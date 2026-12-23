"""Opt-in rolling minutes review. Only the meeting actor can publish a result."""

from collections import deque
from dataclasses import asdict, dataclass
from time import monotonic

import numpy as np
import yaml

from .session import Ring
from .models import pcm
from .fusion import Evidence, State, decide, POLICIES


@dataclass(frozen=True)
class WindowConfig:
    window_s: int = 60
    hop_s: int = 15
    warmup_s: int = 60
    right_context_s: int = 5
    budget_s: float = 8
    min_anchor_ms: int = 2000
    min_anchor_rounds: int = 2
    min_purity: float = 0.70
    min_confidence: float = 0.75
    min_margin: float = 0.30
    max_overlap: float = 0.12
    policy: str = "max"
    publish_margin: float = 0.0
    trace_proposals: bool = False
    min_new_s: int = 5
    short_window_s: int = 0
    long_hold_s: int = 60
    vp_floor: float = 0.60
    vp_gap: float = 0.15
    keep_overlaps: bool = False

    def __post_init__(self):
        for key in (
            "window_s",
            "hop_s",
            "warmup_s",
            "right_context_s",
            "min_anchor_ms",
            "min_anchor_rounds",
            "min_new_s",
            "short_window_s",
            "long_hold_s",
        ):
            if type(getattr(self, key)) is not int:
                raise ValueError(key)
        if (
            self.policy not in POLICIES
            or type(self.trace_proposals) is not bool
            or type(self.keep_overlaps) is not bool
            or self.min_new_s < 1
            or self.long_hold_s < 0
            or (
                self.short_window_s != 0
                and not self.hop_s + self.right_context_s
                <= self.short_window_s
                < self.window_s
            )
        ):
            raise ValueError("invalid decision or adaptive settings")
        if not (
            0 <= self.right_context_s < self.warmup_s <= self.window_s
            and 0 < self.hop_s <= self.window_s - self.right_context_s
            and self.min_anchor_ms > 0
            and self.min_anchor_rounds > 0
        ):
            raise ValueError("invalid warmup/window/hop/context or anchor limits")
        for key in (
            "budget_s",
            "min_purity",
            "min_confidence",
            "min_margin",
            "max_overlap",
            "publish_margin",
            "vp_floor",
            "vp_gap",
        ):
            value = getattr(self, key)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(key)
            if key != "budget_s" and not 0 <= value <= 1:
                raise ValueError(key)
        if self.budget_s <= 0:
            raise ValueError("budget_s must be positive")

    @classmethod
    def load(cls, path, **overrides):
        with open(path, encoding="utf8") as f:
            data = yaml.safe_load(f)
        return cls(**{**data, **{k: v for k, v in overrides.items() if v is not None}})


@dataclass(frozen=True)
class Row:
    round_id: int
    first: int
    stop: int
    start_ms: int
    end_ms: int
    speaker: str
    status: str = "assigned"

    @property
    def key(self):
        return (self.round_id, self.first, self.stop)

    @property
    def anchor(self):
        return (
            self.status == "assigned"
            and self.speaker != "UNKNOWN"
            and not self.speaker.startswith("~")
        )


@dataclass(frozen=True)
class Window:
    start_ms: int
    end_ms: int
    cutoff_ms: int
    tail: bool
    audio: np.ndarray
    rows: tuple[Row, ...]
    config: WindowConfig

    def eligible(self, row):
        return row.end_ms <= self.cutoff_ms and row.status != "overlap"


@dataclass(frozen=True)
class Proposal:
    key: tuple[int, int, int]
    speaker: str
    confidence: float
    margin: float
    original_cos: float | None = None
    target_cos: float | None = None


class FrameReviewer:
    """Assign independent local slots to existing global IDs via clean frozen rows."""

    def __init__(self, infer):
        from scipy.optimize import linear_sum_assignment

        self.assign = linear_sum_assignment
        self.infer = infer

    def __call__(self, job):
        c = job.config
        p = np.asarray(self.infer(job.audio), dtype=np.float32)
        if (
            p.ndim != 2
            or p.shape[1] < 2
            or abs(len(p) * 160 - len(job.audio)) > 160
            or not np.all((p >= 0) & (p <= 1))
        ):
            raise ValueError(
                "need independent 10 ms probabilities for exactly this window"
            )
        names = sorted({r.speaker for r in job.rows if r.anchor})
        if not names:
            return []
        index = {name: i for i, name in enumerate(names)}
        votes = np.zeros((p.shape[1], len(names)))
        rounds = {}
        candidates = []
        for row in job.rows:
            a = (row.start_ms - job.start_ms) // 10
            b = (row.end_ms - job.start_ms + 9) // 10
            if b > len(p) or row.status == "overlap":
                continue
            region = p[a:b]
            overlap = ((region >= 0.5).sum(axis=1) > 1).mean()
            scores = region.mean(axis=0)
            slot = int(scores.argmax())
            top = float(scores[slot])
            margin = top - float(np.partition(scores, -2)[-2])
            if (
                top < c.min_confidence
                or margin < c.min_margin
                or overlap > c.max_overlap
            ):
                continue
            if row.anchor:
                j = index[row.speaker]
                votes[slot, j] += min(3000, row.end_ms - row.start_ms)
                rounds.setdefault((slot, j), set()).add(row.round_id)
            if job.eligible(row):
                candidates.append((row, slot, top, margin))

        # Unmatched slots are legal. Reject ambiguous mappings in either direction.
        good = np.zeros_like(votes)
        for (i, j), ids in rounds.items():
            support = votes[i, j]
            if (
                support >= c.min_anchor_ms
                and len(ids) >= c.min_anchor_rounds
                and support >= c.min_purity * max(votes[i].sum(), votes[:, j].sum())
            ):
                good[i, j] = support
        ii, jj = self.assign(good, maximize=True)
        mapping = {i: names[j] for i, j in zip(ii, jj) if good[i, j]}
        return [
            Proposal(row.key, mapping[slot], top, margin)
            for row, slot, top, margin in candidates
            if slot in mapping
        ]


def _predict(reviewer, job):
    # A plugin may yield proposals lazily. Materialize on the worker, never on poll().
    return tuple(reviewer(job))


class RollingReview:
    """One per meeting. Feed frozen rows only. executor=None is synchronous replay only."""

    def __init__(self, config, reviewer, sink, *, executor=None):
        self.config = config
        self.reviewer = reviewer
        self.sink = sink
        self.executor = executor
        self.audio = Ring(config.window_s * 16000 + 160)
        self.rows = deque()
        self.best = {}
        self.next_ms = config.warmup_s * 1000
        self.pending = None
        self.closed = False
        self.last_end = 0
        self.long_until = -1

    def push_audio(self, samples, start_sample):
        if self.closed or start_sample != self.audio.end:
            raise ValueError("closed or discontinuous review audio")
        self.audio.append(pcm(samples))
        start = self.audio.end // 160 * 10 - self.config.window_s * 1000
        while self.rows and self.rows[0].start_ms < start:
            self.best.pop(self.rows.popleft().key, None)

    def add(self, row):
        if (
            self.closed
            or row.start_ms < 0
            or row.start_ms >= row.end_ms
            or row.end_ms * 16 > self.audio.end
            or row.first < 0
            or row.stop <= row.first
            or not isinstance(row.speaker, str)
            or not row.speaker
        ):
            raise ValueError(
                "expected ordered, non-overlapping frozen rows in available audio"
            )
        if row.start_ms < self.last_end:
            if self.config.keep_overlaps:
                return False
            raise ValueError("expected ordered, non-overlapping frozen rows")
        self.last_end = row.end_ms
        self.rows.append(row)
        return True

    def observe(self, events):
        for e in events:
            if e["final"]:
                for s in e["segments"]:
                    self.add(
                        Row(
                            e["round_id"],
                            s["first"],
                            s["stop"],
                            s["start_ms"],
                            s["end_ms"],
                            s["speaker"],
                            s["status"],
                        )
                    )

    def _snapshot(self, end, tail):
        size = self.config.window_s
        if self.config.short_window_s:
            recent = [
                r
                for r in self.rows
                if r.start_ms >= end - self.config.short_window_s * 1000
                and r.end_ms <= end
            ]
            # Use original, causally available labels only. Retain the larger audio ring.
            if (
                len({r.speaker for r in recent if r.anchor}) >= 4
                or sum(not r.anchor for r in recent[-5:]) >= 2
            ):
                self.long_until = end + self.config.long_hold_s * 1000
            if end > self.long_until:
                size = self.config.short_window_s
        start = max(0, end - size * 1000)
        cutoff = end if tail else end - self.config.right_context_s * 1000
        rows = tuple(r for r in self.rows if r.start_ms >= start and r.end_ms <= end)
        if not rows or not any(r.end_ms <= cutoff for r in rows):
            self.sink(dict(kind="skip", reason="empty", end_ms=end, tail=tail))
            return None
        audio = self.audio.read(start * 16, end * 16).copy()
        audio.flags.writeable = False
        return Window(start, end, cutoff, tail, audio, rows, self.config)

    def _publish(self, job, proposals, elapsed):
        # Validate the entire batch before publishing. Never feed revisions into anchors.
        rows = {r.key: r for r in job.rows if job.eligible(r)}
        known = {r.speaker for r in job.rows if r.anchor}
        updates = []
        accepted = {}
        seen = set()
        audit = []
        for p in proposals:
            if (
                p.key not in rows
                or p.key in seen
                or p.speaker not in known
                or not 0 <= p.confidence <= 1
                or not 0 <= p.margin <= 1
                or any(
                    v is not None and not -1 <= v <= 1
                    for v in (
                        getattr(p, "original_cos", None),
                        getattr(p, "target_cos", None),
                    )
                )
            ):
                raise ValueError(
                    "invalid proposal, unmapped ID, duplicate or out of scope"
                )
            seen.add(p.key)
            r = rows[p.key]
            old = self.best.get(p.key, State(r.speaker))
            v = Evidence(
                job.end_ms,
                p.speaker,
                float(p.confidence),
                float(p.margin),
                *[
                    None if x is None else float(x)
                    for x in (
                        getattr(p, "original_cos", None),
                        getattr(p, "target_cos", None),
                    )
                ],
            )
            state, reason = decide(self.config, r.speaker, old, v)
            if self.config.trace_proposals:
                audit.append(
                    dict(
                        key=p.key,
                        **asdict(v),
                        previous=old.speaker,
                        result=state.speaker,
                        reason=reason,
                    )
                )
            accepted[p.key] = state
            if old.speaker != state.speaker:
                updates.append(
                    dict(
                        **asdict(r),
                        previous=old.speaker,
                        target=state.speaker,
                        confidence=float(p.confidence),
                        margin=float(p.margin),
                    )
                )
        self.sink(
            dict(
                kind="review",
                start_ms=job.start_ms,
                end_ms=job.end_ms,
                cutoff_ms=job.cutoff_ms,
                tail=job.tail,
                applied_ms=self.audio.end // 16,
                elapsed_s=elapsed,
                rows=len(job.rows),
                eligible=len(rows),
                proposed=len(seen),
                updates=updates,
                **(
                    dict(evidence=audit, eligible_keys=list(rows))
                    if self.config.trace_proposals
                    else {}
                ),
            )
        )
        active = {r.key for r in self.rows}
        self.best.update({k: v for k, v in accepted.items() if k in active})

    def _poll(self):
        if self.pending is None:
            return
        future, job, start = self.pending
        elapsed = monotonic() - start
        if not future.done():
            if elapsed > self.config.budget_s:
                future.cancel()
            return
        self.pending = None
        if elapsed > self.config.budget_s or future.cancelled():
            self.sink(
                dict(kind="skip", reason="timeout", end_ms=job.end_ms, tail=False)
            )
            return
        try:
            proposals = future.result()
            self._publish(job, proposals, elapsed)
        except Exception as exc:
            self.sink(
                dict(
                    kind="skip",
                    reason="worker_error",
                    error=type(exc).__name__,
                    end_ms=job.end_ms,
                    tail=False,
                )
            )

    def tick(self, *, overloaded=False):
        """Call after delivering current ASR callbacks, on the meeting actor."""
        if self.closed:
            raise RuntimeError("review ended")
        self._poll()
        now = self.audio.end // 160 * 10
        if now < self.next_ms:
            return
        hop = self.config.hop_s * 1000
        self.next_ms += ((now - self.next_ms) // hop + 1) * hop
        if overloaded or self.pending is not None:
            self.sink(
                dict(
                    kind="skip",
                    reason="pressure" if overloaded else "busy",
                    end_ms=now,
                    tail=False,
                )
            )
            return
        job = self._snapshot(now, False)
        if job is None:
            return
        start = monotonic()
        if self.executor is None:
            self._publish(job, _predict(self.reviewer, job), monotonic() - start)
        else:
            try:
                self.pending = (
                    self.executor.submit(_predict, self.reviewer, job),
                    job,
                    start,
                )
            except RuntimeError:
                self.sink(dict(kind="skip", reason="rejected", end_ms=now, tail=False))

    def finish(self):
        """Replay scores the tail separately. Live hosts keep their own final pass."""
        if self.closed:
            return
        self.closed = True
        if self.pending is not None:
            future, job, _ = self.pending
            future.cancel()
            self.pending = None
            self.sink(dict(kind="skip", reason="eos", end_ms=job.end_ms, tail=False))
        if self.executor is None and self.audio.end >= 16:
            job = self._snapshot(self.audio.end // 16, True)
            if job is not None:
                start = monotonic()
                self._publish(job, _predict(self.reviewer, job), monotonic() - start)
        self.audio.data.fill(0)
        self.rows.clear()
        self.best.clear()
