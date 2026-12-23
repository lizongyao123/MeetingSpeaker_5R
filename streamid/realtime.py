"""Win24 opt-in single-writer session. All timestamps are integer milliseconds."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic_ns

import numpy as np
import yaml

from .decoder import Turn, UNK
from .history import Activity, Patch, Step
from .session import Session, Word


@dataclass(frozen=True)
class LiveOptions:
    history: str = "disabled"  # disabled | observe | apply
    age_ms: int | None = 10000
    overlay_ms: int = 30000
    gate: str = "inherit"  # inherit | stable
    confirm_ms: int = 600
    max_changes: int = 2
    update_period: int | None = None

    def __post_init__(self):
        if self.history not in ("disabled", "observe", "apply") or self.gate not in (
            "inherit",
            "stable",
        ):
            raise ValueError("invalid Win24 mode")
        for k in ("age_ms", "overlay_ms", "confirm_ms", "max_changes", "update_period"):
            v = getattr(self, k)
            if v is None and k in ("age_ms", "update_period"):
                continue
            if type(v) is not int or v <= 0:
                raise ValueError(k)
        if self.overlay_ms % 10:
            raise ValueError("overlay_ms must align to 10ms")
        if self.history == "disabled" and self.update_period is not None:
            raise ValueError("use observe or apply to configure the HF cache")

    @classmethod
    def load(cls, path):
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8"))["live"])


def now_ms():
    return monotonic_ns() // 1_000_000


@dataclass
class Pending:
    sent: int
    accepted: tuple = ()
    changes: int = 0
    vote: tuple = ()
    vote_at: int = -1
    writable: bool = True


class RealtimeSession(Session):
    """Use step() for the ordered backend and patch_activity() for delayed revisions."""

    def __init__(
        self,
        encode,
        compare=None,
        config=None,
        audit=None,
        *,
        options=None,
        clock=now_ms,
        trace=None,
    ):
        super().__init__(encode, compare, config, audit, trace=trace)
        self.opt = options or LiveOptions()
        if self.c.rounds != 5 or self.c.extra_embeddings:
            raise ValueError("Win24 requires rounds=5, extra_embeddings=0")
        self.clock = clock
        self._last_clock = -1
        self.activity = Activity(len(self.activity.data), self.c.slots)
        self.pending = {}
        self.stats = Counter(self.stats)
        self.seq = -1
        self.read_only = False
        self._seen = {}
        self._last_words = None
        self._submitted = 0
        self._cut_ms = 0

    def _now(self):
        t = self.clock()
        if type(t) is not int or t < self._last_clock:
            raise ValueError("need monotonic integer milliseconds")
        self._last_clock = t
        return t

    @property
    def deadline(self):
        if self.queue and self.opt.age_ms is not None:
            return self.pending[self.queue[0].rid].sent + self.opt.age_ms
        return None

    def _log(self, kind, **fields):
        if self.trace:
            self.trace(dict(kind=kind, epoch=self.epoch, at_ms=self._now(), **fields))

    def _sample_range(self, t, x, y):
        # A different crop after a 10ms boundary change must not trigger another forward.
        seen = self._seen.setdefault(t.rid, [])
        if (x, y) not in self.features:
            if self.read_only or any(a < t.b and t.a < b for a, b in seen):
                self.stats["crop_skipped"] += 1
                return
            seen.append((t.a, t.b))
        super()._sample_range(t, x, y)

    def _verify(self, reference, s):
        if self.read_only:
            return self.checks.get((reference, s))
        return super()._verify(reference, s)

    def _patch(self, epoch, seq, p, hi):
        if self.opt.history == "disabled":
            return False
        if self.eos or epoch != self.epoch:
            self.stats["stale_epoch"] += 1
            return False
        lo = max(self.reset_at // 10, self.activity.end - self.opt.overlay_ms // 10)
        apply = self.opt.history == "apply"
        try:
            n, changed, flips = self.activity.patch(p, seq, lo, hi, apply)
        except (TypeError, ValueError, OverflowError):
            self.stats["invalid_patch"] += 1
            return False
        self.stats.update(patch_frames=n, changed_frames=changed, slot_flips=flips)
        if n and self.trace:
            self._log(
                "history_patch",
                seq=seq,
                start=p.start,
                changed=changed,
                flips=flips,
                frames=np.asarray(p.probs).tolist(),
                valid=None if p.valid is None else np.asarray(p.valid).tolist(),
            )
        if apply and changed:
            # Cached turn boundaries depend on neighbouring rounds too.
            for row in self.queue:
                row.cached = None
            return True
        return False

    def patch_activity(self, epoch, seq, patch):
        events = self.tick()
        if self._patch(epoch, seq, patch, self.activity.end):
            events += self._review(True)
        return events

    def step(self, step):
        events = self.tick()
        if (
            type(step.seq) is not int
            or not 0 <= step.seq < 2**63
            or type(step.start) is not int
        ):
            raise ValueError("invalid step coordinates")
        if step.epoch != self.epoch or step.seq <= self.seq:
            self.stats["ignored_step"] += 1
            return events
        if (
            not len(step.new)
            or (step.start + len(step.new)) * 160 > self.audio.end + 159
        ):
            raise ValueError("step exceeds real media")
        self._log("step", seq=step.seq, start=step.start, input_samples=self.audio.end)
        self.push_activity(step.new, step.start)
        self.seq = step.seq
        for p in step.patches:
            self._patch(step.epoch, step.seq, p, step.start)
        return events + self._review(False)

    def _review(self, readonly):
        self.read_only = readonly
        try:
            return self._refresh()
        finally:
            self.read_only = False

    def _live_turns(self):
        # Open pre-switch rows remain visible, but never cross a slot namespace.
        saved = self.queue
        try:
            self.queue = [r for r in saved if r.words[0].start_ms >= self._cut_ms]
            if not self.queue:
                return []
            turns = self._turns()
            self._joint(turns)
            return turns
        finally:
            self.queue = saved

    def _allow(self, row, current, st):
        if row.last is None or self.opt.gate == "inherit":
            return True
        old = [s["speaker"] for s in row.last for _ in range(s["first"], s["stop"])]
        edits = [
            t
            for t in current
            if any(k != t.label for k in old[t.index : t.index + len(t.words)])
        ]
        if not edits:
            st.vote = ()
            return True
        # A missing row that now has clean candidate speech may enter the
        # provisional pool. Never demote a confirmed identity this way.
        if all(
            t.label.startswith("~")
            and all(k == UNK for k in old[t.index : t.index + len(t.words)])
            for t in edits
        ):
            st.vote = ()
            return True
        if st.changes >= self.opt.max_changes:
            return False
        fast = True
        for t in edits:
            if (
                not t.complete
                or t.blocked
                or t.label not in self.bank.profiles
                or self.bank.profiles[t.label].tentative
                or t.frame_coverage < 0.80
                or t.frame_margin < 0.15
                or t.overlap > 0.12
                or t.vp_state == "conflict"
            ):
                st.vote = ()
                return False
            if any(
                m.name in old[t.index : t.index + len(t.words)]
                and m.name != t.label
                and m.good
                and m.trusted >= 0.60
                for m in t.matches
            ):
                st.vote = ()
                return False
            verified = any(m.name == t.label and m.good for m in t.matches)
            urgent = (
                t.change in ("asr", "both")
                and verified
                and t.frame_coverage >= 0.90
                and t.frame_margin >= 0.25
            )
            if st.changes and not verified:
                st.vote = ()
                return False
            if not verified and (
                t.slot is None
                or len(self.history.votes[t.slot]) < 2
                or self.history.votes[t.slot][-1][0] != t.label
            ):
                st.vote = ()
                return False
            fast &= urgent or (
                verified
                and all(
                    k == UNK or k.startswith("~")
                    for k in old[t.index : t.index + len(t.words)]
                )
            )
        vote = tuple((t.index, len(t.words), t.label) for t in current)
        if vote != st.vote:
            st.vote, st.vote_at = vote, self.stable_ms
        if not fast and self.stable_ms - st.vote_at < self.opt.confirm_ms:
            return False
        st.changes += 1
        st.vote = ()
        return True

    def _refresh(self):
        turns = self._live_turns()
        events = []
        # Feature extraction may have crossed a wall-clock deadline.
        for row in self.queue:
            current = [t for t in turns if t.rid == row.rid]
            st = self.pending.get(row.rid)
            if st is None:
                st = self.pending[row.rid] = Pending(self._submitted)
            if self.opt.age_ms is not None and self._now() >= st.sent + self.opt.age_ms:
                st.writable = False
                if row.last is None:
                    missing = Turn(
                        row.words, None, 0, 0, "none", rid=row.rid, epoch=self.epoch
                    )
                    events += self._emit(row, [missing], False)
                continue
            if not current:
                if row.last is None:
                    # A newly arriving delayed ASR final straddles a switch.
                    current = [
                        Turn(
                            row.words, None, 0, 0, "none", rid=row.rid, epoch=self.epoch
                        )
                    ]
                else:
                    continue
            st.writable = self._allow(row, current, st)
            if st.writable:
                st.accepted = tuple(current)
                events += self._emit(row, current, False)
            else:
                self.stats["held"] += 1
                self._log("held", round_id=row.rid, targets=[t.label for t in current])
        return events + self.tick()

    def _seal(self, reason):
        row = self.queue[0]
        st = self.pending[row.rid]
        old = row.words[0].start_ms < self._cut_ms
        # Only learn from the accepted path. No sixth transcript, no extra forward.
        if not old and st.writable and st.accepted:
            turns = [
                replace(t)
                for r in self.queue
                if self.pending[r.rid].writable
                for t in self.pending[r.rid].accepted
                if t.a >= self._cut_ms
            ]
            self.read_only = reason == "age"
            try:
                self._freeze(row, turns)
            finally:
                self.read_only = False
            # finish() may drain several rounds without another decode between
            # them. Carry confirmed aliases within the open window only.
            for before, after in zip(st.accepted, turns):
                if before.label.startswith("~") and after.label in self.bank.profiles:
                    for later in self.queue[1:]:
                        state = self.pending[later.rid]
                        state.accepted = tuple(
                            (
                                replace(t, label=after.label)
                                if t.label == before.label
                                else t
                            )
                            for t in state.accepted
                        )
            # A timely exit can confirm a provisional ID before the next text.
            if reason != "age" and (
                self.deadline is None or self._now() < self.deadline
            ):
                for seg in row.last:
                    if seg["speaker"].startswith("~"):
                        labels = {
                            t.label
                            for t in turns
                            if t.rid == row.rid
                            and seg["first"] <= t.index < seg["stop"]
                        }
                        if len(labels) == 1:
                            name = next(iter(labels))
                            if (
                                name in self.bank.profiles
                                or name in self.reserved.values()
                            ):
                                seg["speaker"] = name
                                seg["status"] = (
                                    "assigned"
                                    if name in self.bank.profiles
                                    else "candidate"
                                )
        else:
            self.prev = self.prev_slot = self.prev_candidate = None
        self.queue.pop(0)
        self.pending.pop(row.rid)
        self._seen.pop(row.rid, None)
        self.stats["freeze_" + reason] += 1
        row.version += 1
        event = dict(
            round_id=row.rid,
            revision=row.version,
            final=True,
            segments=[dict(s, decision_state="frozen") for s in row.last],
        )
        self._log(
            "live_freeze", reason=reason, age_ms=self._now() - st.sent, event=event
        )
        return [event]

    def _pop(self):
        return self._seal("eos" if self.eos else "rounds")

    def tick(self):
        self._open()
        events = []
        while self.deadline is not None and self._now() >= self.deadline:
            events += self._seal("age")
        return events

    def submit(self, round_id, words):
        events = self.tick()
        ws = [w if isinstance(w, Word) else Word(**w) for w in words]
        if not ws:
            return events
        if round_id == self.last_id:
            if ws != self._last_words:
                raise ValueError("conflicting ASR retransmission")
            return events
        self._submitted = self._now()
        events += super().submit(round_id, ws)
        self._last_words = ws
        return events

    def reset_slots(self):
        super().reset_slots()
        self.seq = -1
        self._cut_ms = self.reset_at
        self.prev = self.prev_candidate = None

    def finish(self):
        events = self.tick()
        events += super().finish()
        self.activity.overlay.fill(0)
        self._last_words = None
        return events


class RealtimeMeeting:
    """Synchronous HF/array adapter. Schedule tick on the same actor even during silence."""

    def __init__(
        self,
        diarizer,
        encode,
        *,
        compare=None,
        enroll=None,
        config=None,
        options=None,
        clock=now_ms,
        audit=None,
        trace=None,
        shadow=None,
    ):
        self.session = RealtimeSession(
            encode, compare, config, audit, options=options, clock=clock, trace=trace
        )
        self.diarizer = diarizer
        self.shadow = shadow
        if shadow:
            shadow.active = diarizer
        self.eos = False
        opt = self.session.opt
        if opt.history != "disabled":
            if not hasattr(diarizer, "enable_history") or not hasattr(
                diarizer, "push_steps"
            ):
                raise ValueError(
                    "unsupported history backend; use RealtimeSession.step for external NeMo"
                )
            diarizer.enable_history(opt.update_period)
        if (
            shadow
            and self.session.c.buffer_s < shadow.c.replay_s + shadow.c.timeout_s + 2
        ):
            raise ValueError("increase buffer_s for shadow replay and catchup")
        for k, v in (enroll or {}).items():
            self.session.bank.enroll(k, v)

    def _pump(self, x, last):
        s = self.session
        events = []
        if s.opt.history == "disabled":
            chunks = [
                (
                    self.diarizer.push(x, last=True) if last else self.diarizer.push(x),
                    None,
                )
            ]
        else:
            chunks = self.diarizer.push_steps(x, last)
        for new, history in chunks:
            if not len(new):
                continue
            n = s.activity.end
            if s.opt.history != "disabled" and history is None:
                s.stats["missing_history"] += 1
            patches = (
                (Patch(n - len(history), history),)
                if history is not None and len(history)
                else ()
            )
            events += s.step(Step(s.epoch, s.seq + 1, n, new, patches))
        return events

    def tick(self):
        events = self.session.tick()
        if self.shadow and not self.eos:
            events += self.shadow.poll(self)
        return events

    def audio(self, start_sample, samples):
        events = self.tick()
        self.session.push_audio(samples, start_sample)
        return events + self._pump(samples, False)

    def asr(self, round_id, words):
        return self.session.submit(round_id, words)

    def end_audio(self):
        if self.eos:
            return []
        self.eos = True
        if self.shadow:
            self.shadow.close()
        events = self._pump([], True)
        s = self.session
        if abs(s.activity.end * 160 - s.audio.end) > 160:
            raise ValueError("clock drift >10ms at EOS")
        s.seal_activity()
        return events + s.refresh()

    def finish(self):
        events = self.end_audio()
        return events + self.session.finish()
