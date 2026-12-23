"""Optional, cancellable replay. The worker only sees snapshots, never a live bank."""

from dataclasses import dataclass
from threading import Event
from time import monotonic
from collections import Counter
import numpy as np


@dataclass(frozen=True)
class Rebuild:
    replay_s: int = 90
    anchors: int = 4
    cooldown_s: int = 120
    timeout_s: int = 15
    holdout_s: int = 15
    min_gain: float = 0.05
    takeover: bool = False
    automatic: bool = False

    def __post_init__(self):
        if any(
            type(v) is not int or v <= 0
            for v in (self.replay_s, self.cooldown_s, self.timeout_s, self.holdout_s)
        ):
            raise ValueError("positive integer durations required")
        if (
            type(self.anchors) is not int
            or not 0 <= self.anchors <= 4
            or not self.holdout_s < self.replay_s <= 120
            or not 0.0 < self.min_gain <= 1
            or type(self.takeover) is not bool
            or type(self.automatic) is not bool
        ):
            raise ValueError("invalid rebuild configuration")


@dataclass(frozen=True)
class Proof:
    """Frozen independent voice evidence on [a,b), absolute 10 ms frames."""

    a: int
    b: int
    name: str


def evidence(bank, start, end, count):
    """Select independent audio samples from confirmed profiles, never enrollment PCM."""
    proofs = []
    anchors = []
    for name, profile in sorted(bank.profiles.items()):
        if profile.tentative:
            continue
        approved = []
        for s in profile.samples:
            if s.a < 10000 or s.quality < 0.95 or s.ms < 700:
                continue
            # Leave the query out. A registered example can corroborate an in-meeting clip.
            refs = [
                r for r in profile.samples if r is not s and (r.b <= s.a or r.a >= s.b)
            ]
            if profile.reg is not None:
                refs.append(profile.reg)
            if not refs or max(float(r.vec @ s.vec) for r in refs) < 0.65:
                continue
            if any(
                float((p.scales @ s.vec).max()) > 0.55
                for k, p in bank.profiles.items()
                if k != name
            ):
                continue
            a, b = (s.a + 9) // 10, s.b // 10
            if start <= a < b <= end:
                proofs.append(Proof(a, b, name))
            if b <= start and s.ms >= 2300:
                approved.append(s)
        if approved and count:
            s = max(approved, key=lambda z: (z.quality, z.ms, z.b))
            anchors.append((name, s))
    active = Counter()
    for p in proofs:
        active[p.name] += p.b - p.a
    selected = []
    for name, s in sorted(anchors, key=lambda x: (active[x[0]], -x[1].b, x[0])):
        if (
            len(selected) >= count
            or len(set(active) | {k for k, _ in selected} | {name}) > 6
        ):
            continue
        if any(float(prev.vec @ s.vec) > 0.55 for _, prev in selected):
            continue
        selected.append((name, s))
    clips = []
    for name, s in sorted(selected):
        length = min(300, s.ms // 10 - 30) * 160
        a = (len(s.audio) - length) // 2
        clips.append((name, s.audio[a : a + length].copy()))
    return tuple(sorted(proofs, key=lambda p: p.a)), clips


def prefix(clips):
    chunks = []
    spans = []
    n = 0
    for name, x in clips:
        length = len(x) // 160
        if not 200 <= length <= 300 or length * 160 != len(x):
            raise ValueError("anchor must be 2-3s aligned to 10ms")
        spans.append(Proof(n + 15, n + length - 15, name))
        chunks.extend([x, np.zeros(5120, np.float32)])
        n += length + 32
    return (np.concatenate(chunks) if chunks else np.empty(0, np.float32)), spans


def _fit(probs, rows, anchors):
    from scipy.optimize import linear_sum_assignment

    names = sorted({p.name for p in rows})
    slots = probs.shape[1]
    if not names:
        return {}
    support = np.zeros((slots, len(names)))
    durations = np.zeros(len(names))
    counts = Counter()
    for p in rows:
        k = names.index(p.name)
        support[:, k] += probs[p.a : p.b].sum(axis=0)
        durations[k] += p.b - p.a
        counts[p.name] += 1
    f1 = 2 * support / np.maximum(1, support.sum(axis=1, keepdims=True) + durations)
    # A collision invalidates the prefix hint for both identities.
    hints = {}
    for p in anchors:
        m = probs[p.a : p.b].mean(axis=0)
        j = int(m.argmax())
        if m[j] >= 0.80 and m[j] - np.delete(m, j).max() >= 0.30:
            hints[j] = None if j in hints else (p.name, m[j])
    scores = np.full_like(support, -1.0)
    for i in range(slots):
        for k, name in enumerate(names):
            hint = hints.get(i)
            if hint and hint[0] != name:
                continue
            if support[i, k] < 70 or (counts[name] < 2 and hint is None):
                continue
            scores[i, k] = (
                f1[i, k] if hint is None else 0.75 * f1[i, k] + 0.25 * hint[1]
            )
    allowed = scores.copy()
    for i, k in np.ndindex(scores.shape):
        competitor = max(
            np.delete(scores[i], k).max(initial=0),
            np.delete(scores[:, k], i).max(initial=0),
        )
        if scores[i, k] - competitor < 0.10:
            allowed[i, k] = -1
    r, c = linear_sum_assignment(
        np.column_stack([allowed, np.full((slots, slots), 0.65)]), maximize=True
    )
    return {
        int(i): names[k]
        for i, k in zip(r, c)
        if k < len(names) and allowed[i, k] > 0.65
    }


def validate(a, b, proofs, anchors, offset, holdout, required_gain):
    """Compare A and B on disjoint real evidence. No A pseudo-labels as truth."""
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or len(b) < offset + len(a)
        or not np.all((b >= 0) & (b <= 1))
    ):
        raise ValueError("bad validation inputs")
    if any(p.a < 0 or p.b > len(a) or p.a >= p.b for p in proofs) or any(
        x.b > y.a for x, y in zip(proofs, proofs[1:])
    ):
        raise ValueError("invalid or overlapping independent evidence")
    cut = len(a) - holdout
    train = [p for p in proofs if p.b <= cut]
    test = [p for p in proofs if p.a >= cut]
    train_b = [Proof(p.a + offset, p.b + offset, p.name) for p in train]
    ma = _fit(a, train, [])
    mb = _fit(b, train_b, anchors)
    covered = {p.name for p in test}
    n = sum(p.b - p.a for p in test)
    result = dict(
        a_map=ma,
        b_map=mb,
        held_frames=n,
        accept=False,
        reason="insufficient_validation",
    )
    if (
        n < 400
        or len(covered) < 2
        or not covered.issubset(set(ma.values()))
        or not covered.issubset(set(mb.values()))
        or not set(ma.values()).issubset(set(mb.values()))
    ):
        return result

    def correct(data, mapping, shift):
        totals = Counter()
        for t in test:
            x = data[t.a + shift : t.b + shift]
            j = x.argmax(axis=1)
            totals[t.name] += sum(
                1
                for slot, peak in zip(j, x.max(1))
                if peak >= 0.55 and mapping.get(slot) == t.name
            )
        return totals

    left, right = correct(a, ma, 0), correct(b, mb, offset)
    gain = (sum(right.values()) - sum(left.values())) / n
    ok = gain >= required_gain and all(right[k] >= left[k] for k in covered)
    return dict(result, accept=ok, reason="validated" if ok else "low_gain", gain=gain)


def _run(factory, stream, wave, cancel, until, active, options):
    if cancel.is_set() or monotonic() >= until:
        raise TimeoutError("replay cancelled")
    if stream is None:
        stream = factory()
        if stream is active:
            raise ValueError("factory must return a new, empty state")
        if options.history != "disabled":
            stream.enable_history(options.update_period)
    chunks = []
    for i in range(0, len(wave), 16000):
        if cancel.is_set() or monotonic() >= until:
            raise TimeoutError("replay cancelled")
        p = stream.push(wave[i : i + 16000])
        if len(p):
            chunks.append(p)
    # No flush. Keep the live cache and the unconsumed right context.
    return stream, chunks


class Shadow:
    """One controller per meeting. Provide a shared low-priority thread executor per GPU."""

    def __init__(self, factory, executor, config=None):
        self.active = None
        self.anchor_sources = {}
        self.factory = factory
        self.executor = executor
        self.c = config or Rebuild()
        self.job = None
        self.last_start = None
        self.next_check = 0
        self.signal = None
        self.stats = Counter()
        self.last_result = None

    def _stop(self, reason):
        if self.job:
            self.cancel.set()
            self.job.cancel()
            self.job = None
            self.chunks = []
            self.anchor_sources = {}
            self.stats[reason] += 1
        return False

    def close(self):
        self._stop("cancelled")
        self.active = None
        self.anchor_sources = {}

    def start(self, s, *, force_test=False):
        end = s.audio.end // 160
        q = end - self.c.replay_s * 100
        if self.job or s.eos or s.overloaded or q < max(0, s.reset_at // 10):
            return False
        if (
            self.last_start is not None
            and end - self.last_start < 100 * self.c.cooldown_s
        ):
            return False
        if force_test and self.c.takeover:
            raise ValueError("forced test must run in shadow mode")
        x = s.audio.read(q * 160, s.audio.end)
        if x is None:
            self.stats["missing_pcm"] += 1
            return False
        refs, clips = evidence(s.bank, q, end, self.c.anchors)
        if not force_test and len({r.name for r in refs}) < 2:
            self.stats["insufficient_proofs"] += 1
            return False
        prompt, self.anchors = prefix(clips)
        self.offset = len(prompt) // 160
        self.anchor_sources = {k: s.bank.profiles[k].samples for k, _ in clips}
        self.q = q
        self.proofs = refs
        self.epoch = s.epoch
        self.cut = end
        self.last_start = end
        self.chunks = []
        self.cursor = s.audio.end
        self.consumed = False
        self.until = monotonic() + self.c.timeout_s
        self.cancel = Event()
        self.job = self.executor.submit(
            _run,
            self.factory,
            None,
            np.concatenate([prompt, x]),
            self.cancel,
            self.until,
            self.active,
            s.opt,
        )
        self.stats["started"] += 1
        return True

    def _trigger(self, s):
        now = s.activity.end
        if now < self.next_check:
            return False
        self.next_check = now + 500
        # Repeated strong frozen voice observations disagree with a slot's recent identity.
        conflicts = []
        for slot, v in enumerate(s.history.votes):
            if not v:
                continue
            name = v[-1][0]
            for other, p in s.bank.profiles.items():
                if other == name or p.tentative:
                    continue
                for z in p.samples:
                    if z.quality < 0.95 or z.b < now * 10 - 30000 or z.a < s.reset_at:
                        continue
                    frames = s.activity.read(z.a // 10, z.b // 10)
                    if frames is not None and frames[:, slot].mean() >= 0.80:
                        conflicts.append((z.b, slot, other))
        current = max(conflicts) if len(conflicts) >= 2 else None
        previous = self.signal
        self.signal = current
        return bool(
            previous
            and current
            and current[0] > previous[0]
            and current[1:] == previous[1:]
        )

    def poll(self, m):
        s = m.session
        try:
            if not self.job:
                if (
                    self.c.automatic
                    and not s.eos
                    and not s.overloaded
                    and self._trigger(s)
                ):
                    self.start(s)
                return []
            if (
                s.eos
                or s.overloaded
                or s.epoch != self.epoch
                or monotonic() >= self.until
            ):
                self._stop("expired")
                return []
            if not self.job.done():
                return []
            stream, pieces = self.job.result()
            if not self.consumed:
                self.chunks.extend(pieces)
                self.consumed = True
            if self.cursor < s.audio.end:
                x = s.audio.read(self.cursor, s.audio.end)
                if x is None:
                    self._stop("gap")
                    return []
                self.cursor = s.audio.end
                self.consumed = False
                self.job = self.executor.submit(
                    _run,
                    self.factory,
                    stream,
                    x.copy(),
                    self.cancel,
                    self.until,
                    self.active,
                    s.opt,
                )
                return []
            cut = s.activity.end
            committed = self.q + sum(map(len, self.chunks)) - self.offset
            if committed < max(cut, self.cut):
                return []
            a = s.activity.read(self.q, self.cut)
            if a is None or committed * 160 > self.cursor + 159 or stream is m.diarizer:
                self._stop("alignment")
                return []
            b = np.concatenate(self.chunks)
            proofs = [Proof(t.a - self.q, t.b - self.q, t.name) for t in self.proofs]
            check = validate(
                a,
                b,
                proofs,
                self.anchors,
                self.offset,
                self.c.holdout_s * 100,
                self.c.min_gain,
            )
            self.last_result = dict(
                check,
                anchors=len(self.anchors),
                cut=cut,
                origin=self.q,
                prefix=self.offset,
            )
            s._log("shadow", **self.last_result)
            sources_before = self.anchor_sources
            self._stop(check["reason"])
            if not check["accept"] or not self.c.takeover:
                return []
            current, _ = evidence(s.bank, self.q, self.cut, 0)
            if any(
                k not in s.bank.profiles or s.bank.profiles[k].samples is not sources
                for k, sources in sources_before.items()
            ):
                self.stats["stale_anchors"] += 1
                return []
            if not set(self.proofs).issubset(set(current)) or any(
                k not in s.bank.profiles for k in check["b_map"].values()
            ):
                self.stats["stale_bank"] += 1
                return []
            suffix = b[self.offset + cut - self.q :]
            if monotonic() >= self.until or len(suffix) > len(s.activity.data):
                self.stats["alignment"] += 1
                return []
        except Exception as exc:
            self.last_result = {"reason": "error", "error": type(exc).__name__}
            self._stop("error")
            return []
        # Only the single-writer owner can commit. Do not swallow failures after swap.
        s.reset_slots()
        self.active = m.diarizer = stream
        for slot, name in check["b_map"].items():
            s.history.observe(slot, name, cut * 10)
        self.stats["takeovers"] += 1
        if len(suffix):
            s.push_activity(suffix, cut)
        return s.refresh()
