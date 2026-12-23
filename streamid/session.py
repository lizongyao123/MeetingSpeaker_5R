"""One ordered actor per meeting. Media clock is ms from the original PCM, end exclusive."""

import itertools
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from .bank import Bank, Config, Sample, score
from .decoder import UNK, Turn, boundaries, decode, runs
from .models import pcm
from .context import SlotHistory, word_stats
from .windows import integrate, combine, add_boundary_candidates


@dataclass(frozen=True)
class Word:
    text: str
    start_ms: int
    end_ms: int
    change: bool = False

    def __post_init__(self):
        if (
            not self.text
            or not isinstance(self.text, str)
            or type(self.change) != bool
            or type(self.start_ms) != int
            or type(self.end_ms) != int
            or not 0 <= self.start_ms < self.end_ms
        ):
            raise ValueError("bad ASR word; attach punctuation to a timed word")


@dataclass
class Result:
    rid: int
    words: list
    version: int = 0
    last: object = None
    cached: object = None


class Ring:
    def __init__(self, n, width=None):
        self.data = np.zeros((n,) if not width else (n, width), np.float32)
        self.end = 0

    def append(self, a):
        size = len(self.data)
        if len(a) > size:
            raise ValueError("push smaller media blocks")
        start = self.end % size
        n = min(len(a), size - start)
        self.data[start : start + n] = a[:n]
        if n < len(a):
            self.data[: len(a) - n] = a[n:]
        self.end += len(a)

    def read(self, a, b):
        if a < max(0, self.end - len(self.data)) or b > self.end or a >= b:
            return None
        i = a % len(self.data)
        n = b - a
        if i + n <= len(self.data):
            return self.data[i : i + n]
        return np.concatenate((self.data[i:], self.data[: i + n - len(self.data)]))


class Session:
    """Serialize all methods for one session. Submit only nonduplicated, original-time inputs."""

    def __init__(self, encode, compare=None, config=None, audit=None, *, trace=None):
        self.c = config or Config()
        self.bank = Bank(encode, self.c)
        self.compare = compare
        self.audit = audit
        self.audio = Ring(16000 * self.c.buffer_s)
        self.activity = Ring(100 * self.c.buffer_s, self.c.slots)
        self.stable_ms = 0
        self.external_clock = False
        self.eos = False
        self.pressure = False
        self.extra_left = self.c.extra_embeddings
        self.budget = self.c.max_checks
        self.stats = dict(
            primary=0, extra=0, checks=0, overload_freezes=0, rate_limited=0
        )
        self.births = []
        self.trace = trace
        self._tape = None
        self.epoch = 0
        self.last_id = -1
        self.last_ms = 0
        self.prev = None
        self.prev_candidate = None
        self.prev_slot = None
        self.queue = []
        self.features = OrderedDict()
        self.stabilities = OrderedDict()
        self.checks = OrderedDict()
        self.closed = False
        self.reserved = {}
        self.history = SlotHistory(self.c)
        self.reset_at = 0

    def reset_slots(self):
        """Call on diarizer restart, retaining identity profiles and frozen results."""
        self._open()
        self.epoch += 1
        self.reset_at = self.activity.end * 10
        self.history = SlotHistory(self.c)
        self.bank.slots.clear()
        self.prev_slot = None

    def _open(self):
        if self.closed:
            raise RuntimeError("session is closed")

    def push_audio(self, x, start_sample=None):
        self._open()
        if start_sample is not None and start_sample != self.audio.end:
            raise ValueError("PCM gap or replay")
        if self.eos:
            raise RuntimeError("audio ended")
        self.audio.append(pcm(x))

    @property
    def backlog_ms(self):
        return max(0, self.audio.end // 16 - self.stable_ms)

    @property
    def overloaded(self):
        return self.pressure or self.backlog_ms > self.c.max_backlog_ms

    def set_pressure(self, busy):
        """Host can signal queue/GPU pressure separately from media lag."""
        self._open()
        self.pressure = bool(busy)

    def advance_watermark(self, stable_until_ms):
        """Advance an externally supplied watermark without submitting new frames."""
        self.push_activity(np.empty((0, self.c.slots)), stable_until_ms=stable_until_ms)
        return self.refresh()

    def seal_activity(self):
        """Only after upstream has flushed the last chunk."""
        self._open()
        self.eos = True
        self.stable_ms = self.activity.end * 10

    def push_activity(self, probs, start_frame=None, *, stable_until_ms=None):
        self._open()
        if start_frame is not None and start_frame != self.activity.end:
            raise ValueError("activity gap or replay")
        p = np.asarray(probs, dtype=np.float32)
        if p.ndim != 2 or p.shape[1] != self.c.slots or not np.all((0 <= p) & (p <= 1)):
            raise ValueError(f"expected probabilities [T,{self.c.slots}]")
        if self.eos:
            raise RuntimeError("activity ended")
        available = (self.activity.end + len(p)) * 10
        if stable_until_ms is not None:
            if (
                type(stable_until_ms) is not int
                or not self.stable_ms <= stable_until_ms <= available
            ):
                raise ValueError("non-monotonic or unavailable watermark")
        elif self.external_clock:
            raise ValueError("keep supplying the stable watermark")
        self.activity.append(p)
        self.external_clock = stable_until_ms is not None
        self.stable_ms = stable_until_ms if self.external_clock else available
        if self.trace:
            self.trace(
                dict(
                    kind="activity",
                    start=self.activity.end - len(p),
                    stable_ms=self.stable_ms,
                    epoch=self.epoch,
                    frames=p.tolist(),
                )
            )

    def _sample(self, t, solo_runs):
        if not solo_runs:
            return
        a, b, _k = max(solo_runs, key=lambda r: r[1] - r[0])
        x = max(t.a, (t.a // 10 + a) * 10)
        y = min(t.b, (t.a // 10 + b) * 10)
        guard = min(120, (y - x) // 10)
        x += guard
        y -= guard
        if y - x < self.c.min_query_ms:
            return
        y = min(y, x + 4000)
        self._sample_range(t, x, y)

    def _sample_range(self, t, x, y):
        key = (x, y)
        if key not in self.features:
            wave = self.audio.read(x * 16, y * 16)
            if wave is None:
                return
            if self._tape is not None:
                vec = self._tape.vector(key, wave, self.bank)
            else:
                vec = self.bank.embed(wave) if np.any(wave) else None
            if vec is None:
                return
            self.stats["primary"] += 1
            self.features[key] = Sample(x, y, vec, wave.copy(), t.solo)
            if len(self.features) > 160:
                self.features.popitem(last=False)
        t.sample = self.features[key]
        if key not in self.stabilities:
            if (
                t.sample.ms < self.c.stability_ms
                or self.extra_left < 2
                or self.overloaded
            ):
                return
            self.extra_left -= 2
            before = self.bank.embedding_calls
            self.stabilities[key] = self.bank.stability(t.sample.audio)
            self.stats["extra"] += self.bank.embedding_calls - before
            if len(self.stabilities) > 160:
                self.stabilities.popitem(last=False)
        t.stability = self.stabilities[key]
        if t.stability is not None and t.stability < self.c.stability_cos:
            t.blocked = "unstable_halves"
            t.sample = None

    def _context(self, turns):
        # Require ASR coverage as well as PCM. Never cross a CHG or use the sixth
        # transcript to revise the oldest round. Cache only immutable acoustic features.
        c = self.c
        if not c.extra_embeddings or self.overloaded:
            return
        for i, t in enumerate(turns):
            if (
                not c.future_ms
                or t.blocked
                or t.slot is None
                or t.b - t.a >= 1000
                or t.a < self.reset_at
                or t.solo < 0.95
                or t.overlap > 0.02
            ):
                continue
            end = t.b + c.future_ms
            covered = t.b
            for u in turns[i + 1 :]:
                if (
                    not u.complete
                    or u.change != "none"
                    or u.slot != t.slot
                    or u.a - covered > 100
                    or u.blocked
                ):
                    break
                covered = u.b
                if covered >= end:
                    break
            if covered < end:
                continue
            start = max(t.a, end - 1520)
            key = ("context", start, end, t.slot)
            if key not in self.features:
                if not self.extra_left:
                    continue
                p = self.activity.read(start // 10, (end + 9) // 10)
                if p is None or runs(p, c) != [(0, len(p), t.slot)]:
                    continue
                wave = self.audio.read(start * 16, end * 16)
                if wave is None or not np.any(wave) or end - start < c.min_query_ms:
                    continue
                self.extra_left -= 1
                self.stats["extra"] += 1
                self.features[key] = Sample(
                    start, end, self.bank.embed(wave), wave.copy()
                )
                if len(self.features) > 160:
                    self.features.popitem(last=False)
            t.context = self.features[key]

    def _references(self, sample):
        # Imported/repaired profiles can contain a pending query. Mixed scales
        # cannot be un-mixed, so fall back to independent source vectors.
        for p in self.bank.profiles.values():
            kept = tuple(z for z in p.samples if z.b <= sample.a or z.a >= sample.b)
            if len(kept) == len(p.samples):
                yield p
                continue
            refs = ((p.reg,) if p.reg else ()) + kept
            if refs:
                yield replace(p, samples=kept, scales=np.stack([z.vec for z in refs]))

    def _supplement(self, t):
        if t.context is None or t.proposed or t.matches:
            return
        ranked = sorted(
            (score(t.context.vec, p, t.a, self.c) for p in self._references(t.context)),
            key=lambda m: -m.score,
        )
        if not ranked or not ranked[0].good:
            return
        if len(ranked) > 1 and ranked[0].score - ranked[1].score < self.c.min_gap:
            return
        t.matches = ranked[:5]
        t.evidence[ranked[0].name] = 0.8
        t.prior_only = True

    def _turns(self):
        out = []
        prev = self.prev_slot
        for result in self.queue:
            if result.cached is not None:
                out.extend(
                    replace(t, matches=[], evidence={}, boundary_ids={})
                    for t in result.cached
                )
                prev = out[-1].slot
                continue
            offset = len(out)
            words = result.words
            a = words[0].start_ms // 10
            b = (words[-1].end_ms + 9) // 10
            p = self.activity.read(a, min(b, self.stable_ms // 10))
            kinds = boundaries(
                words,
                p if p is not None else np.empty((0, self.c.slots)),
                a * 10,
                self.c,
                prev,
            )
            start = 0
            for i in range(1, len(words) + 1):
                if (
                    i < len(words)
                    and kinds[i] == "none"
                    and words[i].start_ms - words[i - 1].end_ms < 500
                    and words[i].end_ms - words[start].start_ms <= 3000
                ):
                    continue
                ws = words[start:i]
                t = Turn(ws, None, 0.0, 0.0, kinds[start])
                t.rid = result.rid
                t.index = start
                prob = self.activity.read(t.a // 10, (t.b + 9) // 10)
                t.epoch = self.epoch
                delay = self.c.right_context_ms
                if t.change != "none":
                    delay = max(delay, self.c.switch_context_ms)
                if t.b - t.a < 1000:
                    delay = max(delay, self.c.short_context_ms)
                t.ready_ms = ((t.b + 9) // 10) * 10 + (
                    0 if self.external_clock or self.eos else delay
                )
                water = min(self.audio.end // 16, self.stable_ms)
                retained = max(0, self.activity.end - len(self.activity.data)) * 10
                t.frame_coverage = max(
                    0, (min(water, t.b) - max(retained, t.a)) / (t.b - t.a)
                )
                if (
                    prob is not None
                    and t.b * 16 <= self.audio.end
                    and self.stable_ms >= t.ready_ms
                ):
                    t.complete = True
                    active = max(1, int((prob.max(1) >= self.c.activity).sum()))
                    t.overlap = float(
                        ((prob >= self.c.activity).sum(1) > 1).sum() / active
                    )
                    r = runs(prob, self.c)
                    counts = np.bincount(
                        [k for _, _, k in r],
                        weights=[y - x for x, y, _ in r],
                        minlength=self.c.slots,
                    )
                    if r:
                        t.slot = int(counts.argmax())
                    if self.c.multi_window:
                        shift = min(80, (t.b - t.a) // 100 * 10)
                        lo, hi = t.a // 10, (t.b + 9) // 10
                        # Require both probes; never borrow a frame from a different epoch.
                        extended = None
                        if (
                            shift
                            and delay >= shift
                            and not self.external_clock
                            and (lo * 10 - shift) >= self.reset_at
                            and hi * 10 + shift <= water
                        ):
                            extended = self.activity.read(
                                lo - shift // 10, hi + shift // 10
                            )
                        t.windows = integrate(
                            ws,
                            prob if extended is None else extended,
                            lo * 10 if extended is None else lo * 10 - shift,
                            0 if extended is None else shift,
                        )
                        values = combine(t.windows)
                        t.frame_scores = tuple(map(float, values))
                        winner = int(values.argmax())
                        if counts[winner]:
                            t.slot = winner
                        elif r:
                            # No clean run supporting the soft winner. Never embed the rival instead.
                            t.blocked = "weak_word_margin"
                        elif (
                            values[winner] >= self.c.activity
                            and t.overlap <= self.c.max_overlap
                        ):
                            t.slot = winner
                            t.blocked = "weak_word_margin"
                    if t.slot is not None:
                        t.solo = float(counts[t.slot] / active)
                        t.coverage, t.frame_margin = word_stats(
                            ws, prob, t.slot, t.a // 10 * 10
                        )
                        if t.frame_scores:
                            t.frame_margin = float(
                                values[t.slot] - np.delete(values, t.slot).max()
                            )
                        if t.frame_margin < self.c.word_margin:
                            t.blocked = "weak_word_margin"
                        if self.overloaded:
                            t.blocked = "backpressure"
                        elif not t.blocked:
                            self._sample(t, [z for z in r if z[2] == t.slot])
                out.append(t)
                prev = t.slot
                start = i
            if (
                not self.overloaded
                and all(t.complete for t in out[offset:])
                and all(u.complete for u in out[:offset])
            ):
                result.cached = [replace(t) for t in out[offset:]]
        self._context(out)
        return out

    def _verify(self, reference, s):
        if self.compare is None:
            return None
        key = (reference, s)
        if key not in self.checks:
            if self.budget <= 0 or self.overloaded:
                return None
            self.budget -= 1
            self.stats["checks"] += 1
            if self._tape is not None:
                flag = self._tape.verify(reference, s, self)
            else:
                flag = self.compare(reference.audio.copy(), s.audio.copy())
            if flag is not None and type(flag) not in (bool, np.bool_):
                raise TypeError("compare must return bool or None")
            self.checks[key] = None if flag is None else bool(flag)
            if len(self.checks) > 64:
                self.checks.popitem(last=False)
        return self.checks[key]

    def _gallery(self, t, previous):
        s = t.sample
        c = self.c
        if s is None:
            return
        refs = {p.name: p for p in self._references(s)}
        all_scores = [score(s.vec, r, t.a, c) for r in refs.values()]
        if self.audit or self._tape is not None:
            t.retrieval = tuple(
                m.name for m in sorted(all_scores, key=lambda m: -m.score)[:3]
            )
        t.raw_peak = max((m.peak for m in all_scores), default=-1.0)
        if len(refs) < len(self.bank.profiles):
            # Never create a duplicate identity solely because its evidence was excluded.
            t.raw_peak = max(t.raw_peak, c.novel)
        # Include a strong anchor even if five isolated scale peaks mask it.
        for m in all_scores:
            if m.peak >= c.novel or m.trusted >= c.novel:
                t.matches.append(m)
        t.matches.sort(key=lambda m: -m.score)
        t.matches = t.matches[:5]
        if not t.matches:
            return
        best = t.matches[0]
        close = len(t.matches) > 1 and best.score - t.matches[1].score < c.min_gap
        conflict = t.change in ("asr", "both") and best.name == previous
        if s.ms >= c.min_fragment_ms and (
            close or conflict or not best.good or best.state == "sleeping"
        ):
            for m in t.matches[:2]:
                m.check = self._verify(refs[m.name].anchor, s)
            t.matches.sort(
                key=lambda m: (
                    -(m.score + (0.15 if m.check else -0.7 if m.check is False else 0))
                )
            )
        for m in t.matches:
            if m.check is False:
                continue
            evidence = max(0.03, min(0.99, 0.50 + 2.25 * (m.score - m.threshold)))
            if not m.good:
                continue
            if m.good and m.check is True:
                evidence = max(evidence, 0.90)
            t.evidence[m.name] = evidence
        if t.matches[0].good:
            t.proposed = t.matches[0].name

    def _joint(self, turns):
        c = self.c
        # Candidates are re-derived from immutable past + each current sample ONCE.
        pool = {k: list(v) for k, v in self.bank.pending.items()}
        # A change on a reused slot cuts continuity even when voice is missing.
        barriers = set()
        last_slot = self.prev_slot

        previous = self.prev
        for idx, t in enumerate(turns):
            if (
                t.change in ("asr", "both") and t.slot == last_slot
            ) or t.blocked == "unstable_halves":
                barriers.add(idx)
            last_slot = t.slot
            if self._tape is not None:
                t.gallery_ids = tuple(self.bank.profiles)
            t.bank_at_score = self.bank.version
            t.raw_peak = -1.0
            t.evidence = {UNK: 0.23}
            if t.blocked or not t.complete or t.slot is None:
                previous = None
                continue
            self._gallery(t, previous)
            if (
                t.proposed
                and self.bank.profiles[t.proposed].tentative
                and t.matches[0].score < 0.65
            ):
                t.evidence = {UNK: 1.0}
                t.proposed = None
                t.prior_only = True
                previous = None
                continue
            if t.overlap > c.max_overlap:
                # Only a dominant, clean, independently verified run can label
                # a partly overlapped span. No transition-based imputation or writes.
                if (
                    t.solo < 0.70
                    or not t.sample
                    or t.sample.ms < c.min_write_ms
                    or not t.matches
                    or not t.matches[0].good
                    or t.matches[0].score < 0.70
                    or (
                        len(t.matches) > 1
                        and t.matches[0].score - t.matches[1].score < c.min_gap
                    )
                ):
                    t.evidence = {UNK: 1.0}
                else:
                    t.evidence = {UNK: 0.23, t.matches[0].name: 0.85}
                    t.prior_only = True
                t.proposed = None
                previous = None
                continue
            self._supplement(t)
            s = t.sample
            # Short chunks may form one continuous solo run, without crossing a change.
            adjacent = any(
                0 <= j < len(turns)
                and turns[j].slot == t.slot
                and turns[j].sample
                and turns[j].overlap <= 0.02
                and turns[max(j, idx)].change == "none"
                and turns[max(j, idx)].a - turns[min(j, idx)].b <= 150
                and s is not None
                and s.vec @ turns[j].sample.vec >= 0.60
                for j in (idx - 1, idx + 1)
            )
            if (
                s
                and not t.proposed
                and t.raw_peak < c.novel
                and not t.matches
                and t.solo >= 0.93
                and t.overlap <= 0.02
                and (s.ms >= c.min_fragment_ms or adjacent)
            ):
                # One provisional handle per first observation. Never pool through explicit changes.
                choices = []
                for key, items in pool.items():
                    if (
                        key == previous or key == self.prev_candidate and idx == 0
                    ) and t.change in ("asr", "both"):
                        continue
                    if t.a - items[-1].b > c.candidate_ttl_ms:
                        continue
                    sim = [float(s.vec @ z.vec) for z in items]
                    if min(sim) > 0.44 and np.median(sim) >= 0.56:
                        choices.append((np.mean(sim), key))
                name = max(choices)[1] if choices else f"~{t.rid}.{t.index}"
                pool.setdefault(name, []).append(s)
                t.proposed = name
                t.evidence[name] = 0.90
            if t.proposed:
                previous = t.proposed
            else:
                previous = None

        # Use future confirmed or provisional exemplars to repair short/reappearing turns.
        for idx, t in enumerate(turns):
            s = t.sample
            if (
                t.blocked
                or t.prior_only
                or not t.complete
                or t.slot is None
                or t.overlap > c.max_overlap
            ):
                continue
            if s and t.solo >= 0.75:
                for key, items in pool.items():
                    if key == t.proposed:
                        continue
                    sims = [
                        float(s.vec @ v.vec)
                        for v in items
                        if v is not s
                        and max(v.a - s.b, s.a - v.b) <= c.candidate_ttl_ms
                    ]
                    if sims and np.median(sims) >= 0.48:
                        t.evidence[key] = min(0.85, float(np.median(sims)))
            candidates = []
            if t.a >= self.reset_at and not any(
                j <= idx and turns[j].slot == t.slot for j in barriers
            ):
                prior = self.history.lookup(t.slot, t.a)
                if prior and prior[1] in self.bank.profiles:
                    candidates.append(prior)
            for j, u in enumerate(turns):
                if u is t or u.slot != t.slot or not u.proposed:
                    continue
                if (
                    u.a < self.reset_at
                    or t.a < self.reset_at
                    or any(
                        min(idx, j) < k <= max(idx, j) and turns[k].slot == t.slot
                        for k in barriers
                    )
                ):
                    continue
                diff = max(u.a - t.b, t.a - u.b, 0)
                if diff <= c.slot_prior_ms:
                    candidates.append((diff, u.proposed))
            if candidates:
                nearest, name = min(candidates)
                t.prior, t.prior_age = name, nearest
                if not s and any(
                    v != name and d <= nearest + 200 for d, v in candidates
                ):
                    continue
                contradicted = any(
                    m.name == name and m.check is False for m in t.matches
                )
                if not contradicted and (
                    not s
                    or (s.ms < 800 and not t.matches and t.proposed is None)
                    or (name == t.proposed and name in t.evidence)
                ):
                    t.prior_only = t.proposed != name
                    t.evidence[name] = max(
                        t.evidence.get(name, 0), 0.67 if not s else 0.49
                    )
            # Missing evidence must stay unknown, especially for actual overlap.
            if t.matches and (
                not t.matches[0].good
                or (
                    len(t.matches) > 1
                    and t.matches[1].check is not False
                    and t.matches[0].score - t.matches[1].score < c.min_gap
                    and (not t.matches[0].check or t.matches[1].check)
                )
            ):
                t.evidence[UNK] = 0.46
                if (
                    len(t.matches) > 1
                    and t.matches[0].good
                    and t.matches[1].good
                    and (not t.matches[0].check or t.matches[1].check)
                    and t.matches[1].check is not False
                    and t.matches[0].score - t.matches[1].score < c.min_gap
                ):
                    # Two credible identities within the margin require evidence beyond continuity.
                    t.evidence = {UNK: 1.0}
        last = next((k for k, v in self.reserved.items() if v == self.prev), self.prev)
        if self.trace:
            before = [dict(t.evidence) for t in turns]
        if c.joint_boundaries and c.multi_window:
            add_boundary_candidates(turns, self.history, self.reset_at, c)
        decode(turns, last, c)
        if self.trace:
            from .decision_trace import snapshot

            self.trace(
                snapshot(turns, last, c, self.stable_ms, self.bank.version, before)
            )

    def _promotable(self, items):
        if sum(s.ms for s in items) < self.c.min_enroll_ms:
            return False
        # Never re-encode halves here. Reuse an optional prior stability result.
        if (
            len(items) == 1
            and self.stabilities.get((items[0].a, items[0].b), 1.0) < self.c.active
        ):
            return False
        if any(y.a < x.b for x, y in itertools.pairwise(items)):
            return False
        q = np.mean([s.vec for s in items], axis=0)
        q = q / max(1e-6, np.linalg.norm(q))
        if self.bank.profiles:
            ranked = sorted(
                self.bank.profiles.values(), key=lambda p: -float(p.anchor.vec @ q)
            )
            if max(float(np.max(p.scales @ q)) for p in ranked) >= self.c.novel:
                return False
            if self.compare:
                flag = self._verify(ranked[0].anchor, max(items, key=lambda z: z.ms))
                if flag is not False:
                    return False
        return True

    def _freeze(self, first, turns):
        # Future audio can confirm an ID. Only frozen samples enter persistent banks.
        bank = self.bank
        c = self.c
        # Evaluate each cluster once per frozen round. Each sample belongs to exactly
        # one round. A reservation names a future cluster but stores no draft PCM.
        remap = {}
        considered = set()
        for t in turns:
            if t.rid != first.rid:
                break
            k = t.label
            s = t.sample
            if self.overloaded or not t.complete or t.a < self.reset_at:
                if self.overloaded:
                    self.stats["overload_freezes"] += 1
                if k.startswith("~"):
                    t.label = UNK
                self.prev, self.prev_slot, self.prev_candidate = None, None, None
                continue
            if k.startswith("~"):
                if k not in considered:
                    considered.add(k)
                    contributors = [
                        u
                        for u in turns
                        if u.label == k
                        and u.proposed == k
                        and u.gap > 0.35
                        and u.sample
                    ]
                    past = list(bank.pending.get(k, []))
                    committed = past + [
                        u.sample for u in contributors if u.rid == first.rid
                    ]
                    proofs = past + [u.sample for u in contributors]
                    linked = any(
                        u.slot == t.slot
                        and u.change == "none"
                        and 0 <= u.a - t.b <= 150
                        for u in contributors
                    )
                    if (
                        (committed or linked)
                        and self._promotable(proofs)
                        and (
                            sum(x.ms for x in committed) < c.min_enroll_ms
                            or self._promotable(committed)
                        )
                    ):
                        if k not in self.reserved:
                            self.births = [at for at in self.births if t.b - at < 60000]
                            if len(self.births) >= c.new_ids_per_minute:
                                self.stats["rate_limited"] += 1
                                if committed:
                                    bank.pending[k] = committed[-8:]
                                t.label = UNK
                                self.prev = self.prev_slot = self.prev_candidate = None
                                continue
                            self.births.append(t.b)
                            self.reserved[k] = bank.allocate()
                        name = self.reserved[k]
                        if sum(x.ms for x in committed) >= c.min_enroll_ms:
                            tentative = (
                                len(committed) == 1
                                and (committed[0].a, committed[0].b)
                                not in self.stabilities
                            )
                            if bank.rebuild(
                                name, committed, t.b, deferred=True, tentative=tentative
                            ):
                                remap[k] = name
                                bank.pending.pop(k, None)
                                self.reserved.pop(k, None)
                        else:
                            remap[k] = name
                    if committed and remap.get(k) not in bank.profiles:
                        bank.pending[k] = committed[-8:]
                t.label = remap.get(k, UNK)
            elif (
                k in bank.profiles
                and s
                and t.proposed == k
                and t.matches
                and t.gap > 0.50
                and t.solo >= 0.97
                and t.overlap <= 0.02
                and s.ms >= c.min_fragment_ms
            ):
                top = t.matches[0]
                clean = (
                    top.good
                    and top.state != "suspect"
                    and top.trusted >= 0.56
                    and top.score >= 0.56
                    and (
                        len(t.matches) == 1
                        or top.score - t.matches[1].score >= c.min_gap
                    )
                )
                old = bank.profiles[k]
                # 1 s ASR chunks otherwise never reach the long-turn write threshold.
                if s.ms < c.min_write_ms:
                    clean = (
                        clean
                        and top.trusted >= 0.68
                        and top.score >= 0.65
                        and s.quality >= 0.99
                    )
                if old.tentative:
                    clean = clean and top.trusted >= 0.65 and top.score >= 0.65
                if clean and (
                    not old.samples or s.a - max(z.b for z in old.samples) >= 3000
                ):
                    bank.rebuild(k, (*old.samples, s), t.b, deferred=True)
            if t.a >= self.reset_at:
                if t.blocked == "unstable_halves" and t.slot is not None:
                    self.history.votes[t.slot].clear()
                    bank.slots.pop(t.slot, None)
                if (
                    t.change in ("asr", "both")
                    and self.prev_slot == t.slot
                    and t.slot is not None
                ):
                    self.history.votes[t.slot].clear()
                    bank.slots.pop(t.slot, None)
                if t.overlap:
                    frames = self.activity.read(t.a // 10, (t.b + 9) // 10)
                    if frames is not None:
                        self.history.overlap(frames, t.a // 10 * 10)
            if (
                t.label in bank.profiles
                and not bank.profiles[t.label].tentative
                and t.gap > 0.35
                and t.proposed == k
                and t.a >= self.reset_at
                and s
                and s.ms >= c.min_fragment_ms
                and t.solo >= 0.95
                and t.overlap <= 0.02
            ):
                self.history.observe(t.slot, t.label, t.b)
                p = bank.profiles[t.label]
                if t.b > p.updated:
                    bank.profiles[t.label] = replace(p, updated=t.b)
                bank.slots[t.slot] = (t.label, t.b)
            # An unresolved label must not serve as a later speaker anchor.
            self.prev, self.prev_slot = (
                (None, None) if t.label == UNK else (t.label, t.slot)
            )
            self.prev_candidate = k if k.startswith("~") else None
        bank.expire(first.words[-1].end_ms)
        live = set(bank.pending) | {u.proposed for u in turns if u.rid != first.rid}
        self.reserved = {k: v for k, v in self.reserved.items() if k in live}

    def _emit(self, r, turns, final):
        spans = []
        for t in turns:
            if t.rid != r.rid:
                continue
            state = (
                "missing"
                if not t.complete
                else (
                    "overlap"
                    if t.overlap > self.c.max_overlap
                    else (
                        "uncertain"
                        if t.label == UNK
                        else "candidate" if t.label.startswith("~") else "assigned"
                    )
                )
            )
            span = {
                "first": t.index,
                "stop": t.index + len(t.words),
                "speaker": t.label,
                "status": state,
                "decision_state": (
                    "frozen"
                    if final
                    else (
                        "pending"
                        if not t.complete or t.blocked == "backpressure"
                        else (
                            "provisional"
                            if t.label == UNK or t.label.startswith("~")
                            else "confirmed"
                        )
                    )
                ),
                "start_ms": t.a,
                "end_ms": t.b,
                "text": "".join(w.text for w in t.words),
            }
            if self.audit:
                self.audit(
                    dict(
                        round_id=r.rid,
                        **span,
                        change=t.change,
                        slot=t.slot,
                        gap=t.gap,
                        solo=t.solo,
                        overlap=t.overlap,
                        bank_version=t.bank_at_score,
                        bank_after=self.bank.version,
                        frame_mean=t.coverage,
                        stable_ms=self.stable_ms,
                        available_ms=self.activity.end * 10,
                        ready_ms=t.ready_ms,
                        frame_coverage=t.frame_coverage,
                        backlog_ms=self.backlog_ms,
                        overloaded=self.overloaded,
                        frame_scores=t.frame_scores,
                        windows=t.windows,
                        slot_epoch=t.epoch,
                        boundary_ids=t.boundary_ids,
                        shifted_join=t.shifted_join,
                        calls=dict(self.stats),
                        query_ms=t.sample.ms if t.sample else 0,
                        raw_peak=t.raw_peak,
                        rank=next(
                            (
                                i + 1
                                for i, m in enumerate(t.matches)
                                if m.name == t.label
                            ),
                            None,
                        ),
                        margin=(
                            t.matches[0].score - t.matches[1].score
                            if len(t.matches) >= 2
                            else None
                        ),
                        fmargin=t.frame_margin,
                        stability=t.stability,
                        blocked=t.blocked,
                        context_ms=t.context.ms if t.context else 0,
                        prior=t.prior,
                        prior_age_ms=t.prior_age,
                        read_only=t.prior_only,
                        proposed=t.proposed,
                        evidence=dict(t.evidence),
                        retrieval=t.retrieval,
                        vp_state=t.vp_state,
                        weak_recall=bool(
                            t.matches and t.boundary_ids and t.vp_state == "weak"
                        ),
                        scores=[m.report() for m in t.matches],
                        final=final,
                    )
                )
            if spans and (
                spans[-1]["speaker"] == t.label != UNK
                and spans[-1]["status"] == state
                and t.change == "none"
                and t.a - spans[-1]["end_ms"] < 500
            ):
                spans[-1].update(
                    stop=span["stop"], end_ms=t.b, text=spans[-1]["text"] + span["text"]
                )
            else:
                spans.append(span)
        if spans == r.last and not final:
            return []
        r.last = spans
        r.version += 1
        return [
            {
                "round_id": r.rid,
                "revision": r.version,
                "final": final,
                "segments": [s.copy() for s in spans],
            }
        ]

    def _refresh(self):
        if not self.queue:
            return []
        turns = self._turns()
        self._joint(turns)
        return [e for r in self.queue for e in self._emit(r, turns, False)]

    def refresh(self):
        self._open()
        return self._refresh()

    def _pop(self):
        turns = self._turns()
        self._joint(turns)
        r = self.queue[0]
        self._freeze(r, turns)
        if self._tape is not None:
            self._tape.freeze(r, turns, self)
        if self.trace:
            self.trace(
                dict(
                    kind="freeze",
                    round_id=r.rid,
                    labels=[
                        dict(first=t.index, speaker=t.label)
                        for t in turns
                        if t.rid == r.rid
                    ],
                )
            )
        self.queue.pop(0)
        return self._emit(r, turns, True)

    def submit(self, round_id, words):
        self._open()
        if type(round_id) != int or round_id <= self.last_id:
            raise ValueError("round_id must increase")
        ws = [w if isinstance(w, Word) else Word(**w) for w in words]
        end = self.last_ms
        for w in ws:
            if w.start_ms < end:
                raise ValueError(
                    "require monotonic non-overlapping ASR words on one stream"
                )
            end = w.end_ms
        if self.trace:
            self.trace(
                dict(
                    kind="asr",
                    round_id=round_id,
                    arrival_audio_ms=self.audio.end // 16,
                    words=[[w.start_ms, w.end_ms, w.change] for w in ws],
                )
            )
        if not ws:
            events = self.refresh()
        else:
            self.budget = self.c.max_checks
            self.extra_left = self.c.extra_embeddings
            # Strict: freeze the oldest before showing or using the sixth transcript.
            events = self._pop() if len(self.queue) == self.c.rounds else []
            self.queue.append(Result(round_id, ws))
            events += self._refresh()
        self.last_id = round_id
        self.last_ms = end
        return events

    def finish(self):
        self._open()
        events = []
        if not self.external_clock:
            self.seal_activity()
        while self.queue:
            self.budget = self.c.max_checks
            events += self._pop()
        self.closed = True
        self.features.clear()
        self.stabilities.clear()
        self.checks.clear()
        self.reserved.clear()
        self.history = SlotHistory(self.c)
        self.audio.data.fill(0)
        self.activity.data.fill(0)
        self.bank = Bank(self.bank.encoder, self.c)
        return events
