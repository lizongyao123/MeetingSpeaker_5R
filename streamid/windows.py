"""CPU-only evidence from independent slot probabilities, in original media time."""

import numpy as np


def integrate(words, prob, base_ms, shift=0):
    """No padding a missing window or attributing inter-word silence to a speaker."""
    a, b = words[0].start_ms, words[-1].end_ms
    length = b - a
    starts = base_ms + 10 * np.arange(len(prob))
    weights = np.zeros(len(prob))
    for w in words:
        lo = (w.start_ms - base_ms) // 10
        hi = (w.end_ms - base_ms + 9) // 10
        x = starts[lo:hi]
        weights[lo:hi] += np.minimum(x + 10, w.end_ms) - np.maximum(x, w.start_ms)

    def mean(w):
        return tuple(float(x) for x in (w @ prob / w.sum()))

    windows = {"full": mean(weights)}
    if length < 300:
        return windows
    trim = min(
        int(0.15 * length),
        40 if length < 600 else 80 if length < 1000 else 150 if length <= 2000 else 250,
    )
    core = length // 5
    for key, left, right in (
        ("trim", trim, trim),
        ("left", trim, 0),
        ("right", 0, trim),
        ("core", core, core),
    ):
        # Only outermost intersecting frames can have fractional weight.
        mask = weights.copy()
        lo, hi = a + left, b - right
        mask[(starts >= hi) | (starts + 10 <= lo)] = 0
        for j in {(lo - base_ms) // 10, (hi - base_ms - 1) // 10}:
            mask[j] = sum(
                max(
                    0,
                    min(w.end_ms, hi, starts[j] + 10) - max(w.start_ms, lo, starts[j]),
                )
                for w in words
            )
        if mask.sum() >= max(80, weights.sum() * 0.35):
            windows[key] = mean(mask)
    if shift:
        for key, d in (("earlier", -shift), ("later", shift)):
            windows[key] = mean(np.roll(weights, d // 10))
    return windows


def combine(windows):
    full = np.asarray(windows["full"])
    if len(windows) == 1:
        return full
    # Shifts are sensitivity probes. They can damp, but never create, a winner.
    robust = np.median(
        [v for k, v in windows.items() if k not in ("earlier", "later")], axis=0
    )
    fraction = 0.55
    if "earlier" in windows and np.argmax(windows["earlier"]) != np.argmax(
        windows["later"]
    ):
        fraction = 0.3
    return full * (1 - fraction) + robust * fraction


def add_boundary_candidates(turns, history, reset_at, c):
    """Let the joint decoder move a local boundary without creating write evidence."""
    for i, t in enumerate(turns):
        if (
            not t.complete
            or not t.frame_scores
            or t.a < reset_at
            or t.b - t.a >= 2000
            or t.overlap > c.max_overlap
            or t.blocked not in (None, "weak_word_margin")
            or max(t.frame_scores) < 0.4
            or (t.matches and (not c.weak_recall or t.vp_state != "weak"))
            or t.proposed
            or t.context is not None
        ):
            continue
        # Both a distinct slot and a direct clean neighbour are required for a
        # competing label. Never let a borrowed label act as another anchor.
        neighbours = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(turns):
                u = turns[j]
                if (
                    u.a >= reset_at
                    and u.proposed
                    and u.slot is not None
                    and u.solo >= 0.9
                    and u.overlap <= 0.02
                    and not u.prior_only
                    and u.sample
                    and u.sample.ms >= c.min_fragment_ms
                    and max(t.a - u.b, u.a - t.b) <= 500
                ):
                    neighbours.append(u)
        if not neighbours:
            continue
        for slot in np.argsort(t.frame_scores)[-2:].tolist():
            support = t.frame_scores[slot]
            if support < 0.25 or max(t.frame_scores) - support > 0.28:
                continue
            names = {u.proposed for u in neighbours if u.slot == slot}
            if len(names) != 1:
                continue
            name = names.pop()
            if t.matches:
                # Weak retrieval is neither a positive ID nor a veto. Only direct,
                # unambiguous evidence from a known neighbour may resolve it.
                if (
                    name.startswith("~")
                    or support < 0.60
                    or not any(
                        u.slot == slot
                        and u.proposed == name
                        and u.matches
                        and u.matches[0].good
                        and u.matches[0].trusted >= 0.60
                        and (
                            len(u.matches) == 1
                            or u.matches[0].score - u.matches[1].score >= c.min_gap
                        )
                        for u in neighbours
                    )
                ):
                    continue
            if (slot == t.slot or t.matches) and any(
                (t if u.a < t.a else u).change in ("asr", "both")
                for u in neighbours
                if u.slot == slot
            ):
                continue
            prior = history.lookup(slot, t.a)
            if prior and prior[1] != name:
                continue
            if t.blocked and support < 0.4:
                continue
            if t.change in ("asr", "both") and i + 1 < len(turns):
                right = turns[i + 1]
                if (
                    right.change == "acoustic"
                    and right.slot == slot
                    and right.proposed == name
                    and right.a - t.b <= 500
                    and t.b - t.a < 1000
                ):
                    right.shifted_join = name
            t.boundary_ids[slot] = name
            t.evidence[name] = max(
                t.evidence.get(name, 0), min(0.86, 0.20 + 0.78 * support)
            )
            t.prior_only = True
        if t.boundary_ids and t.blocked:
            t.evidence["UNKNOWN"] = 0.40
