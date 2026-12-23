"""Causal, bounded, per-segment arbitration shared by live review and CPU replay."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

POLICIES = ("max", "latest", "vote", "agree", "voice")


@dataclass(frozen=True)
class Evidence:
    end_ms: int
    speaker: str
    confidence: float
    margin: float
    original_cos: float | None = None
    target_cos: float | None = None


@dataclass(frozen=True)
class State:
    speaker: str
    peak: float = -1
    history: tuple[Evidence, ...] = ()


def decide(cfg, original, previous, vote):
    """Return next state and audit reason. A low-score proposal is an abstention."""
    if vote.confidence < cfg.min_confidence:
        return previous, "confidence"
    if vote.margin < max(cfg.min_margin, cfg.publish_margin):
        return previous, "margin"
    if cfg.policy == "max" and vote.margin <= previous.peak:
        return previous, "locked_by_peak"
    history = previous.history
    if cfg.policy in ("vote", "agree", "voice"):
        # A new vote needs new audio. Don't count an almost identical tail twice.
        if history and vote.end_ms - history[-1].end_ms < cfg.min_new_s * 1000:
            return previous, "correlated"
        if history and vote.end_ms - history[-1].end_ms > 2 * cfg.hop_s * 1000:
            history = ()
        history = (*history[-2:], vote)
        held = State(previous.speaker, previous.peak, history)
        support = sum(v.speaker == vote.speaker for v in history)
        if cfg.policy == "agree":
            if support < 3:
                return held, "need_three"
        else:
            if support < 2:
                return held, "need_two"
            # Latest vote must agree with a strict weighted majority.
            weights = defaultdict(float)
            for v in history:
                weights[v.speaker] += v.confidence * (1 + v.margin)
            if 2 * weights[vote.speaker] <= sum(weights.values()):
                return held, "weak_vote"
            if cfg.policy == "voice" and vote.speaker != original:
                a, b = vote.original_cos, vote.target_cos
                if (
                    a is not None
                    and b is not None
                    and a >= cfg.vp_floor
                    and a - b >= cfg.vp_gap
                ):
                    return held, "voice_veto"
    state = State(vote.speaker, vote.margin, history)
    return state, "unchanged" if vote.speaker == previous.speaker else "update"


def independent_cosines(query, block, references, original, target, as_of_ms):
    """Cached 256-D embeddings only. Exclude the query block and late references.

    references: (speaker, start_ms, end_ms, available_ms, embedding) tuples.
    Returns the second best cosine per ID, requiring two non-overlapping clips.
    Supply clean, independently confirmed anchors and the entire query block.
    """

    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        n = np.linalg.norm(x)
        if x.shape != (256,) or not np.isfinite(n) or n < 1e-8:
            raise ValueError("invalid 256-D embedding")
        return x / n

    lo, hi = block
    if not 0 <= lo < hi <= as_of_ms:
        raise ValueError("invalid block")
    q = unit(query)
    scores = defaultdict(list)
    for name, a, b, available, x in references:
        if (
            name not in (original, target)
            or not 0 <= a < b <= available <= as_of_ms
            or (a < hi and b > lo)
        ):
            continue
        scores[name].append((float(np.clip(unit(x) @ q, -1, 1)), a, b))

    def second(name):
        # The first threshold at which at least two independent clips exist.
        earliest_end = float("inf")
        latest_start = -1
        for value, a, b in sorted(scores[name], reverse=True):
            if a >= earliest_end or b <= latest_start:
                return value
            earliest_end = min(earliest_end, b)
            latest_start = max(latest_start, a)
        return None

    return second(original), second(target)
