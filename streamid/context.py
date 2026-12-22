"""Read-only context for a single meeting. All times are absolute milliseconds."""

from collections import deque
from itertools import combinations

import numpy as np


def word_stats(words, probs, slot, base):
    """Integrate over timed words only, excluding gaps and fractional frame edges."""
    weights = np.zeros(len(probs), dtype=np.float64)
    for word in words:
        a, b = word.start_ms - base, word.end_ms - base
        frames = np.arange(a // 10, (b + 9) // 10)
        weights[frames] += np.minimum(b, frames * 10 + 10) - np.maximum(a, frames * 10)
    own = probs[:, slot]
    rival = np.delete(probs, slot, axis=1).max(axis=1)
    return (
        float(np.average(own, weights=weights)),
        float(np.average(own - rival, weights=weights)),
    )


class SlotHistory:
    """Never train the prior with its own predictions or provisional labels."""

    def __init__(self, config):
        self.c = config
        self.votes = [deque(maxlen=64) for _ in range(config.slots)]
        self.conflicts = {}

    def observe(self, slot, name, end):
        votes = self.votes[slot]
        if votes and votes[-1][0] != name:
            votes.clear()
        votes.append((name, end))

    def overlap(self, p, base):
        # Sustained simultaneous activation vetoes *prior-only* assignments.
        # No global bijection: A-B-A and reuse of an old slot remain legal.
        for i, j in combinations(np.flatnonzero((p >= 0.8).any(0)).tolist(), 2):
            both = (p[:, i] >= 0.8) & (p[:, j] >= 0.8)
            edges = np.flatnonzero(np.diff(np.r_[False, both, False]))
            for a, b in edges.reshape(-1, 2):
                if (b - a) * 10 >= self.c.min_switch_ms:
                    self.conflicts[i, j] = base + int(b) * 10

    def lookup(self, slot, now):
        votes = [
            (n, b) for n, b in self.votes[slot] if 0 <= now - b <= self.c.history_ms
        ]
        if not votes:
            return None
        name, end = votes[-1]
        if len(votes) < 2 and now - end > self.c.slot_prior_ms:
            return None
        for pair, at in self.conflicts.items():
            if slot in pair and 0 <= now - at <= self.c.history_ms:
                others = self.votes[sum(pair) - slot]
                if (
                    others
                    and others[-1][0] == name
                    and 0 <= now - others[-1][1] <= self.c.history_ms
                ):
                    return None
        return now - end, name
