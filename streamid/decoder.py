"""Joint inference on atomic text spans. Costs are potentials, not calibrated posteriors."""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

UNK = "UNKNOWN"


@dataclass
class Turn:
    words: list
    slot: int | None
    solo: float
    overlap: float
    change: str
    sample: object = None
    complete: bool = False
    matches: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    label: str = UNK
    gap: float = 0.0
    proposed: str | None = None
    rid: int = 0
    index: int = 0
    raw_peak: float = -1.0
    coverage: float = 0.0
    frame_margin: float = 0.0
    stability: float | None = None
    context: object = None
    prior: str | None = None
    prior_age: int | None = None
    prior_only: bool = False
    blocked: str | None = None
    bank_at_score: int = 0
    frame_scores: tuple = ()
    windows: dict = field(default_factory=dict)
    boundary_ids: dict = field(default_factory=dict)
    frame_coverage: float = 0.0
    ready_ms: int = 0
    epoch: int = 0
    shifted_join: str | None = None
    retrieval: tuple = ()
    gallery_ids: tuple = ()

    @property
    def vp_state(self):
        if any(m.check is False for m in self.matches):
            return "conflict"
        if any(m.check is True for m in self.matches):
            return (
                "verified"
                if any(m.check is True and m.good for m in self.matches)
                else "inconclusive"
            )
        if any(m.good for m in self.matches):
            return "support"
        return "weak" if self.matches else "missing"

    @property
    def a(self):
        return self.words[0].start_ms

    @property
    def b(self):
        return self.words[-1].end_ms


def transition(prev, cur, turn, c):
    if not prev or prev == UNK or cur == UNK:
        return 0.0
    kind = turn.change
    if kind == "acoustic" and prev == cur == turn.shifted_join:
        # ASR marked this switch one short turn earlier. Do not charge it twice.
        return 0.0
    p = getattr(c, "p_" + kind)
    # A missing CHG is weak evidence. Avoid forcing UNKNOWN on an independently
    # strong match. An explicit false alarm requires much stronger counterevidence.
    if kind == "none" and cur != prev and turn.evidence[cur] >= 0.85:
        p = 0.40
    elif kind == "asr" and cur == prev and turn.matches:
        m = turn.matches[0]
        if (
            m.name == cur
            and m.good
            and m.trusted >= 0.80
            and m.score >= 0.80
            and turn.solo >= 0.95
        ):
            p = 0.65
    # Center potentials at the preferred transition so unknowns cannot win by avoiding a penalty.
    return c.transition_scale * math.log((1 - p if prev == cur else p) / max(p, 1 - p))


def decode(turns, last, c):
    """Max-product, with max-marginal gaps from a backward pass."""
    f = []
    back = []
    for i, t in enumerate(turns):
        prev = f[-1] if i else {last: 0.0}
        row = {}
        links = {}
        for k, v in t.evidence.items():
            b = max(prev, key=lambda j: prev[j] + transition(j, k, t, c))
            row[k] = prev[b] + transition(b, k, t, c) + math.log(max(1e-7, v))
            links[k] = b
        f.append(row)
        back.append(links)
    k = max(f[-1], key=f[-1].get)
    suffix = {j: 0.0 for j in f[-1]}
    for i in reversed(range(len(turns))):
        t = turns[i]
        t.label = k
        scores = sorted((f[i][j] + suffix[j] for j in f[i]), reverse=True)
        t.gap = float(scores[0] - scores[1]) if len(scores) > 1 else 0.0
        k = back[i][k]
        if i:
            suffix = {
                j: max(
                    math.log(max(t.evidence[next_id], 1e-7))
                    + transition(j, next_id, t, c)
                    + suffix[next_id]
                    for next_id in suffix
                )
                for j in f[i - 1]
            }


def runs(p, c):
    """Stable solo runs in a [T,K] activity tensor. No argmax on silence."""
    hi = p.argmax(1)
    active = np.where((p.max(1) >= c.activity) & ((p > c.other).sum(1) == 1), hi, -1)
    breaks = np.r_[0, 1 + np.flatnonzero(np.diff(active)), len(active)]
    return [
        (int(a), int(b), int(active[a]))
        for a, b in itertools.pairwise(breaks)
        if b > a and active[a] >= 0
    ]


def boundaries(words, p, base_ms, c, prev_slot=None):
    # Distinct acoustic changes snap to at most one word boundary, in chronological order.
    stable = [
        (base_ms + a * 10, base_ms + b * 10, k)
        for a, b, k in runs(p, c)
        if (b - a) * 10 >= c.min_switch_ms
    ]
    # Detect brief, confident words missed by the minimum run duration.
    edges = {}
    if stable and prev_slot is not None and stable[0][2] != prev_slot:
        edges[0] = True
    pos = 1
    for left, right in itertools.pairwise(stable):
        if left[2] == right[2]:
            continue
        center = (left[1] + right[0]) / 2

        def distance(i, center=center):
            return max(0, words[i - 1].end_ms - center, center - words[i].start_ms)

        opts = [i for i in range(pos, len(words)) if distance(i) <= c.boundary_ms]
        if not opts:
            continue
        i = min(opts, key=lambda j: (distance(j) - (60 if words[j].change else 0), j))
        edges[i] = True
        pos = i + 1
    last = prev_slot
    for j, word in enumerate(words):
        a = (word.start_ms - base_ms) // 10
        b = (word.end_ms - base_ms + 9) // 10
        if b > len(p) or word.end_ms - word.start_ms < 80:
            last = None
            continue
        value = p[a:b].mean(0)
        k = int(value.argmax())
        if value[k] < 0.8 or np.partition(value, -2)[-2] > c.other:
            last = None
            continue
        if last is not None and k != last:
            edges[j] = True
        last = k
    return [
        (
            ("both" if w.change else "acoustic")
            if j in edges
            else ("asr" if w.change else "none")
        )
        for j, w in enumerate(words)
    ]
