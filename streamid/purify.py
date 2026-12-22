"""Reinspect historical snippets offline or on the meeting worker, never on a live HF cache."""

import itertools
from dataclasses import dataclass

import numpy as np

from .bank import Sample
from .decoder import runs
from .models import pcm


@dataclass(frozen=True)
class Clip:
    start_ms: int
    audio: np.ndarray
    probs: np.ndarray
    changes_ms: (
        tuple
    ) = ()  # absolute word times in the original recording, before the new speaker


def purify(bank, name, clips, *, compare=None, apply=False):
    """Rebuild from disjoint archived snippets. Apply only with a pre-existing anchor.
    Call on the session owner. Changes only future recognition, never frozen rounds.
    """
    profile = bank.profiles[name]
    c = bank.cfg
    evidence = []
    seen_until = -1
    report = {
        "name": name,
        "version": bank.version,
        "retained": [],
        "rejected": [],
        "applied": False,
    }
    for clip in sorted(clips, key=lambda x: x.start_ms):
        x = pcm(clip.audio)
        p = np.asarray(clip.probs, dtype=np.float32)
        if (
            clip.start_ms < seen_until
            or clip.start_ms < 0
            or len(x) % 160
            or p.shape != (len(x) // 160, c.slots)
            or not np.all((p >= 0) & (p <= 1))
        ):
            raise ValueError("expected disjoint 10ms-aligned PCM and activity")
        seen_until = clip.start_ms + len(x) // 16
        for a, b, _ in runs(p, c):
            lo = clip.start_ms + a * 10
            hi = clip.start_ms + b * 10
            breaks = [lo] + sorted({k for k in clip.changes_ms if lo < k < hi}) + [hi]
            for left, r in itertools.pairwise(breaks):
                for start in range(left + 120, r - 120, 3000):
                    end = min(start + 3000, r - 120)
                    if end - start < c.min_write_ms:
                        continue
                    wave = x[
                        (start - clip.start_ms) * 16 : (end - clip.start_ms) * 16
                    ].copy()
                    if not np.any(wave):
                        continue
                    v = bank.embed(wave)
                    anchor = float(v @ profile.anchor.vec)
                    rival = max(
                        (
                            float(v @ other.anchor.vec)
                            for other in bank.profiles.values()
                            if other.name != name
                        ),
                        default=-1.0,
                    )
                    ok = anchor >= c.active and anchor - rival >= c.min_gap
                    flag = None
                    if (
                        compare is not None
                        and anchor >= c.active - 0.12
                        and anchor - rival >= c.min_gap
                    ):
                        flag = compare(profile.anchor.audio.copy(), wave.copy())
                        if flag is not None and type(flag) not in (bool, np.bool_):
                            raise TypeError("invalid comparison")
                        ok = bool(flag) if flag is not None else False
                    # Without a registered identity, avoid self-verification by overlapping the anchor.
                    if (
                        not profile.reg
                        and start < profile.anchor.b
                        and end > profile.anchor.a
                    ):
                        ok = False
                    stability = bank.stability(wave)
                    if stability is not None and stability < c.stability_cos:
                        ok = False
                    row = {
                        "stability": stability,
                        "start_ms": start,
                        "end_ms": end,
                        "anchor": anchor,
                        "rival": rival,
                        "check": None if flag is None else bool(flag),
                    }
                    report["retained" if ok else "rejected"].append(row)
                    if ok:
                        evidence.append(Sample(start, end, v, wave))
    if len(evidence) < 2 or sum(s.ms for s in evidence) < c.min_enroll_ms:
        report["reason"] = "insufficient independent evidence"
        return report
    gram = np.stack([s.vec for s in evidence])
    if (gram @ gram.T).min() < c.active - 0.05:
        report["reason"] = "inconsistent retained evidence"
        return report
    if apply:
        report["applied"] = bank.rebuild(name, evidence, profile.updated)
        report["new_version"] = bank.version
    return report
