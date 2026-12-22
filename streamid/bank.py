"""Bounded per-identity evidence. All scores are RAW cosine. Never EMA a draft."""

from dataclasses import asdict, dataclass

import numpy as np
import yaml


@dataclass(frozen=True)
class Config:
    buffer_s: int = 120
    rounds: int = 5
    active_ms: int = 1800000
    registered: float = 0.60
    active: float = 0.50
    sleeping: float = 0.60
    novel: float = 0.35
    min_gap: float = 0.06
    max_peak_gap: float = 0.20
    support: float = 0.30
    min_query_ms: int = 400
    min_fragment_ms: int = 700
    min_enroll_ms: int = 2000
    min_write_ms: int = 1250
    candidate_ttl_ms: int = 120000
    max_samples: int = 12
    max_ref_seconds: int = 15
    max_candidates: int = 32
    max_checks: int = 4
    slot_prior_ms: int = 12000
    activity: float = 0.55
    other: float = 0.35
    max_overlap: float = 0.12
    boundary_ms: int = 250
    min_switch_ms: int = 200
    transition_scale: float = 0.65
    p_both: float = 0.99
    p_asr: float = 0.95
    p_acoustic: float = 0.75
    p_none: float = 0.08

    history_ms: int = 90000
    future_ms: int = 760
    stability_ms: int = 1500
    stability_cos: float = 0.50
    word_margin: float = 0.20

    def __post_init__(self):
        if not (
            0 <= self.slot_prior_ms <= self.history_ms
            and 0 <= self.future_ms <= 1000
            and self.stability_ms >= 2 * self.min_query_ms
            and 0 <= self.stability_cos <= 1
            and 0 <= self.word_margin <= 1
        ):
            raise ValueError("invalid context or quality thresholds")
        if (
            not 1 <= self.rounds <= 5
            or self.buffer_s < 10
            or self.max_samples < 3
            or self.max_ref_seconds < 2
            or self.max_candidates < 1
        ):
            raise ValueError("invalid buffer limits")
        if (
            not 0
            < self.novel
            < min(self.registered, self.active, self.sleeping)
            <= max(self.registered, self.active, self.sleeping)
            <= 1
        ):
            raise ValueError("invalid raw cosine thresholds")
        if (
            not 0 < self.other < self.activity < 1
            or not 0
            < self.p_none
            < 0.5
            < self.p_acoustic
            <= self.p_asr
            <= self.p_both
            < 1
        ):
            raise ValueError("check thresholds")
        if (
            not 0
            < self.min_query_ms
            <= self.min_fragment_ms
            <= self.min_write_ms
            <= self.min_enroll_ms
        ):
            raise ValueError("invalid durations")

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf8") as f:
            return cls(**yaml.safe_load(f))


def unit(x):
    x = np.asarray(x, np.float32).reshape(-1)
    n = np.linalg.norm(x)
    if len(x) != 256 or not np.isfinite(n) or n < 1e-7:
        raise ValueError("invalid speaker vector")
    return x / n


@dataclass(frozen=True, eq=False)
class Sample:
    a: int
    b: int
    vec: np.ndarray
    audio: np.ndarray
    quality: float = 1.0

    @property
    def ms(self):
        return self.b - self.a


@dataclass(frozen=True)
class Profile:
    name: str
    reg: Sample | None
    samples: tuple
    scales: np.ndarray
    updated: int

    @property
    def anchor(self):
        return self.reg or self.samples[0]


@dataclass
class Match:
    name: str
    state: str
    peak: float
    median: float
    support: float
    trusted: float
    score: float
    threshold: float
    check: bool | None = None

    @property
    def good(self):
        if self.check is False:
            return False
        if self.check is True:
            return self.trusted >= 0.35 and self.score >= self.threshold - 0.12
        return (
            self.peak >= self.threshold
            and self.trusted >= self.threshold - 0.06
            and self.score >= self.threshold - 0.05
            and self.state != "suspect"
        )

    def report(self):
        return {**asdict(self), "good": bool(self.good)}


def score(query, profile, now, c):
    state = (
        "registered"
        if profile.reg
        else ("sleeping" if now - profile.updated >= c.active_ms else "active")
    )
    threshold = getattr(c, state)
    values = np.clip(profile.scales @ query, -1.0, 1.0)
    peak = float(values.max())
    median = float(np.median(values))
    support = float(np.mean(values >= threshold))
    robust = 0.2 * peak + 0.45 * float(np.sort(values)[-3:].mean()) + 0.35 * median
    refs = ([profile.reg] if profile.reg else []) + list(profile.samples)
    single = sorted((float(s.vec @ query) for s in refs), reverse=True)
    anchor = float(profile.anchor.vec @ query)
    trusted = 0.5 * anchor + 0.5 * sum(single[:2]) / len(single[:2])
    if (
        peak - median > c.max_peak_gap
        or support < (0.1 if profile.reg else c.support)
        or (profile.reg and anchor < threshold - 0.06)
    ):
        state = "suspect"
    return Match(
        profile.name,
        state,
        peak,
        median,
        support,
        trusted,
        0.4 * robust + 0.6 * trusted,
        threshold,
    )


class Bank:
    def __init__(self, encoder, c):
        self.cfg = c
        self.encoder = encoder
        self.profiles = {}
        self.rejected = []
        self.previous = {}
        self.next_number = 1
        self.version = 0
        self.pending = {}
        self.slots = {}

    def embed(self, audio):
        return unit(self.encoder(audio))

    def stability(self, wave):
        if len(wave) < 16 * self.cfg.stability_ms:
            return None
        mid = len(wave) // 2
        if not np.any(wave[:mid]) or not np.any(wave[mid:]):
            return -1.0
        return float(self.embed(wave[:mid]) @ self.embed(wave[mid:]))

    def enroll(self, name, audio):
        from .models import pcm

        if (
            not name
            or name in self.profiles
            or name.startswith(("~", "@"))
            or name == "UNKNOWN"
        ):
            raise ValueError("duplicate or reserved id")
        audio = pcm(audio)[: self.cfg.max_ref_seconds * 16000].copy()
        if len(audio) < 16000:
            raise ValueError("need at least one second of verified audio")
        s = Sample(-len(audio) // 16, 0, self.embed(audio), audio)
        self.profiles[name] = Profile(name, s, (), s.vec[None], 0)
        self.version += 1

    def rebuild(self, name, items, now):
        """Recompute bounded gallery using independent sources. Reject contaminants first."""
        old = self.profiles.get(name)
        reg = old.reg if old else None
        kept = []
        rejected = []
        for s in sorted(items, key=lambda x: x.a):
            if kept and s.a < kept[-1].b:
                continue
            kept.append(s)
        if not kept:
            return False
        mat = np.stack([s.vec for s in kept])
        gram = mat @ mat.T
        if reg:
            anchor = reg.vec
        else:
            centrality = np.median(gram, axis=1)
            anchor = mat[int(centrality.argmax())]
        good = mat @ anchor >= self.cfg.active - 0.05
        if not reg and good.sum() <= len(kept) // 2:
            return False
        rejected = [s for i, s in enumerate(kept) if not good[i]]
        kept = [s for i, s in enumerate(kept) if good[i]]
        if not kept:
            return False
        best = max(kept, key=lambda s: float(s.vec @ anchor) + 0.12 * s.quality)
        pool = [best] + [s for s in reversed(kept) if s is not best][
            : self.cfg.max_samples - 1
        ]
        refs = [reg.vec] if reg else []
        # Limit re-encoding cost. Only full windows, no duplicated padded scales.
        audio = np.concatenate([s.audio for s in pool])[
            : 16000 * self.cfg.max_ref_seconds
        ]
        refs.append(self.embed(audio))
        for length in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15):
            n = 16000 * length
            if len(audio) <= n:
                break
            v = unit(
                np.mean(
                    [
                        self.embed(audio[j : j + n])
                        for j in range(0, len(audio) - n + 1, n)
                    ],
                    axis=0,
                )
            )
            if all(float(v @ x) < 0.999999 for x in refs):
                refs.append(v)
        proposal = Profile(
            name,
            reg,
            tuple(pool),
            np.stack(refs),
            max(now, max(x.b for x in kept), old.updated if old else 0),
        )
        if old:
            self.previous[name] = old
        self.profiles[name] = proposal
        self.rejected = (self.rejected + [(name, s.a, s.b) for s in rejected])[-128:]
        self.version += 1
        return True

    def rollback(self, name):
        self.profiles[name] = self.previous.pop(name)
        self.version += 1

    def allocate(self):
        while True:
            name = f"G{self.next_number:04d}"
            self.next_number += 1
            if name not in self.profiles:
                return name

    def expire(self, now):
        self.pending = {
            k: v
            for k, v in self.pending.items()
            if now - v[-1].b <= self.cfg.candidate_ttl_ms
        }
        while len(self.pending) > self.cfg.max_candidates:
            del self.pending[min(self.pending, key=lambda k: self.pending[k][-1].b)]
