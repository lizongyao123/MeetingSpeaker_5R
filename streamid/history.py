"""Causal 10 ms activity revisions. Coordinates are absolute, never cache indices."""

from dataclasses import dataclass
import numpy as np
from .session import Ring


@dataclass(frozen=True)
class Patch:
    start: int
    probs: np.ndarray
    valid: np.ndarray | None = None


@dataclass(frozen=True)
class Step:
    epoch: int
    seq: int
    start: int
    new: np.ndarray
    patches: tuple[Patch, ...] = ()


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.array(x, dtype=np.float32, copy=True)


def nemo_fifo(high_resolution_preds, *, row, cache_len, fifo_len, origins, upsample=8):
    """NeMo 3.1, BEFORE streaming_update, after the official channel permutation.

    origins is the host's pre-update absolute 10 ms FIFO frame IDs for this row.
    -1 marks non-media (prefix, padding). Split on gaps instead of inventing time.
    Pass probabilities, not logits. Async batches must use per-row valid lengths.
    """
    if (
        min(cache_len, fifo_len, row) < 0
        or upsample != 8
        or len(high_resolution_preds.shape) != 3
        or row >= high_resolution_preds.shape[0]
    ):
        raise ValueError("expected 10ms high-resolution NeMo output")
    count = fifo_len * upsample
    ids = np.asarray(origins)
    if count == 0 and ids.size == 0:
        return ()
    if ids.shape != (count,) or ids.dtype.kind != "i" or (ids < -1).any():
        raise ValueError("invalid FIFO origin queue")
    a = cache_len * upsample
    h = _array(high_resolution_preds[row, a : a + count])
    if len(h) != count or not np.all((h >= 0) & (h <= 1)):
        raise ValueError("invalid FIFO slice")
    valid = np.flatnonzero(ids >= 0)
    real = ids[valid]
    if not len(real):
        return ()
    if np.any(np.diff(real) <= 0):
        raise ValueError("unordered FIFO media")
    return tuple(
        Patch(int(ids[i[0]]), h[i])
        for i in np.split(valid, np.flatnonzero(np.diff(real) != 1) + 1)
    )


def hf_cache(config, period=None):
    # No global hooks or second forward. A stream owns its private cache.
    from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
        Nemotron3DiarizationSpeakerCache,
    )

    class Capture(Nemotron3DiarizationSpeakerCache):
        history = None

        def update(self, chunk_input_embeds, chunk_logits, *args, **kwargs):
            a = self.num_cache_frames * self.subsampling_factor
            b = a + self.num_fifo_frames * self.subsampling_factor
            self.history = chunk_logits[0, a:b].detach().float().sigmoid()
            return super().update(chunk_input_embeds, chunk_logits, *args, **kwargs)

    cache = Capture(config.streaming_config, speaker_cache_update_period=period)
    if cache.subsampling_factor != 8 or config.audio_config.subsampling_factor != 8:
        raise ValueError("unsupported HF encoder stride")
    return cache


class Activity(Ring):
    """The base scores are immutable. Overlay versions live as long as base frames."""

    def __init__(self, n, slots):
        super().__init__(n, slots)
        self.overlay = np.empty_like(self.data)
        self.version = np.full(n, -1, np.int64)

    def append(self, a):
        super().append(a)
        self.version[np.arange(self.end - len(a), self.end) % len(self.data)] = -1

    def read(self, a, b):
        base = super().read(a, b)
        if base is None:
            return None
        i = np.arange(a, b) % len(self.data)
        touched = self.version[i] >= 0
        if not touched.any():
            return base
        out = base.copy()
        out[touched] = self.overlay[i[touched]]
        return out

    def patch(self, patch, seq, lo, hi, apply):
        """Return fresh, changed and top-slot-flipped frame counts."""
        if type(patch.start) is not int or type(seq) is not int or not 0 <= seq < 2**63:
            raise ValueError("bad history coordinates")
        p = np.asarray(patch.probs, dtype=np.float32)
        if (
            p.ndim != 2
            or p.shape[1] != self.data.shape[1]
            or not np.all((p >= 0) & (p <= 1))
        ):
            raise ValueError("invalid history probabilities")
        mask = np.ones(len(p), bool) if patch.valid is None else np.asarray(patch.valid)
        if mask.dtype != bool or mask.shape != (len(p),):
            raise ValueError("expected boolean validity mask")
        a = max(0, lo, self.end - len(self.data), patch.start)
        b = min(hi, self.end, patch.start + len(p))
        if a >= b:
            return (0, 0, 0)
        ix = np.arange(a, b) % len(self.data)
        src = slice(a - patch.start, b - patch.start)
        keep = mask[src] & (self.version[ix] < seq)
        old = self.read(a, b)[keep]
        val = p[src][keep]
        if apply:
            self.overlay[ix[keep]] = val
            self.version[ix[keep]] = seq
        return (
            len(val),
            int(np.any(old != val, axis=1).sum()),
            int((old.argmax(1) != val.argmax(1)).sum()),
        )
