"""NeMo Speech 3.1 eager-only adapter. Does not edit the installed package or model."""

from dataclasses import dataclass
from .history import Step, nemo_fifo, _array


@dataclass(frozen=True)
class StreamRow:
    epoch: int
    seq: int
    start: int  # next absolute 10ms media frame
    length: int  # real NEW frames in this row (exclude padding)
    origins: tuple[int, ...] | None = None  # None only for uninterrupted real media


class _View:
    """Local receiver of the original unbound step, intercepting a single forward_infer."""

    def __init__(self, model):
        self.model_ref = model
        self.h = None

    def __getattr__(self, key):
        return getattr(self.model_ref, key)

    def forward_infer(self, *args, **kw):
        out = self.model_ref.forward_infer(*args, **kw)
        self.h = out[0] if isinstance(out, tuple) else out
        return out


def forward_with_fifo(model, rows, *, streaming_state, total_preds, **kwargs):
    """Run one stock step and return (original_result, tuple of Step, diagnostic strings).

    Match rows to the *current* batch order. Drain each Step on its original session
    actor. Do not call the original step again. Use empty total_preds for bounded
    accumulation when the caller only needs new predictions. High-res eager only.
    """
    import torch

    if (
        model.training
        or not model.high_resolution
        or model.upsample_factor != 8
        or kwargs.get("return_logits")
        or not kwargs.get("update_state", True)
    ):
        raise ValueError("requires eval, high_resolution, advancing NeMo 3.1 step")
    state = streaming_state
    n = len(rows)
    if not n or n != total_preds.shape[0] or n != state.fifo.shape[0]:
        raise ValueError("batch metadata mismatch")
    if any(
        type(row.start) is not int
        or row.start < 0
        or type(row.length) is not int
        or row.length <= 0
        for row in rows
    ):
        raise ValueError("invalid active media rows")
    if model.async_streaming:
        sizes = list(zip(state.spkcache_lengths.tolist(), state.fifo_lengths.tolist()))
        perm = None
    else:
        sizes = [(state.spkcache.shape[1], state.fifo.shape[1])] * n
        perm = state.spk_perm.argsort(dim=1) if state.spk_perm is not None else None
    old = total_preds.shape[1]
    view = _View(model)
    kwargs["return_native_resolution"] = True
    with torch.inference_mode():
        result = type(model).forward_streaming_step(
            view, streaming_state=state, total_preds=total_preds, **kwargs
        )
        output = result[1][:, old:]
        steps = []
        errors = []
        for i, row in enumerate(rows):
            if row.length > output.shape[1]:
                raise ValueError("valid media exceeds returned chunk; stop this stream")
            new = _array(output[i, : row.length])
            nc, nf = sizes[i]
            patches = ()
            try:
                if view.h is None:
                    raise ValueError("missing joint predictions")
                # Match the official sync permutation and validate the new region
                # against the returned prediction before trusting any historical frame.
                h = view.h[i : i + 1]
                if perm is not None:
                    h = h.index_select(-1, perm[i])
                lc = round(
                    kwargs.get("left_offset", 0) / model.encoder.subsampling_factor
                )
                a = (nc + nf + lc) * 8
                if not torch.equal(h[0, a : a + row.length], output[i, : row.length]):
                    raise ValueError("unverified channel or time layout")
                origins = row.origins
                if origins is None:
                    if row.start < nf * 8:
                        raise ValueError("FIFO before session start")
                    origins = range(row.start - nf * 8, row.start)
                patches = nemo_fifo(
                    h, row=0, cache_len=nc, fifo_len=nf, origins=origins
                )
                if any(p.start + len(p.probs) > row.start for p in patches):
                    raise ValueError("FIFO crosses current input")
            except (ValueError, IndexError, TypeError) as exc:
                errors.append((i, str(exc)))
                patches = ()
            steps.append(Step(row.epoch, row.seq, row.start, new, patches))
    return result, tuple(steps), tuple(errors)
