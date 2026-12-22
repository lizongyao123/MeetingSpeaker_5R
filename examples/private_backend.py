"""Adapt these contracts using the objects already initialized in your service."""

import numpy as np


def wrap(embedding_model, infer_pcm, compare_pcm, references=None):
    """infer_pcm(model, PCM float32) calls the existing compute_fbank + EmbeddingModel once.
    compare_pcm(enroll, query) must already be bidirectional, session isolated.
    """
    import torch

    @torch.inference_mode()
    def encode(pcm):
        v = infer_pcm(embedding_model, pcm)
        if isinstance(v, torch.Tensor):
            v = v.detach().float().cpu().numpy()
        return np.asarray(v, dtype=np.float32).reshape(256)

    def compare(a, b):
        result = compare_pcm(a, b)
        if result is None or type(result) == bool:
            return result
        raise TypeError(
            "Convert the private comparison to True/False/None in your wrapper"
        )

    return {"encode": encode, "compare": compare, "enroll": references or {}}


# Example entry point in YOUR service module:
# def build(args):
#     return wrap(existing_model, your_infer_pcm, your_compare_speaker_pcm, your_enroll_dict)
# Set components["diarizer"] too if your service already produces activity posteriors.
