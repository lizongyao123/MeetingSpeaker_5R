"""Session-local streaming Nemotron and ResNet34-LM backends. No downloads."""

import numpy as np


def pcm(x):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 1 or not np.isfinite(a).all() or np.max(abs(a), initial=0) > 1.001:
        raise ValueError("Expected mono float PCM in [-1,1], 16000 Hz")
    return a


class Nemotron:
    """One stream owns one cache. Model weights may be shared between streams."""

    def __init__(self, model, processor):
        self.model = model.eval()
        self.p = processor
        f = self.p.feature_extractor
        if (f.sampling_rate, f.hop_length) != (16000, 160):
            raise ValueError("require 10ms frames, 16kHz")
        self.buf = np.zeros(0, np.float32)
        self.frame = 0
        self.cache = None
        self.closed = False

    @classmethod
    def load(cls, path, device="cuda", mode="low_latency"):
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        p = AutoProcessor.from_pretrained(path, local_files_only=True)
        p.set_streaming_mode(mode)
        return cls(
            AutoModelForAudioFrameClassification.from_pretrained(
                path, local_files_only=True
            ).to(device),
            p,
        )

    def offline(self, x):
        """Score one self-contained window without touching any streaming cache."""
        import torch

        with torch.inference_mode():
            inputs = self.p(
                pcm(x).copy(),
                sampling_rate=16000,
                is_streaming=False,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            logits = self.model(**inputs).logits[0]
            return logits.float().sigmoid().cpu().numpy()

    def enable_history(self, period=None):
        """Enable Win24 per-stream FIFO capture before any audio arrives."""
        from .history import hf_cache

        if self.cache is not None or self.frame or self.closed or len(self.buf):
            raise RuntimeError("enable history on a fresh stream")
        self.cache = hf_cache(self.model.config, period)

    def push(self, x, last=False):
        rows = [p for p, _ in self.push_steps(x, last)]
        return np.concatenate(rows) if rows else np.empty((0, 8), np.float32)

    def push_steps(self, x, last=False):
        """List of (new, pre-update FIFO) arrays, in forward order."""

        import torch

        if self.closed:
            raise RuntimeError("diarizer already flushed")
        p = self.p
        self.buf = np.concatenate((self.buf, pcm(x)))
        rows = []
        with torch.inference_mode():
            while self.buf.size:
                first = self.frame == 0
                n = (
                    p.num_samples_first_audio_chunk
                    if first
                    else p.num_samples_per_audio_chunk
                )
                tail = self.buf.size < n
                if tail and not last:
                    break
                raw = self.buf[:n]
                if first and tail and raw.size <= p.feature_extractor.n_fft // 2:
                    raw = np.pad(
                        raw, (0, p.feature_extractor.n_fft // 2 + 1 - raw.size)
                    )
                inputs = p(
                    raw,
                    sampling_rate=16000,
                    is_streaming=True,
                    is_first_audio_chunk=first,
                    is_last_audio_chunk=tail,
                    return_tensors="pt",
                )
                inputs = inputs.to(self.model.device, dtype=self.model.dtype)
                out = self.model(**inputs, speaker_cache=self.cache)
                probs = out.logits[0].float().sigmoid().cpu().numpy()
                if not tail and len(probs) != p.num_mel_frames_per_step:
                    raise RuntimeError(
                        "Unexpected score length. Check processor and checkpoint pair."
                    )
                self.cache = out.speaker_cache
                history = getattr(self.cache, "history", None)
                rows.append(
                    (probs, history.cpu().numpy() if history is not None else None)
                )
                if history is not None:
                    self.cache.history = None
                if tail:
                    break
                start = 0 if first else p.audio_chunk_start(self.frame)
                self.frame += p.num_mel_frames_per_step
                self.buf = self.buf[p.audio_chunk_start(self.frame) - start :].copy()
        if last:
            self.closed = True
            self.cache = None
            self.buf = np.zeros(0, np.float32)
        return rows


class ResNet34LM:
    """Standard WeSpeaker fbank -> network. For private wrappers inject encode(pcm) instead."""

    def __init__(self, network, device="cuda", fbank=None):
        self.net = network.eval().to(device)
        self.device = device
        self.fbank = fbank

    @classmethod
    def load(cls, path, device="cuda", factory=None, fbank=None):
        import torch

        if factory is None:
            # TorchScript is legacy. Some newer torch builds hide the public alias.
            loader = getattr(torch.jit, "load", None)
            if loader is None:
                from torch.jit._serialization import load as loader
            net = loader(str(path), map_location="cpu")
        else:
            net = factory()
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            net.load_state_dict(
                {k.removeprefix("module."): v for k, v in state.items()}, strict=True
            )
        return cls(net, device, fbank)

    def __call__(self, x):
        import torch

        with torch.inference_mode():
            if self.fbank is None:
                from torchaudio.compliance.kaldi import fbank

                waveform = torch.from_numpy(pcm(x).copy())[None, :] * 32768
                feats = fbank(
                    waveform,
                    num_mel_bins=80,
                    frame_length=25,
                    frame_shift=10,
                    dither=0.0,
                    sample_frequency=16000,
                    window_type="hamming",
                    use_energy=False,
                )
                feats = feats - feats.mean(0, keepdim=True)
            else:
                feats = torch.as_tensor(self.fbank(pcm(x)), dtype=torch.float32)
            if feats.ndim != 2 or feats.shape[1] != 80:
                raise ValueError("need fbank [T,80]")
            out = self.net(feats[None].to(self.device))
            if isinstance(out, (list, tuple)):
                out = out[-1]
            e = out.detach().float().cpu().numpy().reshape(-1)
            if e.size != 256:
                raise ValueError("ResNet34-LM must return 256 features")
            return e


def bidirectional(check):
    """Wrap a one-way audio comparison only. Existing symmetric functions need no wrapper."""

    def compare(a, b):
        f, r = check(a, b), check(b, a)
        return f if f is not None and f == r else None

    return compare
