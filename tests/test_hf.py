import numpy as np
import pytest


def test_hf_cpu_stream():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import (
        Nemotron3DiarizationConfig,
        Nemotron3DiarizationForAudioFrameClassification,
        Nemotron3DiarizationProcessor,
        NemotronAsrStreamingFeatureExtractor,
    )

    from streamid.models import Nemotron

    torch.set_num_threads(1)
    p = Nemotron3DiarizationProcessor(
        NemotronAsrStreamingFeatureExtractor(feature_size=128)
    )
    cfg = Nemotron3DiarizationConfig(audio_config={"num_hidden_layers": 1})
    model = Nemotron3DiarizationForAudioFrameClassification(cfg)
    wave = np.random.default_rng(13).uniform(-0.2, 0.2, 16000 * 25 + 333).astype("f")
    for mode in ["low_latency", "very_low_latency", "ultra_low_latency"]:
        p.set_streaming_mode(mode)
        d = Nemotron(model, p)
        if mode == "low_latency":
            split = len(wave) // 2
            left = d.push(wave[:split])
            cache = d.cache
            offline = d.offline(wave)
            assert d.cache is cache
            assert offline.shape[1] == 8 and abs(len(offline) - len(wave) / 160) <= 1
            joined = np.vstack([left, d.push(wave[split:], last=True)])
            np.testing.assert_allclose(
                joined, Nemotron(model, p).push(wave, last=True), atol=1e-5
            )
            d = Nemotron(model, p)
        a = np.vstack(
            [d.push(x) for x in np.array_split(wave, 67)] + [d.push([], last=True)]
        )
        b = Nemotron(model, p).push(wave, last=True)
        assert a.shape[1] == 8 and abs(len(a) - len(wave) / 160) <= 1
        np.testing.assert_allclose(a, b, atol=1e-5)
        assert d.cache is None


def test_fbank_torchscript(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from streamid.models import ResNet34LM

    class Mock(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.pad(x.square().mean(1), (0, 176))

    path = tmp_path / "example.pt"
    trace = getattr(torch.jit, "trace", None)
    if trace is None:
        from torch.jit._trace import trace
    trace(Mock(), torch.randn(1, 100, 80)).save(str(path))
    x = np.random.default_rng(23).normal(0, 0.1, 32000).astype("f")
    model = ResNet34LM.load(path, "cpu")
    v = model(x)
    torch.save({"state_dict": Mock().state_dict()}, path)
    other = ResNet34LM.load(path, "cpu", factory=Mock)
    np.testing.assert_allclose(v, other(x), rtol=1e-5, atol=1e-6)
    assert v.shape == (256,) and np.isfinite(v).all() and np.linalg.norm(v) > 0
