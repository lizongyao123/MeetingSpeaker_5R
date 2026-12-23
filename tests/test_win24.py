from concurrent.futures import Future
import numpy as np
import pytest
from streamid import (
    Config,
    Nemotron,
    RealtimeMeeting,
    RealtimeSession,
    LiveOptions,
    Shadow,
    Rebuild,
    Patch,
    Step,
    Word,
    nemo_fifo,
)
from streamid.history import Activity
from streamid.shadow import Proof, validate, prefix, evidence
from streamid.bank import Sample


def wave(ms, i=1):
    return np.full(ms * 16, i / 100, np.float32)


def prob(n, k=0):
    p = np.full((n, 8), 0.01, "f")
    p[:, k] = 0.99
    return p


def encode(x):
    return np.bincount(np.rint(x * 100).astype(int), minlength=256).astype("f")


def add(s, ms=1000, i=1, slot=0):
    s.push_audio(wave(ms, i))
    return s.step(Step(s.epoch, s.seq + 1, s.activity.end, prob(ms // 10, slot)))


def make(**options):
    clock = [0]
    s = RealtimeSession(encode, options=LiveOptions(**options), clock=lambda: clock[0])
    for i, k in enumerate("AB", 1):
        s.bank.enroll(k, wave(2000, i))
    return s, clock


def test_overlay_wrap_valid_mask_order():
    r = Activity(8, 8)
    r.append(prob(7))
    r.append(prob(6))
    assert r.patch(Patch(3, prob(8, 1)), 3, 0, 13, True) == (6, 6, 6)
    mask = np.arange(5) % 2 == 0
    assert r.patch(Patch(8, prob(5, 2), mask), 2, 0, 13, True) == (1, 1, 1)
    assert r.read(5, 13).argmax(1).tolist() == [1] * 6 + [0, 2]
    r.append(prob(8, 4))
    assert np.all(r.read(13, 21).argmax(1) == 4)
    assert r.patch(Patch(5, prob(8)), 99, 0, 21, True) == (0, 0, 0)


def test_nemo_mixed_batch_padding_gap():
    h = np.stack([prob(64, 0), prob(64, 1)])
    h[1, 8:24] = prob(16, 4)
    tags = [-1] * 3 + list(range(10, 15)) + list(range(19, 27))
    a, b = nemo_fifo(h, row=1, cache_len=1, fifo_len=2, origins=tags)
    assert a.start == 10 and b.start == 19 and len(a.probs) == 5 and len(b.probs) == 8
    assert np.all(b.probs.argmax(1) == 4)
    with pytest.raises(ValueError):
        nemo_fifo(h, row=1, cache_len=3, fifo_len=1, origins=tags)


def test_early_patch_observe_and_apply():
    for mode, expected in [("observe", 0), ("apply", 1), ("disabled", 0)]:
        s, _ = make(history=mode)
        add(s)
        s.patch_activity(0, 1, Patch(0, prob(100, 1)))
        s.submit(1, [Word("好", 0, 1000)])
        assert s.pending[1].accepted[0].slot == expected
        assert s.stats["slot_flips"] == (0 if mode == "disabled" else 100)


def test_patch_invalidate_no_forward():
    s, _ = make(history="apply")
    add(s)
    s.submit(1, [Word("一", 0, 1000)])
    assert s.queue[0].cached
    before = (
        s.bank.embedding_calls,
        s.bank.version,
        s.stable_ms,
        s.audio.end,
        s.activity.end,
    )
    p = prob(100, 1)
    p[:3] = 0
    for seq in range(1, 21):
        s.patch_activity(0, seq, Patch(0, p))
    assert s.pending[1].accepted[0].slot == 1
    assert s.pending[1].accepted[0].sample is None
    assert before == (
        s.bank.embedding_calls,
        s.bank.version,
        s.stable_ms,
        s.audio.end,
        s.activity.end,
    )
    add(s)
    assert s.bank.embedding_calls == before[0]


def test_history_actually_changes_short_speaker():
    s, _ = make(history="apply")
    for j, k in enumerate("AB"):
        s.history.observe(j, k, 0)
        s.history.observe(j, k, 0)
    add(s, 300)
    assert s.submit(1, [Word("嗯", 0, 300)])[0]["segments"][0]["speaker"] == "A"
    out = s.patch_activity(0, 1, Patch(0, prob(30, 1)))
    assert out[-1]["segments"][0]["speaker"] == "B"
    assert not s.bank.pending


def test_stable_vote_needs_new_audio():
    s, _ = make(history="apply", gate="stable")
    for j, k in enumerate("AB"):
        for _ in range(2):
            s.history.observe(j, k, 0)
    add(s, 300)
    s.submit(1, [Word("嗯", 0, 300)])
    assert not s.patch_activity(0, 1, Patch(0, prob(30, 1)))
    assert not s.refresh()
    assert not add(s, 300)
    assert add(s, 300)[0]["segments"][0]["speaker"] == "B"


def test_older_epoch_and_corrupt_patch():
    s, _ = make(history="apply")
    add(s)
    s.reset_slots()
    s.step(Step(0, 9, 100, prob(2)))
    s.push_audio(wave(1000))
    s.step(
        Step(
            1,
            0,
            100,
            prob(100, 1),
            (Patch(0, prob(100, 1)), Patch(2, prob(5) * np.nan)),
        )
    )
    assert s.activity.end == 200 and s.stats["invalid_patch"] == 1
    assert np.all(s.activity.read(0, 100).argmax(1) == 0)
    with pytest.raises(ValueError):
        s.step(Step(1, 1, 202, prob(1)))


def test_5r_empty_duplicate_age_and_6th():
    s, c = make()
    add(s, 6000)
    for i in range(5):
        w = [Word("字", i * 1000, (i + 1) * 1000)]
        s.submit(i, w)
        assert s.submit(i, w) == [] and not s.submit(i + 1, [])
    c[0] = 3300
    e = s.submit(5, [Word("第六句", 5000, 6000, True)])
    assert e[0]["final"] and e[0]["round_id"] == 0 and e[-1]["round_id"] == 5
    assert s.deadline == 10000
    c[0] = 10000
    assert [r["round_id"] for r in s.tick()] == [1, 2, 3, 4]
    assert s.deadline == 13300
    c[0] = 13400
    assert s.tick()[0]["round_id"] == 5
    assert not s.tick() and not s.finish()


def test_timeout_no_retroactive_assignment():
    s, c = make(history="apply")
    s.push_audio(wave(1000))
    e = s.submit(1, [Word("字", 0, 1000)])
    c[0] = 11000
    out = s.step(Step(0, 1, 0, prob(100)))
    assert len(out) == 1 and out[0]["final"]
    assert (
        out[0]["segments"][0]["speaker"] == e[0]["segments"][0]["speaker"] == "UNKNOWN"
    )
    assert not s.bank.profiles["A"].samples


def test_hf_cpu_same_forward_fifo_evictions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import (
        Nemotron3DiarizationConfig,
        Nemotron3DiarizationForAudioFrameClassification,
        Nemotron3DiarizationProcessor,
        NemotronAsrStreamingFeatureExtractor,
    )

    torch.set_num_threads(1)
    torch.manual_seed(13)
    p = Nemotron3DiarizationProcessor(
        NemotronAsrStreamingFeatureExtractor(feature_size=128)
    )
    p.set_streaming_mode("low_latency")
    model = Nemotron3DiarizationForAudioFrameClassification(
        Nemotron3DiarizationConfig(audio_config={"num_hidden_layers": 1})
    )
    x = np.random.default_rng(9).uniform(-0.2, 0.2, 16000 * 24 + 87).astype("f")
    expected = Nemotron(model, p).push(x, last=True)
    d = Nemotron(model, p)
    d.enable_history()
    steps = d.push_steps(x, last=True)
    np.testing.assert_array_equal(np.vstack([a for a, _ in steps]), expected)
    assert len(steps[0][1]) == 0 and len(steps[1][1]) == len(steps[0][0])
    assert any(len(b[1]) < len(a[1]) for a, b in zip(steps, steps[1:]))
    assert np.any(steps[1][1] != steps[0][0])
    d = Nemotron(model, p)
    m = RealtimeMeeting(
        d, encode, options=LiveOptions(history="apply", update_period=128)
    )
    for a in range(0, len(x), 4000):
        m.audio(a, x[a : a + 4000])
    m.finish()
    assert m.session.stats["patch_frames"] > 0 and d.closed


class Backend:
    def __init__(self, k=0):
        self.k = k
        self.input = 0

    def push(self, x, last=False):
        self.input += len(x)
        return prob(len(x) // 160, self.k)


def test_eos_delayed_asr():
    m = RealtimeMeeting(Backend(), encode)
    m.audio(0, wave(1000))
    m.end_audio()
    assert m.asr(1, [Word("尾", 0, 1000)])
    assert m.finish()[-1]["final"]
    with pytest.raises(RuntimeError):
        m.audio(16000, wave(1000))


def test_prefix():
    x, rows = prefix([(str(i), wave(3000)) for i in range(4)])
    assert len(x) == 13280 * 16 and len(rows) == 4 and rows[1].a == 347


def test_independent_holdout_permutation():
    refs = [Proof(i * 100, (i + 1) * 100, "AB"[i % 2]) for i in range(10)]
    a = np.vstack([prob(100, i % 2 if i < 6 else 0) for i in range(10)])
    b = np.vstack([prob(100, 1 - i % 2) for i in range(10)])
    check = validate(a, b, refs, [], 0, 400, 0.05)
    assert (
        check["accept"] and check["gain"] == 0.5 and check["b_map"] == {1: "A", 0: "B"}
    )
    assert not validate(b, b, refs, [], 0, 400, 0.05)["accept"]
    assert not validate(a, b, refs, [], 0, 200, 0.05)["accept"]


class Immediate:
    def submit(self, f, *args):
        future = Future()
        try:
            future.set_result(f(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


def test_shadow_no_flush_no_live_side_effects():
    spare = Backend(1)
    ctl = Shadow(lambda: spare, Immediate(), Rebuild(replay_s=10, holdout_s=4))
    m = RealtimeMeeting(Backend(), encode, shadow=ctl)
    for i in range(10):
        m.audio(i * 16000, wave(1000))
    assert ctl.start(m.session, force_test=True)
    m.tick()
    assert ctl.last_result["reason"] == "insufficient_validation"
    assert (
        m.session.activity.end == 1000
        and m.session.epoch == 0
        and spare.input == 160000
    )
    assert m.diarizer is not spare
    m.finish()


def test_shadow_pressure_cancels():
    ctl = Shadow(Backend, Immediate(), Rebuild(replay_s=10, holdout_s=4))
    m = RealtimeMeeting(Backend(), encode, shadow=ctl)
    m.audio(0, wave(10000))
    assert ctl.start(m.session, force_test=True)
    m.session.set_pressure(True)
    m.tick()
    assert ctl.cancel.is_set() and not ctl.job
    m.finish()


@pytest.mark.parametrize("async_mode", [False, True])
def test_nemo_real_call_shape_and_permutation(async_mode):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from streamid.nemo import StreamRow, forward_with_fifo

    class Fake:
        training = False
        high_resolution = True
        upsample_factor = 8
        async_streaming = async_mode
        encoder = SimpleNamespace(subsampling_factor=8)
        calls = 0

        def forward_infer(self):
            self.calls += 1
            return torch.from_numpy(np.stack([prob(56), prob(56, 1)]))

        def forward_streaming_step(self, streaming_state, total_preds, **kw):
            x = self.forward_infer()
            if not self.async_streaming:
                x = torch.flip(x, (-1,))
            streaming_state.fifo_lengths.zero_()
            return streaming_state, torch.cat((total_preds, x[:, :8]), dim=1)

    model = Fake()
    st = SimpleNamespace(
        fifo=torch.empty(2, 3, 8),
        spkcache=torch.empty(2, 2, 8),
        spkcache_lengths=torch.tensor([2, 1]),
        fifo_lengths=torch.tensor([3, 1]),
        spk_perm=torch.arange(7, -1, -1).repeat(2, 1),
    )
    out, steps, errors = forward_with_fifo(
        model,
        [StreamRow(0, 1, 24, 8), StreamRow(1, 7, 48, 5)],
        streaming_state=st,
        total_preds=torch.zeros(2, 80, 8),
    )
    assert not errors and model.calls == 1
    assert steps[1].new.shape == (5, 8)
    p = steps[1].patches[0]
    assert p.start == (40 if async_mode else 24)
    assert np.all(p.probs.argmax(1) == (1 if async_mode else 6))


def test_shadow_takeover_preserves_old_round_and_global_ids():
    class Alt:
        def __init__(self):
            self.i = 0

        def push(self, x, last=False):
            slot = 1 - self.i % 2
            self.i += 1
            return prob(len(x) // 160, slot)

    ctl = Shadow(Alt, Immediate(), Rebuild(replay_s=10, holdout_s=4, takeover=True))
    m = RealtimeMeeting(
        Backend(), encode, shadow=ctl, enroll={"A": wave(2000), "B": wave(2000, 2)}
    )
    s = m.session
    for i in range(21):
        add(s, slot=(i - 11) % 2 if 11 <= i < 17 else 0)
    for j, name in enumerate("AB"):
        v = np.eye(256, dtype=np.float32)[j + 1]
        items = [
            Sample(i * 1000, (i + 1) * 1000, v, wave(1000, j + 1), 1.0)
            for i in range(11 + j, 21, 2)
        ]
        assert s.bank.rebuild(name, items, 21000, deferred=True)
    row = m.asr(1, [Word("旧", 20000, 21000)])[0]
    ver = s.bank.version
    assert ctl.start(s)
    m.tick()
    assert s.epoch == 1 and ctl.stats["takeovers"] == 1 and s.bank.version == ver
    assert s.activity.end == 2100
    assert not s.step(Step(0, 99, 2100, prob(1)))
    m.audio(21000 * 16, wave(1000))
    assert s.activity.end == 2200
    assert m.finish()[0]["segments"][0]["speaker"] == row["segments"][0]["speaker"]


def test_anchors_are_real_independent_and_exclude_replay():
    s, _ = make()
    for j, k in enumerate("AB"):
        v = np.eye(256, dtype="f")[j + 1]
        s.bank.rebuild(
            k,
            [Sample(12000 + 5000 * j, 16000 + 5000 * j, v, wave(4000, j + 1), 1.0)],
            21000,
            deferred=True,
        )
    refs, clips = evidence(s.bank, 1650, 2500, 4)
    assert len(clips) == 1 and clips[0][0] == "A" and len(clips[0][1]) == 48000
    assert refs == (Proof(1700, 2100, "B"),)


def test_unsupported_backend_is_explicit():
    with pytest.raises(ValueError, match="unsupported"):
        RealtimeMeeting(Backend(), encode, options=LiveOptions(history="apply"))


def test_shadow_factory_cannot_replay_into_active():
    a = Backend()
    ctl = Shadow(lambda: a, Immediate(), Rebuild(replay_s=10, holdout_s=4))
    m = RealtimeMeeting(a, encode, shadow=ctl)
    m.audio(0, wave(10000))
    assert ctl.start(m.session, force_test=True)
    m.tick()
    assert ctl.stats["error"] == 1 and m.diarizer.input == 160000


def test_replay_demo_and_replay_time_order():
    from experiments.win24 import demo, replay, score

    audio, mk, encoder, enroll = demo()

    def run(mode):
        return replay(audio, mk(), encoder, enroll, LiveOptions(history=mode))["rows"]

    a, b = run("disabled"), run("apply")
    assert a == run("observe")
    truth = {str(j): "B" if j == 6 or j % 2 else "A" for j in range(12)}
    assert score(a, b, truth)["fix"] == 1 and score(a, b, truth)["brk"] == 0
    bad = list(mk())
    bad[-1]["at_ms"] = 0
    with pytest.raises(ValueError, match="order"):
        replay(audio, bad, encoder, enroll, LiveOptions())


def test_confirmation_before_sixth_does_not_see_sixth():
    results = []
    for identity in [1, 2]:
        s = RealtimeSession(encode, clock=lambda: 0)
        for i in range(5):
            add(s)
            s.submit(i, [Word("某", 1000 * i, 1000 * i + 1000)])
        add(s, i=identity)
        results.append(
            s.submit(
                5,
                [Word("第六" if identity == 1 else "不同", 5000, 6000, identity == 2)],
            )[0]
        )
    assert results[0] == results[1]
    assert results[0]["final"] and results[0]["segments"][0]["speaker"] == "G0001"


def test_config_and_age_disabled():
    from pathlib import Path

    opt = LiveOptions.load(Path(__file__).parents[1] / "live_win24.yaml")
    assert opt.history == "observe"
    s, c = make(age_ms=None)
    add(s)
    s.submit(1, [Word("长", 0, 1000)])
    c[0] = 100000
    assert s.deadline is None and not s.tick()
    assert s.finish()[0]["final"]


def test_eos_promotes_once_and_keeps_stable_identity_for_all_open_rounds():
    s = RealtimeSession(encode, clock=lambda: 0)
    for i in range(5):
        add(s)
        s.submit(i, [Word("字", 1000 * i, 1000 * i + 1000)])
    assert [e["segments"][0]["speaker"] for e in s.finish()] == ["G0001"] * 5


def test_real_shadow_consumes_incremental_audio_once_on_catchup():
    spare = Backend()
    ctl = Shadow(lambda: spare, Immediate(), Rebuild(replay_s=10, holdout_s=4))
    m = RealtimeMeeting(Backend(), encode, shadow=ctl)
    m.audio(0, wave(10000))
    assert ctl.start(m.session, force_test=True)
    add(m.session, 500)
    m.tick()
    m.tick()
    m.tick()
    assert spare.input == 10500 * 16 and m.session.activity.end == 1050
    assert ctl.job is None and m.diarizer is not spare
    m.finish()
