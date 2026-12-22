import numpy as np
import pytest
from streamid import LabelLedger, Session, Word, Config
from streamid.context import word_stats
from streamid.decoder import boundaries


def encode(x):
    return np.bincount(np.rint(x * 100).astype(int), minlength=256).astype("f")


def session(audit=None, *, extras=0):
    s = Session(encode, audit=audit, config=Config(extra_embeddings=extras))
    for i, n in enumerate("AB", 1):
        s.bank.enroll(n, np.full(16000, i / 100))
    return s


def feed(s, ms, person=1, slot=0):
    s.push_audio(np.full(ms * 16, person / 100))
    p = np.zeros((ms // 10, 8))
    p[:, slot] = 0.97
    s.push_activity(p)


def test_silent_slot_change_not_carried():
    s = session()
    feed(s, 2000)
    s.submit(1, [Word("first", 0, 2000)])
    s._pop()
    feed(s, 240, 2)
    e = s.submit(2, [Word("嗯", 2000, 2240, True)])
    assert e[-1]["segments"][0]["speaker"] == "UNKNOWN"
    s._pop()
    feed(s, 240, 2)
    assert (
        s.submit(3, [Word("好", 2240, 2480)])[-1]["segments"][0]["speaker"] == "UNKNOWN"
    )


def test_provisional_context_never_enrolls():
    trace = []
    s = session(trace.append, extras=1)
    feed(s, 240, 2, 1)
    assert (
        s.submit(1, [Word("嗯", 0, 240, True)])[0]["segments"][0]["speaker"]
        == "UNKNOWN"
    )
    feed(s, 800, 2, 1)
    assert not s.refresh()
    updated = s.submit(2, [Word("好的", 240, 1040)])
    assert updated[0]["round_id"] == 1 and updated[0]["segments"][0]["speaker"] == "B"
    assert trace[-2]["context_ms"] == 1000 and trace[-2]["read_only"]
    s._pop()
    assert not s.bank.profiles["B"].samples and not s.bank.slots
    assert not s.bank.pending


def test_context_cannot_cross_change():
    s = session()
    feed(s, 240)
    s.submit(1, [Word("嗯", 0, 240)])
    feed(s, 1000, 2)
    s.submit(2, [Word("好", 240, 1240, True)])
    assert s._pop()[0]["segments"][0]["speaker"] == "UNKNOWN"


def test_montage_does_not_pollute():
    rows = []
    s = session(rows.append, extras=2)
    feed(s, 1200)
    feed(s, 1200, 2)
    s.submit(1, [Word("剪辑", 0, 2400)])
    s._pop()
    assert rows[-1]["blocked"] == "unstable_halves"
    assert rows[-1]["speaker"] == "UNKNOWN"
    assert not s.bank.pending and not s.bank.slots
    assert not any(p.samples for p in s.bank.profiles.values())


def test_repeated_history_and_reset():
    s = session()
    for i in range(2):
        feed(s, 1500)
        s.submit(i, [Word("说", i * 1500, i * 1500 + 1500)])
        s._pop()
    feed(s, 20000, 2, 1)
    feed(s, 240)
    assert s.submit(2, [Word("嗯", 23000, 23240)])[0]["segments"][0]["speaker"] == "A"
    s._pop()
    s.reset_slots()
    feed(s, 240)
    assert (
        s.submit(3, [Word("嗯", 23240, 23480)])[0]["segments"][0]["speaker"]
        == "UNKNOWN"
    )
    assert "A" in s.bank.profiles


def test_overlap_veto_and_expiration():
    s = session()
    for k in (0, 1):
        s.history.observe(k, "A", 1000)
        s.history.observe(k, "A", 2000)
    assert s.history.lookup(0, 3000) == (1000, "A")
    s.history.overlap(np.ones((30, 8)), 2000)
    assert s.history.lookup(0, 3000) is None
    s.history.observe(1, "B", 4000)
    assert s.history.lookup(0, 5000) == (3000, "A")
    assert s.history.lookup(0, 93000) is None


def test_subframe_word_weights_exclude_gaps():
    p = np.zeros((10, 8))
    p[:, 1] = 1
    p[[0, 9]] = [1, 0, 0, 0, 0, 0, 0, 0]
    assert word_stats([Word("1", 5, 10), Word("2", 90, 98)], p, 0, 0) == (1, 1)


def test_short_word_edge():
    p = np.zeros((52, 8))
    p[:20, 0] = 1
    p[20:32, 1] = 1
    p[32:, 0] = 1
    assert boundaries(
        [Word("a", 0, 200), Word("b", 200, 320), Word("a", 320, 520)], p, 0, Config()
    ) == ["none", "acoustic", "acoustic"]


def test_pins_atomic_and_late_rows():
    d = LabelLedger()
    for sn, rl in [(136, 4), (137, 0), (139, 0), (144, 0)]:
        assert d.append(sn, rl) is None
    msg = d.revise([(136, 5, 2), (137, 5, 1)])
    assert [(v["sn"], v["kind"], v["speaker"]) for v in msg["updates"]] == [
        (136, "rev", 5),
        (137, "rev", 5),
        (139, "pin", 4),
    ]
    before = d.snapshot()
    assert d.revise([(136, 7, 1), (137, 5, 1)]) is None
    with pytest.raises(ValueError):
        d.revise([(139, 6, 2), (136, 7, 2)])
    assert d.snapshot() == before
    d.revise([(144, 7, 1)])
    assert d.append(147, 0)["updates"][0]["speaker"] == 4
    assert [x["speaker"] for x in d.snapshot()["rows"]] == [5, 5, 4, 7, 4]


def test_pin_does_not_block_real_revision():
    d = LabelLedger()
    d.append(136, 4)
    d.append(137, 0)
    d.append(138, 0)
    assert d.revise([(136, 5, 1)])["updates"][-1]["sn"] == 137
    msg = d.revise([(137, 6, 1)])
    assert msg["updates"][-1]["sn"] == 138
    assert [r["speaker"] for r in d.snapshot()["rows"]] == [5, 6, 4]


def test_partial_overlap_label_is_read_only():
    s = session()
    s.push_audio(np.full(40000, 0.01))
    p = np.zeros((250, 8))
    p[:, 0] = 0.98
    p[200:, 1] = 0.95
    s.push_activity(p)
    s.submit(1, [Word("mixed", 0, 2500)])
    span = s._pop()[0]["segments"][0]
    assert (span["speaker"], span["status"]) == ("A", "overlap")
    assert not s.bank.slots and not s.bank.profiles["A"].samples


def test_purify_rejects_hidden_mixture_even_if_compare_agrees():
    from streamid import Clip, purify

    s = session()
    p = np.zeros((240, 8))
    p[:, 0] = 0.95
    wave = np.repeat([0.01, 0.02], [24000, 14400])
    report = purify(
        s.bank, "A", [Clip(0, wave, p)], compare=lambda a, b: True, apply=True
    )
    assert not report["applied"] and report["rejected"][0]["stability"] < 0.5


def test_randomized_legacy_replay():
    rng = np.random.default_rng(82)
    d = LabelLedger()
    wire = {}
    expected = {}
    version = {}
    original = 1
    for step in range(250):
        if not wire or rng.random() < 0.45:
            sn = step * 3
            value = 0 if wire and rng.random() < 0.8 else int(rng.integers(1, 6))
            original = value or original
            wire[sn] = value
            expected[sn] = original
            version[sn] = 0
            msg = d.append(sn, value)
        else:
            batch = []
            for k in rng.choice(list(wire), size=min(3, len(wire)), replace=False):
                k = int(k)
                version[k] += 1
                expected[k] = int(rng.integers(1, 6))
                batch.append((k, expected[k], version[k]))
            msg = d.revise(batch)
        if msg:
            for change in msg["updates"]:
                wire[change["sn"]] = change["speaker"]
        carry = None
        for k, v in wire.items():
            carry = v or carry
            assert carry == expected[k]


def test_exclude_repaired_query_from_its_own_gallery():
    from streamid.bank import Sample

    s = Session(encode)
    wave = np.full(32000, 0.01, dtype="f")
    assert s.bank.rebuild("A", [Sample(0, 2000, s.bank.embed(wave), wave)], 2000)
    feed(s, 2000)
    assert (
        s.submit(1, [Word("self", 0, 2000)])[0]["segments"][0]["speaker"] == "UNKNOWN"
    )
    s._pop()
    assert not s.bank.pending


def test_context_does_not_reencode_on_refresh():
    calls = []

    def counted(x):
        calls.append(len(x))
        return encode(x)

    s = Session(counted)
    s.bank.enroll("A", np.full(16000, 0.01))
    feed(s, 240)
    s.submit(1, [Word("嗯", 0, 240)])
    feed(s, 2400)
    s.submit(2, [Word("长句", 240, 2640)])
    n = len(calls)
    for _ in range(15):
        assert not s.refresh()
    assert n == len(calls)
