import numpy as np
import pytest

from streamid import Config, Session, Word, bidirectional
from streamid.bank import Bank, Profile, Sample, score
from streamid.decoder import Turn, decode
from streamid.session import Ring


def encode(x):
    return np.bincount(np.rint(x * 100).astype(int), minlength=256).astype("f")


def media(s, ms, person=1, slot=0, overlap=False):
    s.push_audio(np.full(ms * 16, person / 100, dtype="f"))
    p = np.full((ms // 10, 8), 0.02, dtype="f")
    p[:, slot] = 0.97
    if overlap:
        p[:, (slot + 1) % 8] = 0.9
    s.push_activity(p)


def reg(s):
    for i, label in enumerate("AB", 1):
        s.bank.enroll(label, np.full(32000, i / 100, dtype="f"))


def seg(events, rid):
    return [e for e in events if e["round_id"] == rid][-1]["segments"]


def test_wait_window_and_freeze():
    s = Session(encode)
    events = []
    for i in range(6):
        media(s, 1000)
        ev = s.submit(2 * i, [Word("字", 1000 * i, 1000 * i + 1000)])
        if i == 5:
            assert ev[0]["final"] and ev[0]["round_id"] == 0
        events.extend(ev)
        events.extend(s.submit(2 * i + 1, []))
        assert len(s.queue) == min(i + 1, 5)
        if i < 5:
            assert not s.bank.profiles
    events += s.finish()
    assert len([e for e in events if e["final"]]) == 6
    assert {e["segments"][0]["speaker"] for e in events if e["final"]} == {"G0001"}
    for rid in range(0, 12, 2):
        group = [e for e in events if e["round_id"] == rid]
        assert [e["revision"] for e in group] == list(range(1, len(group) + 1))
        assert all(not e["final"] for e in group[:-1])
    with pytest.raises(RuntimeError):
        s.refresh()


@pytest.mark.parametrize("tag,slot", [(True, 0), (False, 1), (True, 1)])
def test_fast_change(tag, slot):
    s = Session(encode)
    reg(s)
    media(s, 1200)
    media(s, 600, 2, slot)
    media(s, 1200)
    ans = s.submit(
        1,
        [
            Word("可以吗", 0, 1200),
            Word("可以", 1200, 1800, tag),
            Word("继续", 1800, 3000, tag),
        ],
    )
    assert [x["speaker"] for x in seg(ans, 1)] == ["A", "B", "A"]
    assert "".join(x["text"] for x in seg(ans, 1)) == "可以吗可以继续"
    assert not s.refresh()


def test_short_with_future():
    s = Session(encode)
    reg(s)
    media(s, 2000)
    media(s, 300, 2, 1)
    s.submit(1, [Word("前句", 0, 2000)])
    e = s.submit(2, [Word("嗯", 2000, 2300, True)])
    assert seg(e, 2)[0]["speaker"] == "UNKNOWN"
    media(s, 2100, 2, 1)
    e = s.submit(3, [Word("我的意见", 2300, 4400)])
    assert seg(e, 2)[0]["speaker"] == "B"


def test_overlap_no_write():
    s = Session(encode)
    reg(s)
    media(s, 3000, 1, 0, True)
    s.submit(1, [Word("混合", 0, 3000)])
    e = s._pop()
    assert seg(e, 1)[0]["status"] == "overlap"
    assert not s.bank.profiles["A"].samples


def test_late_activity():
    s = Session(encode)
    reg(s)
    s.push_audio(np.full(32000, 0.01))
    assert seg(s.submit(1, [Word("a", 0, 2000)]), 1)[0]["status"] == "missing"
    p = np.zeros((200, 8))
    p[:, 3] = 0.99
    s.push_activity(p)
    assert seg(s.refresh(), 1)[0]["speaker"] == "A"
    with pytest.raises(ValueError):
        s.push_activity(p, 0)
    with pytest.raises(ValueError):
        s.submit(1, [])
    with pytest.raises(ValueError):
        s.submit(2, [Word("b", 100, 200)])


def test_reentry_after_31min_and_slot_change():
    s = Session(encode)
    media(s, 3000)
    s.submit(1, [Word("first", 0, 3000)])
    assert seg(s._pop(), 1)[0]["speaker"] == "G0001"
    for _ in range(31):
        media(s, 60000, 2, 3)
    media(s, 2000, 1, 6)
    e = s.submit(2, [Word("again", 1863000, 1865000)])
    assert seg(e, 2)[0]["speaker"] == "G0001"


def test_quarantine_and_rollback():
    b = Bank(encode, Config())

    def sample(i, label):
        w = np.full(32000, label / 100, dtype="f")
        return Sample(i * 2000, (i + 1) * 2000, b.embed(w), w)

    b.rebuild("X", [sample(0, 1)], 2000)
    assert b.rebuild("X", [sample(0, 1), sample(1, 1), sample(2, 2)], 6000)
    assert b.rejected == [("X", 4000, 6000)]
    assert len(b.profiles["X"].samples) == 2
    b.rollback("X")
    assert len(b.profiles["X"].samples) == 1


def test_peak_and_margin():
    c = Config()
    q = np.eye(256, dtype="f")[0]

    def vec(v):
        return q * v + np.eye(256, dtype="f")[1] * np.sqrt(1 - v * v)

    def profile(name, vs):
        sample = Sample(0, 1200, vec(vs[-1]), np.ones(5))
        return Profile(name, None, (sample,), np.stack([vec(v) for v in vs]), 1200)

    a = score(q, profile("A", [0.78, 0.32, 0.33, 0.34, 0.38]), 1500, c)
    b = score(q, profile("B", [0.69, 0.66, 0.65, 0.64, 0.66]), 1500, c)
    assert a.peak > b.peak and a.score < b.score and not a.good and b.good


def test_split_unknown_not_registered():
    s = Session(encode)
    media(s, 1200, 1)
    media(s, 1200, 2)
    s.submit(1, [Word("a", 0, 1200), Word("b", 1200, 2400, True)])
    s._pop()
    assert not s.bank.profiles and len(s.bank.pending) == 2


def test_prevent_same_sample_growth():
    s = Session(encode)
    media(s, 1100)
    s.submit(1, [Word("a", 0, 1100)])
    for _ in range(15):
        s.refresh()
    s._pop()
    assert not s.bank.profiles and len(next(iter(s.bank.pending.values()))) == 1


def test_bidirectional():
    assert bidirectional(lambda a, b: a > b)(3, 4) is None
    assert bidirectional(lambda a, b: a != b)(3, 4) is True


def test_sequence():
    ts = []
    for x in [0.98, 0.65, 0.97]:
        t = Turn([], 0, 1.0, 0.0, "asr")
        t.evidence = {"A": x, "B": 1 - x}
        ts.append(t)
    decode(ts, None, Config())
    assert [t.label for t in ts] == ["A", "B", "A"]


def test_ring():
    r = Ring(7)
    r.append(np.arange(4))
    r.append(np.arange(4, 9))
    assert r.read(0, 2) is None
    np.testing.assert_array_equal(r.read(2, 9), np.arange(2, 9))


def test_one_word_round_change_missed_and_false_alarm():
    s = Session(encode)
    reg(s)
    for i, (person, chg) in enumerate([(1, False), (2, False), (2, True)]):
        media(s, 1500, person)
        s.submit(i, [Word("a", i * 1500, (i + 1) * 1500, chg)])
    assert [e["segments"][0]["speaker"] for e in s.finish()] == ["A", "B", "B"]


def test_compare_gray_zone():
    ref = np.eye(256, dtype="f")[0]
    other = ref * 0.52 + np.eye(256, dtype="f")[1] * np.sqrt(1 - 0.52**2)

    def infer(x):
        return ref if x[0] < 0.015 else other

    for flag, expected in [(True, "A"), (False, "UNKNOWN"), (None, "UNKNOWN")]:
        calls = []

        def compare(a, b, flag=flag, calls=calls):
            calls.append((len(a), len(b)))
            return flag

        s = Session(infer, compare)
        s.bank.enroll("A", np.full(16000, 0.01))
        media(s, 1500, 2)
        e = s.submit(0, [Word("word", 0, 1500)])
        assert seg(e, 0)[0]["speaker"] == expected
        s.refresh()
        assert len(calls) == 1


def test_no_score_tie_registration():
    s = Session(encode)
    for who in ["A", "B"]:
        s.bank.enroll(who, np.full(16000, 0.01))
    media(s, 1500)
    assert seg(s.submit(1, [Word("tie", 0, 1500)]), 1)[0]["speaker"] == "UNKNOWN"


def test_pending_until_2s_frozen():
    s = Session(encode)
    for i in range(5):
        media(s, 1000)
        s.submit(i, [Word("a", 1000 * i, 1000 * (i + 1))])
    assert seg(s._pop(), 0)[0]["speaker"] == "G0001"
    assert not s.bank.profiles and len(s.reserved) == 1
    s._pop()
    assert not s.bank.profiles
    s._pop()
    assert "G0001" in s.bank.profiles and not s.reserved


def test_e2e(tmp_path):
    import json

    from examples.demo import run
    from streamid.evaluate import evaluate

    events = run(tmp_path)
    reference = json.loads((tmp_path / "reference.json").read_text())
    report = evaluate(reference, events)
    assert report["correct"] == 9 and report["predicted_speakers"] == 2
    assert [e["segments"][0]["speaker"] for e in events if e["round_id"] == 6] == [
        "UNKNOWN",
        "~8.0",
        "G0002",
    ]


def test_very_long_wait():
    s = Session(encode)
    reg(s)
    media(s, 1500)
    s.submit(0, [Word("a", 0, 1500)])
    for i in range(1, 5):
        media(s, 60000)
        s.submit(i, [])
    assert seg(s.finish(), 0)[0]["speaker"] == "A"


def test_repair_historical_montage():
    from streamid.purify import Clip, purify

    s = Session(encode)
    reg(s)
    wave = np.repeat([0.01, 0.02, 0.01], 32000)
    p = np.zeros((600, 8))
    p[:, 0] = 0.96
    clip = Clip(0, wave, p, (2000, 4000))
    report = purify(s.bank, "A", [clip])
    assert len(report["rejected"]) == 1 and len(report["retained"]) == 2
    assert not report["applied"] and not s.bank.profiles["A"].samples
    assert purify(s.bank, "A", [clip], apply=True)["applied"]
    assert len(s.bank.profiles["A"].samples) == 2
    s.bank.rollback("A")
    assert not s.bank.profiles["A"].samples


def test_live_and_late_asr():
    from examples.demo import Trace
    from streamid import Meeting

    p = np.zeros((300, 8))
    p[:, 0] = 0.96
    m = Meeting(Trace(p), encode)
    m.audio(0, np.full(48000, 0.01))
    m.end_audio()
    m.asr(1, [Word("a", 0, 3000)])
    assert seg(m.finish(), 1)[0]["speaker"] == "G0001"
    with pytest.raises(RuntimeError):
        m.audio(48000, [])


def test_config_and_audit_json():
    import json
    from pathlib import Path

    c = Config.load(Path(__file__).parents[1] / "speaker_rec.yaml")
    assert c == Config()
    rows = []
    s = Session(encode, config=c, audit=lambda row: rows.append(json.dumps(row)))
    reg(s)
    media(s, 2500)
    s.submit(1, [Word("x", 0, 2500)])
    s.finish()
    assert json.loads(rows[-1])["scores"][0]["good"]


def test_nine_global_ids_can_reuse_local_slot():
    s = Session(encode)
    events = []
    for i in range(9):
        media(s, 3000, i + 1, i % 3)
        events += s.submit(i, [Word("talk", i * 3000, i * 3000 + 3000, i > 0)])
    events += s.finish()
    ids = {e["segments"][0]["speaker"] for e in events if e["final"]}
    assert "UNKNOWN" not in ids and len(ids) == 9
