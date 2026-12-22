import json
import numpy as np
import pytest

from streamid import Config, Session, Word
from streamid.bank import Bank
from streamid.decision_trace import replay_decisions
from streamid.windows import integrate


def encode(x):
    return np.bincount(np.rint(x * 100).astype(int), minlength=256).astype("f")


def activity(n, slot=0, k=4):
    p = np.zeros((n, k), "f")
    p[:, slot] = 0.98
    return p


def add(s, n=200, person=1, slot=0):
    s.push_audio(np.full(n * 160, person / 100))
    s.push_activity(activity(n, slot, s.c.slots))


def ref(s):
    for i, k in enumerate("AB", 1):
        s.bank.enroll(k, np.full(16000, i / 100))


def test_stable_watermark_wait_recovery_and_no_sixth_round():
    rows = []
    s = Session(
        encode, config=Config(slots=4, short_context_ms=1000), audit=rows.append
    )
    ref(s)
    s.push_audio(np.full(16000, 0.02))
    s.push_activity(activity(100, 1), stable_until_ms=250)
    r = s.submit(1, [Word("换人", 0, 900, True)])[0]["segments"][0]
    assert (r["speaker"], r["decision_state"]) == ("UNKNOWN", "pending")
    assert rows[-1]["frame_coverage"] == pytest.approx(250 / 900)
    assert s.stats["primary"] == 0
    with pytest.raises(ValueError):
        s.push_activity(activity(0), stable_until_ms=249)
    with pytest.raises(ValueError):
        s.push_activity(activity(0))
    s.push_activity(activity(0), stable_until_ms=900)
    assert s.refresh()[0]["segments"][0]["speaker"] == "B"
    assert not s.submit(2, [])
    assert len(s.queue) == 1


def test_lag_no_inherit_or_implicit_eos():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    s.push_audio(np.full(32000, 0.01))
    s.push_activity(activity(200), stable_until_ms=1000)
    s.submit(0, [Word("先说", 0, 1000)])
    s._pop()
    assert (
        s.submit(1, [Word("抢话", 1000, 2000, True)])[0]["segments"][0]["speaker"]
        == "UNKNOWN"
    )
    assert s.finish()[-1]["segments"][0]["speaker"] == "UNKNOWN"


def test_right_context_and_both_probes():
    rows = []
    s = Session(
        encode, config=Config(slots=4, switch_context_ms=800), audit=rows.append
    )
    ref(s)
    add(s, 120)
    r = s.submit(1, [Word("a", 200, 1200, True)])
    assert r[0]["segments"][0]["decision_state"] == "pending"
    add(s, 79)
    assert not s.refresh()
    add(s, 1)
    assert s.refresh()[0]["segments"][0]["speaker"] == "A"
    assert set(rows[-1]["windows"]) == {
        "full",
        "left",
        "right",
        "trim",
        "core",
        "earlier",
        "later",
    }


def test_seal_releases_internal_delay():
    s = Session(encode, config=Config(right_context_ms=320))
    ref(s)
    add(s)
    assert s.submit(0, [Word("尾句", 0, 2000)])[0]["segments"][0]["status"] == "missing"
    assert s.finish()[0]["segments"][0]["speaker"] == "A"


def test_zero_extra_calls_including_promotion_and_rebuild():
    calls = []

    def counted(x):
        calls.append(len(x))
        return encode(x)

    s = Session(counted, config=Config(slots=4))
    add(s, 300)
    s.submit(1, [Word("first", 0, 3000)])
    assert s._pop()[0]["segments"][0]["speaker"] == "G0001"
    assert len(calls) == 1 and s.bank.profiles["G0001"].tentative
    assert not s.bank.slots and s.bank.maintenance_job() is None
    add(s, 600)
    s.submit(2, [Word("again", 6000, 9000)])
    for _ in range(30):
        s.refresh()
    s._pop()
    assert len(calls) == s.stats["primary"] == 2 and not s.stats["extra"]
    job = s.bank.maintenance_job()
    assert job and not job.tentative
    scales = Bank.compute_scales(job, encode, s.c)
    assert s.bank.publish_scales(job, scales)
    assert not s.bank.publish_scales(job, scales)
    assert s.bank.maintenance_job() is None


def test_backpressure_blocks_new_ids_and_recovers():
    s = Session(encode, config=Config(slots=4, max_backlog_ms=100))
    s.push_audio(np.full(48000, 0.01))
    s.push_activity(activity(250))
    r = s.submit(0, [Word("a", 0, 2500)])
    assert r[0]["segments"][0]["decision_state"] == "pending"
    assert s.stats["primary"] == 0
    s.push_activity(activity(50))
    assert s.refresh()[0]["segments"][0]["speaker"].startswith("~")
    s.set_pressure(True)
    assert s._pop()[0]["segments"][0]["speaker"] == "UNKNOWN"
    assert not s.bank.profiles and not s.bank.pending and not s.births
    s.set_pressure(False)
    add(s, 300)
    s.submit(1, [Word("b", 3000, 6000)])
    assert s._pop()[0]["segments"][0]["speaker"] == "G0001"


def test_rate_guard():
    s = Session(encode, config=Config(slots=4, new_ids_per_minute=1))
    for i in range(2):
        add(s, 300, i + 1, i)
        s.submit(i, [Word("new", 3000 * i, 3000 * i + 3000, True)])
        result = s._pop()
    assert result[0]["segments"][0]["speaker"] == "UNKNOWN"
    assert len(s.bank.profiles) == 1 and s.stats["rate_limited"] == 1


def test_window_no_leakage():
    p = activity(100)
    p[10:90] = activity(80, 1)
    w = integrate([Word("字", 5, 100), Word("词", 900, 995)], p, 0)
    assert all(v[0] > 0.97 and v[1] == 0 for v in w.values())
    assert list(integrate([Word("嗯", 0, 240)], p, 0)) == ["full"]


def test_soft_winner_beats_duration():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    p = activity(200, 1)
    p[:108] = 0
    p[:108, :2] = [0.56, 0.34]
    s.push_audio(np.full(32000, 0.02))
    s.push_activity(p)
    assert s.submit(0, [Word("near", 0, 2000)])[0]["segments"][0]["speaker"] == "B"


def test_local_move_and_trace_replay():
    trace = []
    audit = []
    s = Session(encode, config=Config(slots=4), trace=trace.append, audit=audit.append)
    ref(s)
    add(s, 150)
    s.submit(1, [Word("A", 0, 1500)])
    s.push_audio(np.full(3840, 0.02))
    s.push_activity(np.vstack([activity(12), activity(12, 1)]))
    assert (
        s.submit(2, [Word("嗯", 1500, 1740, True)])[0]["segments"][0]["speaker"]
        == "UNKNOWN"
    )
    add(s, 150, 2, 1)
    e = s.submit(3, [Word("B", 1740, 3240)])
    assert next(r for r in e if r["round_id"] == 2)["segments"][0]["speaker"] == "B"
    assert next(r for r in reversed(audit) if r["round_id"] == 2)["boundary_ids"] == {
        1: "B"
    }
    s.finish()
    batches = list(replay_decisions(json.loads(json.dumps(trace))))
    without = list(replay_decisions(trace, no_boundary=True))
    assert any(
        r["round_id"] == 2 and r["actual"] == "UNKNOWN" and r["expected"] == "B"
        for b in without
        for r in b
    )
    assert batches and all(r["actual"] == r["expected"] for b in batches for r in b)
    assert sum(r["kind"] == "freeze" for r in trace) == 3
    assert s.stats["primary"] == 2 and s.stats["extra"] == 0


def test_no_false_short_speaker_in_silence():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    add(s, 150)
    s.submit(1, [Word("A", 0, 1500)])
    s.push_audio(np.zeros(3840))
    s.push_activity(np.zeros((24, 4)))
    s.submit(2, [Word("noise", 1500, 1740)])
    add(s, 150, 2, 1)
    s.submit(3, [Word("B", 1740, 3240)])
    assert s.finish()[1]["segments"][0]["speaker"] == "UNKNOWN"


def test_asr_two_switches_do_not_collapse():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    add(s, 150)
    s.submit(0, [Word("A", 0, 1500)])
    add(s, 24, 2, 1)
    s.submit(1, [Word("嗯", 1500, 1740, True)])
    add(s, 150, 1, 0)
    s.submit(2, [Word("A", 1740, 3240, True)])
    assert s.finish()[1]["segments"][0]["speaker"] == "UNKNOWN"


def test_late_sixth_round_cannot_revise_oldest():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    s.push_audio(np.full(96000, 0.01))
    s.push_activity(activity(600), stable_until_ms=100)
    for i in range(6):
        e = s.submit(i, [Word("a", 1000 * i, 1000 * i + 1000)])
    assert e[0]["final"] and e[0]["round_id"] == 0
    assert e[0]["segments"][0]["speaker"] == "UNKNOWN"
    assert not s.stats["primary"]
    updates = s.advance_watermark(6000)
    assert [e["round_id"] for e in updates] == list(range(1, 6))
    assert all(e["segments"][0]["speaker"] == "A" for e in updates)


def test_stale_background_result_rejected():
    s = Session(encode, config=Config(slots=4))
    ref(s)
    add(s, 200)
    s.submit(0, [Word("a", 0, 2000)])
    s._pop()
    first = s.bank.maintenance_job()
    add(s, 600)
    s.submit(1, [Word("a", 6000, 8000)])
    s._pop()
    latest = s.bank.maintenance_job()
    assert first is not latest
    assert not s.bank.publish_scales(first, Bank.compute_scales(first, encode, s.c))
    assert s.bank.publish_scales(latest, Bank.compute_scales(latest, encode, s.c))


def test_default_budget_wait_does_not_allow_more_extras():
    s = Session(encode, config=Config(slots=4, extra_embeddings=1))
    ref(s)
    add(s, 300)
    s.submit(1, [Word("a", 0, 3000)])
    for i in range(2, 32):
        s.submit(i, [])
    assert s.stats["extra"] == 0 and s.stats["primary"] == 1
