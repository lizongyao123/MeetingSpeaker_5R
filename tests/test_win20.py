import json

import numpy as np
import pytest
from streamid.state_replay import Recorder, replay, evaluate
from streamid import Session, Config, Word


def run_boundary(sim, *, weak=True, check=None, right=1, wrapper=None):
    a, b, z = np.eye(256)[:3]

    def enc(x):
        return [None, a, b, sim * a + np.sqrt(1 - sim**2) * z][round(float(x[0]) * 100)]

    rows = []
    s = Session(
        enc,
        config=Config(slots=4, weak_recall=weak),
        audit=rows.append,
        compare=(lambda x, y: check) if check is not None else None,
    )
    for i, k in enumerate("AB", 1):
        s.bank.enroll(k, np.full(16000, i / 100))
    if wrapper:
        s = wrapper(s)
    length = 800 if check is None else 1000
    for i, (start, dur, slot, pid) in enumerate(
        [(0, 1500, 0, 1), (1500, length, 1, 3), (1500 + length, 1500, right, 2)]
    ):
        s.push_audio(np.full(dur * 16, pid / 100))
        p = np.zeros((dur // 10, 4))
        p[:, slot] = 0.98
        s.push_activity(p)
        s.submit(i, [Word("机密语音", start, start + dur, i == 1)])
    s.finish()
    return [r for r in rows if r["round_id"] == 1][-1]


@pytest.mark.parametrize("sim", [0.36, 0.50, 0.59])
def test_weak_only(sim):
    old = run_boundary(sim, weak=False)
    assert old["speaker"] == "UNKNOWN"
    new = run_boundary(sim)
    assert new["speaker"] == "B" and new["read_only"]
    assert new["weak_recall"] and new["vp_state"] == "weak"
    assert new["calls"] == old["calls"]


def test_no_bypass_of_conflicts_or_bad_neighbour():
    assert run_boundary(0.34)["speaker"] == "B"
    for record in [
        run_boundary(0.5, check=False),
        run_boundary(0.5, right=2),
        run_boundary(0.61),
    ]:
        assert not record["boundary_ids"] and not record["weak_recall"]


def capture(**kw):
    log = []
    run_boundary(**kw, wrapper=lambda s: Recorder(s, log.append))
    raw = json.dumps(log)
    assert "机密语音" not in raw
    return json.loads(raw)


def test_l2():
    data = capture(sim=0.5)
    report = replay(data)
    assert report["changes"] == [] and report["stats"]["weak_added"] == 1
    assert replay(data, weak_recall=False)["changes"] == [
        dict(round_id=1, first=0, stop=1, old="B", new="UNKNOWN")
    ]
    assert (
        replay(capture(sim=0.5, weak=False), weak_recall=True)["changes"][0]["new"]
        == "B"
    )
    refs = [dict(round_id=i, first=0, stop=1, speaker=n) for i, n in enumerate("ABB")]
    assert evaluate(report["rows"], refs)["correct"] == 3
    with pytest.raises(ValueError):
        evaluate(report["rows"], refs[:-1])


def test_incomplete_journal():
    data = capture(sim=0.5, check=False)
    assert replay(data)["rows"][1]["speaker"] == "UNKNOWN"
    with pytest.raises(ValueError, match="truncated"):
        replay(data[:-1])
    with pytest.raises(ValueError, match="sequence"):
        replay(data[:2] + data[3:])
    edited = next(r for r in data if r.get("checks"))
    edited["checks"] = {}
    with pytest.raises(ValueError, match="missing comparison"):
        replay(data)


def test_causal_missing_vector():
    data = capture(sim=0.5)
    step = next(r for r in data if r.get("vectors"))
    data[-1]["vectors"].update(step["vectors"])
    step["vectors"] = {}
    with pytest.raises(ValueError, match="missing embedding"):
        replay(data)


def test_dynamic_replay():
    log = []
    engine = Session(
        lambda x: np.eye(256)[int(x[0] * 100 + 0.5)], config=Config(slots=4)
    )
    s = Recorder(engine, log.append)
    for i in range(20):
        p = np.zeros((200, 4))
        p[:, i % 2] = 0.96
        s.push_audio(np.full(32000, 0.01 * (1 + i % 2)))
        s.push_activity(p, stable_until_ms=i * 2000 + 1800)
        s.submit(2 * i, [Word("test", i * 2000, i * 2000 + 2000, True)])
        s.advance_watermark(i * 2000 + 2000)
        s.submit(2 * i + 1, [])
        if i == 10:
            s.reset_slots()
        if i in (12, 13):
            s.set_pressure(i == 12)
    s.seal_activity()
    s.finish()
    report = replay(json.loads(json.dumps(log)))
    assert len(report["rows"]) == 20 and report["calls"]["extra"] == 0
    assert report["rows"][0]["speaker"] == "G0001"


def test_cli_roundtrip(tmp_path, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace
    from streamid import replay as media
    from streamid import state_replay as l2
    import wave

    class Diar:
        def push(self, x, last=False):
            frames = np.zeros((len(x) // 160, 4))
            frames[:, 0] = 0.98
            return frames

    src = tmp_path / "test.wav"
    with wave.open(str(src), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(np.full(32000, 128, "<i2").tobytes())
    asr = tmp_path / "asr.jsonl"
    asr.write_text(
        json.dumps(
            dict(
                round_id=0,
                arrival_ms=2000,
                words=[dict(text="test", start_ms=0, end_ms=2000)],
            )
        )
        + "\n"
    )
    journal = tmp_path / "test.jsonl"
    minutes = tmp_path / "minutes.json"
    monkeypatch.setitem(
        sys.modules,
        "test_backend",
        SimpleNamespace(
            build=lambda args: dict(
                diarizer=Diar(),
                encode=lambda x: np.eye(256)[0],
                enroll={"A": np.ones(16000)},
            )
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            str(src),
            str(asr),
            "--plugin",
            "test_backend",
            "--config",
            "speaker_rec_win20_4slot.yaml",
            "--state",
            str(journal),
        ],
    )
    media.main()
    capsys.readouterr()
    assert journal.stat().st_mode & 0o077 == 0
    ref = tmp_path / "ref.json"
    ref.write_text('[{"round_id":0,"first":0,"stop":1,"speaker":"A"}]')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "l2",
            str(journal),
            "--reference",
            str(ref),
            "--weak-recall",
            "off",
            "--minutes",
            str(minutes),
        ],
    )
    l2.main()
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["gallery"] == result["metrics"]["top1"] == 1
    assert result["online_delta"]["net"] == result["minutes_delta"]["net"] == 0
    assert json.loads(minutes.read_text())[0]["speaker"] == "A"
