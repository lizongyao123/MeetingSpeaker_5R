import json

import numpy as np
import pytest

from experiments.win22_rows import run
from experiments.win22_smoke import build_reviewer, fixture
from experiments.win23 import main
from experiments.win23_metrics import validate, measure, report
from streamid.fusion import Evidence, State, decide, independent_cosines
from streamid.rolling import Row, RollingReview, WindowConfig


def profile(**kwargs):
    return WindowConfig.load("rolling_win23.yaml", **kwargs)


@pytest.mark.parametrize(
    "policy,expected",
    [("max", "A"), ("latest", "B"), ("vote", "B"), ("agree", "B"), ("voice", "A")],
)
def test_peak_lock_and_voice_veto(policy, expected):
    state = State("A")
    for t, name, gap in [
        (60, "A", 0.95),
        (75, "B", 0.72),
        (90, "B", 0.75),
        (105, "B", 0.82),
    ]:
        state, reason = decide(
            profile(policy=policy),
            "A",
            state,
            Evidence(t * 1000, name, 0.95, gap, 0.75, 0.4),
        )
    assert state.speaker == expected and len(state.history) <= 3
    if policy == "voice":
        assert reason == "voice_veto"


def test_no_double_vote_or_stale_history():
    cfg = profile(policy="vote")
    state = State("A")
    for t in [60, 61, 120]:
        state, why = decide(cfg, "A", state, Evidence(t * 1000, "B", 0.95, 0.8))
        assert state.speaker == "A"
    state, why = decide(cfg, "A", state, Evidence(135000, "B", 0.9, 0.5))
    assert why == "update" and state.speaker == "B"


def test_no_self_or_future_voiceprint():
    x, y = np.eye(256)[:2]
    refs = [
        ("A", 0, 200, 200, x),
        ("A", 100, 210, 210, x),
        ("A", 300, 600, 600, x),
        ("A", 700, 750, 1200, x),
        ("B", 0, 200, 200, y),
        ("B", 210, 300, 400, y),
    ]
    assert independent_cosines(x, (400, 650), refs, "A", "B", 800) == (None, 0.0)
    refs.append(("A", 750, 800, 800, x))
    assert independent_cosines(x, (400, 650), refs, "A", "B", 800) == (1.0, 0.0)


def test_auto_selects_only_from_available_rows_and_holds():
    c = profile(
        window_s=20,
        short_window_s=8,
        hop_s=2,
        warmup_s=8,
        long_hold_s=4,
        right_context_s=1,
    )
    used = []
    r = RollingReview(
        c, lambda w: used.append((w.end_ms, w.start_ms)) or [], lambda e: None
    )
    for i in range(18):
        r.push_audio(np.zeros(16000), i * 16000)
        r.add(Row(i, 0, 1, i * 1000, i * 1000 + 999, str(i) if i < 4 else "0A"))
        r.tick()
    assert used == [
        (8000, 0),
        (10000, 0),
        (12000, 0),
        (14000, 6000),
        (16000, 8000),
        (18000, 10000),
    ]
    assert len(r.audio.data) == 20 * 16000 + 160


def test_overlap_passthrough_retains_denominator(tmp_path):
    wav, rows, ref = fixture(tmp_path)
    rows[1]["start_ms"] = 1500
    rows[1]["speaker"] = "1"
    truth = {(int(k), 0, 1): v for k, v in ref.items()}
    with pytest.raises(ValueError, match="non-overlapping"):
        run(wav, rows, WindowConfig(), build_reviewer(None))
    events, log = run(wav, rows, profile(), build_reviewer(None))
    baseline, cfg = validate(events, log)
    counts, edits = measure(baseline, log, truth, "max", 0, cfg)
    assert counts["units"] == 150 and counts["excluded"] == 1
    assert counts["fix"] == 3 and counts["tail_ok"] == 149
    assert all(k[0] != 3 for _, _, k, _ in edits)
    assert counts["n_5s"] < 150 and counts["n_120s"] < counts["n_5s"]
    assert report(counts)["duration_delta_pp"] > 0
    assert sum(w.get("proposed", 0) for w in log) > len(edits)
    log[1]["evidence"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        validate(events, log)


def test_fixed_hop_trace_replay_and_sweep(tmp_path, monkeypatch):
    def cli(*args):
        monkeypatch.setattr("sys.argv", ["win23", *map(str, args)])
        main()

    a, b = tmp_path / "first", tmp_path / "again"
    cli("--demo", "--out", a)
    cli("--from-traces", a, "--out", b)
    assert (a / "summary.json").read_bytes() == (b / "summary.json").read_bytes()
    s = json.loads((a / "summary.json").read_text())
    assert len(s) == 60
    for size, ms in [(60, 960000), (120, 1770000), (300, 2760000)]:
        arm = s[f"w{size}.max.0.2"]
        assert arm["scheduled"] == arm["windows"] == 16
        assert arm["input_ms"] == ms
        assert arm["rolling_ok"] == 149 and arm["tail_ok"] == 150
    assert s["wauto.vote.0"]["voice_pairs"] == 0
    with pytest.raises(SystemExit):
        cli("--from-traces", a, "--hop-s", 30, "--out", tmp_path / "bad")


def test_batch_plugin_uses_fixed_reference_after_capture(tmp_path, monkeypatch):
    wav, rows, ref = fixture(tmp_path)
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "".join(
            json.dumps(
                dict(
                    id=i,
                    wav=wav.name,
                    rows="rows.jsonl",
                    reference="ref.json",
                    groups=["ge4"] if i == "A" else [],
                )
            )
            + "\n"
            for i in ["A", "B"]
        )
    )
    dest = tmp_path / "results"
    monkeypatch.setattr(
        "sys.argv",
        [
            "win23",
            "--manifest",
            str(manifest),
            "--plugin",
            "experiments.win22_smoke",
            "--windows",
            "120",
            "--policies",
            "max",
            "--margins",
            "0.2",
            "--out",
            str(dest),
        ],
    )
    main()
    totals = json.loads((dest / "summary.json").read_text())["w120.max.0.2"]
    assert totals["units"] == 300 and totals["net"] == 6
    assert (
        json.loads((dest / "summary.json").read_text())["ge4/w120.max.0.2"]["units"]
        == 150
    )
    assert totals["meetings"] == 2 and totals["input_ms"] == 3540000


def test_low_margin_candidate_can_be_replayed(tmp_path):
    from streamid.rolling import Proposal

    wav, rows, ref = fixture(tmp_path)

    def reviewer(job):
        return [
            Proposal(r.key, ref[str(r.round_id)], 0.9, 0.1)
            for r in job.rows
            if r.round_id == 19 and job.eligible(r)
        ]

    events, log = run(wav, rows, profile(), reviewer)
    assert log[1]["evidence"][0]["reason"] == "margin"
    assert not log[1]["updates"]
    baseline, cfg = validate(events, log)
    _, edits = measure(baseline, log, None, "max", 0, cfg)
    assert edits == [(60000, False, (19, 0, 1), "2")]


def test_build_paired_manifest(tmp_path):
    from experiments.win23_manifest import build

    root = tmp_path / "dataset"
    path = tmp_path / "manifest.jsonl"
    for dirname, ext in [("aud", "wav"), ("rows", "jsonl"), ("ref", "json")]:
        (root / dirname).mkdir(parents=True)
        (root / dirname / ("M1." + ext)).touch()
    assert build(root, path, {"subset": ["M1"]}) == 1
    item = json.loads(path.read_text())
    assert item["groups"] == ["subset"]
    assert (tmp_path / item["rows"]).is_file()
    with pytest.raises(FileExistsError):
        build(root, path, {})
    (root / "ref" / "M1.json").unlink()
    with pytest.raises(FileNotFoundError):
        build(root, tmp_path / "missing.jsonl", {})
