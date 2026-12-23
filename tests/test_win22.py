import json
import wave
from concurrent.futures import Future

import numpy as np
import pytest

from examples.demo import encoder
from experiments.win22_score import score
from streamid import Session, Meeting
from streamid.replay import replay
from streamid.rolling import FrameReviewer, Proposal, RollingReview, Row, WindowConfig


def feed(review, seconds, *, pressure=False):
    for _ in range(seconds):
        start = review.audio.end
        review.push_audio(np.zeros(16000, "f"), start)
        i = start // 16000
        review.add(Row(i, 0, 1, 1000 * i, 1000 * i + 1000, "A"))
        review.tick(overloaded=pressure)


@pytest.mark.parametrize(
    "overrides",
    [
        {"window_s": 0},
        {"hop_s": 0},
        {"window_s": 30},
        {"hop_s": 56},
        {"warmup_s": True},
        {"right_context_s": -1},
        {"budget_s": float("nan")},
        {"min_confidence": 1.001},
    ],
)
def test_invalid(overrides):
    with pytest.raises(ValueError):
        WindowConfig(**overrides)


@pytest.mark.parametrize("size", [60, 120, 300])
def test_window_bounds_and_tail(size):
    config = WindowConfig.load("rolling_win22.yaml", window_s=size)
    observed = []

    def review(job):
        assert not job.audio.flags.writeable
        assert len(job.audio) == (job.end_ms - job.start_ms) * 16
        assert job.rows[0].start_ms == job.start_ms
        assert job.rows[-1].end_ms == job.end_ms
        observed.append((job.start_ms, job.end_ms, job.cutoff_ms, job.tail))
        return []

    r = RollingReview(config, review, lambda x: None)
    feed(r, 333)
    r.finish()
    r.finish()
    assert observed[0] == (0, 60000, 55000, False)
    assert observed[-2] == (330000 - size * 1000, 330000, 325000, False)
    assert observed[-1] == (333000 - size * 1000, 333000, 333000, True)
    assert len(observed) == 20
    assert not r.rows and not r.audio.data.any()


def test_permuted_tracks_repair_only_wrong_row_and_veto_overlap():
    log = []

    def infer(x):
        p = np.zeros((len(x) // 160, 4))
        for i, s in enumerate(x[::16000].astype(int)):
            p[i * 100 : (i + 1) * 100, s] = 0.96
        return p

    c = WindowConfig(window_s=12, warmup_s=12, hop_s=6, right_context_s=1)
    r = RollingReview(c, FrameReviewer(infer), log.append)
    for i in range(18):
        slot = 3 if i % 2 == 0 else 1
        r.push_audio(np.full(16000, slot / 4, "f"), i * 16000)
        label = "B" if i % 2 or i == 4 else "A"
        r.add(
            Row(
                i,
                0,
                1,
                i * 1000,
                i * 1000 + 1000,
                label,
                "overlap" if i == 6 else "assigned",
            )
        )
        if i == 11:
            r.reviewer = FrameReviewer(lambda x: infer(x * 4))
        if i == 17:
            r.reviewer = FrameReviewer(lambda x: infer(x * 4)[:, ::-1])
        r.tick()
    assert [(u["round_id"], u["target"]) for u in log[0]["updates"]] == [(4, "A")]
    assert log[1]["updates"] == [] and log[1]["proposed"] == 10


def test_invalid_batch_preserves_ledger():
    log = []
    r = RollingReview(
        WindowConfig(),
        lambda j: [
            Proposal(j.rows[0].key, "A", 1, 1),
            Proposal(j.rows[-1].key, "A", 1, 1),
        ],
        log.append,
    )
    with pytest.raises(ValueError, match="invalid proposal"):
        feed(r, 60)
    assert not r.best and not log


class Deferred:
    def __init__(self):
        self.calls = []

    def submit(self, fn, reviewer, job):
        f = Future()
        f.set_running_or_notify_cancel()
        self.calls.append((job, f))
        return f


def test_budget_pressure_no_backlog_and_no_late_edits(monkeypatch):
    t = [0]
    monkeypatch.setattr("streamid.rolling.monotonic", lambda: t[0])
    pool = Deferred()
    log = []
    r = RollingReview(WindowConfig(), None, log.append, executor=pool)
    feed(r, 60, pressure=True)
    feed(r, 30)
    assert len(pool.calls) == 1
    job, future = pool.calls[0]
    assert job.start_ms == 15000
    t[0] = 9
    future.set_result([])
    r.tick()
    feed(r, 15)
    assert len(pool.calls) == 2
    r.finish()
    pool.calls[1][1].set_result([])
    assert [x["reason"] for x in log] == ["pressure", "busy", "timeout", "eos"]


def test_live_worker_failure_and_success():
    pool = Deferred()
    log = []
    r = RollingReview(WindowConfig(), None, log.append, executor=pool)
    feed(r, 60)
    pool.calls[0][1].set_exception(RuntimeError("OOM"))
    feed(r, 15)
    pool.calls[1][1].set_result([])
    r.tick()
    assert log[0]["reason"] == "worker_error"
    assert log[1]["kind"] == "review"
    with pytest.raises(ValueError, match="background executor"):
        Meeting(None, encoder, rolling=RollingReview(WindowConfig(), None, log.append))


def test_five_minute_causal_replay_preserves_baseline(tmp_path):
    wav = tmp_path / "audio.wav"
    asr = tmp_path / "asr.jsonl"
    with wave.open(str(wav), "wb") as w, asr.open("w") as f:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        for i in range(150):
            w.writeframes(np.full(32000, 328 * (1 + i % 2), "<i2").tobytes())
            print(
                json.dumps(
                    dict(
                        round_id=i,
                        arrival_ms=(i + 1) * 2000 + 73,
                        words=[
                            dict(
                                text="a",
                                start_ms=i * 2000,
                                end_ms=(i + 1) * 2000,
                                change=True,
                            )
                        ],
                    )
                ),
                file=f,
            )

    class Stream:
        samples = 0

        def push(self, x, last=False):
            start = self.samples // 160
            self.samples += len(x)
            frames = np.arange(start, self.samples // 160)
            return np.eye(8, dtype="f")[frames // 200 % 2]

    def run(r):
        return list(replay(wav, asr, Stream(), Session(encoder), rolling=r))

    events = run(None)
    log = [dict(kind="configuration", profile={})]

    def review(job):
        assert all(row.end_ms <= job.end_ms for row in job.rows)
        if not job.tail:
            assert job.rows[-1].end_ms <= job.end_ms - 10000
        return []

    actual = run(RollingReview(WindowConfig(), review, log.append))
    assert actual == events
    log.append(dict(kind="done", end_ms=300000))
    assert [r["end_ms"] for r in log[1:-1]] == list(range(60000, 300001, 15000))
    report, rows = score(events, log)
    assert report["windows"] == 16 and len(rows) == 150
    assert report["rolling_only"]["changed"] == 0


def test_paired_score_does_not_credit_tail_or_count_multiple_revisions():
    row = dict(round_id=1, first=0, stop=1, start_ms=0, end_ms=1000, speaker="A")
    events = [dict(final=True, round_id=1, segments=[row])]

    def window(end, old, new):
        return dict(
            kind="review",
            start_ms=0,
            end_ms=end,
            cutoff_ms=end,
            tail=end == 60000,
            elapsed_s=0.01,
            updates=[dict(**row, previous=old, target=new)],
        )

    log = [
        dict(kind="configuration", profile={}),
        window(20000, "A", "C"),
        window(40000, "C", "B"),
        window(60000, "B", "A"),
        dict(kind="done", end_ms=60000),
    ]
    ref = [dict(row, speaker="B")]
    report, _ = score(events, log, ref)
    assert report["rolling_only"]["net"] == 1 and report["edit_events"] == 2
    assert report["with_tail"]["net"] == 0
    with pytest.raises(ValueError):
        score(events, log, ref * 2)
    with pytest.raises(ValueError):
        score(events, log[:-1], ref)


def test_fixed_rows_cli_and_explicit_gt(tmp_path, monkeypatch):
    from experiments.win22_rows import main
    from experiments.win22_smoke import fixture

    wav, rows, truth = fixture(tmp_path)
    src = tmp_path / "rows.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps(truth))
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "win22_rows",
            str(wav),
            str(src),
            "--plugin",
            "experiments.win22_smoke",
            "--window-s",
            "60",
            "--reference",
            str(gt),
            "--output",
            str(output),
        ],
    )
    main()
    result = json.loads(output.read_text())
    assert result["report"]["rolling_only"]["net"] == 3
    assert result["report"]["with_tail"]["net"] == 4
    assert result["log"][1]["end_ms"] == 60000
    assert result["log"][2]["start_ms"] == 15000
    assert result["minutes"][-1]["rolling"] != result["minutes"][-1]["with_tail"]


def test_live_review_never_changes_stream():
    pool = Deferred()
    logs = []
    review = RollingReview(WindowConfig(), None, logs.append, executor=pool)

    class Frames:
        def push(self, x, last=False):
            probs = np.zeros((len(x) // 160, 8), "f")
            probs[:, 0] = 0.95
            return probs

    live = Meeting(Frames(), encoder, rolling=review)
    baseline = Meeting(Frames(), encoder)
    for i in range(31):
        x = np.full(32000, 0.01, "f")
        assert live.audio(i * 32000, x) == baseline.audio(i * 32000, x)
        words = [dict(text="x", start_ms=i * 2000, end_ms=(i + 1) * 2000)]
        assert live.asr(i, words) == baseline.asr(i, words)
        if i == 29:
            job, future = pool.calls[0]
            assert job.rows[-1].round_id == 23
            future.set_result([])
    assert live.finish() == baseline.finish()
    assert len(logs) == 1 and logs[0]["kind"] == "review"
