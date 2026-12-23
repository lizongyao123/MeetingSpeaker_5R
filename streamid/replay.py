"""Replay original PCM and ASR arrivals causally, or integrate Session into your own actor."""

import argparse
import importlib
import json
import wave
from contextlib import nullcontext

import numpy as np

from . import Config, Nemotron, ResNet34LM, Session


def read_events(path):
    last = 0
    with open(path, encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            at = record["arrival_ms"]
            if (
                not isinstance(at, int)
                or at < last
                or at < max((w["end_ms"] for w in record["words"]), default=0)
            ):
                raise ValueError("arrival must follow previous arrival and word ends")
            last = at
            yield record


def replay(audio, asr, diarizer, session, *, rolling=None):
    def observe(events):
        if rolling is not None:
            rolling.observe(events)
        return events

    with wave.open(str(audio), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError("WAV must be 16kHz mono PCM16")
        events = iter(read_events(asr))
        ev = next(events, None)
        start = 0
        while start < w.getnframes():
            n = min(3200, w.getnframes() - start)
            if ev:
                n = min(n, ev["arrival_ms"] * 16 - start)
            if n:
                x = np.frombuffer(w.readframes(n), "<i2").astype("f") / 32768
                if len(x) != n:
                    raise EOFError("truncated PCM")
                session.push_audio(x, start)
                if rolling is not None:
                    # Split only the review input, preserving baseline packet boundaries.
                    boundary = rolling.next_ms * 16
                    if start < boundary < start + n:
                        rolling.push_audio(x[: boundary - start], start)
                        rolling.tick()
                        rolling.push_audio(x[boundary - start :], boundary)
                    else:
                        rolling.push_audio(x, start)
                p = diarizer.push(x)
                if len(p):
                    session.push_activity(p)
                    yield from session.refresh()
                start += n
            while ev and ev["arrival_ms"] * 16 <= start:
                yield from observe(session.submit(ev["round_id"], ev["words"]))
                ev = next(events, None)
            if rolling is not None and start < w.getnframes():
                rolling.tick()
        tail = diarizer.push([], last=True)
        session.push_activity(tail)
        if abs(session.activity.end * 160 - start) > 160:
            raise ValueError("clock drift >10ms at EOS, check processor and frame time")
        session.seal_activity()
        yield from session.refresh()
        while ev:
            if any(wd["end_ms"] * 16 > start for wd in ev["words"]):
                raise ValueError("word after EOF")
            yield from observe(session.submit(ev["round_id"], ev["words"]))
            ev = next(events, None)
        yield from observe(session.finish())
        if rolling is not None:
            rolling.finish()


def _private_open(path, flags):
    import os

    return os.open(path, flags, 0o600)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("wav")
    a.add_argument("asr")
    a.add_argument("--config", default="speaker_rec.yaml")
    a.add_argument("--device", default="cuda")
    a.add_argument("--nemotron", help="local HF checkpoint directory")
    a.add_argument("--resnet", help="local TorchScript file, or state_dict with plugin")
    a.add_argument(
        "--plugin", help="trusted Python module exporting build(args) -> dict"
    )
    a.add_argument("--audit")
    a.add_argument("--state", help="opt-in sensitive L2 JSONL, creates a new file")

    a.add_argument(
        "--trace", help="optional raw activity and pre-freeze decision JSONL"
    )
    a.add_argument("--rolling-log", help="opt in to independent rolling minutes JSONL")
    a.add_argument("--rolling-config", help="window YAML (defaults to WindowConfig)")
    for name in ("window", "hop", "warmup", "right-context"):
        a.add_argument(f"--{name}-s", type=int)
    args = a.parse_args()
    overrides = {
        k: getattr(args, k)
        for k in ("window_s", "hop_s", "warmup_s", "right_context_s")
        if getattr(args, k) is not None
    }
    if not args.rolling_log and (args.rolling_config or overrides):
        a.error("rolling options require --rolling-log")
    if args.rolling_log and args.rolling_log in (args.trace, args.audit, args.state):
        a.error("rolling log must be separate")
    if args.rolling_log:
        from .rolling import WindowConfig, FrameReviewer, RollingReview

        profile = (
            WindowConfig.load(args.rolling_config, **overrides)
            if args.rolling_config
            else WindowConfig(**overrides)
        )
    if args.state and args.state in (args.trace, args.audit):
        a.error("state, trace and audit must use separate files")
    components = importlib.import_module(args.plugin).build(args) if args.plugin else {}
    if "diarizer" not in components and not args.nemotron:
        a.error("pass --nemotron or provide diarizer via plugin")
    if "encode" not in components and not args.resnet:
        a.error("pass --resnet or provide encode via plugin")
    d = components.get("diarizer") or Nemotron.load(args.nemotron, args.device)
    enc = components.get("encode") or ResNet34LM.load(
        args.resnet, args.device, components.get("factory"), components.get("fbank")
    )
    if args.rolling_log:
        reviewer = components.get("review_window")
        if reviewer is None:
            infer = components.get("window_probs") or getattr(d, "offline", None)
            if infer is None:
                a.error("plugin needs review_window(job) or window_probs(pcm)")
            reviewer = FrameReviewer(infer)
    with (
        (
            open(args.rolling_log, "x", encoding="utf8", opener=_private_open)
            if args.rolling_log
            else nullcontext()
        ) as log,
        (
            open(args.state, "x", encoding="utf8", opener=_private_open)
            if args.state
            else nullcontext()
        ) as state,
        (
            open(args.trace, "w", encoding="utf8") if args.trace else nullcontext()
        ) as trace,
        (
            open(args.audit, "w", encoding="utf8") if args.audit else nullcontext()
        ) as audit,
    ):
        session = Session(
            enc,
            components.get("compare"),
            Config.load(args.config),
            (
                (lambda row: print(json.dumps(row, ensure_ascii=False), file=audit))
                if audit
                else None
            ),
            trace=(
                (lambda record: print(json.dumps(record), file=trace))
                if trace
                else None
            ),
        )
        for sid, x in components.get("enroll", {}).items():
            session.bank.enroll(sid, x)
        if state:
            from .state_replay import Recorder

            session = Recorder(
                session, lambda row: print(json.dumps(row, allow_nan=False), file=state)
            )
        rolling = None
        if log:
            from dataclasses import asdict

            def emit(row):
                print(json.dumps(row, allow_nan=False), file=log, flush=True)

            emit(
                dict(
                    kind="configuration",
                    profile=asdict(profile),
                    mode="synchronous_replay",
                )
            )
            rolling = RollingReview(profile, reviewer, emit)
        for e in replay(args.wav, args.asr, d, session, rolling=rolling):
            print(json.dumps(e, ensure_ascii=False), flush=True)
        if log:
            emit(dict(kind="done", end_ms=rolling.audio.end // 16))


if __name__ == "__main__":
    main()
