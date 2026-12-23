"""Window sweep over one fixed online ledger. No ASR/online diarizer rerun."""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import wave

import numpy as np

from streamid.models import Nemotron
from streamid.rolling import FrameReviewer, RollingReview, Row, WindowConfig
from streamid.replay import _private_open
from .win22_score import score


def run(wav, rows, profile, reviewer):
    """rows must contain the actual availability time of the frozen online label."""
    events = []
    log = [dict(kind="configuration", profile=asdict(profile), mode="fixed_rows")]
    review = RollingReview(profile, reviewer, log.append)
    records = iter(rows)
    row = next(records, None)
    previous = -1
    seen = set()
    with wave.open(str(wav), "rb") as src:
        if (src.getframerate(), src.getnchannels(), src.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise ValueError("expected 16 kHz mono PCM16 WAV")
        end = src.getnframes()
        start = 0
        while start < end:
            # No data after the current deadline may influence the reviewer.
            limit = min(end, review.next_ms * 16)
            while start < limit:
                n = min(16000, limit - start)
                x = np.frombuffer(src.readframes(n), "<i2").astype("f") / 32768
                if len(x) != n:
                    raise EOFError("truncated WAV")
                review.push_audio(x, start)
                start += n
            while row is not None and (start == end or row["arrival_ms"] * 16 <= start):
                sn = row["sn"]
                speaker = row["speaker"]
                if (
                    type(sn) is not int
                    or sn in seen
                    or any(
                        type(row[k]) is not int
                        for k in ("start_ms", "end_ms", "arrival_ms")
                    )
                    or row["arrival_ms"] < max(previous, row["end_ms"])
                    or not isinstance(speaker, str)
                    or speaker == "0"
                ):
                    raise ValueError(
                        "need unique sn, resolved speaker and ordered times"
                    )
                previous = row["arrival_ms"]
                seen.add(sn)
                unit = Row(
                    sn,
                    0,
                    1,
                    row["start_ms"],
                    row["end_ms"],
                    speaker,
                    row.get("status", "assigned"),
                )
                kept = review.add(unit)
                segment = asdict(unit)
                if profile.keep_overlaps or profile.trace_proposals:
                    segment.update(
                        arrival_ms=row["arrival_ms"],
                        excluded=not kept or unit.status == "overlap",
                    )
                events.append(dict(round_id=sn, final=True, segments=[segment]))
                row = next(records, None)
            if start < end:
                review.tick()
    review.finish()
    log.append(dict(kind="done", end_ms=end // 16))
    return events, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("rows", type=Path)
    parser.add_argument("--config", default="rolling_win22.yaml")
    parser.add_argument("--window-s", type=int)
    parser.add_argument("--hop-s", type=int)
    parser.add_argument("--warmup-s", type=int)
    parser.add_argument("--right-context-s", type=int)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--nemotron", help="local HF model path")
    backend.add_argument(
        "--plugin", help="trusted module providing build_reviewer(args)"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--reference", type=Path, help="fixed JSON mapping from sn to global speaker"
    )
    args = parser.parse_args()
    profile = WindowConfig.load(
        args.config,
        window_s=args.window_s,
        hop_s=args.hop_s,
        warmup_s=args.warmup_s,
        right_context_s=args.right_context_s,
    )
    if args.plugin:
        reviewer = importlib.import_module(args.plugin).build_reviewer(args)
    else:
        reviewer = FrameReviewer(Nemotron.load(args.nemotron, args.device).offline)
    with args.rows.open(encoding="utf8") as f:
        events, log = run(
            args.wav, (json.loads(s) for s in f if s.strip()), profile, reviewer
        )
    ref = None
    if args.reference:
        fixed = json.loads(args.reference.read_text(encoding="utf8"))
        ref = [
            dict(round_id=int(k), first=0, stop=1, speaker=v) for k, v in fixed.items()
        ]
    report, minutes = score(events, log, ref)
    with open(args.output, "x", encoding="utf8", opener=_private_open) as f:
        json.dump(dict(report=report, minutes=minutes, log=log), f, ensure_ascii=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
