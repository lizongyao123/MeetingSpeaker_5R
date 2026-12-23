"""Reproducible synthetic 5-minute meeting. Amplitude encodes the two oracle slots."""

import json
from pathlib import Path
import tempfile
import wave

import numpy as np

from .win22_rows import run
from .win22_score import score
from streamid.rolling import FrameReviewer, WindowConfig


def fixture(root):
    wav = root / "fixture.wav"
    ref = {}
    rows = []
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        for i in range(150):
            sn = 2 * i + 1
            person = i % 2
            w.writeframes(np.full(32000, (person + 1) * 4096, "<i2").tobytes())
            ref[str(sn)] = str(person + 1)
            # Four errors. One label arrives after the last pre-EOS review.
            online = 1 - person if i in {9, 41, 95, 149} else person
            rows.append(
                dict(
                    sn=sn,
                    start_ms=i * 2000,
                    end_ms=i * 2000 + 1900,
                    arrival_ms=(i + 1) * 2000 + 10,
                    speaker=str(online + 1),
                )
            )
    return wav, rows, ref


def build_reviewer(args):
    def infer(x):
        slots = (x[::160] * 8).astype(int) - 1
        # Deliberate local slot permutation across overlapping windows.
        if slots[0]:
            slots = 1 - slots
        return np.eye(4, dtype="f")[slots]

    return FrameReviewer(infer)


def main():
    with tempfile.TemporaryDirectory() as p:
        wav, rows, ref = fixture(Path(p))
        truth = [
            dict(round_id=int(k), first=0, stop=1, speaker=v) for k, v in ref.items()
        ]
        for size in (60, 120, 300):
            events, log = run(
                wav, rows, WindowConfig(window_s=size), build_reviewer(None)
            )
            summary, _ = score(events, log, truth)
            assert summary["windows"] == 16
            assert summary["rolling_only"]["fix"] == 3
            assert summary["with_tail"]["fix"] == 4
            assert summary["with_tail"]["brk"] == 0
            print(json.dumps({"synthetic": True, **summary}))


if __name__ == "__main__":
    main()
