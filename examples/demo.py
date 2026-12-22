"""No weights. Synthetic labels encoded as waveform amplitude, not a voice model."""

import json
import wave
from pathlib import Path

import numpy as np

from streamid import Session
from streamid.replay import replay


def encoder(wave):
    return np.bincount(np.rint(wave * 100).astype(int), minlength=256).astype("f")


class Trace:
    def __init__(self, p):
        self.p = p
        self.i = 0

    def push(self, x, last=False):
        n = len(x) // 160
        self.i += n
        return self.p[self.i - n : self.i]


def run(target):
    target = Path(target)
    target.mkdir(exist_ok=True, parents=True)
    wav = target / "test.wav"
    asr = target / "asr.jsonl"
    data = [
        (1000, 1, 0, "我来介绍", False),
        (1000, 1, 0, "今天的", False),
        (1000, 1, 0, "会议议程。", False),
        (300, 2, 1, "好。", True),
        (1500, 2, 1, "我有一个问题。", False),
        (1700, 2, 1, "可以先问吗？", False),
        (1000, 1, 3, "请讲。", True),
        (1300, 2, 1, "谁来负责？", True),
        (1200, 1, 0, "我来负责。", True),
    ]
    x = []
    p = []
    at = 0
    truth = {}
    with asr.open("w", encoding="utf8") as f:
        for i, (ms, speaker, slot, text, change) in enumerate(data):
            x.extend([speaker * 328] * (16 * ms))
            prob = np.full((ms // 10, 8), 0.01)
            prob[:, slot] = 0.96
            p.append(prob)
            row = {
                "round_id": i * 2,
                "arrival_ms": at + ms,
                "words": [
                    {"text": text, "start_ms": at, "end_ms": at + ms, "change": change}
                ],
            }
            print(json.dumps(row, ensure_ascii=False), file=f)
            truth[str(i * 2)] = [str(speaker)]
            at += ms
            if i == 2:
                print(
                    json.dumps({"round_id": 5, "arrival_ms": at, "words": []}), file=f
                )
    (target / "reference.json").write_text(json.dumps(truth), encoding="utf8")
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(np.array(x, dtype="<i2").tobytes())
    events = list(replay(wav, asr, Trace(np.vstack(p)), Session(encoder)))
    (target / "events.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events),
        encoding="utf8",
    )
    return events


if __name__ == "__main__":
    for e in run("demo_out"):
        if e["final"]:
            print(e["round_id"], e["segments"][0]["speaker"], e["segments"][0]["text"])
