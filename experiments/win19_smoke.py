"""Synthetic ingestion/clock smoke test only. IDs are encoded by amplitude."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from examples.demo import encoder
from streamid import Config, Session, Word


def run(count, trace=None):
    c = Config.load(
        Path(__file__).resolve().parents[1] / "speaker_rec_win19_4slot.yaml"
    )
    s = Session(encoder, config=c, trace=trace)
    ids = []

    def verify(events):
        for row in events:
            if row["final"]:
                expected = "G%04d" % (1 + row["round_id"] % 4)
                assert row["segments"][0]["speaker"] == expected, row
                ids.append(row["round_id"])

    for i in range(count):
        p = np.zeros((200, 4))
        p[:, i % 4] = 0.98
        s.push_audio(np.full(32000, (i % 4 + 1) * 0.01))
        s.push_activity(p)
        verify(s.refresh())
        verify(s.submit(i, [Word("test", i * 2000, 2000 * (i + 1), i != 0)]))
        assert len(s.queue) <= 5
    features = len(s.features)
    verify(s.finish())
    assert ids == list(range(count))
    assert s.stats["primary"] == count and not s.stats["extra"]
    return dict(rounds=count, feature_cache=features, **s.stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=900)
    parser.add_argument("--trace")
    args = parser.parse_args()
    with open(args.trace, "x", encoding="utf8") if args.trace else nullcontext() as f:
        sink = (lambda record: print(json.dumps(record), file=f)) if f else None
        print(json.dumps(run(args.rounds, sink)))
