"""Round-trip synthetic four-slot sessions without saving voiceprints to disk."""

import json
from pathlib import Path
import numpy as np

from examples.demo import encoder
from streamid import Config, Session, Word
from streamid.state_replay import Recorder, replay
from streamid.blocks import review


def run(count=900):
    config = Config.load(
        Path(__file__).resolve().parents[1] / "speaker_rec_win20_4slot.yaml"
    )
    records = []
    live = Session(encoder, config=config)
    s = Recorder(live, lambda r: records.append(json.dumps(r, allow_nan=False)))
    for i in range(count):
        p = np.zeros((200, 4))
        p[:, i % 4] = 0.98
        s.push_audio(np.full(32000, (i % 4 + 1) * 0.01))
        s.push_activity(p)
        s.refresh()
        s.submit(i, [Word("sample", i * 2000, (i + 1) * 2000, i != 0)])
    s.finish()
    result = replay(map(json.loads, records))
    assert result["calls"] == live.stats
    assert not live.stats["extra"] and not result["changes"]
    assert len(result["rows"]) == count
    assert all(
        r["speaker"] == "G%04d" % (1 + i % 4) for i, r in enumerate(result["rows"])
    )
    assert not review(result["rows"], result["registered"], result["conflicts"])[
        "actions"
    ]
    return dict(
        units=count, events=len(records), changed=len(result["changes"]), **live.stats
    )


if __name__ == "__main__":
    print(json.dumps(run()))
