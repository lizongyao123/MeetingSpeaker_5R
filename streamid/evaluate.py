"""Speaker attribution on a fixed ASR word sequence, one permutation per entire meeting."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(ref, events):
    versions = {}
    finals = {}
    for event in events:
        rid = str(event["round_id"])
        if (
            rid not in ref
            or rid in finals
            or event["revision"] != versions.get(rid, 0) + 1
        ):
            raise ValueError("invalid revision")
        versions[rid] = event["revision"]
        if not event["final"]:
            continue
        seq = []
        for s in event["segments"]:
            if (
                s["first"] != len(seq)
                or s["stop"] <= s["first"]
                or s["speaker"].startswith("~")
            ):
                raise ValueError("invalid segmentation")
            seq.extend([s["speaker"]] * (s["stop"] - s["first"]))
        if len(seq) != len(ref[rid]):
            raise ValueError("word count mismatch")
        finals[rid] = seq
    if set(finals) != set(ref):
        raise ValueError("missing final result")
    pairs = [
        (gold, hyp)
        for k in ref
        for gold, hyp in zip(ref[k], finals[k], strict=True)
        if gold is not None
    ]
    if not pairs:
        raise ValueError("no scored words")
    labels = sorted({a for a, b in pairs})
    preds = sorted({b for a, b in pairs} - {"UNKNOWN"})
    count = np.zeros((len(labels), len(preds)), int)
    unknown = 0
    for a, b in pairs:
        if b == "UNKNOWN":
            unknown += 1
        else:
            count[labels.index(a), preds.index(b)] += 1
    ids = linear_sum_assignment(count, maximize=True)
    hits = int(count[ids].sum())
    return {
        "words": len(pairs),
        "correct": hits,
        "wrong_assigned": len(pairs) - hits - unknown,
        "assigned_accuracy": hits / (len(pairs) - unknown)
        if len(pairs) > unknown
        else None,
        "exact_label_hits_no_permutation": sum(
            a == b and b != "UNKNOWN" for a, b in pairs
        ),
        "unknown": unknown,
        "accuracy": hits / len(pairs),
        "coverage": 1 - unknown / len(pairs),
        "reference_speakers": len(labels),
        "predicted_speakers": len(preds),
        "revisions_excluding_freeze": sum(max(0, x - 2) for x in versions.values()),
    }


if __name__ == "__main__":
    import sys

    ref = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    with open(sys.argv[2], encoding="utf8") as f:
        print(json.dumps(evaluate(ref, (json.loads(line) for line in f)), indent=2))
