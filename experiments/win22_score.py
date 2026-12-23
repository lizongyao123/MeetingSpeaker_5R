"""Compare frozen ASR segments and rolling minutes with fixed identity references."""

import argparse
import json
from pathlib import Path


def key(r):
    return (r["round_id"], r["first"], r["stop"])


def score(events, log, reference=None):
    baseline = {}
    for e in events:
        if e["final"]:
            for s in e["segments"]:
                k = (e["round_id"], s["first"], s["stop"])
                if k in baseline:
                    raise ValueError("duplicate frozen unit")
                baseline[k] = s
    if (
        not baseline
        or not log
        or log[0]["kind"] != "configuration"
        or log[-1]["kind"] != "done"
    ):
        raise ValueError("empty or incomplete replay")
    original = {k: r["speaker"] for k, r in baseline.items()}
    before_tail = original.copy()
    current = original.copy()
    last = -1
    tail = False
    count = edits = 0
    latency = []
    duration = log[-1]["end_ms"]
    for w in log[1:-1]:
        if (
            w["kind"] not in ("review", "skip")
            or tail
            or not last < w["end_ms"] <= duration
            or w["tail"] != (w["end_ms"] == duration)
        ):
            raise ValueError("unordered or inconsistent windows")
        last = w["end_ms"]
        tail = w["tail"]
        if w["kind"] == "skip":
            continue
        if not tail:
            count += 1
            edits += len(w["updates"])
            latency.append(w["elapsed_s"])
        for u in w["updates"]:
            k = key(u)
            if (
                k not in current
                or u["previous"] != current[k]
                or any(
                    baseline[k][f] != u[f] for f in ("speaker", "start_ms", "end_ms")
                )
                or not w["start_ms"] <= u["start_ms"] < u["end_ms"] <= w["cutoff_ms"]
            ):
                raise ValueError("stale or mismatched minutes log")
            current[k] = u["target"]
            if not tail:
                before_tail[k] = u["target"]

    result = dict(
        profile=log[0]["profile"],
        units=len(original),
        windows=count,
        edit_events=edits,
        review_seconds=sum(latency),
    )
    truth = None
    if reference is not None:
        truth = {key(r): r["speaker"] for r in reference}
        if (
            len(truth) != len(reference)
            or set(truth) != set(original)
            or any(
                not isinstance(v, str) or not v or v == "UNKNOWN"
                for v in truth.values()
            )
        ):
            raise ValueError("require one fixed global speaker per frozen segment")
        result["baseline_correct"] = sum(v == truth[k] for k, v in original.items())
        result["baseline_pct"] = 100 * result["baseline_correct"] / len(original)

    for name, labels in (("rolling_only", before_tail), ("with_tail", current)):
        row = dict(changed=sum(v != original[k] for k, v in labels.items()))
        if truth is not None:
            fix = sum(original[k] != truth[k] == v for k, v in labels.items())
            brk = sum(original[k] == truth[k] != v for k, v in labels.items())
            correct = sum(truth[k] == v for k, v in labels.items())
            if correct - result["baseline_correct"] != fix - brk:
                raise ValueError("inconsistent paired counts")
            row.update(
                fix=fix,
                brk=brk,
                net=fix - brk,
                correct=correct,
                accuracy_pct=100 * correct / len(labels),
                delta_pp=100 * (fix - brk) / len(labels),
            )
        result[name] = row
    return result, [
        dict(
            round_id=k[0],
            first=k[1],
            stop=k[2],
            speaker=v,
            rolling=before_tail[k],
            with_tail=current[k],
        )
        for k, v in original.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--minutes", type=Path)
    args = p.parse_args()

    def read(path):
        with path.open(encoding="utf8") as f:
            return [json.loads(line) for line in f if line.strip()]

    ref = (
        json.loads(args.reference.read_text(encoding="utf8"))
        if args.reference
        else None
    )
    report, rows = score(read(args.events), read(args.log), ref)
    if args.minutes:
        from streamid.replay import _private_open

        with open(args.minutes, "x", encoding="utf8", opener=_private_open) as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
