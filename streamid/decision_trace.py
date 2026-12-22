"""L1 replay: fixed candidate lattice, no model, PCM or voiceprints required."""

import argparse
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

from .bank import Config
from .decoder import Turn, decode


def snapshot(turns, last, c, stable_ms, version, before):
    rows = []
    for t, original in zip(turns, before):
        m = t.matches[0] if t.matches else None
        rows.append(
            dict(
                round_id=t.rid,
                first=t.index,
                start=t.a,
                end=t.b,
                slot=t.slot,
                shifted_join=t.shifted_join,
                epoch=t.epoch,
                solo=t.solo,
                change=t.change,
                complete=t.complete,
                blocked=t.blocked,
                expected=t.label,
                evidence=dict(t.evidence),
                pre_boundary=original,
                windows=t.windows,
                boundary_ids=t.boundary_ids,
                frame_scores=t.frame_scores,
                match=(
                    None
                    if m is None
                    else dict(
                        name=m.name, good=bool(m.good), trusted=m.trusted, score=m.score
                    )
                ),
            )
        )
    return dict(
        kind="decode",
        config=asdict(c),
        last=last,
        stable_ms=stable_ms,
        bank_version=version,
        rows=rows,
    )


def replay_decisions(records, *, no_boundary=False, **overrides):
    """Re-score each pre-freeze decision independently. Never simulate write feedback."""
    allowed = {"p_none", "p_acoustic", "p_asr", "p_both", "transition_scale"}
    if set(overrides) - allowed:
        raise ValueError("L1 replay supports transition changes only")
    for record in records:
        if record["kind"] != "decode":
            continue
        c = replace(Config(**record["config"]), **overrides)
        turns = []
        for row in record["rows"]:
            match = row["match"]
            t = Turn(
                [],
                row["slot"],
                row["solo"],
                0,
                row["change"],
                evidence=row["pre_boundary" if no_boundary else "evidence"],
                shifted_join=None if no_boundary else row["shifted_join"],
                matches=[] if not match else [SimpleNamespace(**match)],
            )
            turns.append(t)
        decode(turns, record["last"], c)
        yield [
            dict(
                round_id=r["round_id"],
                first=r["first"],
                expected=r["expected"],
                actual=t.label,
                gap=t.gap,
            )
            for r, t in zip(record["rows"], turns)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--transition-scale", type=float)
    parser.add_argument("--no-boundary", action="store_true")
    args = parser.parse_args()
    overrides = (
        {}
        if args.transition_scale is None
        else dict(transition_scale=args.transition_scale)
    )
    if args.no_boundary:
        overrides["no_boundary"] = True
    count = changed = batches = 0
    with open(args.trace, encoding="utf8") as f:
        for batch in replay_decisions(map(json.loads, f), **overrides):
            batches += 1
            count += len(batch)
            changed += sum(r["actual"] != r["expected"] for r in batch)
    print(json.dumps(dict(batches=batches, decisions=count, changed=changed)))
    if not count or (not overrides and changed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
