"""Offline paired replay of frozen utterance proposals. Python 3.10+, no dependencies."""
import argparse
import json
import random
from collections import Counter, defaultdict

ARMS = ("online", "stock", "unlock_all", "unlock", "protect", "both")
KEYS = ("meeting", "unit", "gold", "online", "stock", "proposal", "vp")
FLAGS = ("only_vp_block", "frame_pass", "stable", "overlap_risk", "online_anchor_valid")


def validate(rows):
    if not rows:
        raise ValueError("Supply the complete scored population, including unchanged units")
    seen = set()
    for i, row in enumerate(rows, 1):
        if any(not isinstance(row.get(k), str) or not row[k] for k in KEYS):
            raise ValueError(f"row {i}: expected nonempty strings {KEYS}")
        if any(type(row.get(k)) is not bool for k in FLAGS):
            raise ValueError(f"row {i}: expected booleans {FLAGS}")
        key = row["meeting"], row["unit"]
        if key in seen:
            raise ValueError(f"duplicate {key}")
        seen.add(key)
        if row["vp"] not in ("online", "proposal", "undecided", "conflict", "missing"):
            raise ValueError(f"invalid VP state at {key}")
        if row["only_vp_block"] and (
            row["stock"] != row["online"] or row["vp"] != "undecided"
            or row["proposal"] == row["online"] or row["proposal"] == "UNKNOWN"
        ):
            raise ValueError(f"inconsistent VP-only rejection at {key}")
        if row["gold"] == "UNKNOWN":
            raise ValueError("Score a common labeled subset; do not score missing gold as correct")
        for k in ("online", "stock"):
            field = k + "_error"
            if field in row and ((row[field] == "ok") != (row[k] == row["gold"])):
                raise ValueError(f"{field} contradicts gold at {key}")


def decide(row):
    # No access to references or retrospective near/far categories.
    online, stock = row["online"], row["stock"]
    eligible = row["only_vp_block"] and row["vp"] == "undecided"
    safe = eligible and row["frame_pass"] and row["stable"] and not row["overlap_risk"]
    protect = (online != "UNKNOWN" and row["online_anchor_valid"]
               and row["vp"] == "online")
    raw = row["proposal"] if eligible else stock
    unlock = raw if safe else stock
    return dict(online=online, stock=stock, unlock_all=raw, unlock=unlock,
                protect=online if protect else stock, both=online if protect else unlock)


def compare(rows, outputs, src, dst, repeats):
    counts = Counter(dict(fix=0, brk=0, wrong_to_wrong=0, changes=0, net=0))
    groups = defaultdict(lambda: [0, 0])
    for row, out in zip(rows, outputs, strict=True):
        a, b, truth = out[src], out[dst], row["gold"]
        gain = int(b == truth) - int(a == truth)
        group = groups[row["meeting"]]
        group[0] += gain
        group[1] += 1
        counts["net"] += gain
        if a != b:
            counts["changes"] += 1
            counts["fix" if gain > 0 else "brk" if gain < 0 else "wrong_to_wrong"] += 1
    assert counts["net"] == counts["fix"] - counts["brk"]
    vals = list(groups.values())
    ci = None
    if len(vals) > 1 and repeats:
        rng = random.Random(42)
        samples = []
        for _ in range(repeats):
            sample = rng.choices(vals, k=len(vals))
            samples.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
        samples.sort()
        ci = [round(samples[int((repeats-1)*q)], 4) for q in (.025, .975)]
    return dict(counts, pp=round(100 * counts["net"] / len(rows), 4),
                paired_meeting_ci95_pp=ci,
                meetings_won=sum(x > 0 for x, _ in vals),
                meetings_lost=sum(x < 0 for x, _ in vals))


def report(rows, repeats=2000):
    validate(rows)
    preds = [decide(row) for row in rows]
    errors = {a: sum(out[a] != row["gold"] for out, row in zip(preds, rows, strict=True))
              for a in ARMS}
    results = {}
    for src, dst in [("online", "stock"), ("online", "both")] + [
            ("stock", a) for a in ARMS[2:]]:
        diff = compare(rows, preds, src, dst, repeats)
        assert diff["net"] == errors[src] - errors[dst]
        results[f"{src}->{dst}"] = diff
    migration = Counter()
    for row in rows:
        def label(k):
            return "ok" if row[k] == row["gold"] else row.get(k + "_error", "other")
        migration[label("online") + "->" + label("stock")] += 1
    return dict(units=len(rows), meetings=len({r["meeting"] for r in rows}),
                errors=errors, comparisons=results, migration=migration,
                interaction_units=errors["unlock"] + errors["protect"]
                - errors["stock"] - errors["both"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("bootstrap count must be nonnegative")
    with open(args.jsonl, encoding="utf8") as source:
        print(json.dumps(report([json.loads(line) for line in source if line.strip()],
                                args.bootstrap), indent=2, ensure_ascii=False))
