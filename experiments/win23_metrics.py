"""CPU-only decisions from the complete plugin output, on fixed online identities."""

from collections import Counter, defaultdict
from dataclasses import replace

from streamid.fusion import Evidence, State, decide
from streamid.rolling import WindowConfig
from .win22_score import key, score


def validate(events, log):
    # Validate the original edits independently, then reproduce *every* decision.
    score(events, log)
    cfg = WindowConfig(**log[0]["profile"])
    if not cfg.trace_proposals or not log[-2].get("tail"):
        raise ValueError("need a complete Win23 trace, including the tail")
    rows = {key(s): s for e in events for s in e["segments"]}
    last = 0
    for w in log[1:-1]:
        end = w["end_ms"]
        expected = cfg.warmup_s * 1000 if not last else last + cfg.hop_s * 1000
        if (not w["tail"] and end != expected) or (w["tail"] and end > expected):
            raise ValueError("missing or misaligned scheduled window")
        last = end
        if w["kind"] == "skip":
            continue
        if (
            w["applied_ms"] != end
            or w["cutoff_ms"]
            != (end if w["tail"] else end - cfg.right_context_s * 1000)
            or not 0 <= w["start_ms"] < end
        ):
            raise ValueError("invalid fixed replay clock")
        keys = {tuple(k) for k in w["eligible_keys"]}
        if len(w["evidence"]) != w["proposed"] or len(keys) != w["eligible"]:
            raise ValueError("incomplete proposal trace")
        seen = set()
        for v in w["evidence"]:
            k = tuple(v["key"])
            r = rows[k]
            if (
                k in seen
                or k not in keys
                or r["excluded"]
                or not 0 <= v["confidence"] <= 1
                or not 0 <= v["margin"] <= 1
                or v["end_ms"] != end
                or not w["start_ms"] <= r["start_ms"] < r["end_ms"] <= w["cutoff_ms"]
                or (not w["tail"] and r["arrival_ms"] > end)
            ):
                raise ValueError("non-causal, excluded or duplicate evidence")
            seen.add(k)
    simulate(rows, log, cfg, verify=True)
    return rows, cfg


def simulate(rows, log, cfg, *, verify=False):
    states = {}
    edits = []
    reasons = Counter()
    for w in log[1:-1]:
        if w["kind"] == "skip":
            continue
        changes = []
        for v in w["evidence"]:
            k = tuple(v["key"])
            original = rows[k]["speaker"]
            before = states.get(k, State(original))
            evidence = Evidence(
                v["end_ms"],
                v["speaker"],
                v["confidence"],
                v["margin"],
                v["original_cos"],
                v["target_cos"],
            )
            after, why = decide(cfg, original, before, evidence)
            states[k] = after
            if verify and (before.speaker, after.speaker, why) != (
                v["previous"],
                v["result"],
                v["reason"],
            ):
                raise ValueError("trace and decision engine disagree")
            if not w["tail"]:
                reasons[why] += 1
            if before.speaker != after.speaker:
                changes.append((k, before.speaker, after.speaker))
                edits.append((w["applied_ms"], w["tail"], k, after.speaker))
        if verify and changes != [
            (key(u), u["previous"], u["target"]) for u in w["updates"]
        ]:
            raise ValueError("baseline edits did not reproduce")
    return edits, reasons


def measure(rows, log, truth, policy, margin, cfg):
    edits, reasons = simulate(
        rows, log, replace(cfg, policy=policy, publish_margin=margin)
    )
    duration = log[-1]["end_ms"]
    live = defaultdict(list)
    tail = {}
    for t, is_tail, k, target in edits:
        if is_tail:
            tail[k] = target
        else:
            live[k].append((t, target))
    counts = Counter(meetings=1, units=len(rows))
    for w in log[1:-1]:
        if w["tail"]:
            continue
        counts["scheduled"] += 1
        if w["kind"] == "skip":
            counts["skip"] += 1
            continue
        counts["windows"] += 1
        counts["input_ms"] += w["end_ms"] - w["start_ms"]
        counts["wall_s"] += w["elapsed_s"]
        counts["over_budget"] += int(w["elapsed_s"] > cfg.budget_s)
        counts["proposed"] += w["proposed"]
        counts["no_proposal"] += w["eligible"] - w["proposed"]
        counts["voice_pairs"] += sum(
            v["original_cos"] is not None and v["target_cos"] is not None
            for v in w["evidence"]
        )
    for k, r in rows.items():
        original = r["speaker"]
        label = original
        arrival = r["arrival_ms"]
        counts["excluded"] += int(r["excluded"])
        counts["edits"] += len(live[k])
        counts["multi_edit_rows"] += int(len(live[k]) > 1)
        for t, new in live[k]:
            counts["edit_age_ms"] += t - arrival
            counts["returns"] += int(new == original)
            label = new
        counts["changed"] += int(label != original)
        if truth is None:
            continue
        gold = truth[k]
        counts["scored"] += 1
        counts["online_ok"] += int(original == gold)
        counts["rolling_ok"] += int(label == gold)
        counts["tail_ok"] += int(tail.get(k, label) == gold)
        counts["fix"] += int(original != gold == label)
        counts["brk"] += int(original == gold != label)
        # Age is measured from availability, not sentence end. Censor at EOS.
        for age in (5, 15, 30, 60, 120):
            deadline = arrival + age * 1000
            if deadline >= duration:
                continue
            current = original
            for t, new in live[k]:
                if t > deadline:
                    break
                current = new
            counts[f"n_{age}s"] += 1
            counts[f"online_{age}s"] += int(original == gold)
            counts[f"ok_{age}s"] += int(current == gold)
        # Time spent with a wrong draft label, assuming visibility until EOS.
        exposure = max(0, duration - arrival)
        counts["row_ms"] += exposure
        counts["online_wrong_ms"] += exposure * (original != gold)
        prev = original
        last = arrival
        for t, new in live[k]:
            counts["rolling_wrong_ms"] += (t - last) * (prev != gold)
            last = t
            counts["break_events"] += int(prev == gold != new)
            prev = new
        counts["rolling_wrong_ms"] += max(0, duration - last) * (prev != gold)
    for reason, n in reasons.items():
        counts["reason_" + reason] = n
    return counts, edits


def report(counts):
    c = Counter(counts)

    def ratio(a, b):
        return a / b if b else None

    result = dict(
        c,
        mean_edit_age_s=ratio(c["edit_age_ms"], 1000 * c["edits"]),
        edits_per_meeting=ratio(c["edits"], c["meetings"]),
    )
    n = c["scored"]
    if not n:
        return result
    if n != c["units"] or c["fix"] - c["brk"] != c["rolling_ok"] - c["online_ok"]:
        raise ValueError("non-paired comparison")
    result.update(
        online_pct=100 * c["online_ok"] / n,
        rolling_pct=100 * c["rolling_ok"] / n,
        with_tail_pct=100 * c["tail_ok"] / n,
        net=c["fix"] - c["brk"],
        delta_pp=100 * (c["fix"] - c["brk"]) / n,
        brk_per_fix=ratio(c["brk"], c["fix"]),
        broken_pct=100 * c["brk"] / n,
        duration_delta_pp=ratio(
            100 * (c["online_wrong_ms"] - c["rolling_wrong_ms"]), c["row_ms"]
        ),
    )
    for age in (5, 15, 30, 60, 120):
        m = c[f"n_{age}s"]
        result[f"acc_{age}s"] = ratio(100 * c[f"ok_{age}s"], m)
        result[f"delta_{age}s_pp"] = ratio(
            100 * (c[f"ok_{age}s"] - c[f"online_{age}s"]), m
        )
    return result
