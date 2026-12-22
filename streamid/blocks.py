"""Offline, reversible minutes suggestions. No GT, no writes to Session or frozen events."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Rules:
    min_lines: int = 5
    min_samples: int = 3
    min_ms: int = 4000
    alias_ms: int = 5000
    gap_ms: int = 500
    alias_cos: float = 0.65
    coherence: float = 0.55
    min_advantage: float = 0.08
    support: float = 0.75
    novel: float = 0.35


def _usable(r):
    return (
        r["complete"]
        and r["slot"] is not None
        and r["overlap"] <= 0.02
        and not r["overloaded"]
        and not r["blocked"]
        and r["vp_state"] != "conflict"
    )


def _source(r):
    x = r["sample"]
    return (
        x
        and not r["read_only"]
        and r["solo"] >= 0.93
        and x["b"] - x["a"] >= 700
        and r["start"] <= x["a"] < x["b"] <= r["end"]
    )


def _enough(group, ms, c):
    return (
        len(group) >= c.min_samples
        and sum(r["sample"]["b"] - r["sample"]["a"] for r in group) >= ms
    )


def _vectors(group):
    # Cap each gallery comparison. Keep early and recent exemplars.
    if len(group) > 32:
        group = [group[i] for i in np.linspace(0, len(group) - 1, 32, dtype=int)]
    matrix = np.asarray([r["sample"]["vec"] for r in group], dtype=np.float32)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != 256
        or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
    ):
        raise ValueError("invalid profile evidence")
    return matrix


def _coherent(matrix, c):
    products = matrix @ matrix.T
    # A majority should support each exemplar. Ignore the diagonal.
    np.fill_diagonal(products, -np.inf)
    return bool(np.all((products >= c.coherence).sum(axis=1) >= len(matrix) // 2))


def _aliases(groups, registered, conflicts, c, blocks):
    # One homogeneous error band may look exactly like a duplicate profile.
    # Require support in two independent blocks for both identities.
    occurrences = defaultdict(set)
    for i, block in enumerate(blocks):
        for r in block:
            if (
                _source(r)
                and r["gap"] > 0.35
                and (
                    r["speaker"] == r["proposed"]
                    or (r["proposed"] or "").startswith("~")
                )
            ):
                occurrences[r["speaker"]].add(i)
    qualified = {
        n: _vectors(v)
        for n, v in groups.items()
        if len(occurrences[n]) >= 2 and _enough(v, c.alias_ms, c)
    }
    qualified = {n: v for n, v in qualified.items() if _coherent(v, c)}
    slots = {n: {(r["epoch"], r["slot"]) for r in group} for n, group in groups.items()}
    pairs = {}
    for x, y in combinations(sorted(qualified), 2):
        if x in registered and y in registered:
            continue
        if not slots[x] & slots[y]:
            continue
        if any(
            ((epoch, i) in slots[x] and (epoch, j) in slots[y])
            or ((epoch, j) in slots[x] and (epoch, i) in slots[y])
            for epoch, i, j in conflicts
        ):
            continue
        cross = qualified[x] @ qualified[y].T
        strength = min(float(np.median(cross.max(axis=k))) for k in (0, 1))
        if strength >= c.alias_cos:
            pairs[x, y] = strength
    # Complete linkage: do not merge A and C on the strength of A-B and B-C.
    parents = {n: n for n in groups}
    for (x, y), _ in sorted(pairs.items(), key=lambda item: -item[1]):
        a, b = parents[x], parents[y]
        if a == b:
            continue
        left = [n for n in parents if parents[n] == a]
        right = [n for n in parents if parents[n] == b]
        if any(tuple(sorted((i, j))) not in pairs for i in left for j in right):
            continue
        members = left + right
        root = min(members, key=lambda n: (n not in registered, -len(groups[n]), n))
        for n in members:
            parents[n] = root
    return {n: p for n, p in parents.items() if n != p}, pairs


def _blocks(rows, c):
    block = []
    last_vec = None
    for r in rows:
        good = _usable(r)
        v = np.asarray(r["sample"]["vec"]) if good and _source(r) else None
        if block and (
            not good
            or r["epoch"] != block[-1]["epoch"]
            or r["slot"] != block[-1]["slot"]
            or r["change"] != "none"
            or r["start"] - block[-1]["end"] > c.gap_ms
            or (v is not None and last_vec is not None and v @ last_vec < c.novel)
        ):
            yield block
            block = []
            last_vec = None
        if good:
            block.append(r)
            if v is not None:
                last_vec = v
    if block:
        yield block


def review(rows, registered=(), conflicts=(), rules=Rules()):
    """Create a proposed alias table and separate, uncommitted atomic block edits."""
    groups = defaultdict(list)
    end = -1
    for r in rows:
        if r["start"] < end or r["end"] <= r["start"]:
            raise ValueError("need time-ordered, disjoint atomic spans")
        end = r["end"]
        if (
            _usable(r)
            and _source(r)
            and r["gap"] > 0.35
            and r["speaker"] != "UNKNOWN"
            and (r["speaker"] == r["proposed"] or (r["proposed"] or "").startswith("~"))
        ):
            groups[r["speaker"]].append(r)
    blocks = list(_blocks(rows, rules))
    aliases, pairs = _aliases(groups, set(registered), conflicts, rules, blocks)
    result = dict(aliases=aliases, actions=[], examined=0)
    for n, parent in aliases.items():
        result["actions"].append(
            dict(
                op="MERGE",
                source=n,
                target=parent,
                strength=pairs[tuple(sorted((n, parent)))],
            )
        )
    for block in blocks:
        if len({r["round_id"] for r in block}) < rules.min_lines:
            continue
        result["examined"] += 1
        sources = [r for r in block if _source(r)]
        if not _enough(sources, rules.min_ms, rules):
            continue
        query = _vectors(sources)
        if not _coherent(query, rules):
            continue
        start, stop = block[0]["start"], block[-1]["end"]
        owners = {r["speaker"] for r in block}
        if len(owners) != 1 or "UNKNOWN" in owners:
            continue
        old = next(iter(owners))
        if old in aliases or old in aliases.values():
            continue
        # Exclude the entire block from every gallery. Never use a prototype
        # containing part of the block, or a previously proposed edit.
        scores = {}
        unknown_rival = False
        for name, items in groups.items():
            refs = [r for r in items if r["end"] <= start or r["start"] >= stop]
            if not _enough(refs, rules.min_ms, rules):
                unknown_rival = True
                continue
            refs = _vectors(refs)
            if not _coherent(refs, rules):
                unknown_rival = True
                continue
            # Second-best source requires corroboration from distinct snippets.
            scores[name] = np.partition(query @ refs.T, -2, axis=1)[:, -2]
        if old not in scores:
            continue
        current = scores[old]
        ranked = sorted(
            ((float(np.median(v)), n) for n, v in scores.items()), reverse=True
        )
        best, name = ranked[0]
        if (
            best < rules.novel
            and not unknown_rival
            and not registered
            and np.max(current) < rules.novel
        ):
            op = "SPLIT"
            target = f"@review-{block[0]['round_id']}-{block[0]['first']}"
            support = 1.0
        elif (
            name != old
            and best >= rules.alias_cos
            and best - ranked[1][0] >= rules.min_advantage
            and name not in aliases
            and name not in aliases.values()
        ):
            support = float(np.mean(scores[name] - current >= rules.min_advantage))
            if support < rules.support:
                continue
            op, target = "REASSIGN", name
        else:
            continue
        result["actions"].append(
            dict(
                op=op,
                source=old,
                target=target,
                start=start,
                end=stop,
                support=support,
                old_score=float(np.median(current)),
                best_score=best,
                units=[
                    dict(round_id=r["round_id"], first=r["first"], stop=r["stop"])
                    for r in block
                ],
            )
        )
    return result


def project(rows, report):
    """Return detached minutes labels, never mutate input rows or apply edits online."""

    def key(r):
        return r["round_id"], r["first"], r["stop"]

    edits = {}
    for action in report["actions"]:
        if action["op"] == "MERGE":
            continue
        for unit in action["units"]:
            if key(unit) in edits:
                raise ValueError("conflicting block proposals")
            edits[key(unit)] = action
    result = []
    for r in rows:
        old = r["speaker"]
        name = report["aliases"].get(old, old)
        edit = edits.pop(key(r), None)
        if edit:
            if old != edit["source"] or name != old:
                raise ValueError("stale block proposal")
            name = edit["target"]
        result.append(
            dict(
                round_id=r["round_id"],
                first=r["first"],
                stop=r["stop"],
                start=r["start"],
                end=r["end"],
                speaker=name,
            )
        )
    if edits:
        raise ValueError("unpaired block proposal")
    return result
