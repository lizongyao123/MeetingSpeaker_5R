"""Opt-in, ordered L2 recording and CPU replay. Contains biometric data, no PCM/text."""

import argparse
from dataclasses import asdict, replace
import json
from collections import Counter

import numpy as np

from .bank import Config, Profile, Sample
from .session import Session, Word


def _vec(value):
    v = np.asarray(value, dtype=np.float32)
    if v.shape != (256,) or not np.isclose(np.linalg.norm(v), 1.0, atol=1e-5):
        raise ValueError("bad recorded embedding")
    return v


def _labels(events):
    return [
        dict(
            round_id=e["round_id"],
            revision=e["revision"],
            final=e["final"],
            segments=[
                {k: v for k, v in t.items() if k != "text"} for t in e["segments"]
            ],
        )
        for e in events or ()
    ]


class _Tape:
    def __init__(self, playback=False):
        self.playback = playback
        self.frozen = []
        self.begin({})

    def begin(self, record):
        self.vectors = record.get("vectors", {})
        self.checks = record.get("checks", {})
        self.frozen = []

    def vector(self, key, wave, bank):
        index = "%s:%s" % key
        if self.playback:
            if index not in self.vectors:
                raise ValueError(f"missing embedding for {index} at this step")
            v = self.vectors[index]
            return _vec(v) if v is not None else None
        v = bank.embed(wave) if np.any(wave) else None
        self.vectors[index] = v.tolist() if v is not None else None
        return v

    def verify(self, ref, s, engine):
        reg = next((k for k, p in engine.bank.profiles.items() if p.reg is ref), None)
        key = json.dumps([reg, ref.a, ref.b, s.a, s.b])
        if self.playback:
            if key not in self.checks:
                raise ValueError(f"missing comparison for {key} at this step")
            return self.checks[key]
        flag = engine.compare(ref.audio.copy(), s.audio.copy())
        self.checks[key] = None if flag is None else bool(flag)
        return flag

    def freeze(self, r, turns, engine):
        for t in turns:
            if t.rid != r.rid:
                continue
            s = t.sample
            self.frozen.append(
                dict(
                    round_id=r.rid,
                    first=t.index,
                    stop=t.index + len(t.words),
                    start=t.a,
                    end=t.b,
                    speaker=t.label,
                    epoch=t.epoch,
                    slot=t.slot,
                    change=t.change,
                    overlap=t.overlap,
                    solo=t.solo,
                    blocked=t.blocked,
                    complete=t.complete,
                    read_only=t.prior_only,
                    vp_state=t.vp_state,
                    proposed=t.proposed,
                    bank_version=t.bank_at_score,
                    gap=t.gap,
                    overloaded=engine.overloaded,
                    gallery=list(t.gallery_ids),
                    retrieval=list(t.retrieval),
                    candidates=list(t.evidence),
                    boundary_ids=dict(t.boundary_ids),
                    matches=[m.report() for m in t.matches],
                    sample=None if not s else dict(a=s.a, b=s.b, vec=s.vec.tolist()),
                )
            )


class Recorder:
    """Wrap a fresh Session after enrollment. Send every subsequent input through this object."""

    def __init__(self, session, sink):
        b = session.bank
        if (
            session.audio.end
            or session.activity.end
            or session.last_id != -1
            or session.epoch
            or session.closed
            or session.eos
            or session.pressure
            or session._tape is not None
            or session.c.extra_embeddings
            or b.pending
            or b.version != len(b.profiles)
            or any(not p.reg or p.samples for p in b.profiles.values())
        ):
            raise ValueError(
                "record a fresh, zero-extra session after initial enrollment"
            )
        self.engine = session
        self.sink = sink
        self.index = 0
        self.version = b.version
        self.tape = session._tape = _Tape()
        sink(
            dict(
                kind="start",
                schema=1,
                config=asdict(session.c),
                compare=session.compare is not None,
                enroll=[
                    dict(name=k, a=p.reg.a, vec=p.reg.vec.tolist())
                    for k, p in b.profiles.items()
                ],
            )
        )

    @property
    def activity(self):
        return self.engine.activity

    def _call(self, kind, params, *args, **kwargs):
        if self.engine.bank.version != self.version:
            raise ValueError("unrecorded external gallery mutation")
        self.tape.begin({})
        result = getattr(self.engine, kind)(*args, **kwargs)
        self.index += 1
        self.version = self.engine.bank.version
        self.sink(
            dict(
                seq=self.index,
                kind=kind,
                params=params,
                vectors=self.tape.vectors,
                checks=self.tape.checks,
                events=_labels(result),
                frozen=self.tape.frozen,
                version=self.version,
            )
        )
        return result

    def push_audio(self, x, start_sample=None):
        return self._call("push_audio", dict(samples=len(x)), x, start_sample)

    def push_activity(self, probs, start_frame=None, *, stable_until_ms=None):
        return self._call(
            "push_activity",
            dict(
                p=np.asarray(probs, dtype=np.float32).tolist(), stable=stable_until_ms
            ),
            probs,
            start_frame,
            stable_until_ms=stable_until_ms,
        )

    def submit(self, round_id, words):
        ws = [w if isinstance(w, Word) else Word(**w) for w in words]
        return self._call(
            "submit",
            dict(rid=round_id, words=[[w.start_ms, w.end_ms, w.change] for w in ws]),
            round_id,
            ws,
        )

    def refresh(self):
        return self._call("refresh", {})

    def advance_watermark(self, stable_until_ms):
        return self._call(
            "advance_watermark", dict(ms=stable_until_ms), stable_until_ms
        )

    def set_pressure(self, busy):
        return self._call("set_pressure", dict(busy=bool(busy)), busy)

    def reset_slots(self):
        return self._call("reset_slots", {})

    def seal_activity(self):
        return self._call("seal_activity", {})

    def finish(self):
        return self._call("finish", {})


def _forbidden(*args):
    raise RuntimeError("L2 replay must never call a model")


def replay(records, *, weak_recall=None):
    """Stream commands in arrival order. No look-ahead into subsequent vector batches."""
    records = iter(records)
    head = next(records, {})
    if head.get("kind") != "start" or head.get("schema") != 1:
        raise ValueError("missing L2 header")
    c = Config(**head["config"])
    if c.extra_embeddings:
        raise ValueError("unsupported optional embedding path")
    if weak_recall is not None:
        c = replace(c, weak_recall=weak_recall)
    engine = Session(_forbidden, _forbidden if head["compare"] else None, c)
    tape = engine._tape = _Tape(True)
    for r in head["enroll"]:
        v = _vec(r["vec"])
        s = Sample(r["a"], 0, v, np.empty(0))
        name = r["name"]
        engine.bank.profiles[name] = Profile(name, s, (), v[None], 0)
        engine.bank.version += 1
    frozen = []
    changes = []
    counts = Counter()
    conflicts = set()
    from .context import SlotHistory

    coactivity = SlotHistory(c)
    tail = np.empty((0, c.slots), dtype=np.float32)
    for seq, record in enumerate(records, 1):
        if record["seq"] != seq or engine.closed:
            raise ValueError("broken L2 event sequence")
        tape.begin(record)
        k, p = record["kind"], record["params"]
        if k == "push_audio":
            if not 0 <= p["samples"] <= len(engine.audio.data):
                raise ValueError("bad audio length")
            events = engine.push_audio(np.zeros(p["samples"], dtype=np.float32))
        elif k == "push_activity":
            probs = np.asarray(p["p"], dtype=np.float32).reshape(-1, c.slots)
            events = engine.push_activity(probs, stable_until_ms=p["stable"])
            if len(probs):
                combined = np.vstack([tail, probs])
                coactivity.overlap(combined, (engine.activity.end - len(combined)) * 10)
                tail = combined[-max(1, (c.min_switch_ms + 9) // 10) :].copy()
                conflicts.update((engine.epoch, i, j) for i, j in coactivity.conflicts)
        elif k == "submit":
            events = engine.submit(p["rid"], [Word("_", *w) for w in p["words"]])
        elif k == "advance_watermark":
            events = engine.advance_watermark(p["ms"])
        elif k == "set_pressure":
            events = engine.set_pressure(p["busy"])
        elif k in ("refresh", "reset_slots", "seal_activity", "finish"):
            events = getattr(engine, k)()
        else:
            raise ValueError(f"unknown event {k}")
        if k == "reset_slots":
            coactivity = SlotHistory(c)
            tail = np.empty((0, c.slots), dtype=np.float32)
        expected = record["frozen"]
        if weak_recall is None:
            if (
                record["events"] != _labels(events)
                or record["version"] != engine.bank.version
                or json.dumps(expected, sort_keys=True)
                != json.dumps(tape.frozen, sort_keys=True)
            ):
                raise ValueError(f"reproduction diverged at event {seq} ({k})")
        if len(expected) != len(tape.frozen):
            raise ValueError("incompatible segmentation")
        for a, b in zip(expected, tape.frozen):
            if any(a[x] != b[x] for x in ("round_id", "first", "stop", "start", "end")):
                raise ValueError("unpaired unit")
            if a["speaker"] != b["speaker"]:
                changes.append(
                    dict(
                        round_id=b["round_id"],
                        first=b["first"],
                        stop=b["stop"],
                        old=a["speaker"],
                        new=b["speaker"],
                    )
                )
            counts[b["vp_state"]] += 1
            if b["boundary_ids"] and b["vp_state"] == "weak":
                counts["weak_added"] += 1
        frozen.extend(tape.frozen)
    if not engine.closed:
        raise ValueError("truncated L2 stream")
    return dict(
        rows=frozen,
        changes=changes,
        stats=dict(counts),
        calls=engine.stats,
        registered=[e["name"] for e in head["enroll"]],
        conflicts=sorted(conflicts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal")
    parser.add_argument("--weak-recall", choices=("on", "off"))
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument(
        "--minutes", help="write separate projected labels to a new JSON file"
    )
    parser.add_argument("--reference", help="fixed reference JSON with mapped IDs")
    args = parser.parse_args()
    with open(args.journal, encoding="utf8") as f:
        report = replay(map(json.loads, f))
        baseline = report["rows"]
        if args.weak_recall:
            f.seek(0)
            report = replay(map(json.loads, f), weak_recall=args.weak_recall == "on")
    rows = report.pop("rows")
    if args.blocks or args.minutes:
        from .blocks import review, project

        report["review"] = review(rows, report["registered"], report["conflicts"])
        minutes = project(rows, report["review"])
        if args.minutes:
            with open(args.minutes, "x", encoding="utf8") as out:
                json.dump(minutes, out, ensure_ascii=False)
    if args.reference:
        with open(args.reference, encoding="utf8") as f:
            reference = json.load(f)
            report["metrics"] = evaluate(rows, reference)
            report["online_delta"] = paired(baseline, rows, reference)
            if args.blocks or args.minutes:
                report["minutes_delta"] = paired(rows, minutes, reference)
    report["units"] = len(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def paired(before, after, reference):
    def by_key(rows):
        values = {(r["round_id"], r["first"], r["stop"]): r["speaker"] for r in rows}
        if len(values) != len(rows):
            raise ValueError("duplicate unit")
        return values

    old, new, truth = map(by_key, (before, after, reference))
    if old.keys() != new.keys() or old.keys() != truth.keys():
        raise ValueError("unpaired unit")
    fix = sum(old[k] != g == new[k] for k, g in truth.items())
    brk = sum(old[k] == g != new[k] for k, g in truth.items())
    return dict(
        fix=fix,
        brk=brk,
        net=fix - brk,
        pp=100 * (fix - brk) / len(old) if old else None,
    )


def evaluate(rows, reference):
    """One vote per fixed atomic unit. Never silently drop an unmatched unit."""

    def key(r):
        return r["round_id"], r["first"], r["stop"]

    expected = {key(r): r["speaker"] for r in reference}
    if (
        len(expected) != len(reference)
        or len(rows) != len(reference)
        or set(expected) != set(map(key, rows))
    ):
        raise ValueError("reference must exactly cover fixed atomic units")
    counts = Counter(
        dict(gallery=0, queried=0, top1=0, top3=0, candidate=0, correct=0, unknown=0)
    )
    causes = Counter()
    for row in rows:
        gold = expected[key(row)]
        if (
            not isinstance(gold, str)
            or not gold
            or gold == "UNKNOWN"
            or gold.startswith(("~", "@"))
        ):
            raise ValueError("need an independent known reference mapping")
        ranked = row["retrieval"]
        counts["gallery"] += gold in row["gallery"]
        counts["queried"] += row["sample"] is not None
        if row["speaker"] != gold:
            if not row["complete"] or row["blocked"] == "backpressure":
                cause = "not_ready"
            elif gold in row["candidates"]:
                cause = "lost_in_decision"
            elif gold not in row["gallery"]:
                cause = "absent_from_gallery"
            elif gold in ranked:
                cause = "top3_filtered"
            elif row["sample"] is None:
                cause = "missing_sample"
            else:
                cause = "outside_top3"
            causes[cause] += 1
        counts["top1"] += gold in ranked[:1]
        counts["top3"] += gold in ranked[:3]
        counts["candidate"] += gold in row["candidates"]
        counts["provisional"] += any(k.startswith("~") for k in row["candidates"])
        counts["correct"] += gold == row["speaker"]
        counts["unknown"] += row["speaker"] == "UNKNOWN"
    return dict(units=len(rows), error_stage=dict(causes), **counts)


if __name__ == "__main__":
    main()
