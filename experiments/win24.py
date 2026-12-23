"""Paired, media- and availability-ordered Win24 replay. Truth only enters score()."""

import argparse
import json
from collections import Counter
from pathlib import Path
import wave

import numpy as np

from streamid import Config, LiveOptions, RealtimeSession, ResNet34LM, Step, Patch


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected 16k mono PCM16 WAV")
        return (
            np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32)
            / 32768
        )


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def step_record(step, at_ms):
    """Serialize a completed Step at its true availability, not media end."""
    return dict(
        kind="step",
        at_ms=at_ms,
        epoch=step.epoch,
        seq=step.seq,
        start=step.start,
        new=step.new.tolist(),
        patches=[
            dict(
                start=p.start,
                probs=p.probs.tolist(),
                valid=None if p.valid is None else p.valid.tolist(),
            )
            for p in step.patches
        ],
    )


def replay(samples, events, encoder, enroll, options, config=None):
    # This replay is deliberately independent of the scoring reference.
    now = [0]
    s = RealtimeSession(encoder, config=config, options=options, clock=lambda: now[0])
    for name, audio in enroll.items():
        s.bank.enroll(name, audio)
    rows = {}

    def deliver(batch):
        for e in batch:
            key = str(e["round_id"])
            row = rows.setdefault(key, dict(first_ms=now[0], updates=[]))
            if "freeze_ms" in row:
                raise AssertionError("post-freeze edit")
            # One speaker per round, duration-weighted projection; tie: earliest.
            duration = Counter()
            for seg in e["segments"]:
                duration[seg["speaker"]] += seg["end_ms"] - seg["start_ms"]
            label = duration.most_common(1)[0][0]
            if not row["updates"] or row["updates"][-1][1] != label:
                row["updates"].append([now[0], label])
            if e["final"]:
                row["freeze_ms"] = now[0]

    done = False
    for e in events:
        t = e["at_ms"]
        if done or type(t) is not int or t < now[0]:
            raise ValueError("bad event order")
        while s.deadline is not None and s.deadline <= t:
            now[0] = s.deadline
            deliver(s.tick())
        now[0] = t
        kind = e["kind"]
        if kind == "audio":
            end = e["end_sample"]
            if type(end) is not int or not s.audio.end < end <= len(samples):
                raise ValueError("bad PCM watermark")
            s.push_audio(samples[s.audio.end : end], s.audio.end)
        elif kind == "step":
            patches = tuple(
                Patch(p["start"], p["probs"], p.get("valid")) for p in e["patches"]
            )
            deliver(
                s.step(
                    Step(
                        e["epoch"],
                        e["seq"],
                        e["start"],
                        np.asarray(e["new"], np.float32),
                        patches,
                    )
                )
            )
        elif kind == "asr":
            deliver(s.submit(e["round_id"], e["words"]))
        elif kind == "pressure":
            s.set_pressure(e["busy"])
        elif kind == "seal":
            if (
                s.audio.end != len(samples)
                or abs(s.activity.end * 160 - len(samples)) > 160
            ):
                raise ValueError("incomplete media or EOS drift")
            s.seal_activity()
            deliver(s.refresh())
        elif kind == "finish":
            if not s.eos:
                raise ValueError("seal the audio before finish")
            deliver(s.finish())
            done = True
        else:
            raise ValueError(f"unknown event: {kind}")
    if not done or not rows or any("freeze_ms" not in row for row in rows.values()):
        raise ValueError("incomplete event stream")
    return dict(rows=rows, counters=dict(s.stats))


def score(a, b, ref):
    if not a or a.keys() != b.keys() or a.keys() != ref.keys():
        raise ValueError("reference must cover all and only the input rounds")
    stats = Counter(
        n=len(a), baseline=0, correct=0, first=0, fix=0, brk=0, wrong_to_wrong=0
    )
    for key, x in a.items():
        y = b[key]
        truth = ref[key]
        if (
            not isinstance(truth, str)
            or truth == "UNKNOWN"
            or truth.startswith("~")
            or not truth
        ):
            raise ValueError("use fixed confirmed reference identities")
        before = x["updates"][-1][1]
        after = y["updates"][-1][1]
        stats["baseline"] += int(before == truth)
        stats["correct"] += int(after == truth)
        stats["first"] += int(y["updates"][0][1] == truth)
        if before != after:
            stats[
                (
                    "fix"
                    if truth == after
                    else "brk" if truth == before else "wrong_to_wrong"
                )
            ] += 1
    assert stats["correct"] - stats["baseline"] == stats["fix"] - stats["brk"]
    return stats


def demo():
    """Handcrafted slot changes, not a quality benchmark."""

    def encoder(x):
        return np.bincount(np.rint(x * 100).astype(int), minlength=256).astype("f")

    def p(n, k):
        z = np.full((n, 8), 0.01, "f")
        z[:, k] = 0.99
        return z

    def events():
        for i in range(12):
            t = (i + 1) * 1000
            yield dict(kind="audio", at_ms=t, end_sample=t * 16)
            patches = (Patch(600, p(30, 1)),) if i in (7, 8) else ()
            yield step_record(
                Step(0, i, i * 100, p(100, 0 if i == 6 else i % 2), patches), t
            )
            yield dict(
                kind="asr",
                at_ms=t,
                round_id=i,
                words=[
                    dict(text="字", start_ms=t - 1000, end_ms=t - 700 if i == 6 else t)
                ],
            )
        yield dict(kind="seal", at_ms=12100)
        yield dict(kind="finish", at_ms=12500)

    samples = np.concatenate(
        [np.full(16000, 0.02 if i == 6 or i % 2 else 0.01, "f") for i in range(12)]
    )
    return samples, events, encoder, {"A": samples[:16000], "B": samples[16000:32000]}


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    profiles = dict(
        append=LiveOptions(),
        observe=LiveOptions(history="observe"),
        fifo=LiveOptions(history="apply"),
        stable=LiveOptions(history="apply", gate="stable"),
    )
    totals = {k: Counter() for k in profiles}
    config = Config.load(args.config) if args.config else None
    if args.demo:
        entries = [dict(id="demo")]
        samples, event_factory, encoder, enroll = demo()
    else:
        if not args.resnet:
            raise ValueError("--resnet is required on real audio")
        encoder = ResNet34LM.load(args.resnet, args.device)
        entries = jsonl(args.manifest)
        root = args.manifest.parent
    seen = set()
    for i, entry in enumerate(entries):
        name = entry["id"]
        if name in seen:
            raise ValueError("duplicate meeting")
        seen.add(name)
        if not args.demo:
            samples = read_wav(root / entry["wav"])
            enroll = {k: read_wav(root / v) for k, v in entry.get("enroll", {}).items()}

            def event_factory():
                return jsonl(root / entry["events"])

        trials = {
            k: replay(samples, event_factory(), encoder, enroll, o, config)
            for k, o in profiles.items()
        }
        if trials["observe"]["rows"] != trials["append"]["rows"]:
            raise AssertionError("observe changed the ledger")
        if not trials["observe"]["counters"].get("patch_frames"):
            raise ValueError("unsupported or absent FIFO evidence")
        if args.demo:
            ref = {str(j): "B" if j == 6 or j % 2 else "A" for j in range(12)}
        else:
            ref = json.loads((root / entry["reference"]).read_text(encoding="utf8"))
        for key, data in trials.items():
            data["scores"] = score(trials["append"]["rows"], data["rows"], ref)
            totals[key].update(data["scores"])
        (args.out / f"{i:05d}.json").write_text(
            json.dumps(dict(id=name, trials=trials), ensure_ascii=False),
            encoding="utf8",
        )
    if not seen:
        raise ValueError("empty manifest")
    summary = dict(
        simulated=args.demo,
        meetings=len(seen),
        profiles={
            k: dict(
                v,
                accuracy_pct=100 * v["correct"] / v["n"],
                delta_pp=100 * (v["fix"] - v["brk"]) / v["n"],
            )
            for k, v in totals.items()
        },
    )
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resnet")
    run(parser.parse_args())
