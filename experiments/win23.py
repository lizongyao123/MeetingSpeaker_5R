"""Run paired window experiments once, then sweep decisions without a GPU."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib
import json
from pathlib import Path
import re
import tempfile

from streamid.fusion import POLICIES
from streamid.models import Nemotron
from streamid.replay import _private_open
from streamid.rolling import WindowConfig, FrameReviewer
from .win22_rows import run
from .win23_metrics import validate, measure, report


def save(path, obj):
    with open(path, "x", encoding="utf8", opener=_private_open) as f:
        json.dump(obj, f, allow_nan=False, ensure_ascii=False)


def jsonl(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]


def jobs(args):
    if args.from_traces:
        root = args.from_traces
        index = json.loads((root / "index.json").read_text(encoding="utf8"))
        for name in index:
            if Path(name).name != name or not name.endswith(".trace.json"):
                raise ValueError("invalid trace filename")
            yield json.loads((root / name).read_text(encoding="utf8"))
        return
    if args.demo:
        from .win22_smoke import fixture, build_reviewer

        with tempfile.TemporaryDirectory() as directory:
            wav, rows, truth = fixture(Path(directory))
            yield from capture(
                args, "demo", wav, rows, build_reviewer(None), lambda: truth
            )
        return
    base = args.manifest.parent
    ids = set()
    for item in jsonl(args.manifest):
        name = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ids:
            raise ValueError(
                "need unique meeting IDs containing letters, digits, _ or -"
            )
        ids.add(name)
        wav = base / item["wav"]
        rows_path = base / item["rows"]

        # Use a separate plugin context per meeting and arm. No reference passed.
        def make(profile):
            if args.plugin:
                plugin = importlib.import_module(args.plugin)
                context = argparse.Namespace(
                    wav=str(wav),
                    rows=rows_path,
                    config=str(args.config),
                    device=args.device,
                    window_s=profile.window_s,
                    hop_s=profile.hop_s,
                    warmup_s=profile.warmup_s,
                    right_context_s=profile.right_context_s,
                    profile=profile,
                    meeting_id=name,
                    plugin=args.plugin,
                    nemotron=None,
                )
                return plugin.build_reviewer(context)
            return FrameReviewer(model.offline)

        if args.nemotron and len(ids) == 1:
            model = Nemotron.load(args.nemotron, args.device)

        def truth():
            if item.get("reference"):
                return json.loads((base / item["reference"]).read_text(encoding="utf8"))

        for job in capture(args, name, wav, jsonl(rows_path), None, truth, make):
            job["groups"] = item.get("groups", [])
            yield job


def capture(args, name, wav, rows, reviewer, truth, make=None):
    for size in args.windows:
        adaptive = size == "auto"
        profile = WindowConfig.load(
            args.config,
            window_s=300 if adaptive else int(size),
            short_window_s=120 if adaptive else 0,
            hop_s=args.hop_s,
            warmup_s=args.warmup_s,
            right_context_s=args.right_context_s,
            trace_proposals=True,
            keep_overlaps=True,
        )
        backend = make(profile) if make else reviewer
        events, log = run(wav, rows, profile, backend)
        yield dict(meeting=name, window=size, events=events, log=log, reference=truth())


def process(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    index = []
    totals = defaultdict(Counter)
    signatures = {}
    meetings = defaultdict(set)
    for job in jobs(args):
        name, size = job["meeting"], job["window"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not re.fullmatch(
            r"auto|[1-9][0-9]*", size
        ):
            raise ValueError("invalid meeting or window")
        if name in meetings[size]:
            raise ValueError("duplicate meeting/window")
        meetings[size].add(name)
        groups = job.get("groups", [])
        if (
            not isinstance(groups, list)
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", g) for g in groups)
            or len(groups) != len(set(groups))
        ):
            raise ValueError("invalid evaluation groups")
        events, log = job["events"], job["log"]
        rows, cfg = validate(events, log)
        fixed = job["reference"]
        truth = None
        if fixed is not None:
            if not isinstance(fixed, dict):
                raise ValueError("reference must be a JSON object keyed by sn")
            truth = {(int(k), 0, 1): v for k, v in fixed.items()}
            if (
                len(truth) != len(fixed)
                or set(truth) != set(rows)
                or any(
                    not isinstance(v, str) or not v or v == "UNKNOWN"
                    for v in truth.values()
                )
            ):
                raise ValueError("require one fixed reference ID per original sn")
        signature = (
            cfg.hop_s,
            cfg.warmup_s,
            cfg.right_context_s,
            log[-1]["end_ms"],
            events,
            groups,
            fixed,
        )
        if signatures.setdefault(name, signature) != signature:
            raise ValueError("input rows, references or schedule differ across windows")
        prefix = f"{name}.w{size}"
        if not args.from_traces:
            filename = prefix + ".trace.json"
            save(root / filename, job)
            index.append(filename)
        trials = {}
        for policy in args.policies:
            for margin in args.margins:
                counts, edits = measure(rows, log, truth, policy, margin, cfg)
                label = f"w{size}.{policy}.{margin:g}"
                totals[label].update(counts)
                for group in groups:
                    totals[group + "/" + label].update(counts)
                trials[label] = dict(metrics=report(counts), edits=edits)
        save(root / (prefix + ".results.json"), trials)
        print(prefix, "verified", len(rows), "units", flush=True)
    if not totals or any(group != set(signatures) for group in meetings.values()):
        raise ValueError("empty or unpaired experiment")
    result = {k: report(v) for k, v in totals.items()}
    save(root / "summary.json", result)
    fields = sorted({k for v in result.values() for k in v})
    with open(
        root / "summary.csv",
        "x",
        encoding="utf-8-sig",
        newline="",
        opener=_private_open,
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["experiment"] + fields)
        writer.writeheader()
        for label, values in result.items():
            writer.writerow(dict(experiment=label, **values))
    if index:
        save(root / "index.json", index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--from-traces", type=Path)
    source.add_argument("--demo", action="store_true")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--plugin")
    model.add_argument("--nemotron")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", type=Path, default=Path("rolling_win23.yaml"))
    parser.add_argument("--windows", nargs="+")
    parser.add_argument("--hop-s", type=int)
    parser.add_argument("--warmup-s", type=int)
    parser.add_argument("--right-context-s", type=int)
    parser.add_argument(
        "--policies", nargs="+", choices=POLICIES, default=list(POLICIES)
    )
    parser.add_argument("--margins", nargs="+", type=float, default=[0, 0.2, 0.5])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.manifest) != bool(args.plugin or args.nemotron):
        parser.error(
            "manifest requires --plugin or --nemotron, demo and replay require neither"
        )
    if args.from_traces and any(
        x is not None
        for x in (args.windows, args.hop_s, args.warmup_s, args.right_context_s)
    ):
        parser.error("a saved trace fixes windows and timing")
    args.windows = args.windows or ["60", "120", "300", "auto"]
    if any(not re.fullmatch(r"auto|[1-9][0-9]*", s) for s in args.windows):
        parser.error("choose positive integer seconds or auto")
    if (
        any(not 0 <= x <= 1 for x in args.margins)
        or len(set(f"{x:g}" for x in args.margins)) != len(args.margins)
        or len(set(args.policies)) != len(args.policies)
        or len(set(args.windows)) != len(args.windows)
    ):
        parser.error("invalid or duplicate experiment")
    process(args)


if __name__ == "__main__":
    main()
