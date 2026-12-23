"""Build a paired local manifest without passing any evaluation groups to models."""

import argparse
import json
import os
from pathlib import Path
import re

from streamid.replay import _private_open


def build(root, output, groups):
    files = sorted((root / "rows").glob("*.jsonl"))
    if not files:
        raise ValueError("expected rows/<meeting>.jsonl")
    keys = {f.stem for f in files}
    for tag, subset in groups.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", tag)
            or not isinstance(subset, list)
            or any(not isinstance(k, str) for k in subset)
            or not set(subset) <= keys
        ):
            raise ValueError(f"expected a JSON list of known meeting keys for {tag}")
    entries = []
    for rows in files:
        name = rows.stem
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"invalid meeting ID {name}")
        item = dict(
            id=name, groups=[tag for tag, subset in groups.items() if name in subset]
        )
        for field, path in (
            ("wav", root / "aud" / (name + ".wav")),
            ("rows", rows),
            ("reference", root / "ref" / (name + ".json")),
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
            item[field] = os.path.relpath(path, output.parent)
        entries.append(item)
    with open(output, "x", encoding="utf8", opener=_private_open) as f:
        for item in entries:
            print(json.dumps(item, ensure_ascii=False), file=f)
    return len(entries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--group", action="append", nargs=2, metavar=("NAME", "JSON"), default=[]
    )
    args = p.parse_args()
    groups = {k: json.loads(Path(v).read_text(encoding="utf8")) for k, v in args.group}
    if len(groups) != len(args.group):
        p.error("duplicate group name")
    print(build(args.root, args.out, groups), "meetings")


if __name__ == "__main__":
    main()
