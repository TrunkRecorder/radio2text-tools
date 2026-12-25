#!/usr/bin/env python3
"""NeMo manifests: OUT/train.json and OUT/test.json, a line per clip of `audio_filepath`, `duration` and `text`."""

from __future__ import annotations

import sys

from _common import load, new_folder, parser, run, write_jsonl


def convert(args) -> None:
    splits = load(args.folder, args.text, args.skip_gaps, args.removed)
    out = new_folder(args.out)
    for split, group in splits.items():
        write_jsonl(out / f"{split}.json", [{"audio_filepath": str(r["path"]), "duration": r["duration"], "text": r["text"]} for r in group])


if __name__ == "__main__":
    sys.exit(run(convert, parser("Make NeMo manifests of a downloaded slice. The audio is named where it is.").parse_args()))
