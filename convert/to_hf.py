#!/usr/bin/env python3
"""A Hugging Face audiofolder: load_dataset("audiofolder", data_dir=OUT).

OUT/train/ and OUT/test/, each with its audio and a metadata.jsonl of `file_name`, `text` and the clip's other columns.
"""

from __future__ import annotations

import shutil
import sys

from _common import load, log, new_folder, parser, run, write_jsonl

# Where things were in the download, which means nothing here.
DROP = {"audio_path", "frames_path", "audio_member", "frames_member", "shard", "path", "text"}


def convert(args) -> None:
    splits = load(args.folder, args.text, args.skip_gaps, args.removed)
    out = new_folder(args.out)
    first = next(iter(splits.values()))[0]
    # Only plain values, and only columns with a value somewhere in every split: `datasets` works a column's type out from
    # each split's values, and refuses the folder if one split has only nulls where another has numbers.
    columns = [c for c in first if c not in DROP and not isinstance(first[c], (list, dict)) and all(any(r[c] is not None for r in group) for group in splits.values())]
    if left := [c for c in first if c not in DROP and c not in columns and not isinstance(first[c], (list, dict))]:
        log(f"Left out columns with no values in a split: {', '.join(left)}")
    for split, group in splits.items():
        folder = out / split
        folder.mkdir()
        for r in group:
            shutil.copyfile(r["path"], folder / r["path"].name)
        write_jsonl(folder / "metadata.jsonl", [{"file_name": r["path"].name, "text": r["text"], **{c: r[c] for c in columns}} for r in group])
    log(f'Load it with: datasets.load_dataset("audiofolder", data_dir="{out}")')
    if args.push:
        log(
            "To put it on the Hugging Face Hub (not done for you: you agreed to the dataset's terms, so check they allow it, and keep it private if unsure):\n"
            "  hf auth login\n"
            f"  hf upload {args.push} {out} --repo-type dataset --private"
        )


if __name__ == "__main__":
    p = parser("Make a Hugging Face audiofolder of a downloaded slice.")
    p.add_argument("--push", metavar="NAME/REPO", help="also print (never run) the commands that would put it on the Hub")
    sys.exit(run(convert, p.parse_args()))
