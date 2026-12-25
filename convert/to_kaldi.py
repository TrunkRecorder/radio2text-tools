#!/usr/bin/env python3
"""Kaldi data folders: OUT/train/ and OUT/test/, each with wav.scp, text, utt2spk and spk2utt.

The speaker is the radio when one radio talks in the clip, else the clip itself (several people, or nobody knows who).
There is no `segments` file: each recording is one utterance, and Kaldi takes that from its absence.
"""

from __future__ import annotations

import shlex
import sys

from _common import load, log, new_folder, parser, run


def speaker(row: dict) -> str:
    units = {s["unit"] for s in row["speakers"]}
    # Radio numbers are only unique within a system; none or less means it wasn't known.
    if len(units) == 1 and (unit := units.pop()) and unit > 0:
        return f"{row['system_id']}_{unit}"
    return row["id"]


def convert(args) -> None:
    splits = load(args.folder, args.text, args.skip_gaps, args.removed)
    out = new_folder(args.out)
    for split, group in splits.items():
        wav, text, utt2spk, spk2utt = [], [], [], {}
        for r in group:
            spk = speaker(r)
            # Kaldi wants an utterance's name to begin with its speaker's, so that both sort the same way.
            utt = f"{spk}-{r['id']}"
            path = str(r["path"])
            wav.append(f"{utt} flac -c -d -s {shlex.quote(path)} |" if path.endswith(".flac") else f"{utt} {path}")
            text.append(f"{utt} {r['text']}")
            utt2spk.append(f"{utt} {spk}")
            spk2utt.setdefault(spk, []).append(utt)
        folder = out / split
        folder.mkdir()
        files = {"wav.scp": wav, "text": text, "utt2spk": utt2spk, "spk2utt": [f"{spk} {' '.join(sorted(utts))}" for spk, utts in spk2utt.items()]}
        for name, lines in files.items():
            # In the order of LC_ALL=C sort, which Kaldi checks for: by bytes, of the first field.
            lines.sort(key=lambda line: line.split(" ", 1)[0].encode())
            (folder / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        log(f"{folder}: {len(group)} utterances, {len(spk2utt)} speakers")


if __name__ == "__main__":
    sys.exit(run(convert, parser("Make Kaldi data folders of a downloaded slice. FLAC is read through the flac command, which has to be installed.").parse_args()))
