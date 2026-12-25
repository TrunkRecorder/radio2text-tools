"""What the converters share: reading a downloaded folder, choosing a transcript, and where to write."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


# How long ago a folder may last have been checked for clips taken out of the dataset, days.
CHECKED = 30


class ConvertError(Exception):
    """Something that stops a conversion, said in words."""


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parser(what: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=what)
    p.add_argument("folder", type=Path, help="what r2t_download.py get made: manifest.jsonl and audio/")
    p.add_argument("--out", type=Path, required=True, help="a new folder to write to")
    p.add_argument(
        "--text",
        choices=["spoken", "written", "normalized"],
        default="spoken",
        help="which form of the transcript. spoken (the default) is every word as said, numbers in words and fillers kept: research says "
        "verbatim spoken-form labels train best. written is as it would be written (Engine 14). normalized is spoken without fillers and marks, for scoring",
    )
    p.add_argument("--skip-gaps", action="store_true", help="leave out clips with a stretch nobody could make out (which the spoken and written forms mark <unintelligible>)")
    p.add_argument(
        "--removed",
        type=Path,
        metavar="FILE",
        help="a newer list of the clips taken out of the dataset, to leave out, if the folder can't be checked where it is: what the site's /api/v1/datasets/removed answers",
    )
    return p


def taken_out(folder: Path, newer: Path | None = None) -> set[str]:
    """The clips not to use, by the last time that was asked. Refused if it's long ago: people ask for clips to be taken out, and copies are to go too."""
    path = newer or folder / "removed.json"
    how = f"run: python r2t_download.py clean --out {folder}   (or give a new list with --removed)"
    if not path.exists():
        raise ConvertError(f"there's no {path}, so nobody can say if clips in {folder} have been taken out of the dataset: {how}")
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
        clips = {c["id"] for c in said["clips"]}
        # (The site's own answer doesn't say when: it's as old as the file.)
        days = (time.time() - (said["checked_at"] / 1000 if "checked_at" in said else path.stat().st_mtime)) / 86400
    except (ValueError, KeyError, TypeError) as e:
        raise ConvertError(f"{path} isn't a list of clips taken out ({e!r}): {how}") from None
    if days > CHECKED:
        raise ConvertError(f"{path} is {days:.0f} days old, and clips may have been taken out of the dataset since: {how}")
    return clips


def load(folder: Path, text: str = "spoken", skip_gaps: bool = False, removed: Path | None = None) -> dict[str, list[dict]]:
    """The clips by split ("train", "test"), each with `text` as chosen and `path`, its audio. The splits are kept apart in every layout, so test clips aren't trained on by accident."""
    manifest = folder / "manifest.jsonl"
    if not manifest.exists():
        raise ConvertError(f"there's no {manifest}: give the folder r2t_download.py get made")
    splits: dict[str, list[dict]] = {}
    gone = taken_out(folder, removed)
    empty = gaps = out = near = 0
    with manifest.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["id"] in gone:
                out += 1
                continue
            if row["split"] == "near-test":
                near += 1
                continue
            if not row["audio_path"]:
                raise ConvertError("this was downloaded with --no-audio: get it again with its audio")
            path = (folder / row["audio_path"]).resolve()
            if not path.exists():
                raise ConvertError(f"{path} is missing: run the download again")
            if skip_gaps and any(t["gap"] for t in row["tokens"]):
                gaps += 1
            elif not row[f"text_{text}"].strip():
                empty += 1
            else:
                splits.setdefault(row["split"] or "train", []).append({**row, "text": row[f"text_{text}"], "path": path})
    if out:
        log(f"Left out {out} clips that have been taken out of the dataset")
    if near:
        log(f"Left out {near} clips that may be another recording of what a test clip is of")
    if gaps:
        log(f"Left out {gaps} clips with a stretch nobody could make out")
    if empty:
        log(f"Left out {empty} clips with no words in the {text} form")
    if not splits:
        raise ConvertError("no clips to convert")
    return splits


def new_folder(out: Path) -> Path:
    """Refuses a folder with anything in it: files left from another conversion would get into this one's training set."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ConvertError(f"{out} isn't empty: give a new folder")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"{path}: {len(rows)} clips")


def run(convert, args) -> int:
    try:
        convert(args)
    except (ConvertError, OSError) as e:
        log(str(e))
        return 1
    return 0
