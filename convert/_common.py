"""What the converters share: reading a downloaded folder, choosing a transcript, and where to write."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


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
    return p


def load(folder: Path, text: str = "spoken", skip_gaps: bool = False) -> dict[str, list[dict]]:
    """The clips by split ("train", "test"), each with `text` as chosen and `path`, its audio. The splits are kept apart in every layout, so test clips aren't trained on by accident."""
    manifest = folder / "manifest.jsonl"
    if not manifest.exists():
        raise ConvertError(f"there's no {manifest}: give the folder r2t_download.py get made")
    splits: dict[str, list[dict]] = {}
    empty = gaps = 0
    with manifest.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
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
