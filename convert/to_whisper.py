#!/usr/bin/env python3
"""JSONL for fine-tuning Whisper: OUT/train.jsonl and OUT/test.jsonl, of {"audio": path, "text": …, "duration": seconds}."""

from __future__ import annotations

import sys

from _common import ConvertError, load, new_folder, parser, run, write_jsonl

RATE = 16_000


def resampler():
    """A function that writes one file as 16 kHz mono 16-bit WAV."""
    try:
        import soundfile
        import soxr
    except ImportError as e:
        raise ConvertError(f"--resample needs {e.name}: pip install soundfile soxr. Without --resample the audio is used as it is, and most Whisper trainers resample it themselves") from None

    def resample(source, dest) -> None:
        samples, rate = soundfile.read(source, dtype="float32", always_2d=True)
        soundfile.write(dest, soxr.resample(samples.mean(axis=1), rate, RATE).clip(-1, 1), RATE, subtype="PCM_16")

    return resample


def convert(args) -> None:
    resample = resampler() if args.resample else None
    splits = load(args.folder, args.text, args.skip_gaps, args.removed)
    out = new_folder(args.out).resolve()
    for split, group in splits.items():
        rows = []
        for r in group:
            path = r["path"]
            if resample:
                path = out / "audio" / f"{r['id']}.wav"
                path.parent.mkdir(exist_ok=True)
                resample(r["path"], path)
            rows.append({"audio": str(path), "text": r["text"], "duration": r["duration"]})
        write_jsonl(out / f"{split}.jsonl", rows)


if __name__ == "__main__":
    p = parser("Make JSONL for fine-tuning Whisper of a downloaded slice.")
    p.add_argument("--resample", action="store_true", help="also write the audio as 16 kHz WAV, what Whisper takes (needs soundfile and soxr). Otherwise it's named where it is, as recorded")
    sys.exit(run(convert, p.parse_args()))
