#!/usr/bin/env python3
"""Downloads from the radio2text dataset: a slice's list, and only the audio its clips need.

    export R2T_TOKEN=r2d_…                      # from the datasets page, once you've accepted the terms
    python r2t_download.py list
    python r2t_download.py get --release 2026.W52 --slice train --out radio \
        --filter 'audio_type == "digital" and snr >= 20 and system_state in ("VA", "MD")'
    python r2t_download.py clean --out radio    # now and then: deletes what's been taken out of the dataset since

or, from Python:

    from r2t_download import fetch
    rows = fetch("2026.W52", "train", "radio", filter='snr >= 20', limit=100)

Makes <out>/manifest.jsonl, a line per clip with every column and `audio_path` (relative to <out>), and <out>/audio/.
A download that stops goes on from where it was when it's run again. <out>/removed.json says which clips had been taken
out of the dataset when that was last asked; convert/ won't use a folder where that's long ago.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

import requests

DEFAULT_URL = "https://radio2text.com"
TRIES = 5
CHUNK = 1 << 16  # When a connection drops, what had come of the current chunk is lost, so it's small.
NAME = re.compile(r"[A-Za-z0-9_][\w.-]*")
RELEASE = re.compile(r"\d{4}\.W\d{2}(-[a-z0-9]{1,20})?")


class R2TError(Exception):
    """Something that stops the download, said in words."""


class Gone(R2TError):
    """The site gave it once, and doesn't any more (410): there's no use asking again."""


class FilterError(R2TError):
    """A filter that can't be read, or doesn't fit the columns."""


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ---- Filters: comparisons of a column with a value, joined by and, or, not and parentheses. Read by hand and never
# evaluated as Python, so a filter from anywhere can do nothing but choose rows.

LEX = re.compile(
    r"""\s*(?:(?P<number>-?\d+(?:\.\d+)?(?![\w.]))|(?P<string>"[^"]*"|'[^']*')|(?P<op>==|!=|<=|>=|<|>)|(?P<mark>[(),])|(?P<word>[A-Za-z_]\w*)|(?P<end>$))"""
)
ORDER = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
CONSTANTS = {"true": True, "false": False, "null": None, "none": None}


def _kind(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true or false"
    return "a number" if isinstance(value, (int, float)) else "text" if isinstance(value, str) else "a list"


class Filter:
    """`Filter('snr >= 20')(row)` is whether a row is wanted.

    A missing value equals only `null`, and is never more or less than anything: `snr < 10` leaves out clips whose
    SNR isn't known, and `snr == null` finds them.
    """

    def __init__(self, text: str):
        self.text = text
        self.columns: set[str] = set()
        self._items: list[tuple[str, str]] = []
        at = 0
        while at < len(text):
            m = LEX.match(text, at)
            if not m:
                raise FilterError(f"filter: can't read it from here: {text[at:].strip()[:40]}")
            if m.lastgroup != "end":
                self._items.append((m.lastgroup, m[m.lastgroup]))
            at = m.end()
        self._at = 0
        self._wanted = self._any(0)
        if self._at < len(self._items):
            raise FilterError(f'filter: "and" or "or" was expected before {self._peek()[1]}')

    def __call__(self, row: dict) -> bool:
        return self._wanted(row)

    def check(self, columns) -> None:
        if unknown := sorted(self.columns - set(columns)):
            raise FilterError(f"filter: no column {', '.join(unknown)}. There are: {', '.join(columns)}")

    def _peek(self) -> tuple[str, str]:
        return self._items[self._at] if self._at < len(self._items) else ("end", "the end")

    def _take(self, kind: str, text: str | None = None) -> str | None:
        """The next item if it's this one (words in any case), else None."""
        k, t = self._peek()
        if k != kind or (text is not None and t.lower() != text):
            return None
        self._at += 1
        return t

    def _need(self, mark: str) -> None:
        if not self._take("mark", mark):
            raise FilterError(f"filter: {mark} was expected before {self._peek()[1]}")

    def _any(self, depth: int):
        parts = [self._all(depth)]
        while self._take("word", "or"):
            parts.append(self._all(depth))
        return parts[0] if len(parts) == 1 else lambda row: any(p(row) for p in parts)

    def _all(self, depth: int):
        parts = [self._one(depth)]
        while self._take("word", "and"):
            parts.append(self._one(depth))
        return parts[0] if len(parts) == 1 else lambda row: all(p(row) for p in parts)

    def _one(self, depth: int):
        if depth > 50:
            raise FilterError("filter: too many parentheses")
        if self._take("word", "not"):
            inner = self._one(depth + 1)
            return lambda row: not inner(row)
        if self._take("mark", "("):
            inner = self._any(depth + 1)
            self._need(")")
            return inner
        return self._comparison()

    def _comparison(self):
        column = self._take("word")
        if column is None or column.lower() in {"and", "or", "in", *CONSTANTS}:
            raise FilterError(f"filter: a column was expected, not {column or self._peek()[1]} (as in: snr >= 20)")
        self.columns.add(column)
        if op := self._take("op"):
            value = self._value()
            if op in ORDER:
                if _kind(value) not in ("a number", "text"):
                    raise FilterError(f"filter: {column} {op} needs a number or text")
                order = ORDER[op]
                return lambda row: (have := self._get(row, column, value)) is not None and order(have, value)
            if op == "==":
                return lambda row: self._get(row, column, value) == value
            return lambda row: self._get(row, column, value) != value
        negate = bool(self._take("word", "not"))
        if not self._take("word", "in"):
            raise FilterError(f'filter: {column} has to be compared with something: ==, !=, <, <=, >, >= or in ("a", "b")')
        self._need("(")
        values = [self._value()]
        while self._take("mark", ","):
            if self._peek() == ("mark", ")"):
                break
            values.append(self._value())
        self._need(")")
        return lambda row: any(self._get(row, column, v) == v for v in values) != negate

    def _value(self):
        kind, text = self._peek()
        self._at += 1
        if kind == "number":
            return float(text) if "." in text else int(text)
        if kind == "string":
            return text[1:-1]
        if kind == "word" and text.lower() in CONSTANTS:
            return CONSTANTS[text.lower()]
        raise FilterError(f'filter: a value was expected, not {text} (text goes in quotes: "VA")')

    @staticmethod
    def _get(row: dict, column: str, value):
        """The row's value, which has to be of the kind it's compared with: "20" and 20 are never equal, and that's a mistake worth hearing about."""
        have = row[column]
        if isinstance(have, (list, dict)):
            raise FilterError(f"filter: {column} is a list, which can't be compared")
        if have is not None and value is not None and _kind(have) != _kind(value):
            raise FilterError(f"filter: {column} is {_kind(have)}, compared with {_kind(value)} ({value!r})")
        return have


# ---- The site.

NO_ACCESS = """{status}: {why}
The data is free, and given to people who have agreed to its terms:
  1. sign in at {url}
  2. accept the terms on the datasets page
  3. make a token there, and set it: export R2T_TOKEN=r2d_…  (or --token)"""


class Client:
    def __init__(self, url: str | None = None, token: str | None = None, wait: float = 1.0):
        self.url = (url or os.environ.get("R2T_URL") or DEFAULT_URL).rstrip("/")
        self.token = token or os.environ.get("R2T_TOKEN") or ""
        self.wait = wait
        self.http = requests.Session()
        # Files are kept as they're sent: something that unpacked them on the way would break sizes and ranges.
        self.http.headers["accept-encoding"] = "identity"

    def _refuse(self, r: requests.Response, what: str) -> None:
        try:
            why = str(r.json().get("error"))
        except (ValueError, AttributeError):
            why = r.reason
        if r.status_code == 410:
            raise Gone(why)
        if r.status_code in (401, 403):
            raise R2TError(NO_ACCESS.format(status=r.status_code, why=why, url=self.url))
        raise R2TError(f"{what}: {r.status_code} {why}")

    def _again(self, tried: int, what: str, problem: object) -> None:
        if tried >= TRIES:
            raise R2TError(f"{what}: {problem} (tried {TRIES} times). Run it again to go on from here")
        pause = self.wait * 2 ** (tried - 1)
        log(f"  {what}: {problem}. Trying again in {pause:g} s")
        time.sleep(pause)

    def json(self, path: str) -> dict:
        tried = 0
        while True:
            tried += 1
            try:
                r = self.http.get(f"{self.url}/api/v1{path}", timeout=(10, 60))
                if r.status_code < 400:
                    return r.json()
                if r.status_code < 500:
                    self._refuse(r, path)
                problem: object = r.status_code
            except requests.RequestException as e:
                problem = e
            self._again(tried, path, problem)

    def releases(self) -> list[dict]:
        return self.json("/datasets")["releases"]

    def slices(self, release: str) -> list[dict]:
        """A release's slices. (One that's been withdrawn has them still, but not their files.)"""
        if not RELEASE.fullmatch(release):
            raise R2TError(f'"{release}" isn\'t a release: they\'re named as 2026.W52')
        about = self.json(f"/datasets/{release}")
        if about.get("withdrawn"):
            raise Gone("a clip in it was taken out of the dataset")
        return about["slices"]

    def newest(self) -> str:
        """The newest release that can be had."""
        releases = [r["release"] for r in self.releases() if not r.get("withdrawn")]
        if not releases:
            raise R2TError("there are no releases to download now")
        return releases[0]

    def removed(self) -> Removed:
        return Removed(self.json("/datasets/removed"))

    def download(self, key: str, dest: Path, size: int | None = None, resume: bool = True) -> None:
        """A file of a release to `dest`, by way of `dest`.part, from which it goes on if it was stopped."""
        if not self.token:
            raise R2TError(NO_ACCESS.format(status="No token", why="downloading needs a token of yours", url=self.url))
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        if not resume:
            part.unlink(missing_ok=True)
        tried = 0
        most = part.stat().st_size if part.exists() else 0
        while True:
            tried += 1
            have = part.stat().st_size if part.exists() else 0
            headers = {"authorization": f"Bearer {self.token}"}
            if have:
                headers["range"] = f"bytes={have}-"
            try:
                with self.http.get(f"{self.url}/api/v1/datasets/files/{key}", headers=headers, stream=True, timeout=(10, 120)) as r:
                    span = re.fullmatch(r"bytes (?:(\d+)-\d+|\*)/(\d+)", r.headers.get("content-range", ""))
                    if r.status_code == 416 and span and int(span[2]) == have:
                        total = have  # It had all of it, and stopped before the file was given its name.
                    elif r.status_code == 416:
                        part.unlink(missing_ok=True)
                        raise requests.RequestException("what was there already doesn't fit the file")
                    elif r.status_code >= 500:
                        raise requests.RequestException(f"{r.status_code}")
                    elif r.status_code >= 400:
                        self._refuse(r, key)
                    else:
                        more = r.status_code == 206 and span is not None and span[1] is not None and int(span[1]) == have
                        if r.status_code == 206 and not more:
                            part.unlink(missing_ok=True)
                            raise requests.RequestException("the site sent another part than was asked for")
                        length = r.headers.get("content-length")
                        total = int(span[2]) if more else int(length) if length else None
                        if size is not None and total is not None and total != size:
                            part.unlink(missing_ok=True)
                            raise R2TError(f"{key}: the site has {total} bytes of it, and its list says {size}")
                        with part.open("ab" if more else "wb") as f:
                            for chunk in r.iter_content(CHUNK):
                                f.write(chunk)
                                if f.tell() > most:
                                    most, tried = f.tell(), 1  # It's moving: only tries that bring nothing new count.
                got = part.stat().st_size
                if total is not None and got > total:
                    part.unlink()
                    raise requests.RequestException(f"{got} bytes came of {total}")
                if (total is not None and got < total) or (size is not None and got != size):
                    raise requests.RequestException(f"it stopped at {got} bytes of {total or size}")
                part.replace(dest)
                return
            except requests.RequestException as e:
                self._again(tried, key, e)


# ---- What's been taken out of the dataset. All that's known here of how the site says so is in this part, Gone and
# Client.slices.


class Removed:
    """What the site says has been taken out since it was released: clips, and the shards withheld because they held one."""

    def __init__(self, said: dict):
        self.clips = {c["id"] for c in said["clips"]}
        # Shards not to be kept, by file name. (A shard a clip came out of, whether or not the site says it's withheld.)
        self.shards = {Path(key).name for key in [*said.get("shards", []), *(c["shard"] for c in said["clips"] if c.get("shard"))]}
        self.withheld = set(said.get("shards", []))

    def clean(self, out: Path) -> None:
        """Deletes what's in a downloaded folder of what was taken out, and notes there when that was."""
        held = [p for p in (out / "audio").glob("clip_*") if p.name.split(".")[0] in self.clips]
        held += [p for p in (out / "shards").glob("*") if p.name.removesuffix(".part") in self.shards]
        for p in held:
            p.unlink()
        if held:
            log(f"Deleted from {out}, having been taken out of the dataset: {', '.join(sorted(p.name for p in held))}")
        manifest = out / "manifest.jsonl"
        if manifest.exists():
            with manifest.open(encoding="utf-8") as f:
                lines = list(f)
            kept = [line for line in lines if json.loads(line)["id"] not in self.clips]
            if len(kept) < len(lines):
                write(manifest, "".join(kept))
                log(f"{len(lines) - len(kept)} clips taken out of {manifest}. Make anything you converted from it again")

    def note(self, out: Path) -> None:
        write(out / "removed.json", json.dumps({"checked_at": int(time.time() * 1000), "clips": [{"id": id} for id in sorted(self.clips)]}) + "\n")


def write(path: Path, text: str) -> None:
    """Whole, or not at all."""
    temp = path.with_name(path.name + ".part")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def clean(out: str | Path, *, url: str | None = None, client: Client | None = None) -> None:
    """Brings a downloaded folder up to date with what's been taken out of the dataset. Needs no token."""
    out = Path(out)
    if not (out / "manifest.jsonl").exists():
        raise R2TError(f"there's no {out / 'manifest.jsonl'}: give the folder that get made")
    removed = (client or Client(url)).removed()
    removed.clean(out)
    removed.note(out)
    log(f"{out} has nothing that's been taken out of the dataset")


# ---- Getting a slice.


def read_list(path: Path) -> tuple[list[dict], list[str]]:
    """A slice's rows, and the names of its columns."""
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise R2TError("reading Parquet needs pyarrow: pip install pyarrow, or use --format jsonl") from None
        table = pq.read_table(path)
        return table.to_pylist(), table.column_names
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows, list(rows[0]) if rows else []


def _is(path: Path, sha: str | None) -> bool:
    """Whether a file is there, and is what its checksum says if there is one."""
    return path.exists() and (not sha or hashlib.sha256(path.read_bytes()).hexdigest() == sha)


def _extract(tar_path: Path, wanted: dict[str, str | None], folder: Path) -> None:
    """`wanted` ({name: sha256 or None}) out of a shard. Only files asked for by name are written, so nothing in a tar can choose where it goes."""
    left = dict(wanted)
    with tarfile.open(tar_path, "r:") as tar:
        for member in tar:
            if member.name not in left or not member.isfile():
                continue
            data = tar.extractfile(member).read()
            sha = left.pop(member.name)
            if sha and hashlib.sha256(data).hexdigest() != sha:
                raise R2TError(f"{member.name} in {tar_path.name} isn't what its checksum says: delete {tar_path} and try again")
            temp = folder / f"{member.name}.part"
            temp.write_bytes(data)
            temp.replace(folder / member.name)
            if not left:
                return
    raise R2TError(f"{tar_path.name} doesn't have {', '.join(sorted(left)[:5])}")


def fetch(
    release: str,
    slice: str,
    out: str | Path,
    *,
    filter: str | None = None,
    format: str = "parquet",
    audio: bool = True,
    limit: int | None = None,
    keep_shards: bool = False,
    token: str | None = None,
    url: str | None = None,
    client: Client | None = None,
) -> list[dict]:
    """Downloads a slice (or the part of it a filter chooses) to a folder; the rows of its manifest. `release` may be "latest"."""
    wanted = Filter(filter) if filter else None  # A mistake in it is found before anything is downloaded.
    if format not in ("parquet", "jsonl"):
        raise R2TError("format: parquet or jsonl")
    client = client or Client(url, token)
    out = Path(out)
    # Someone asked for these to be taken out, and copies made before still have them. There's no way round this on
    # purpose, and if the site can't say which they are, nothing is downloaded.
    removed = client.removed()
    if out.is_dir():
        removed.clean(out)
        if (out / "manifest.jsonl").exists():
            removed.note(out)
    if release == "latest":
        release = client.newest()
    made: list[Path] = []  # What this run put there.
    try:
        return _get(client, removed, release, slice, out, made, wanted, format, audio, limit, keep_shards)
    except Gone as e:
        for p in made:
            p.unlink(missing_ok=True)
        for folder in (out / "audio", out / "shards", out):
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        raise Gone(f"{release} was withdrawn: use a newer one (r2t_download.py list says which there are). The site says: {e}") from None


def _get(client: Client, removed: Removed, release: str, slice: str, out: Path, made: list[Path], wanted: Filter | None, format: str, audio: bool, limit: int | None, keep_shards: bool) -> list[dict]:
    slices = client.slices(release)
    chosen = next((s for s in slices if s["slice"] == slice), None)
    if not chosen:
        raise R2TError(f"{release} has no slice {slice}. It has: {', '.join(s['slice'] for s in slices)}")
    file = next((f for f in chosen["files"] if f["format"] == format), None)
    if not file:
        raise R2TError(f"{release} {slice} has no {format} list")

    log(f"{release} {slice}: {chosen['clips']} clips, {chosen['seconds'] / 3600:.2f} hours")
    path = out / f"{release}.{slice}.{'parquet' if format == 'parquet' else 'jsonl.gz'}"
    try:
        # A list isn't gone on with: building a release again replaces it. (A shard never changes.)
        client.download(file["key"], path, file["bytes"] or None, resume=False)
        rows, columns = read_list(path)
    finally:
        # Never left there, however this ends: it may have clips that were taken out. The manifest has the rest of it.
        for p in (path, path.with_name(path.name + ".part")):
            p.unlink(missing_ok=True)
    listed = len(rows)
    rows = [r for r in rows if r["id"] not in removed.clips]
    if listed > len(rows):
        log(f"{listed - len(rows)} clips have been taken out of the dataset since this release: left out")
    if wanted and columns:
        wanted.check(columns)
        rows = [r for r in rows if wanted(r)]
        log(f"{len(rows)} clips fit the filter")
    if limit is not None:
        rows = rows[: max(0, limit)]

    if audio:
        _get_audio(client, removed, rows, out, made, keep_shards)
    for r in rows:
        r["audio_path"] = f"audio/{r['audio_member']}" if audio else None
        r["frames_path"] = f"audio/{r['frames_member']}" if audio and r["frames_member"] else None
    write(out / "manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    removed.note(out)
    log(f"{len(rows)} clips, {sum(r['duration'] for r in rows) / 3600:.2f} hours: {out / 'manifest.jsonl'}")
    return rows


def _get_audio(client: Client, removed: Removed, rows: list[dict], out: Path, made: list[Path], keep_shards: bool) -> None:
    """The audio and frames of `rows` that aren't in `out` yet, or aren't whole."""
    folder = out / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    need: dict[str, dict[str, str | None]] = {}
    for r in rows:
        names = [r["audio_member"]] + ([r["frames_member"]] if r["frames_member"] else [])
        if not all(NAME.fullmatch(n) for n in [Path(r["shard"]).name, *names]):
            raise R2TError(f"{r['id']}: its list doesn't say where its audio is")
        sha = r["sha256"] if re.fullmatch(r"[0-9a-f]{64}", r["sha256"] or "") else None
        for n in names:
            check = sha if n == r["audio_member"] else None
            if not _is(folder / n, check):
                need.setdefault(r["shard"], {})[n] = check
    if gone := sorted(removed.withheld & set(need)):
        raise Gone(f"{gone[0]} is withheld, because a clip in it was taken out")
    for i, (key, names) in enumerate(sorted(need.items()), 1):
        shard = out / "shards" / Path(key).name
        part = shard.with_name(shard.name + ".part")
        log(f"Shard {i} of {len(need)}: {shard.name}, for {len(names)} files")
        # One that was there already was kept by whoever put it there, and stays.
        ours = not shard.exists()
        done = False
        made += [p for p in ([shard, part] if ours else []) + [folder / n for n in names] if not p.exists()]
        try:
            if ours:
                client.download(key, shard)
            _extract(shard, names, folder)
            done = True
        finally:
            # One with a clip that was taken out isn't kept for later, nor to go on from.
            if ours and shard.name in removed.shards or (ours and done and not keep_shards):
                shard.unlink(missing_ok=True)
                part.unlink(missing_ok=True)
    if (out / "shards").is_dir() and not any((out / "shards").iterdir()):
        (out / "shards").rmdir()


def show(client: Client, release: str | None) -> None:
    releases = client.releases()
    if not releases:
        print("There are no releases yet")
    if release:
        releases = [r for r in releases if r["release"] == release] or [{"release": release, "note": ""}]
        if not releases[0].get("withdrawn"):
            releases[0]["slices"] = client.slices(release)
    for i, r in enumerate(releases):
        print(f"{r['release']}{'  (withdrawn: use a newer one)' if r.get('withdrawn') else ''}{'  ' + r['note'] if r['note'] else ''}")
        for s in r["slices"]:
            print(f"  {s['slice']:<24} {s['clips']:>8} clips {s['seconds'] / 3600:>8.2f} h  {s['title']}")
        if i == 0 and len(releases) > 1:
            print("\nEarlier (list --release R shows all their slices):")


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--url", help=f"the site (or R2T_URL; default {DEFAULT_URL})")
    common.add_argument("--token", help="your token (better set as R2T_TOKEN: a command line can be seen by others on the machine)")
    p = argparse.ArgumentParser(description="Download from the radio2text dataset.")
    sub = p.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", parents=[common], help="the releases and their slices (needs no token)")
    ls.add_argument("--release", help="every slice of this one")
    get = sub.add_parser("get", parents=[common], help="download a slice")
    get.add_argument("--release", default="latest", help="as 2026.W52 (default: the newest)")
    get.add_argument("--slice", required=True, help="as train, state-va: see list")
    get.add_argument("--out", required=True, type=Path, help="the folder to put it in")
    get.add_argument("--format", choices=["parquet", "jsonl"], default="parquet", help="the list to download (the manifest is JSONL either way)")
    get.add_argument("--filter", help="""only the clips this fits, as: audio_type == "digital" and snr >= 20 and system_state in ("VA", "MD")""")
    get.add_argument("--limit", type=int, help="at most this many clips")
    get.add_argument("--no-audio", action="store_true", help="only the list and the manifest")
    get.add_argument("--keep-shards", action="store_true", help="keep the tar files, for getting more out of them later (but not one a clip has been taken out of)")
    tidy = sub.add_parser("clean", parents=[common], help="delete what's been taken out of the dataset from a downloaded folder (needs no token)")
    tidy.add_argument("--out", required=True, type=Path, help="the folder that get made")
    a = p.parse_args(argv)
    try:
        client = Client(a.url, a.token)
        if a.command == "list":
            show(client, a.release)
        elif a.command == "clean":
            clean(a.out, client=client)
        else:
            fetch(a.release, a.slice, a.out, filter=a.filter, format=a.format, audio=not a.no_audio, limit=a.limit, keep_shards=a.keep_shards, client=client)
    except (R2TError, OSError, tarfile.TarError) as e:
        log(str(e))
        return 1
    except KeyboardInterrupt:
        log("Stopped. Run it again to go on from here")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
