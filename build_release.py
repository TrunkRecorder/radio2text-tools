#!/usr/bin/env python3
"""Builds a release of the radio2text dataset. Run weekly.

It reads every settled clip from the site, packs audio that isn't in a shard yet into new tar files,
writes a list per slice (Parquet and JSONL) and registers the release. The site renders the transcripts
(radio2text.com's API); nothing here knows the labeling rules.

    R2T_BUILD_TOKEN=… python build_release.py [--release 2026.W52] [--note "…"] [--dry-run] [--out DIR]

It is safe to run again after stopping anywhere. What makes that so:

- Every build has an id of its own, picked at random, in the names of the shards and lists it writes. So no build ever
  writes over another's files, whether it ran before, runs after or is running now.
- Stopped after a shard was uploaded, before it was registered: no clip names the shard and no release lists it. The
  next run packs its clips into another, and the site can delete the first.
- Stopped after a shard was registered: its clips now name it, so the next run doesn't pack them.
- A clip already in another shard when we register: the site keeps the first. That's why where each clip's audio
  is gets read back from the site after packing and isn't assumed. The second copy is wasted space and no more.
- A clip taken out while we pack it: the site withholds the shard it's in from the start, and we pack the others again.
- Stopped while uploading lists: the release isn't registered until every file of it is up, and until then the site
  gives the one before, whose files are still there. (Once it's replaced, the site can delete those.)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import sys
import tarfile
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

DEFAULT_URL = "https://radio2text.com"
MB = 1_000_000
# Everything is uploaded through the site's Worker in one request, and Cloudflare refuses a body over 100 MB
# (on the Free and Pro plans). 90 leaves some room.
SHARD_MB = 90
UPLOAD_LIMIT = 100 * MB
RELEASE = re.compile(r"\d{4}\.W\d{2}(-[a-z0-9]{1,20})?")
SHARD_KEY = re.compile(r"shards/audio-(\d{6})(-[0-9a-z]+)?\.tar")
SHA256 = re.compile(r"[0-9a-f]{64}")


class BuildError(Exception):
    """Something that stops the build, said in words."""


class Refused(BuildError):
    """The site answered 4xx: asking again won't change that."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# ---- The site.


class Site:
    def __init__(self, url: str, token: str, tries: int = 5, wait: float = 1.0):
        self.base = url.rstrip("/") + "/api/v1"
        self.tries = tries
        self.wait = wait
        self.http = requests.Session()
        self.http.headers["authorization"] = f"Bearer {token}"

    def ask(self, method: str, path: str, **more) -> requests.Response:
        """One request, tried again (after 1, 2, 4, 8 seconds) on a 5xx or no answer. Everything asked here can be asked twice."""
        for attempt in range(1, self.tries + 1):
            try:
                r = self.http.request(method, self.base + path, timeout=(10, 300), **more)
                if r.status_code < 400:
                    return r
                try:
                    why = str(r.json().get("error"))
                except (ValueError, AttributeError):
                    why = r.reason
                if r.status_code < 500:
                    raise Refused(r.status_code, f"{method} {path}: {r.status_code} {why}")
                problem = f"{r.status_code} {why}"
            except requests.RequestException as e:
                problem = str(e)
            if attempt < self.tries:
                pause = self.wait * 2 ** (attempt - 1)
                log(f"  {method} {path}: {problem}. Trying again in {pause:g} s")
                time.sleep(pause)
        raise BuildError(f"{method} {path}: {problem} (tried {self.tries} times)")

    def clips(self, page: int = 500) -> tuple[list[dict], int]:
        """Every settled clip, and the version of the rules they were rendered by."""
        for _ in range(3):
            clips: list[dict] = []
            versions = set()
            after = ""
            while after is not None:
                body = self.ask("GET", "/build/clips", params={"after": after, "limit": page}).json()
                clips += body["clips"]
                versions.add(body["rules_version"])
                after = body["next"]
            if len(versions) == 1:
                return clips, versions.pop()
            # Half the transcripts would be by one set of rules and half by another.
            log("The labeling rules changed while the clips were being read: reading them again")
        raise BuildError("the labeling rules keep changing while the clips are being read: try later")

    def shards(self) -> dict[str, dict]:
        """Every shard registered, by key: how many clips it was written with, and its size."""
        return {s["key"]: {"clips": s["clips"], "bytes": s["bytes"]} for s in self.ask("GET", "/build/shards").json()["shards"]}

    def file(self, clip: str, what: str) -> bytes:
        return self.ask("GET", f"/build/{what}/{clip}").content

    def put(self, key: str, data: bytes) -> None:
        # Bytes, not a stream: requests then says how long the body is, which is what lets the site pass it straight to its store.
        kept = self.ask("PUT", f"/build/files/{key}", data=data, headers={"content-type": "application/octet-stream"}).json()
        if kept.get("bytes") != len(data):
            raise BuildError(f"{key}: sent {len(data)} bytes and the site kept {kept.get('bytes')}")


# ---- Shards.


def members_of(clip: dict) -> tuple[str, str | None]:
    """The names of a clip's audio and frames inside its shard."""
    return f"{clip['id']}.{clip['audio_format']}", f"{clip['id']}.frames.jsonl.gz" if clip["has_frames"] else None


def member_bytes(size: int) -> int:
    """What a file takes up in a tar: a header, and itself, in blocks of 512."""
    return 512 + (size + 511) // 512 * 512


def tar_bytes(sizes: list[int]) -> int:
    """The size of a tar of files of these sizes: two empty blocks end it, and it's padded to a full record."""
    n = sum(map(member_bytes, sizes)) + 1024
    return (n + tarfile.RECORDSIZE - 1) // tarfile.RECORDSIZE * tarfile.RECORDSIZE


def make_tar(files: list[tuple[str, bytes]]) -> bytes:
    """The same files always make the same bytes: no times, owners or modes of this machine."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def new_id() -> str:
    """A build's own, for the names of what it writes."""
    return secrets.token_hex(4)


def shard_key(number: int, build_id: str) -> str:
    return f"shards/audio-{number:06d}-{build_id}.tar"


def next_number(keys) -> int:
    return 1 + max((int(m[1]) for key in keys if (m := SHARD_KEY.fullmatch(key))), default=0)


def fetch_clip(site: Site, clip: dict) -> list[tuple[str, bytes]] | None:
    """A clip's files for its shard, or None if it can't be had whole."""
    audio, frames = members_of(clip)
    try:
        files = [(audio, site.file(clip["id"], "audio"))]
        if frames:
            files.append((frames, site.file(clip["id"], "frames")))
    except Refused as e:
        if e.status != 404:
            raise
        # Withdrawn since the list was read, or its file is missing. Not packed without its frames either: a clip
        # stays in its first shard, so it could never have them later.
        log(f"  Left out {clip['id']}: {e}")
        return None
    if SHA256.fullmatch(clip["sha256"]) and hashlib.sha256(files[0][1]).hexdigest() != clip["sha256"]:
        raise BuildError(f"{clip['id']}: its audio isn't what its checksum says")
    return files


def pack(site: Site, clips: list[dict], limit: int, upload: bool, build_id: str, keep=lambda key, data: None) -> tuple[dict[str, dict], bool]:
    """Packs the clips that have no shard into new ones of at most `limit` bytes. Sets each one's `shard`; the shards written, by key, and whether the site withheld any."""
    waiting = [c for c in clips if not c["shard"]]
    number = next_number(site.shards())
    written: dict[str, dict] = {}
    withheld = False
    batch: list[tuple[dict, list[tuple[str, bytes]]]] = []

    def close() -> None:
        nonlocal number, batch, withheld
        if not batch:
            return
        key = shard_key(number, build_id)
        data = make_tar([f for _, files in batch for f in files])
        ids = [c["id"] for c, _ in batch]
        if upload:
            site.put(key, data)
        # Which clips' frames are in it: the site goes by this, not by whether it has frames for a clip now, since
        # frames can reach it after the clip was read here.
        framed = [c["id"] for c, files in batch if len(files) > 1]
        if upload and site.ask("POST", "/build/shards", json={"key": key, "bytes": len(data), "clips": ids, "frames": framed}).json().get("withheld"):
            log(f"  {key}: withheld by the site, because a clip in it was taken out meanwhile")
            withheld = True
        else:
            keep(key, data)
            for c, _ in batch:
                c["shard"] = key
            written[key] = {"bytes": len(data), "clips": len(ids)}
            log(f"  {key}: {len(ids)} clips, {len(data) / MB:.1f} MB")
        number += 1
        batch = []

    for clip in waiting:
        files = fetch_clip(site, clip)
        if not files:
            continue
        sizes = [len(data) for _, data in files]
        if tar_bytes(sizes) > limit:
            raise BuildError(f"{clip['id']} alone is over the size of a shard ({limit / MB:g} MB)")
        if tar_bytes([len(data) for _, held in batch for _, data in held] + sizes) > limit:
            close()
        batch.append((clip, files))
    close()
    return written, withheld


# ---- Rows.

TOKEN = pa.struct([
    ("s", pa.string()), ("w", pa.string()), ("k", pa.string()),
    ("unsure", pa.bool_()), ("gap", pa.bool_()), ("frag", pa.bool_()),
    ("t0", pa.float64()), ("t1", pa.float64()), ("b", pa.int32()), ("n", pa.int32()), ("j", pa.bool_()),
])  # fmt: skip
SPEAKER = pa.struct([("unit", pa.int64()), ("tag", pa.string()), ("pos", pa.float64()), ("at", pa.int64()), ("emergency", pa.bool_())])
TONE = pa.struct([("type", pa.string()), ("value", pa.string()), ("pos", pa.float64()), ("len", pa.float64()), ("unit", pa.int64())])
TONE_PATTERN = pa.struct([
    ("pattern", pa.string()), ("tones", pa.list_(pa.float64())), ("lengths", pa.list_(pa.float64())), ("digits", pa.string()),
    ("format", pa.string()), ("pos", pa.float64()), ("len", pa.float64()), ("unit", pa.int64()),
])  # fmt: skip

# The columns whose names are the site's own.
PLAIN = [
    ("id", pa.string()), ("split", pa.string()), ("duration", pa.float64()),
    ("text_spoken", pa.string()), ("text_written", pa.string()), ("text_normalized", pa.string()),
    ("tokens", pa.list_(TOKEN)), ("speakers", pa.list_(SPEAKER)),
    ("labels", pa.int32()), ("agreement", pa.string()), ("settled_at", pa.int64()),
    ("started_at", pa.int64()), ("freq_hz", pa.int64()), ("audio_type", pa.string()), ("voice_mode", pa.string()),
    ("signal", pa.float64()), ("noise", pa.float64()), ("snr", pa.float64()), ("clean_voice_pct", pa.float64()),
    ("error_count", pa.int64()), ("frames", pa.int64()), ("bad_frames", pa.int64()), ("lost_frames", pa.int64()), ("loudness_leveled", pa.bool_()),
    ("recorder_version", pa.string()), ("plugin_version", pa.string()), ("vocoder", pa.string()),
    ("heard_from", pa.string()), ("freq_error_hz", pa.int64()), ("emergency", pa.bool_()), ("stopped_at", pa.int64()), ("end_reason", pa.string()),
    ("patched_talkgroups", pa.list_(pa.int64())), ("tones", pa.list_(TONE)), ("tone_patterns", pa.list_(TONE_PATTERN)),
    ("instance", pa.string()), ("sha256", pa.string()), ("audio_format", pa.string()), ("has_frames", pa.bool_()),
]  # fmt: skip
# {"system": {"id": …}} becomes system_id, and so on.
NESTED = {
    "system": [(k, pa.string()) for k in ("id", "short_name", "name", "type", "wacn", "sys_id", "nac", "state", "county")],
    "talkgroup": [("number", pa.int64())] + [(k, pa.string()) for k in ("alpha", "description", "tag", "category", "domain")],
}
SCHEMA = pa.schema(
    PLAIN
    + [(f"{group}_{k}", t) for group, fields in NESTED.items() for k, t in fields]
    + [("shard", pa.string()), ("audio_member", pa.string()), ("frames_member", pa.string())]
)


def cast(value, kind: pa.DataType):
    """A JSON value as the column's type (the site leaves out a token's marks that aren't set, and writes set ones as 1)."""
    if pa.types.is_list(kind):
        return [cast(v, kind.value_type) for v in value or []]
    if pa.types.is_struct(kind):
        return {f.name: cast(value.get(f.name), f.type) for f in kind}
    if value is None:
        return None
    if pa.types.is_boolean(kind):
        return bool(value)
    if pa.types.is_integer(kind):
        return int(value)
    return float(value) if pa.types.is_floating(kind) else str(value)


def row_of(clip: dict) -> dict:
    # (`site` is what a Radio2Text before instances called the recorder a clip came from.)
    clip = {**clip, "instance": clip.get("instance", clip.get("site"))}
    row = {name: cast(clip.get(name), kind) for name, kind in PLAIN}
    for group, fields in NESTED.items():
        for name, kind in fields:
            row[f"{group}_{name}"] = cast(clip[group].get(name), kind)
    row["shard"] = clip["shard"]
    row["audio_member"], row["frames_member"] = members_of(clip)
    return row


def new_fields(clip: dict) -> list[str]:
    """What the site says about a clip that no column here is for."""
    known = {name for name, _ in PLAIN} | set(NESTED) | {"shard"}
    return sorted(set(clip) - known) + sorted(f"{g}.{k}" for g, fields in NESTED.items() for k in set(clip[g]) - {name for name, _ in fields})


# ---- Slices.

# The split of a clip that's neither to train on nor in the test set.
NEAR_TEST = "near-test"


# How much two recordings of one transmission may differ in when they began, s: recorders' clocks differ, and one may
# have come in late.
APART = 5
STEP = 10


def heard_as(row: dict) -> set[tuple]:
    """What another recorder's copy of the same transmission would share with this clip: where it was, within `STEP` seconds."""
    where = [("system", row["system_id"], row["talkgroup_number"])]
    # Each contributor has a system of their own at the site; what the radio system says it is, is the same for all.
    if row["system_wacn"] and row["system_sys_id"]:
        where.append(("p25", row["system_wacn"], row["system_sys_id"], row["talkgroup_number"]))
    if row["freq_hz"]:
        where.append(("frequency", row["system_state"], row["freq_hz"]))
    begins = (row["started_at"] or 0) / 1000
    steps = range(int((begins - APART) // STEP), int((begins + (row["duration"] or 0) + APART) // STEP) + 1)
    return {(*w, step) for w in where for step in steps}


def set_copies_apart(rows: list[dict]) -> int:
    """Marks training clips that may be another recording of what a test clip is of: a model trained on one would know the answer."""
    test = set().union(*(heard_as(r) for r in rows if r["split"] == "test"))
    copies = [r for r in rows if r["split"] != "test" and not test.isdisjoint(heard_as(r))]
    for r in copies:
        r["split"] = NEAR_TEST
    return len(copies)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_.]+", "-", text.lower()).strip("-.")


def title(what: str) -> str:
    tail = ", without the test clips"
    return what[: 100 - len(tail)] + tail


def slices_of(rows: list[dict]) -> dict[str, tuple[str, list[dict]]]:
    """name: (title, rows). Only `all` and `test` have test clips: the rest are for training, and mustn't leak them."""
    train = [r for r in rows if r["split"] not in ("test", NEAR_TEST)]
    out = {
        "all": ("Everything, test clips included", rows),
        "train": (title("Training: everything"), train),
        "test": ("The test set: for measuring, not for training", [r for r in rows if r["split"] == "test"]),
        "analog": (title("Analog"), [r for r in train if r["audio_type"] == "analog"]),
        # A recorder may say "digital tdma".
        "digital": (title("Digital"), [r for r in train if r["audio_type"].startswith("digital")]),
    }

    def each(prefix: str, column: str, name) -> None:
        groups: dict[str, list[dict]] = {}
        for r in train:
            if s := slug(r[column]):
                groups.setdefault(f"{prefix}-{s}"[:61], []).append(r)
        for key, group in sorted(groups.items()):
            out[key] = (title(name(group[0])), group)

    each("voice", "voice_mode", lambda r: f"Voice mode {r['voice_mode']}")
    each("state", "system_state", lambda r: f"State {r['system_state']}")
    each("system", "system_id", lambda r: r["system_name"] or r["system_short_name"])
    each("domain", "talkgroup_domain", lambda r: f"Service {r['talkgroup_domain']}")
    out["has-frames"] = (title("With vocoder frames"), [r for r in train if r["has_frames"]])
    return {name: v for name, v in out.items() if v[1]}


def snr_bucket(snr: float | None) -> str:
    if snr is None:
        return "unknown"
    return "under 10" if snr < 10 else "10 to 20" if snr < 20 else "20 to 30" if snr < 30 else "30 and over"


def facets_of(rows: list[dict]) -> dict[str, dict[str, int]]:
    by = {
        "audio_type": lambda r: r["audio_type"],
        "voice_mode": lambda r: r["voice_mode"],
        "state": lambda r: r["system_state"],
        "domain": lambda r: r["talkgroup_domain"],
        "split": lambda r: r["split"],
        "agreement": lambda r: r["agreement"],
        "snr": lambda r: snr_bucket(r["snr"]),
        "has_frames": lambda r: "yes" if r["has_frames"] else "no",
        "system": lambda r: r["system_id"],
    }
    return {name: dict(Counter(of(r) or "unknown" for r in rows).most_common()) for name, of in by.items()}


# ---- The files of a release.


def parquet_bytes(rows: list[dict], release: str, rules_version: int) -> bytes:
    schema = SCHEMA.with_metadata({"release": release, "rules_version": str(rules_version)})
    out = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out, compression="zstd")
    return out.getvalue()


def jsonl_bytes(rows: list[dict]) -> bytes:
    lines = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    return gzip.compress(lines.encode(), mtime=0)


def store(root: Path, key: str, data: bytes) -> None:
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def shard_list(rows: list[dict], sizes: dict[str, dict]) -> list[dict]:
    """The shards a release's audio is in: how many of its clips are in each, and the size of the file."""
    counts = Counter(r["shard"] for r in rows)
    if lost := sorted(set(counts) - set(sizes)):
        raise BuildError(f"clips are in shards the site has no record of: {', '.join(lost[:5])}")
    return [{"key": key, "clips": n, "bytes": sizes[key]["bytes"]} for key, n in sorted(counts.items())]


def build(site: Site, release: str, note: str = "", dry_run: bool = False, out: Path | None = None, shard_mb: float = SHARD_MB, build_id: str = "") -> dict:
    """Builds and registers a release; what its release.json says."""
    if not RELEASE.fullmatch(release):
        raise BuildError(f'"{release}" isn\'t a release: a year and week, as 2026.W52 or 2026.W52-rc1')
    if not 0 < shard_mb * MB <= UPLOAD_LIMIT:
        raise BuildError(f"--shard-mb: more than 0 and at most {UPLOAD_LIMIT // MB}")

    build_id = build_id or new_id()
    log("Reading the settled clips")
    clips, rules_version = site.clips()
    if not clips:
        raise BuildError("there are no settled clips: nothing to release")
    unpacked = [c for c in clips if not c["shard"]]
    log(f"{len(clips)} clips, {sum(c['duration'] for c in clips) / 3600:.2f} hours, by rules version {rules_version}; {len(unpacked)} not in a shard yet")
    if extra := new_fields(clips[0]):
        log(f"Note: the site also gives {', '.join(extra)}, which no column here is for")

    written: dict[str, dict] = {}
    if dry_run and not out:
        # What a shard comes to is only known once its audio is read.
        log(f"Would pack {len(unpacked)} clips ({sum(c['duration'] for c in unpacked) / 60:.1f} minutes) into shards from {shard_key(next_number(site.shards()), build_id)}")
    elif unpacked:
        log("Packing audio")
        listed = clips
        for _ in range(3):
            more, withheld = pack(site, clips, int(shard_mb * MB), not dry_run, build_id, (lambda key, data: store(out, key, data)) if out else lambda key, data: None)
            written.update(more)
            if not dry_run:
                # The site has the last word on where each clip's audio is, and on whether it's still to be released.
                where = {c["id"]: c["shard"] for c in site.clips()[0]}
                for c in listed:
                    c["shard"] = where.get(c["id"], "")
                clips = [c for c in listed if c["id"] in where]
            if not withheld:
                break
        clips = listed
        # Those without a shard now were left out of one, or withdrawn while we worked.
        missing = [c["id"] for c in clips if not c["shard"]]
        clips = [c for c in clips if c["shard"]]
        if missing:
            log(f"Not in this release, having no audio to give: {', '.join(missing[:20])}{' …' if len(missing) > 20 else ''}")
        if not clips:
            raise BuildError("no clip's audio could be packed: nothing to release")

    rows = [row_of(c) for c in clips]
    if copies := set_copies_apart(rows):
        log(f"{copies} clips may be another recording of what a test clip is of: not in the slices for training (split {NEAR_TEST})")
    with tempfile.TemporaryDirectory() as temp:
        root = out or Path(temp)
        slices = []
        for name, (heading, members) in slices_of(rows).items():
            files = []
            for ext, data in (("parquet", parquet_bytes(members, release, rules_version)), ("jsonl.gz", jsonl_bytes(members))):
                key = f"releases/{release}/{build_id}/{name}.{ext}"
                if len(data) > UPLOAD_LIMIT:
                    raise BuildError(f"{key} is {len(data) / MB:.0f} MB, more than can be uploaded in one request: lists have to be split from here on")
                store(root, key, data)
                files.append({"key": key, "format": ext.split(".")[0], "bytes": len(data)})
            seconds = round(sum(r["duration"] for r in members), 3)
            slices.append({"slice": name, "title": heading, "clips": len(members), "seconds": seconds, "files": files, "facets": facets_of(members)})
            log(f"  {name}: {len(members)} clips, {seconds / 60:.1f} minutes, {sum(f['bytes'] for f in files) / 1000:.0f} kB  ({heading})")
        about = {
            "release": release,
            "note": note,
            "rules_version": rules_version,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "clips": len(rows),
            "seconds": round(sum(r["duration"] for r in rows), 3),
            "slices": slices,
            "shards": [] if dry_run and not out else shard_list(rows, {**written, **site.shards()}),
        }
        about_key = f"releases/{release}/release.json"
        store(root, about_key, json.dumps(about, indent=1, ensure_ascii=False).encode())
        if dry_run:
            log(f"Dry run: {len(slices)} slices of {release}, nothing uploaded")
            return about
        log(f"Uploading {2 * len(slices) + 1} files")
        for key in [f["key"] for s in slices for f in s["files"]]:
            site.put(key, (root / key).read_bytes())
        shards = [s["key"] for s in about["shards"]]
        site.ask("POST", "/build/releases", json={"release": release, "note": note, "rules_version": rules_version, "slices": slices, "shards": shards})
        # Last, because its name is the same each time: it says what's registered.
        site.put(about_key, (root / about_key).read_bytes())
    log(f"Released {release}: {len(rows)} clips in {len(slices)} slices")
    return about


def this_week(now: datetime | None = None) -> str:
    year, week, _ = (now or datetime.now(timezone.utc)).isocalendar()
    return f"{year}.W{week:02d}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build a release of the radio2text dataset. The builder's secret is read from R2T_BUILD_TOKEN.")
    p.add_argument("--url", default=os.environ.get("R2T_URL") or DEFAULT_URL, help="the site (or R2T_URL; default %(default)s)")
    p.add_argument("--release", default="", help="its name, as 2026.W52 or 2026.W52-rc1 (default: this ISO week, UTC)")
    p.add_argument("--note", default="", help="a line about it, shown on the site")
    p.add_argument("--dry-run", action="store_true", help="upload nothing: say what would be. With --out, also pack and write everything there")
    p.add_argument("--out", type=Path, help="also keep every file written under this folder")
    p.add_argument("--shard-mb", type=float, default=SHARD_MB, help="the most a shard may be, in MB of 1,000,000 bytes (default %(default)s: Cloudflare takes 100 a request)")
    a = p.parse_args(argv)
    token = os.environ.get("R2T_BUILD_TOKEN", "")
    if not token:
        log("Set R2T_BUILD_TOKEN to the builder's secret (the site's BUILD_TOKEN)")
        return 1
    try:
        build(Site(a.url, token), a.release or this_week(), a.note, a.dry_run, a.out, a.shard_mb)
    except (BuildError, OSError) as e:
        log(f"Failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
