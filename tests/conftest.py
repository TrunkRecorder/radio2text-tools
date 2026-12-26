"""A stand-in for the site: the parts of radio2text.com's API the tools speak to, over real HTTP on this machine."""

import hashlib
import io
import itertools
import json
import re
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

TOOLS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TOOLS), str(TOOLS / "convert")]

import build_release  # noqa: E402
import r2t_download  # noqa: E402


def wav(seconds: float, seed: int = 1) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"".join(((i * seed * 37) % 2000 - 1000).to_bytes(2, "little", signed=True) for i in range(int(seconds * 8000))))
    return out.getvalue()


class FakeSite:
    def __init__(self):
        self.clips: dict[str, dict] = {}
        self.audio: dict[str, bytes] = {}
        self.frames: dict[str, bytes] = {}
        self.shards: dict[str, dict] = {}
        self.files: dict[str, bytes] = {}
        self.releases: dict[str, dict] = {}
        self.removed: list[dict] = []
        self.withheld: set[str] = set()
        self.framed: set[str] = set()
        self.withdrawn: set[str] = set()
        self.asked: list[tuple[str, str]] = []
        self.ranges: list[str | None] = []
        # Called with (method, path) before a request is answered: may return a status to fail with, or "drop" to hang up.
        self.before = lambda method, path: None
        # Sends only this many bytes of the next download, then hangs up.
        self.cut: int | None = None
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def answer(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                url = urlsplit(self.path)
                path = url.path.removeprefix("/api/v1")
                site.asked.append((self.command, path))
                fail = site.before(self.command, path)
                if fail == "drop":
                    self.close_connection = True
                    return
                status, data, headers = (fail, {"error": "made to fail"}, {}) if fail else site.answer(self.command, path, parse_qs(url.query), body, self.headers)
                data = json.dumps(data).encode() if isinstance(data, dict) else data
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                if site.cut is not None and path.startswith("/datasets/files/shards/"):
                    data, site.cut = data[: site.cut], None
                    self.close_connection = True
                self.wfile.write(data)

            do_GET = do_PUT = do_POST = answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def add(self, n: int, seconds: float = 0.5, frames: bool = False, system=None, talkgroup=None, **more) -> dict:
        id = f"clip_{n:010d}"
        self.audio[id] = wav(seconds, n)
        if frames:
            self.frames[id] = f"frames of {id}".encode()
        clip = {
            "id": id, "sha256": hashlib.sha256(self.audio[id]).hexdigest(), "instance": "inst_0000000001", "split": "train", "shard": "",
            "audio_format": "wav", "has_frames": frames, "text_spoken": f"engine fourteen uh clip {n}", "text_written": f"Engine 14 clip {n}",
            "text_normalized": f"engine fourteen clip {n}", "tokens": [{"s": "engine"}, {"s": "fourteen", "w": "14", "k": "num", "t0": 1, "t1": 1.5}, {"s": "uh", "k": "filler", "unsure": 1}],
            "labels": 2, "agreement": "agreed", "settled_at": 20, "started_at": n * 3_600_000, "duration": seconds, "freq_hz": 851012500, "audio_type": "digital", "voice_mode": "p25",
            "signal": -41.2, "noise": -78, "snr": 36.8, "clean_voice_pct": 99.1, "error_count": 3, "frames": 180, "bad_frames": 1, "lost_frames": None, "loudness_leveled": True,
            "recorder_version": "0.8.6", "plugin_version": "0.2.0", "vocoder": "fixed", "heard_from": "Tower 2", "freq_error_hz": -113, "emergency": False, "stopped_at": n * 3_600_000 + 900,
            "end_reason": "terminator", "patched_talkgroups": [101, 102], "tones": [{"type": "tone", "value": "781.25", "pos": 0.1, "len": 1, "unit": 7}],
            "tone_patterns": [{"pattern": "two_tone", "tones": [781.25, 875], "lengths": [1, 3], "digits": "", "format": "Quick Call II", "pos": 0.1, "len": 4, "unit": 7}],
            "speakers": [{"unit": 7, "tag": "E7", "pos": 0, "at": None, "emergency": True}],
            "system": {"id": "sys_0000000001", "short_name": "county", "name": "County Fire", "type": "p25", "wacn": "", "sys_id": "", "nac": "", "state": "VA", "county": "51059", **(system or {})},
            "talkgroup": {"number": 101, "alpha": "FD DISP", "description": "Fire Dispatch", "tag": "", "category": "", "domain": "fire", **(talkgroup or {})},
            **more,
        }  # fmt: skip
        self.clips[id] = clip
        return clip

    def take_out(self, id: str) -> None:
        """A clip taken out: its shard is withheld, releases that used it are withdrawn, and the shard's clips wait for the next build."""
        shard = self.clips.pop(id)["shard"]
        self.removed.append({"id": id, "shard": shard})
        self.withheld.add(shard)
        self.withdrawn |= {n for n, r in self.releases.items() if shard in r["shards"]}
        for c in self.clips.values():
            if c["shard"] == shard:
                c["shard"] = ""

    def answer(self, method, path, q, body, headers):
        if path.startswith("/build/"):
            if headers.get("authorization") != "Bearer build-secret":
                return 401, {"error": "this is for the release builder"}, {}
            return self.build(method, path, q, body, headers)
        if path == "/datasets":
            return 200, {"terms": {}, "releases": [{"release": n, "note": r["note"], "withdrawn": n in self.withdrawn, "slices": r["slices"]} for n, r in reversed(self.releases.items())]}, {}
        if path == "/datasets/removed":
            return 200, {"clips": self.removed, "shards": sorted(self.withheld)}, {}
        if path.startswith("/datasets/files/"):
            key = path.removeprefix("/datasets/files/")
            if key in self.withheld:
                return 410, {"error": "this shard was withdrawn", "reason": "withheld"}, {}
            if key.split("/")[1] in self.withdrawn:
                return 410, {"error": "this release was withdrawn", "reason": "withdrawn"}, {}
            token = headers.get("authorization")
            if token != "Bearer r2d_good":
                return (403, {"error": "accept the terms first (on the datasets page)"}, {}) if token == "Bearer r2d_noterms" else (401, {"error": "that token isn't one we know"}, {})
            data = self.files.get(path.removeprefix("/datasets/files/"))
            self.ranges.append(headers.get("range"))
            if data is None:
                return 404, {"error": "not found"}, {}
            if m := re.fullmatch(r"bytes=(\d+)-", headers.get("range") or ""):
                at = int(m[1])
                if at >= len(data):
                    return 416, b"", {"content-range": f"bytes */{len(data)}"}
                return 206, data[at:], {"content-range": f"bytes {at}-{len(data) - 1}/{len(data)}"}
            return 200, data, {}
        if path.startswith("/datasets/") and path.split("/")[-1] in self.releases:
            release = path.split("/")[-1]
            r = self.releases[release]
            return 200, {"release": release, "withdrawn": release in self.withdrawn, "withheldShards": [k for k in r["shards"] if k in self.withheld], "slices": r["slices"]}, {}
        return 404, {"error": "no such release"}, {}

    def build(self, method, path, q, body, headers):
        if path == "/build/clips":
            after, limit = q.get("after", [""])[0], int(q["limit"][0])
            page = [c for id, c in sorted(self.clips.items()) if id > after][:limit]
            return 200, {"rules_version": 3, "clips": page, "next": page[-1]["id"] if len(page) == limit else None}, {}
        if m := re.fullmatch(r"/build/(audio|frames)/(\w+)", path):
            data = getattr(self, m[1]).get(m[2])
            return (200, data, {}) if data else (404, {"error": "not found"}, {})
        if method == "PUT":
            key = path.removeprefix("/build/files/")
            if key in self.shards:
                return 409, {"error": "that shard is written already"}, {}
            assert int(headers["content-length"]) == len(body) > 0, "the site streams only what says its length"
            self.files[key] = body
            return 200, {"ok": True, "bytes": len(body)}, {}
        if (method, path) == ("GET", "/build/shards"):
            return 200, {"shards": [{"key": k, **s, "withheld": k in self.withheld} for k, s in sorted(self.shards.items())]}, {}
        v = json.loads(body)
        if path == "/build/shards":
            if not isinstance(v.get("frames"), list) or not set(v["frames"]) <= set(v["clips"]):
                return 400, {"error": "frames: the clips in it whose frames were packed"}, {}
            self.framed.update(v["frames"])
            new = {"clips": len(v["clips"]), "bytes": v["bytes"]}
            if self.shards.setdefault(v["key"], new) != new:
                return 409, {"error": "that shard is registered already, with other contents"}, {}
            if not all(id in self.clips for id in v["clips"]):
                self.withheld.add(v["key"])
                return 200, {"ok": True, "withheld": True}, {}
            for id in v["clips"]:
                if id in self.clips and not self.clips[id]["shard"]:
                    self.clips[id]["shard"] = v["key"]
            return 200, {"ok": True}, {}
        if path == "/build/releases":
            assert v["shards"] and all(k in self.shards for k in v["shards"]), "the site has to know which shards a release uses"
            assert all(f["key"] in self.files for s in v["slices"] for f in s["files"])
            self.releases.pop(v["release"], None)
            self.withdrawn.discard(v["release"])
            self.releases[v["release"]] = v
            return 200, {"ok": True}, {}
        return 404, {"error": "not found"}, {}


@pytest.fixture
def site():
    s = FakeSite()
    yield s
    s.server.shutdown()
    s.server.server_close()


@pytest.fixture(autouse=True)
def build_ids(monkeypatch):
    """The builds of a test are b1, b2 and so on."""
    ids = itertools.count(1)
    monkeypatch.setattr(build_release, "new_id", lambda: f"b{next(ids)}")


@pytest.fixture
def builder(site):
    return build_release.Site(site.url, "build-secret", wait=0)


@pytest.fixture
def client(site):
    return r2t_download.Client(site.url, "r2d_good", wait=0)
