import gzip
import io
import json
import tarfile
from datetime import datetime, timezone

import pyarrow.parquet as pq
import pytest

import build_release as b


def names(data: bytes) -> list[str]:
    return tarfile.open(fileobj=io.BytesIO(data)).getnames()


def shards(site) -> list[str]:
    return sorted(k for k in site.files if k.startswith("shards/"))


def test_a_release_end_to_end(site, builder, tmp_path):
    site.add(1, frames=True)
    site.add(2, split="test")
    site.add(3, audio_type="analog", voice_mode="fm", snr=None, system={"id": "sys_2", "state": "MD"}, talkgroup={"domain": ""})
    about = b.build(builder, "2026.W52", "first", out=tmp_path)

    assert names(site.files["shards/audio-000001.tar"]) == ["clip_0000000001.wav", "clip_0000000001.frames.jsonl.gz", "clip_0000000002.wav", "clip_0000000003.wav"]
    table = pq.read_table(io.BytesIO(site.files["releases/2026.W52/all.parquet"]))
    assert table.schema.equals(b.SCHEMA)
    assert table.schema.metadata[b"release"] == b"2026.W52" and table.schema.metadata[b"rules_version"] == b"3"
    rows = table.to_pylist()
    assert rows == [json.loads(line) for line in gzip.decompress(site.files["releases/2026.W52/all.jsonl.gz"]).splitlines()]
    assert (rows[0]["shard"], rows[0]["audio_member"], rows[0]["frames_member"]) == ("shards/audio-000001.tar", "clip_0000000001.wav", "clip_0000000001.frames.jsonl.gz")
    assert (rows[0]["system_state"], rows[0]["talkgroup_domain"], rows[1]["frames_member"]) == ("VA", "fire", None)
    assert rows[0]["tokens"][1]["w"] == "14" and rows[0]["tokens"][2]["unsure"] is True and rows[0]["tokens"][0]["w"] is None
    assert rows[0]["speakers"] == [{"unit": 7, "tag": "E7", "pos": 0.0}]

    assert site.releases["2026.W52"]["slices"] == about["slices"] and site.releases["2026.W52"]["rules_version"] == 3
    assert json.loads(site.files["releases/2026.W52/release.json"]) == about
    assert about["shards"] == [{"key": "shards/audio-000001.tar", "clips": 3, "bytes": len(site.files["shards/audio-000001.tar"])}]
    for s in about["slices"]:
        assert [f["bytes"] for f in s["files"]] == [len(site.files[f["key"]]) for f in s["files"]]
    for key, data in site.files.items():
        assert (tmp_path / key).read_bytes() == data

    # The next week: a new list, and a shard for the new clip only.
    first = site.files["shards/audio-000001.tar"]
    site.add(4)
    b.build(builder, "2026.W53")
    assert shards(site) == ["shards/audio-000001.tar", "shards/audio-000002.tar"]
    listed = json.loads(site.files["releases/2026.W53/release.json"])["shards"]
    assert listed == [{"key": k, "clips": n, "bytes": len(site.files[k])} for k, n in (("shards/audio-000001.tar", 3), ("shards/audio-000002.tar", 1))]
    assert site.files["shards/audio-000001.tar"] == first and names(site.files["shards/audio-000002.tar"]) == ["clip_0000000004.wav"]


def test_slices_leave_test_clips_out_and_facets_count(site):
    clips = [
        site.add(1),
        site.add(2, split="test", snr=9.9),
        site.add(3, audio_type="analog", voice_mode="fm", snr=None, system={"id": "sys_2", "state": ""}, talkgroup={"domain": ""}),
        site.add(4, audio_type="digital tdma", voice_mode="p25 tdma", snr=20, frames=True),
    ]
    got = {name: [int(r["id"][-1]) for r in rows] for name, (_, rows) in b.slices_of([b.row_of(c) for c in clips]).items()}
    assert got == {
        "all": [1, 2, 3, 4], "train": [1, 3, 4], "test": [2], "analog": [3], "digital": [1, 4],
        "voice-fm": [3], "voice-p25": [1], "voice-p25-tdma": [4], "state-va": [1, 4],
        "system-sys_0000000001": [1, 4], "system-sys_2": [3], "domain-fire": [1, 4], "has-frames": [4],
    }  # fmt: skip
    for name, (title, _) in b.slices_of([b.row_of(c) for c in clips]).items():
        assert name in ("all", "test") or title.endswith("without the test clips")
    f = b.facets_of([b.row_of(c) for c in clips])
    assert f["snr"] == {"30 and over": 1, "under 10": 1, "unknown": 1, "20 to 30": 1}
    assert f["state"] == {"VA": 3, "unknown": 1} and f["domain"] == {"fire": 3, "unknown": 1}
    assert f["split"] == {"train": 3, "test": 1} and f["has_frames"] == {"no": 3, "yes": 1} and f["agreement"] == {"agreed": 4}
    assert f["system"] == {"sys_0000000001": 3, "sys_2": 1} and f["voice_mode"] == {"p25": 2, "fm": 1, "p25 tdma": 1}
    assert len(b.title("x" * 200)) == 100


def test_a_test_only_release_has_no_empty_slices(site):
    assert list(b.slices_of([b.row_of(site.add(1, split="test"))])) == ["all", "test"]


@pytest.mark.parametrize("sizes", [[0], [1], [512], [513, 7], [9000, 300], [8000] * 9])
def test_the_size_of_a_tar_is_known_before_it_is_made(sizes):
    assert b.tar_bytes(sizes) == len(b.make_tar([(f"f{i}", b"x" * n) for i, n in enumerate(sizes)]))


def test_shards_stay_under_the_limit_and_number_on(site, builder):
    site.shards["shards/audio-000041.tar"] = {"clips": 1, "bytes": 1}
    site.add(1, shard="shards/audio-000041.tar")
    for n in range(2, 12):
        site.add(n)  # About 8 kB each.
    b.pack(builder, list(site.clips.values()), 30_720, upload=True)
    assert shards(site) == [f"shards/audio-{n:06d}.tar" for n in (42, 43, 44, 45)]
    assert all(len(site.files[k]) <= 30_720 for k in shards(site))
    assert sorted(n for k in shards(site) for n in names(site.files[k])) == [f"clip_{n:010d}.wav" for n in range(2, 12)]


def test_a_clip_over_the_limit_stops_the_build(site, builder):
    site.add(1)
    with pytest.raises(b.BuildError, match="over the size of a shard"):
        b.pack(builder, list(site.clips.values()), 5000, upload=True)
    with pytest.raises(b.BuildError, match="shard-mb"):
        b.build(builder, "2026.W52", shard_mb=101)


# ---- Stopping and starting again.


OTHER = {"clips": 1, "bytes": 1}


def fail_at(site, method, path, status=400):
    site.before = lambda m, p: status if (m, p) == (method, path) else None


def test_stopped_between_uploading_and_registering_a_shard(site, builder):
    site.add(1)
    fail_at(site, "POST", "/build/shards")
    with pytest.raises(b.BuildError):
        b.build(builder, "2026.W52")
    assert shards(site) == ["shards/audio-000001.tar"] and not site.shards and not site.releases
    site.before = lambda m, p: None
    site.add(2)  # Settled in between: the shard is written again, with it.
    b.build(builder, "2026.W52")
    assert shards(site) == ["shards/audio-000001.tar"]
    assert names(site.files["shards/audio-000001.tar"]) == ["clip_0000000001.wav", "clip_0000000002.wav"]


def test_stopped_after_registering_shards(site, builder):
    site.add(1)
    fail_at(site, "PUT", "/build/files/releases/2026.W52/all.jsonl.gz")
    with pytest.raises(b.BuildError):
        b.build(builder, "2026.W52")
    assert not site.releases
    site.before = lambda m, p: None
    before = len(site.asked)
    b.build(builder, "2026.W52")
    assert shards(site) == ["shards/audio-000001.tar"] and "2026.W52" in site.releases
    assert not [p for m, p in site.asked[before:] if "/audio/" in p or (m, p) == ("POST", "/build/shards")], "nothing is packed twice"


def test_numbers_go_on_from_shards_no_clip_names(site, builder):
    for n in (1, 2, 3):
        site.shards[f"shards/audio-{n:06d}.tar"] = OTHER
        site.files[f"shards/audio-{n:06d}.tar"] = b"old"
    site.add(1)
    about = b.build(builder, "2026.W52")
    assert site.files["shards/audio-000003.tar"] == b"old"
    assert [s["key"] for s in about["shards"]] == ["shards/audio-000004.tar"]
    assert len([p for m, p in site.asked if m == "PUT" and "/shards/" in p]) == 1, "found by asking, not by trying"


def test_a_shard_registered_by_another_build_between_upload_and_registering(site, builder):
    site.add(1)

    def other(method, path):
        if (method, path) == ("POST", "/build/shards"):
            site.shards.setdefault("shards/audio-000001.tar", OTHER)

    site.before = other
    with pytest.raises(b.BuildError, match="another build registered shards/audio-000001.tar"):
        b.build(builder, "2026.W52")
    assert not site.releases and site.clips["clip_0000000001"]["shard"] == ""
    site.before = lambda m, p: None
    b.build(builder, "2026.W52")
    assert site.clips["clip_0000000001"]["shard"] == "shards/audio-000002.tar"


def test_a_registration_whose_answer_was_lost_is_sent_again(site, builder):
    site.add(1)
    answer, lost = site.answer, []

    def losing(method, path, *rest):
        got = answer(method, path, *rest)
        if (method, path) == ("POST", "/build/shards") and not lost:
            lost.append(got[0])
            return 502, {"error": "lost"}, {}
        return got

    site.answer = losing
    assert b.build(builder, "2026.W52")["clips"] == 1 and lost == [200] and list(site.shards) == ["shards/audio-000001.tar"]


def test_clips_in_a_shard_the_site_does_not_know_stop_the_build(site, builder):
    site.add(1, shard="shards/audio-000001.tar")
    with pytest.raises(b.BuildError, match="no record of"):
        b.build(builder, "2026.W52")


def test_a_clip_packed_by_someone_else_meanwhile(site, builder):
    site.add(1), site.add(2)

    def other(method, path):
        # Another run registers shard 1 with clip 1, just before ours goes up.
        if method == "PUT" and path.endswith("shards/audio-000001.tar") and not site.shards:
            site.shards["shards/audio-000001.tar"] = OTHER
            site.clips["clip_0000000001"]["shard"] = "shards/audio-000001.tar"

    site.before = other
    about = b.build(builder, "2026.W52")
    assert names(site.files["shards/audio-000002.tar"]) == ["clip_0000000002.wav"]
    assert about["clips"] == 2 and [(s["key"], s["bytes"]) for s in about["shards"]] == [("shards/audio-000001.tar", 1), ("shards/audio-000002.tar", len(site.files["shards/audio-000002.tar"]))]


def test_a_clip_registered_elsewhere_keeps_its_first_shard(site, builder):
    site.add(1), site.add(2)

    def other(method, path):
        if (method, path) == ("POST", "/build/shards"):
            site.shards["shards/audio-000900.tar"] = OTHER
            site.clips["clip_0000000001"]["shard"] = "shards/audio-000900.tar"

    site.before = other
    b.build(builder, "2026.W52")
    rows = pq.read_table(io.BytesIO(site.files["releases/2026.W52/all.parquet"])).to_pylist()
    assert [r["shard"] for r in rows] == ["shards/audio-000900.tar", "shards/audio-000001.tar"]


def test_a_clip_withdrawn_or_missing_is_left_out(site, builder):
    site.add(1), site.add(2), site.add(3, frames=True)
    del site.frames["clip_0000000003"]

    def withdraw(method, path):
        if (method, path) == ("POST", "/build/shards"):
            site.clips.pop("clip_0000000001", None)

    site.before = withdraw
    assert b.build(builder, "2026.W52")["clips"] == 1


def test_retries_server_errors_and_dropped_connections_but_not_refusals(site, builder):
    site.add(1)
    troubles = [503, "drop", 500]
    site.before = lambda m, p: troubles.pop() if troubles and p == "/build/clips" else None
    b.build(builder, "2026.W52")
    assert not troubles and "2026.W52" in site.releases

    site.asked.clear()
    with pytest.raises(b.Refused, match="401"):
        b.Site(site.url, "wrong", wait=0).clips()
    assert len(site.asked) == 1
    site.asked.clear()
    site.before = lambda m, p: 500
    with pytest.raises(b.BuildError, match="tried 5 times"):
        builder.clips()
    assert len(site.asked) == 5


def test_audio_that_is_not_what_its_checksum_says_stops_the_build(site, builder):
    site.add(1)
    site.audio["clip_0000000001"] += b"!"
    with pytest.raises(b.BuildError, match="checksum"):
        b.build(builder, "2026.W52")
    assert not site.files


def test_a_dry_run_uploads_nothing(site, builder, tmp_path):
    site.add(1)
    assert b.build(builder, "2026.W52", dry_run=True)["clips"] == 1
    assert not [p for _, p in site.asked if "/audio/" in p]
    b.build(builder, "2026.W52", dry_run=True, out=tmp_path)
    assert (tmp_path / "shards/audio-000001.tar").exists() and (tmp_path / "releases/2026.W52/release.json").exists()
    assert {m for m, _ in site.asked} == {"GET"} and not site.files


def test_the_command(site, monkeypatch, capsys):
    monkeypatch.delenv("R2T_BUILD_TOKEN", raising=False)
    assert b.main(["--url", site.url]) == 1
    monkeypatch.setenv("R2T_BUILD_TOKEN", "build-secret")
    assert b.main(["--url", site.url]) == 1 and "no settled clips" in capsys.readouterr().err
    site.add(1)
    assert b.main(["--url", site.url, "--release", "latest"]) == 1
    assert b.main(["--url", site.url]) == 0 and list(site.releases) == [b.this_week()]
    assert b.this_week(datetime(2027, 1, 2, tzinfo=timezone.utc)) == "2026.W53"
