import gzip
import io
import json
import tarfile
from datetime import datetime, timezone

import pyarrow.parquet as pq
import pytest

import build_release as b
from r2t_download import fetch

REAL_ID = b.new_id  # (conftest.py gives builds names of its own.)


def names(data: bytes) -> list[str]:
    return tarfile.open(fileobj=io.BytesIO(data)).getnames()


def shards(site) -> list[str]:
    return sorted(k for k in site.files if k.startswith("shards/"))


def test_a_release_end_to_end(site, builder, tmp_path):
    site.add(1, frames=True)
    site.add(2, split="test")
    site.add(3, audio_type="analog", voice_mode="fm", snr=None, system={"id": "sys_2", "state": "MD"}, talkgroup={"domain": ""})
    about = b.build(builder, "2026.W52", "first", out=tmp_path)

    assert names(site.files["shards/audio-000001-b1.tar"]) == ["clip_0000000001.wav", "clip_0000000001.frames.jsonl.gz", "clip_0000000002.wav", "clip_0000000003.wav"]
    table = pq.read_table(io.BytesIO(site.files["releases/2026.W52/b1/all.parquet"]))
    assert table.schema.equals(b.SCHEMA)
    assert table.schema.metadata[b"release"] == b"2026.W52" and table.schema.metadata[b"rules_version"] == b"3"
    rows = table.to_pylist()
    assert rows == [json.loads(line) for line in gzip.decompress(site.files["releases/2026.W52/b1/all.jsonl.gz"]).splitlines()]
    assert (rows[0]["shard"], rows[0]["audio_member"], rows[0]["frames_member"]) == ("shards/audio-000001-b1.tar", "clip_0000000001.wav", "clip_0000000001.frames.jsonl.gz")
    assert (rows[0]["system_state"], rows[0]["talkgroup_domain"], rows[1]["frames_member"]) == ("VA", "fire", None)
    assert rows[0]["tokens"][1]["w"] == "14" and rows[0]["tokens"][2]["unsure"] is True and rows[0]["tokens"][0]["w"] is None
    assert rows[0]["speakers"] == [{"unit": 7, "tag": "E7", "pos": 0.0, "at": None, "emergency": True}]

    assert site.releases["2026.W52"]["slices"] == about["slices"] and site.releases["2026.W52"]["rules_version"] == 3
    assert json.loads(site.files["releases/2026.W52/release.json"]) == about
    assert about["shards"] == [{"key": "shards/audio-000001-b1.tar", "clips": 3, "bytes": len(site.files["shards/audio-000001-b1.tar"])}]
    for s in about["slices"]:
        assert [f["bytes"] for f in s["files"]] == [len(site.files[f["key"]]) for f in s["files"]]
    for key, data in site.files.items():
        assert (tmp_path / key).read_bytes() == data
    assert site.releases["2026.W52"]["shards"] == ["shards/audio-000001-b1.tar"], "what a takedown goes by"

    # The next week: a new list, and a shard for the new clip only.
    first = site.files["shards/audio-000001-b1.tar"]
    site.add(4)
    b.build(builder, "2026.W53")
    assert shards(site) == ["shards/audio-000001-b1.tar", "shards/audio-000002-b2.tar"]
    listed = json.loads(site.files["releases/2026.W53/release.json"])["shards"]
    assert listed == [{"key": k, "clips": n, "bytes": len(site.files[k])} for k, n in (("shards/audio-000001-b1.tar", 3), ("shards/audio-000002-b2.tar", 1))]
    assert site.files["shards/audio-000001-b1.tar"] == first and names(site.files["shards/audio-000002-b2.tar"]) == ["clip_0000000004.wav"]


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
    site.shards["shards/audio-000041-b1.tar"] = {"clips": 1, "bytes": 1}
    site.add(1, shard="shards/audio-000041-b1.tar")
    for n in range(2, 12):
        site.add(n)  # About 8 kB each.
    b.pack(builder, list(site.clips.values()), 30_720, True, "b1")
    assert shards(site) == [f"shards/audio-{n:06d}-b1.tar" for n in (42, 43, 44, 45)]
    assert all(len(site.files[k]) <= 30_720 for k in shards(site))
    assert sorted(n for k in shards(site) for n in names(site.files[k])) == [f"clip_{n:010d}.wav" for n in range(2, 12)]


def test_a_clip_over_the_limit_stops_the_build(site, builder):
    site.add(1)
    with pytest.raises(b.BuildError, match="over the size of a shard"):
        b.pack(builder, list(site.clips.values()), 5000, True, "b1")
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
    assert shards(site) == ["shards/audio-000001-b1.tar"] and not site.shards and not site.releases
    left = site.files["shards/audio-000001-b1.tar"]
    site.before = lambda m, p: None
    site.add(2)  # Settled in between.
    b.build(builder, "2026.W52")
    assert site.files["shards/audio-000001-b1.tar"] == left, "nothing is written over, whoever's it is"
    assert list(site.shards) == ["shards/audio-000001-b2.tar"]
    assert names(site.files["shards/audio-000001-b2.tar"]) == ["clip_0000000001.wav", "clip_0000000002.wav"]


def test_a_release_built_again_leaves_the_one_there_whole_until_its_done(site, builder, client, tmp_path):
    site.add(1), site.add(2)
    b.build(builder, "2026.W52")
    before = dict(site.files)
    site.add(3)
    fail_at(site, "PUT", "/build/files/releases/2026.W52/b2/train.parquet")
    with pytest.raises(b.BuildError):
        b.build(builder, "2026.W52")
    assert {k: site.files[k] for k in before} == before
    assert len(fetch("2026.W52", "all", tmp_path, client=client)) == 2
    site.before = lambda m, p: None
    b.build(builder, "2026.W52")
    assert len(fetch("2026.W52", "all", tmp_path, client=client)) == 3
    assert json.loads(site.files["releases/2026.W52/release.json"])["clips"] == 3


def test_a_builds_id_is_its_own():
    assert len({REAL_ID() for _ in range(100)}) == 100
    key = b.shard_key(7, REAL_ID())
    assert b.SHARD_KEY.fullmatch(key) and b.next_number([key, "shards/audio-000003.tar", "shards/other.tar"]) == 8


def test_stopped_after_registering_shards(site, builder):
    site.add(1)
    fail_at(site, "PUT", "/build/files/releases/2026.W52/b1/all.jsonl.gz")
    with pytest.raises(b.BuildError):
        b.build(builder, "2026.W52")
    assert not site.releases
    site.before = lambda m, p: None
    before = len(site.asked)
    b.build(builder, "2026.W52")
    assert shards(site) == ["shards/audio-000001-b1.tar"] and "2026.W52" in site.releases
    assert not [p for m, p in site.asked[before:] if "/audio/" in p or (m, p) == ("POST", "/build/shards")], "nothing is packed twice"


def test_numbers_go_on_from_shards_no_clip_names(site, builder):
    for n in (1, 2, 3):
        site.shards[f"shards/audio-{n:06d}.tar"] = OTHER
        site.files[f"shards/audio-{n:06d}.tar"] = b"old"
    site.add(1)
    about = b.build(builder, "2026.W52")
    assert site.files["shards/audio-000003.tar"] == b"old"
    assert [s["key"] for s in about["shards"]] == ["shards/audio-000004-b1.tar"]
    assert len([p for m, p in site.asked if m == "PUT" and "/shards/" in p]) == 1, "found by asking, not by trying"


def test_two_builds_at_once(site, builder):
    site.add(1), site.add(2)
    other = []

    def meanwhile(method, path):
        # Another build, all of it, between our upload and our registering it.
        if (method, path) == ("POST", "/build/shards") and not other:
            other.append(True)
            b.build(b.Site(site.url, "build-secret", wait=0), "2026.W52")

    site.before = meanwhile
    about = b.build(builder, "2026.W52")
    assert list(site.shards) == ["shards/audio-000001-b2.tar", "shards/audio-000001-b1.tar"]
    assert [s["key"] for s in about["shards"]] == ["shards/audio-000001-b2.tar"], "a clip's first shard is the one"
    assert names(site.files["shards/audio-000001-b2.tar"]) == ["clip_0000000001.wav", "clip_0000000002.wav"]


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
    assert b.build(builder, "2026.W52")["clips"] == 1 and lost == [200] and list(site.shards) == ["shards/audio-000001-b1.tar"]


def test_clips_in_a_shard_the_site_does_not_know_stop_the_build(site, builder):
    site.add(1, shard="shards/audio-000001-b1.tar")
    with pytest.raises(b.BuildError, match="no record of"):
        b.build(builder, "2026.W52")


def test_a_clip_registered_elsewhere_keeps_its_first_shard(site, builder):
    site.add(1), site.add(2)

    def other(method, path):
        if (method, path) == ("POST", "/build/shards"):
            site.shards["shards/audio-000900-b1.tar"] = OTHER
            site.clips["clip_0000000001"]["shard"] = "shards/audio-000900-b1.tar"

    site.before = other
    b.build(builder, "2026.W52")
    rows = pq.read_table(io.BytesIO(site.files["releases/2026.W52/b1/all.parquet"])).to_pylist()
    assert [r["shard"] for r in rows] == ["shards/audio-000900-b1.tar", "shards/audio-000001-b1.tar"]


def test_a_clip_withdrawn_or_missing_is_left_out(site, builder):
    site.add(1), site.add(2), site.add(3, frames=True)
    del site.frames["clip_0000000003"]

    def withdraw(method, path):
        if (method, path) == ("POST", "/build/shards"):
            site.clips.pop("clip_0000000001", None)

    site.before = withdraw
    about = b.build(builder, "2026.W52")
    # The shard it was in is withheld from the start, and the other clip is packed again.
    assert about["clips"] == 1 and site.withheld == {"shards/audio-000001-b1.tar"}
    assert [s["key"] for s in about["shards"]] == ["shards/audio-000002-b1.tar"]
    assert names(site.files["shards/audio-000002-b1.tar"]) == ["clip_0000000002.wav"]


def test_the_other_clips_of_a_withheld_shard_are_packed_again(site, builder):
    for n in (1, 2, 3):
        site.add(n)
    b.build(builder, "2026.W52")
    site.take_out("clip_0000000002")
    assert "2026.W52" in site.withdrawn
    about = b.build(builder, "2026.W53")
    assert about["clips"] == 2 and [s["key"] for s in about["shards"]] == ["shards/audio-000002-b2.tar"]
    assert names(site.files["shards/audio-000002-b2.tar"]) == ["clip_0000000001.wav", "clip_0000000003.wav"]


def test_another_recording_of_a_test_clip_isnt_trained_on(site, builder):
    p25 = {"wacn": "BEE00", "sys_id": "1A2"}
    site.add(1, split="test", started_at=100_000, system=p25)
    site.add(2, started_at=103_000, system={**p25, "id": "sys_2"}, freq_hz=852_000_000)  # Another contributor's, from another tower.
    site.add(3, started_at=99_000, system={"id": "sys_3"})  # The same frequency and state, and it doesn't say what system.
    site.add(4, started_at=101_000)  # The same system at the site.
    site.add(5, started_at=101_000, system={**p25, "id": "sys_2"}, talkgroup={"number": 102}, freq_hz=852_000_000)  # Another talkgroup.
    site.add(6, started_at=160_000, system=p25)  # A later call.
    about = b.build(builder, "2026.W52")
    listed = {s["slice"]: s["clips"] for s in about["slices"]}
    assert (listed["all"], listed["train"], listed["test"], listed["digital"]) == (6, 2, 1, 2)
    rows = pq.read_table(io.BytesIO(site.files["releases/2026.W52/b1/all.parquet"])).to_pylist()
    assert [r["split"] for r in rows] == ["test", "near-test", "near-test", "near-test", "train", "train"]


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
    assert (tmp_path / "shards/audio-000001-b2.tar").exists() and (tmp_path / "releases/2026.W52/release.json").exists()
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


def test_a_shard_is_registered_with_the_clips_whose_frames_it_holds(site, builder):
    """The site goes by this to say which clips have frames, so it has to match what was packed."""
    plain, framed = site.add(1), site.add(2, frames=True)
    b.build(builder, "2026.W52")
    assert site.framed == {framed["id"]} and plain["id"] not in site.framed
