import json

import pytest

import build_release
from r2t_download import Client, Filter, FilterError, R2TError, fetch, main

ROW = {"audio_type": "digital", "snr": 25.5, "system_state": "VA", "has_frames": True, "noise": None, "labels": 2, "tokens": []}


@pytest.mark.parametrize(
    "text, want",
    [
        ('audio_type == "digital" and snr >= 20 and system_state in ("VA","MD")', True),
        ("snr>=25.5 AND snr<26", True),
        ("snr > -5", True),
        ("system_state not in ('VA',)", False),
        ("not snr > 30", True),
        ('snr > 30 or labels == 2 and system_state == "MD"', False),
        ('(snr > 30 or labels == 2) and system_state == "VA"', True),
        ("has_frames == true and has_frames != False", True),
        ("noise == null", True),
        ("noise < 0", False),
        ("noise >= 0", False),
        ("noise != 3", True),
        ("snr != null", True),
        ('system_state >= "VA"', True),
    ],
)
def test_filters(text, want):
    assert Filter(text)(ROW) is want


@pytest.mark.parametrize(
    "text",
    [
        "", "snr", "has_frames", "true", "1 == 1", "20 < snr", "snr >=", "snr >= noise", "snr = 20", "snr == 20 20", "snr >= 20 and", "(snr >= 20", "snr >= 20)",
        "system_state in ()", 'system_state in "VA"', "system_state == VA", "snr < true", "snr < null", "10 < snr < 20", "snr + 1 > 2", "snr >= 1e5",
        '__import__("os").system("true")', "snr.__class__ == 1", "tokens[0] == 1", 'len(tokens) == 0', "lambda: 0", "snr == 20; labels == 2", "(" * 200 + "snr == 1" + ")" * 200,
    ],
)  # fmt: skip
def test_only_comparisons_are_filters(text):
    with pytest.raises(FilterError):
        Filter(text)


@pytest.mark.parametrize("text", ['snr == "20"', "system_state == 3", "has_frames == 1", 'tokens == "a"', "tokens == null"])
def test_comparing_different_kinds_is_a_mistake(text):
    with pytest.raises(FilterError):
        Filter(text)(ROW)


@pytest.fixture
def released(site, builder):
    for n in range(1, 7):
        site.add(n, snr=n * 10, frames=n == 1, split="test" if n == 6 else "train")
    build_release.build(builder, "2026.W52", shard_mb=0.031)
    assert len(site.shards) == 2
    site.asked.clear()
    return site


def files_asked(site):
    return [p.split("/")[-1] for _, p in site.asked if "/files/" in p]


@pytest.mark.parametrize("format", ["parquet", "jsonl"])
def test_gets_only_the_shards_and_files_a_filter_needs(released, client, tmp_path, format):
    rows = fetch("latest", "train", tmp_path, filter="snr <= 20", format=format, client=client)
    assert files_asked(released) == [f"train.{'parquet' if format == 'parquet' else 'jsonl.gz'}", "audio-000001.tar"]
    assert sorted(p.name for p in (tmp_path / "audio").iterdir()) == ["clip_0000000001.frames.jsonl.gz", "clip_0000000001.wav", "clip_0000000002.wav"]
    assert [json.loads(line) for line in (tmp_path / "manifest.jsonl").open()] == rows
    assert (rows[0]["audio_path"], rows[0]["frames_path"], rows[1]["frames_path"]) == ("audio/clip_0000000001.wav", "audio/clip_0000000001.frames.jsonl.gz", None)
    assert (tmp_path / rows[1]["audio_path"]).read_bytes() == released.audio["clip_0000000002"]
    assert not (tmp_path / "shards").exists()

    # Again, for more: what's there isn't downloaded again.
    released.asked.clear()
    fetch("2026.W52", "train", tmp_path, format=format, limit=2, client=client)
    assert len(files_asked(released)) == 1


def test_clips_taken_out_since_are_never_given(released, client, tmp_path, capsys):
    def there():
        return sorted(p.name for p in tmp_path.rglob("*") if p.is_file())

    released.removed = [{"id": "clip_0000000001", "shard": "shards/audio-000001.tar"}]
    rows = fetch("2026.W52", "train", tmp_path, limit=2, client=client)
    assert [r["id"][-1] for r in rows] == ["2", "3"], "the limit is of what's left"
    assert there() == ["clip_0000000002.wav", "clip_0000000003.wav", "manifest.jsonl"]
    assert "clip_0000000001" not in (tmp_path / "manifest.jsonl").read_text()
    assert "1 clips have been taken out" in capsys.readouterr().err

    # Taken out after it was downloaded: gone from the manifest, and its owner is told about the file.
    released.removed.append({"id": "clip_0000000002", "shard": "shards/audio-000001.tar"})
    assert [r["id"][-1] for r in fetch("2026.W52", "train", tmp_path, filter="snr <= 30", client=client)] == ["3"]
    said = capsys.readouterr().err
    assert "2 clips have been taken out" in said and "Delete these" in said and "clip_0000000002.wav" in said


def test_nothing_is_given_if_the_site_cannot_say_what_was_taken_out(released, client, tmp_path):
    released.before = lambda m, p: 500 if p == "/datasets/removed" else None
    with pytest.raises(R2TError, match="removed"):
        fetch("2026.W52", "train", tmp_path, client=client)
    assert not (tmp_path / "manifest.jsonl").exists() and not (tmp_path / "audio").exists()


def test_no_audio_and_limit(released, client, tmp_path):
    rows = fetch("2026.W52", "all", tmp_path, audio=False, limit=2, client=client)
    assert len(rows) == 2 and rows[0]["audio_path"] is None and not (tmp_path / "audio").exists()
    assert files_asked(released) == ["all.parquet"]


def test_a_download_cut_short_goes_on_from_there(released, client, tmp_path, monkeypatch):
    monkeypatch.setattr("r2t_download.CHUNK", 500)
    released.cut = 1000
    fetch("2026.W52", "train", tmp_path, filter="snr <= 20", client=client)
    assert released.ranges == [None, None, "bytes=1000-"]


@pytest.mark.parametrize("left", ["some", "all", "too much"])
def test_goes_on_from_a_part_left_by_an_earlier_run(released, client, tmp_path, left):
    shard = released.files["shards/audio-000001.tar"]
    (tmp_path / "shards").mkdir()
    (tmp_path / "shards/audio-000001.tar.part").write_bytes({"some": shard[:700], "all": shard, "too much": shard + b"!"}[left])
    rows = fetch("2026.W52", "train", tmp_path, filter="snr <= 20", client=client)
    assert (tmp_path / rows[0]["audio_path"]).read_bytes() == released.audio["clip_0000000001"]
    assert len([r for r in released.ranges if r]) == 1


def test_sizes_and_checksums_are_checked(released, client, tmp_path):
    good = released.files["releases/2026.W52/train.parquet"]
    released.files["releases/2026.W52/train.parquet"] += b"!"
    with pytest.raises(R2TError, match="its list says"):
        fetch("2026.W52", "train", tmp_path, client=client)
    released.files["releases/2026.W52/train.parquet"] = good
    tar = bytearray(released.files["shards/audio-000001.tar"])
    tar[600] ^= 255
    released.files["shards/audio-000001.tar"] = bytes(tar)
    with pytest.raises(R2TError, match="checksum"):
        fetch("2026.W52", "train", tmp_path, client=client)


def test_what_is_wrong_is_said(released, client, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("R2T_TOKEN", raising=False)
    for token in ("r2d_bad", "r2d_noterms", None):
        released.asked.clear()
        with pytest.raises(R2TError, match="(?s)sign in at .*accept the terms.*make a token"):
            fetch("2026.W52", "train", tmp_path, client=Client(released.url, token, wait=0))
        assert len(files_asked(released)) == (1 if token else 0), "a refusal isn't tried again"
    with pytest.raises(R2TError, match="It has: all, train"):
        fetch("2026.W52", "nope", tmp_path, client=client)
    with pytest.raises(R2TError, match="no such release"):
        fetch("2025.W01", "all", tmp_path, client=client)
    with pytest.raises(FilterError, match="no column snrr"):
        fetch("2026.W52", "all", tmp_path, filter="snrr > 3", client=client)
    assert main(["get", "--url", released.url, "--slice", "all", "--out", str(tmp_path)]) == 1
    assert "export R2T_TOKEN" in capsys.readouterr().err


def test_list_needs_no_token(released, capsys):
    assert main(["list", "--url", released.url]) == 0
    assert "2026.W52" in (out := capsys.readouterr().out) and "voice-p25" in out
