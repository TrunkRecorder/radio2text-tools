import json
import shlex
import subprocess
import sys

import pytest
from conftest import TOOLS

import build_release
from r2t_download import fetch


@pytest.fixture
def folder(site, builder, client, tmp_path):
    site.add(1)
    site.add(2, speakers=[{"unit": 7, "tag": "", "pos": 0}, {"unit": 8, "tag": "", "pos": 1}])
    site.add(3, split="test", speakers=[{"unit": 10, "tag": "", "pos": 0}, {"unit": 10, "tag": "", "pos": 2}], noise=None)
    site.add(4, text_spoken="<unintelligible> en route", tokens=[{"s": "", "gap": 1}, {"s": "en"}, {"s": "route"}], speakers=[{"unit": -1, "tag": "", "pos": 0}])
    site.add(5, text_spoken="uh", text_written="", text_normalized="")
    build_release.build(builder, "2026.W52")
    fetch("2026.W52", "all", tmp_path / "in", client=client)
    return tmp_path


def run(name, folder, *more, ok=True):
    r = subprocess.run([sys.executable, str(TOOLS / "convert" / f"{name}.py"), str(folder / "in"), "--out", str(folder / "out"), *more], capture_output=True, text=True)
    assert (r.returncode == 0) is ok, r.stderr
    return folder / "out", r.stderr


def lines(path):
    return [json.loads(line) for line in path.open()]


def test_hf(folder):
    out, said = run("to_hf", folder, "--push", "someone/radio")
    assert "Left out columns with no values in a split: noise" in said
    train = lines(out / "train/metadata.jsonl")
    assert [r["file_name"] for r in train] == [f"clip_{n:010d}.wav" for n in (1, 2, 4, 5)] and all((out / "train" / r["file_name"]).exists() for r in train)
    assert train[0]["text"] == "engine fourteen uh clip 1" and train[0]["system_state"] == "VA" and "tokens" not in train[0] and "shard" not in train[0]
    assert [r["file_name"] for r in lines(out / "test/metadata.jsonl")] == ["clip_0000000003.wav"]
    assert "hf upload someone/radio" in said


def test_whisper_and_nemo(folder):
    out, said = run("to_whisper", folder, "--text", "written", "--skip-gaps")
    assert lines(out / "train.jsonl")[0] == {"audio": str((folder / "in/audio/clip_0000000001.wav").resolve()), "text": "Engine 14 clip 1", "duration": 0.5}
    assert len(lines(out / "train.jsonl")) == 2 and "1 clips with a stretch" in said and "1 clips with no words" in said
    assert "isn't empty" in run("to_nemo", folder, ok=False)[1]
    (folder / "out").rename(folder / "before")
    out, _ = run("to_nemo", folder)
    assert lines(out / "test.json") == [{"audio_filepath": str((folder / "in/audio/clip_0000000003.wav").resolve()), "duration": 0.5, "text": "engine fourteen uh clip 3"}]


def test_whisper_resampled(folder):
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("soxr")
    out, _ = run("to_whisper", folder, "--resample")
    info = soundfile.info(lines(out / "train.jsonl")[0]["audio"])
    assert (info.samplerate, info.channels, info.frames, info.subtype) == (16000, 1, 8000, "PCM_16")


def test_whisper_says_what_resampling_needs(folder):
    # A module that can't be imported, in place of soxr.
    code = f"import sys, runpy; sys.modules['soxr'] = None; sys.path.insert(0, {str(TOOLS / 'convert')!r}); sys.argv = ['to_whisper', {str(folder / 'in')!r}, '--out', {str(folder / 'out')!r}, '--resample']; runpy.run_path({str(TOOLS / 'convert/to_whisper.py')!r}, run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 1 and "pip install soundfile soxr" in r.stderr and not (folder / "out").exists()


def test_kaldi_reads_flac_through_the_flac_command(folder):
    text = (folder / "in/manifest.jsonl").read_text().replace("clip_0000000003.wav", "clip 3's.flac")
    (folder / "in/manifest.jsonl").write_text(text)
    (folder / "in/audio/clip 3's.flac").write_bytes(b"flac")
    out, _ = run("to_kaldi", folder)
    command = (out / "test/wav.scp").read_text().split(" ", 1)[1].strip()
    assert command.endswith(" |") and shlex.split(command[:-2]) == ["flac", "-c", "-d", "-s", str((folder / "in/audio/clip 3's.flac").resolve())]


def test_kaldi(folder):
    out, _ = run("to_kaldi", folder)
    spk = dict(line.split() for line in (out / "train/utt2spk").read_text().splitlines())
    radio = "sys_0000000001_7"
    assert spk == {
        f"{radio}-clip_0000000001": radio, f"{radio}-clip_0000000005": radio,
        "clip_0000000002-clip_0000000002": "clip_0000000002",  # Two radios.
        "clip_0000000004-clip_0000000004": "clip_0000000004",  # Nobody knows whose.
    }  # fmt: skip
    for name in ("wav.scp", "text", "utt2spk", "spk2utt"):
        keys = [line.split()[0] for line in (out / "train" / name).read_text().splitlines()]
        assert keys == sorted(keys) and (name == "spk2utt" or keys == list(spk))
    assert f"{radio} {radio}-clip_0000000001 {radio}-clip_0000000005\n" in (out / "train/spk2utt").read_text()
    assert (out / "test/utt2spk").read_text() == "sys_0000000001_10-clip_0000000003 sys_0000000001_10\n"
    assert (out / "test/text").read_text() == "sys_0000000001_10-clip_0000000003 engine fourteen uh clip 3\n"
    wav = (out / "test/wav.scp").read_text().split(" ", 1)[1].strip()
    assert wav == str((folder / "in/audio/clip_0000000003.wav").resolve())
