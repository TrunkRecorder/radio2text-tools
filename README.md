# radio2text tools

Tools for [radio2text.com](https://radio2text.com), an open speech-to-text dataset of public safety radio.

- **Using the dataset**: `r2t_download.py` downloads a release, or the part of one you want. `convert/` turns that into
  what your trainer reads.
- **Keeping the site**: `build_release.py` builds the week's release.

Python 3.10 or later:

```bash
git clone https://github.com/TrunkRecorder/radio2text-tools
cd radio2text-tools
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Download

See what there is (no account needed):

```bash
python r2t_download.py list
python r2t_download.py list --release 2026.W52     # every slice of an earlier one
```

To download, sign in at [radio2text.com](https://radio2text.com), accept the terms on the datasets page and make a
token there. It's shown once.

```bash
export R2T_TOKEN=r2d_...

python r2t_download.py get --release 2026.W52 --slice train --out radio

# Only some of it: only the audio files those clips are in are downloaded.
python r2t_download.py get --release 2026.W52 --slice train --out strong \
    --filter 'audio_type == "digital" and snr >= 20 and system_state in ("VA", "MD")'

# A look first: the list without audio, or a few clips.
python r2t_download.py get --release 2026.W52 --slice train --out look --no-audio
python r2t_download.py get --release 2026.W52 --slice train --out look --limit 20
```

If it stops, run the same command again: it goes on from where it was. Name the release (not the default, the newest)
in anything you want to be able to repeat.

You get `manifest.jsonl`, a line per clip, and `audio/`. From Python:

```python
from r2t_download import fetch
rows = fetch("2026.W52", "train", "radio", filter="snr >= 20", limit=100)
```

### Clips that were taken out

Anyone can ask for a clip to be taken out of the dataset. New releases don't have it, but one made earlier still lists
it, and its audio is still in the tar file it was packed in. So every download asks the site which clips those are
(`GET /api/v1/datasets/removed`, open to anyone), leaves them out of the manifest and the audio, and says how many. The
same release can therefore come to a few clips fewer later on. There's no option to keep them.

For what you downloaded before, run the same `get` again now and then: the manifest is made without them, and the audio
files to delete are named. Do the same for anything you made from it (`convert/`), and for tar files kept with
`--keep-shards`.

### Slices

`all` is everything and `test` is the test set. **Every other slice leaves the test clips out**, so any of them is safe
to train on: `train`, `analog`, `digital`, `voice-p25` (a voice mode), `state-va`, `system-<id>`, `domain-fire` (a
service) and `has-frames` (with the vocoder's frames). To measure on part of the test set, filter it:
`--slice test --filter 'system_state == "VA"'`.

### Filters

A column compared with a value, joined by `and`, `or`, `not` and parentheses.

| | |
|---|---|
| `snr >= 20` | `==` `!=` `<` `<=` `>` `>=` |
| `system_state in ("VA", "MD")` | also `not in` |
| `has_frames == true` | yes-or-no columns need the comparison |
| `snr != null` | a missing value equals only `null`, and is never more or less than anything |

### Columns

| | |
|---|---|
| `id`, `split` | The clip, and `train` or `test` |
| `text_spoken` | Every word as said: `engine fourteen uh respond to benning road`. A stretch nobody could make out is `<unintelligible>`, and a cut-off word ends in `-` |
| `text_written` | As it would be written: `Engine 14 respond to Benning Road` |
| `text_normalized` | For scoring: spoken, without fillers, gaps and cut-off words |
| `tokens` | The words with what was marked: `s` spoken, `w` written, `k` kind, `unsure`, `gap`, `frag` (cut off), and `t0`/`t1` seconds where known. (`b`, `n` and `j` are only about lining words up with the audio) |
| `labels`, `agreement` | How many people labeled it, and how it was settled |
| `duration`, `started_at`, `settled_at` | Seconds; milliseconds since 1970 (UTC) |
| `audio_type`, `voice_mode`, `freq_hz` | `analog` or `digital`, and which kind |
| `signal`, `noise`, `snr`, `clean_voice_pct`, `error_count`, `frames`, `bad_frames`, `loudness_leveled` | Quality, as the recorder measured it. Null where it didn't |
| `speakers` | Who talks when: `[{unit, tag, pos}]`, `pos` in seconds |
| `system_…`, `talkgroup_…` | Where it was heard: `system_state`, `system_county` (FIPS), `system_name`, `talkgroup_domain`, `talkgroup_description`… |
| `site`, `sha256`, `audio_format`, `has_frames` | The recorder it came from, and its audio file |
| `shard`, `audio_member`, `frames_member` | Where the audio is: a tar file, and the names in it |
| `audio_path`, `frames_path` | Only in `manifest.jsonl`: the files, from its folder |

## Convert

Each takes a downloaded folder and writes a new one, with `train` and `test` kept apart. `--text` chooses the
transcript: `spoken` (the default: research says verbatim spoken-form labels train best), `written` or `normalized`.
`--skip-gaps` leaves out clips with an `<unintelligible>` stretch.

```bash
python convert/to_hf.py      radio --out radio-hf        # Hugging Face audiofolder
python convert/to_whisper.py radio --out radio-whisper --resample
python convert/to_nemo.py    radio --out radio-nemo
python convert/to_kaldi.py   radio --out radio-kaldi
```

| | Writes |
|---|---|
| `to_hf.py` | `train/` and `test/` with the audio and `metadata.jsonl`, for `load_dataset("audiofolder", data_dir="radio-hf")`. `--push you/name` prints the commands that would upload it, and runs nothing |
| `to_whisper.py` | `train.jsonl` of `{"audio", "text", "duration"}`. `--resample` also writes 16 kHz WAVs, which needs `pip install soundfile soxr` |
| `to_nemo.py` | `train.json` of `{"audio_filepath", "duration", "text"}` |
| `to_kaldi.py` | `train/` with `wav.scp`, `text`, `utt2spk`, `spk2utt`. The speaker is the radio when only one talks, else the clip. There's no `segments`: each recording is one utterance |

All but `to_hf.py` (and `--resample`) name the audio where it is, so keep the downloaded folder where it was.
`requirements-extras.txt` has what's needed to resample, to load the Hugging Face folder and to run the tests.

## Build a release

For whoever runs the site. The builder reads the settled clips, packs audio that isn't in a shard yet, writes the
slices' lists and registers the release.

```bash
export R2T_BUILD_TOKEN=...                            # the site's BUILD_TOKEN secret
python build_release.py --dry-run                     # say what would be built
python build_release.py --note "What's new"           # this week's
python build_release.py --release 2026.W52-rc1 --out built   # and keep a copy of every file
```

Against a local copy of the site (run from the site's own repository; its secret is `dev`). `RELEASES_PATH` is where it keeps what's
built, `.data/releases` if it isn't set:

```bash
RELEASES_PATH=/tmp/r2t-releases npm run dev:api
R2T_BUILD_TOKEN=dev R2T_URL=http://localhost:8791 python build_release.py
```

This registers the release, and the shards its clips are in, in the server's database (`DB_PATH`, else
`.data/radio2text.db`): try it on a copy.

- **If it fails, run it again.** The top of `build_release.py` says what happens after stopping at each point.
  Building a release again replaces its lists; shards are never written again.
- **Never run two at once**: they could write the same shard. If it happens, the one that notices stops and names
  the shard to check.
- Files go through the site in one request each, so none may be over 100 MB. The builder stops if a list is.
- `releases/<release>/release.json` has the slices, their counts and the shards, with their sizes.

It runs weekly from `.github/workflows/build-release.yml`, which needs the repository secrets `R2T_BUILD_TOKEN` and
`R2T_URL`. Its weekly run does nothing until the repository variable `BUILD_WEEKLY` is `true`. As a container:

```bash
docker build -t radio2text-builder .
docker run --rm -e R2T_BUILD_TOKEN -e R2T_URL radio2text-builder --dry-run
```

## Tests

```bash
pip install -r requirements.txt pytest soundfile soxr
python -m pytest tests
```
