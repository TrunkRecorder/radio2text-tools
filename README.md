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
it, so the site withdraws that release: it can't be downloaded any more, and `get` says to use a newer one (and leaves
nothing behind). The other clips are in the next release. There's no option to keep what was taken out.

You agreed to delete your copies too. Now and then, and before you train, run

```bash
python r2t_download.py clean --out radio
```

It asks the site what's been taken out (`GET /api/v1/datasets/removed`, open to anyone: no token needed) and **deletes**
those clips from `audio/`, from `manifest.jsonl` and any tar file kept with `--keep-shards` that held one, and says which.
Every `get` into the folder does the same first. When it was last asked is kept in `removed.json`.

`convert/` leaves out what `removed.json` lists, and stops if it's missing or over 30 days old: run `clean`, or if the
folder is somewhere without a network, bring it a new list with `--removed FILE` (the answer to that `GET`, saved). What
you already made with `convert/` has to be made again.

### Slices

`all` is everything and `test` is the test set. **Every other slice leaves the test clips out**, so any of them is safe
to train on: `train`, `analog`, `digital`, `voice-p25` (a voice mode), `state-va`, `system-<id>`, `domain-fire` (a
service) and `has-frames` (with the vocoder's frames). To measure on part of the test set, filter it:
`--slice test --filter 'system_state == "VA"'`.

Two recorders can hear the same transmission. A clip that may be another recording of what a test clip is of (the same
talkgroup or frequency, at the same time) is only in `all`, with the split `near-test`, and `convert/` leaves it out: a
model trained on it would have heard the answer.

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
| `id`, `split` | The clip, and `train`, `test` or `near-test` (see Slices) |
| `text_spoken` | Every word as said: `engine fourteen uh respond to benning road`. A stretch nobody could make out is `<unintelligible>`, and a cut-off word ends in `-` |
| `text_written` | As it would be written: `Engine 14 respond to Benning Road` |
| `text_normalized` | For scoring: spoken, without fillers, gaps and cut-off words |
| `tokens` | The words with what was marked: `s` spoken, `w` written, `k` kind, `unsure`, `gap`, `frag` (cut off), and `t0`/`t1` seconds where known. (`b`, `n` and `j` are only about lining words up with the audio) |
| `labels`, `agreement` | How many people labeled it, and how it was settled |
| `duration`, `started_at`, `settled_at` | Seconds; milliseconds since 1970 (UTC) |
| `audio_type`, `voice_mode`, `freq_hz` | `analog` or `digital`, and which kind |
| `signal`, `noise`, `snr`, `clean_voice_pct`, `error_count`, `frames`, `bad_frames`, `loudness_leveled` | Quality, as the recorder measured it. Null where it didn't |
| `lost_frames` | Voice frames sent that never arrived, so aren't in the audio. Null where the recorder couldn't tell |
| `recorder_version`, `plugin_version`, `vocoder` | What made the clip, and its audio from the voice frames (`fixed`, `enhanced` or `mbelib`) |
| `heard_from`, `freq_error_hz` | The system's site it was heard from, and how far off its channel the voice came in |
| `emergency`, `stopped_at`, `end_reason`, `patched_talkgroups` | How the call went: `stopped_at` in milliseconds since 1970, and every talkgroup it was patched with |
| `tones`, `tone_patterns` | Tones heard in it, `[{type, value, pos, len, unit}]`, and the pages and alerts they make up, `[{pattern, tones, lengths, digits, format, pos, len, unit}]` |
| `speakers` | Who talks when: `[{unit, tag, pos, at, emergency}]`, `pos` in seconds, `at` in milliseconds since 1970 |
| `system_…`, `talkgroup_…` | Where it was heard: `system_state`, `system_county` (FIPS), `system_name`, `talkgroup_domain`, `talkgroup_description`… |
| `instance`, `sha256`, `audio_format`, `has_frames` | The recorder it came from, and its audio file |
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
  Every build writes files of its own (its random id is in their names), so nothing is ever written over: a release
  built again replaces the one before only once all of it is there.
- Don't run two at once. Nothing breaks, but both pack the same clips.
- When a packed clip is taken out, the site withholds its shard and withdraws the releases that used it. The next build
  packs the shard's other clips again.
- Files go through the site in one request each, so none may be over 100 MB. The builder stops if a list is.
- `releases/<release>/release.json` has the slices, their files and counts, and the shards, with their sizes. The lists
  are under `releases/<release>/<build id>/`.

It runs weekly from `.github/workflows/build-release.yml`, which needs the repository secrets `R2T_BUILD_TOKEN` and
`R2T_URL`. Its weekly run does nothing until the repository variable `BUILD_WEEKLY` is `true`. As a container:

```bash
docker build -t radio2text-builder .
docker run --rm -e R2T_BUILD_TOKEN -e R2T_URL radio2text-builder --dry-run
```

Both install `requirements.lock`: `requirements.txt` with every version and checksum fixed, because they hold the
site's secret. The top of the file says how to bring it up to date.

## Tests

```bash
pip install -r requirements.txt pytest soundfile soxr
python -m pytest tests
```
