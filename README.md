# Analysis of Whisper Models on Song Lyrics

This project measures how well OpenAI's Whisper speech recognition models transcribe sung lyrics, and whether separating the vocals from the music first helps.
It uses the MUSDB18 dataset, which provides every song as separate studio recordings (vocals, drums, bass, other), together with the MUSDB18_Lyrics line-by-line lyric annotations.

The project tests two claims:

1. **Separating the vocals from the instrumental improves lyric accuracy.** Benefit = WER(mixture) − WER(separated vocals).
2. **Separation helps more when the accompaniment is louder relative to the vocals.** The benefit grows from the quiet to the loud mixture.

Accuracy is measured with word error rate (WER): (substitutions + deletions + insertions) / reference words, added up over all segments (corpus-level WER).

## How the pipeline works

```text
MUSDB18 stems + lyrics
        │
        ▼
prepare_experiment.py   cuts each lyric line into a clip for every condition (clean, quiet, medium, loud)
        │
        ▼
separate_experiment.py  runs Demucs on the quiet/medium/loud clips to make quiet_sep, medium_sep, loud_sep
        │
        ▼
transcribe_experiment.py  transcribes every clip with Whisper (tiny, base, small)
        │
        ▼
analyze.py              scores every model x condition and writes the summary table, figures and examples
(evaluate.py            scores a single predictions file; analyze.py uses its scoring functions)
```

| File | What it does |
| --- | --- |
| `experiment.json` | The experiment definition: models, decoding settings, audio format, conditions and dataset layout. Every script reads it. |
| `musdb_lyrics.py` | Loads the MUSDB18_Lyrics annotations into `LyricsSegment`s and assigns each track to train/val/test. |
| `prepare_experiment.py` | Cuts every lyric line from the stems into a 16 kHz mono WAV for each mixture condition and writes `prepared/segments.jsonl`. |
| `separate_experiment.py` | Runs Demucs (`htdemucs`) on the mixture clips and saves the separated vocals as new conditions. |
| `transcribe_experiment.py` | Transcribes the prepared clips with MLX Whisper, one results folder per model/condition/partition. Resumes interrupted runs. |
| `evaluate.py` | Scores one predictions file against the lyrics (WER, error types, runaway outputs). |
| `analyze.py` | Scores every run at once and writes `results/summary/` (CSV, figures, example transcriptions). |
| `wer.py` | The word error rate function (edit distance with separate substitution/deletion/insertion counts). |
| `main.py` | Early helper functions (clipping and mixing audio) from the start of the project. |
| `tests/` | Unit tests. |
| `planning/` | Notes: changes made, remaining to-do items, and the plan for comparing results. |

## Conditions

| Condition | Audio | Target SNR |
| --- | --- | ---: |
| `clean` | Vocal stem only (the best case: perfect separation) | – |
| `quiet` | Vocals + instruments | 20 dB |
| `medium` | Vocals + instruments | 10 dB |
| `loud` | Vocals + instruments at the same loudness | 0 dB |
| `quiet_sep` | Demucs vocals separated from `quiet` | 20 dB |
| `medium_sep` | Demucs vocals separated from `medium` | 10 dB |
| `loud_sep` | Demucs vocals separated from `loud` | 0 dB |

SNR is measured per lyric segment from RMS loudness: the three instrumental stems (`drums`, `bass`, `other`) are summed and scaled as one group so the vocals are the target number of dB louder.
All clips are mono, 16 kHz, 16-bit PCM WAV.
Only lyric lines with singing (vocals types a, b, c) are used, and lines the dataset authors rejected are left out, which gives 3,005 segments over train, val and test.

Models: `whisper-tiny` (39M), `whisper-base` (74M) and `whisper-small` (244M), all with the same greedy decoding settings from `experiment.json`.
`whisper-medium` and `whisper-large-v3-turbo` are also defined there but are not part of the final experiment.

## Setup

This runs on a Mac with Apple Silicon (MLX Whisper and Demucs both use the Mac's GPU).

1. Install ffmpeg (needed to save and decode audio):
   ```bash
   brew install ffmpeg
   ```
2. Create the project's own virtual environment and install the dependencies:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
   Run every script with `.venv/bin/python`.
3. Get the data. Download MUSDB18-HQ from Zenodo (record 3338373, `musdb18hq.zip`, 22.7 GB) and check its MD5 against the record page.
   Zenodo limits each connection to roughly 0.3 MB/s, so a browser download takes close to 20 hours; downloading over 16 connections takes under 2 hours:
   ```bash
   brew install aria2
   caffeinate -i aria2c -x 16 -s 16 -k 50M --file-allocation=none -d ~/Downloads "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"
   md5 ~/Downloads/musdb18hq.zip
   mkdir -p MUSDB18 && unzip -q ~/Downloads/musdb18hq.zip -d MUSDB18
   ```
   Review the MUSDB18 license and do not commit or redistribute the dataset (the WAV files are gitignored).
   The lyrics go in `MUSDB18_Lyrics/` and the layout should be:
   ```text
   MUSDB18_Lyrics/train_lyrics/*.txt
   MUSDB18_Lyrics/test_lyrics/*.txt
   MUSDB18/train/<track>/{vocals,drums,bass,other,mixture}.wav
   MUSDB18/test/<track>/{vocals,drums,bass,other,mixture}.wav
   ```
   Track folder names must match the lyric file names.
   Validation tracks (listed in `musdb_lyrics.py`) live in `MUSDB18/train` but are labeled `val`.

## Running the experiment

### 1. Prepare the clips (~12 minutes)

```bash
.venv/bin/python prepare_experiment.py --dataset-root . --output-root prepared
```

Output: `prepared/<partition>/<condition>/<track>_<line>.wav` for clean/quiet/medium/loud, and the manifest `prepared/segments.jsonl` (one record per clip with its timestamps, vocals type, and target and measured SNR).
Add `--limit 10` for a quick test.

### 2. Separate the vocals with Demucs (~1.5–2 hours)

```bash
.venv/bin/python separate_experiment.py
```

Output: `prepared/<partition>/{quiet_sep,medium_sep,loud_sep}/*.wav`, the new records appended to `prepared/segments.jsonl`, and `prepared/separation_metadata.json` (Demucs/PyTorch versions and device).
It prints progress every 200 clips with seconds per clip and time remaining.
Clips that already exist are skipped, so an interrupted run can simply be started again.
Use `--limit 20` to time a small sample first.

### 3. Transcribe with Whisper

```bash
.venv/bin/python transcribe_experiment.py --model whisper-tiny whisper-base whisper-small --condition clean quiet medium loud quiet_sep medium_sep loud_sep
```

Always name the models and conditions: with no `--model`, every model in `experiment.json` runs, including medium and large-v3-turbo.
Timing measured on an M-series Mac: about 6 min (tiny), 8 min (base) and 20 min (small) per condition for all 3,005 segments.

Output, per model/condition/partition, in `results/<model>/<condition>/<partition>/`:
- `raw_predictions.jsonl`: the full Whisper output for every clip, with its transcription time.
- `predictions.json`: `{snippet name: transcription}`, the file the scoring scripts read.
- `run_metadata.json`: settings, software versions, timing and timestamps for the run.

Clips already in `raw_predictions.jsonl` are skipped, so runs resume where they stopped; `--force` transcribes everything again.

### 4. Analyze the results (seconds)

```bash
.venv/bin/python analyze.py
```

Output in `results/summary/`:
- `summary.csv`: one row per model x condition with corpus WER, substitution/deletion/insertion rates, median per-segment WER, runaway rate, WER without runaways, WER per vocals type, and seconds per clip.
- `figures/wer_vs_condition.png`: WER at each background level per model (separated results as dashed lines).
- `figures/separation_benefit.png`: WER(mixture) − WER(separated) at each level, the figure for Claims 1 and 2.
- `figures/heatmap_wer.png`, `error_breakdown.png`, `wer_by_vocals_type.png`, `runaway_rate.png`, `runtime_vs_wer.png`.
- `examples.md`: example transcriptions from every model and condition, plus the worst runaway outputs.

It also prints the WER tables in the terminal.
By default train, val and test are pooled (no model is trained, so they are just disjoint sets of songs); `--partition test` scores only the test songs and `--out <folder>` writes somewhere else.
Runs that don't cover every segment are marked with `*` and left out of the figures.

### Running everything overnight

Once the clips are prepared, steps 2–4 can run back to back.
`caffeinate` keeps the Mac awake (keep it plugged in with the lid open), and the log is saved in `results/full_run.log`:

```bash
caffeinate -is sh -c '.venv/bin/python separate_experiment.py && .venv/bin/python transcribe_experiment.py --model whisper-tiny whisper-base whisper-small --condition quiet_sep medium_sep loud_sep && .venv/bin/python analyze.py' 2>&1 | tee results/full_run.log
```

This transcribes only the separated conditions, since the clean/quiet/medium/loud results already exist in `results/`.
Expect about 3.5–4 hours in total.
If it stops partway, run the same command again and it continues where it left off.

## Scoring a single run

```bash
.venv/bin/python evaluate.py results/whisper-small/loud/test/predictions.json --partition test
```

It prints a WER table per vocals type and a line with the median per-segment WER, the number of runaway segments, and WER without them.
`--partition` must match the predictions file; segments without a prediction are scored as empty output (all deletions), and `--only-predicted` scores only the segments that have one (for partial runs).

## Runaway outputs

Whisper sometimes gets stuck repeating a phrase until it hits its token limit (e.g. 242 words of "bet bet bet …" for a 29-word line).
An output counts as a runaway when it is more than twice the reference length and at least 5 words longer.
Only about 2–3.5% of segments are runaways, but they cause roughly half of all errors, so results are reported both with and without them.

## Direct-media pilot (one song, no stems)

A single MP4/WAV file and its lyrics can be transcribed without MUSDB18 stems.
This is an original-audio baseline, not a controlled SNR experiment.
Use a separate `--prepared-root`, because the pilot overwrites the `segments.jsonl` in that folder:

```bash
.venv/bin/python transcribe_experiment.py \
  --media "MUSDB18_Lyrics/Cristina Vane - So Easy.stem.mp4" \
  --lyrics "MUSDB18_Lyrics/test_lyrics/Cristina Vane - So Easy.txt" \
  --model whisper-tiny \
  --prepared-root prepared_pilot \
  --results-root results

.venv/bin/python evaluate.py \
  results/whisper-tiny/original/pilot/predictions.json \
  --manifest prepared_pilot/segments.jsonl
```

Timestamped lyrics use `M:SS M:SS <a/b/c/d> <text>`; plain-text lyrics are transcribed as one full-song segment.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

The default suite uses synthetic audio, lyrics, and predictions. It does not require
MUSDB18 or Whisper model weights. To also check the real lyrics dataset after placing
`MUSDB18_Lyrics/` in the project root, run:

```bash
RUN_MUSDB18_INTEGRATION=1 .venv/bin/python -m unittest discover -s tests
```
