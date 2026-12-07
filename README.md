# Analysis of Whisper Models on Song Lyrics

## Experiment definition

The complete, versioned experiment design is in
[`experiment.json`](experiment.json). It fixes the model matrix, decoding
settings, audio format, per-segment SNR definition, conditions, and dataset
layout. Every model uses the same decoding settings; model size is the
independent model variable.

The conditions are:

| Condition |      Target SNR |
| --------- | --------------: |
| `clean`   | vocal stem only |
| `quiet`   |           20 dB |
| `medium`  |           10 dB |
| `loud`    |            0 dB |

SNR is measured per lyric segment from the vocal-stem RMS. The three
instrumental stems (`drums`, `bass`, and `other`) are summed, then scaled as a
group to the target SNR. Prepared clips are mono, 16 kHz, 16-bit PCM WAV.

## Dataset setup

Obtain MUSDB18 and the matching MUSDB18_Lyrics release from their official
sources and review their licenses before use. Do not commit or redistribute
the datasets. Arrange them as:

```text
MUSDB18_Lyrics/train_lyrics/*.txt
MUSDB18_Lyrics/test_lyrics/*.txt
MUSDB18/train/<track>/vocals.wav
MUSDB18/train/<track>/drums.wav
MUSDB18/train/<track>/bass.wav
MUSDB18/train/<track>/other.wav
MUSDB18/test/<track>/vocals.wav
MUSDB18/test/<track>/drums.wav
MUSDB18/test/<track>/bass.wav
MUSDB18/test/<track>/other.wav
```

Track directory names must exactly match the lyric file stems. Lyrics from
`train_lyrics` resolve under `MUSDB18/train`; designated validation tracks
remain labeled `val`. Lyrics from `test_lyrics` resolve under `MUSDB18/test`.

## Preparing clips

Install the project dependencies (including `pydub` and an ffmpeg installation),
then run:

```bash
python prepare_experiment.py --dataset-root . --output-root prepared
```

Preparation defaults to all partitions (`train`, `val`, and `test`), covering
all lyric-matched songs in both audio folders. Use `--limit 10` for a small
pilot. The command creates
`prepared/<partition>/<condition>/<snippet_name>.wav` and a
`prepared/segments.jsonl` manifest containing requested and measured SNR
values. Missing stems or lyric directories fail explicitly rather than
producing partial output.

## Running a transcription pilot

After preparing clips, run one model, two conditions, and three test clips:

```bash
python transcribe_experiment.py \
  --prepared-root prepared \
  --results-root results \
  --model whisper-tiny \
  --condition clean quiet medium loud \
  --partition test \
  --limit 3
```

For the full run, omit `--model` to use every configured model, select the four
mix conditions with `--condition clean quiet medium loud`, and omit
`--partition` to run train, validation, and test.

The runner uses the decoding settings in `experiment.json`, saves raw
Whisper responses, and writes evaluator-compatible files under
`results/<model>/<condition>/<partition>/`. Existing raw records are skipped
on restart; use `--force` to retranscribe them. Evaluate a run with:

```bash
python evaluate.py results/whisper-tiny/quiet/test/predictions.json --partition test
```

## Running with one MP4 and lyrics

Separate MUSDB18 stems are not required for a direct pilot. Provide an MP4
and either timestamped MUSDB-style lyrics or plain-text lyrics:

```bash
python transcribe_experiment.py \
  --media song.mp4 \
  --lyrics song.txt \
  --model whisper-tiny \
  --prepared-root prepared \
  --results-root results
```

Timestamped lyrics use `MM:SS MM:SS <a/b/c/d> <text>`. The command clips and
transcribes each eligible segment. Plain text is transcribed as one full-song
segment. This is an original-audio baseline, not a controlled SNR experiment,
because no instrumental stems are present.

Evaluate a direct-media run with:

```bash
python evaluate.py \
  results/whisper-tiny/original/pilot/predictions.json \
  --manifest prepared/segments.jsonl
```

example:

```bash
python transcribe_experiment.py \
  --media "MUSDB18_Lyrics/Cristina Vane - So Easy.stem.mp4" \
  --lyrics "MUSDB18_Lyrics/test_lyrics/Cristina Vane - So Easy.txt" \
  --model whisper-tiny \
  --prepared-root prepared \
  --results-root results
```

```bash
python evaluate.py \
  results/whisper-tiny/original/pilot/predictions.json \
  --manifest prepared/segments.jsonl
```
