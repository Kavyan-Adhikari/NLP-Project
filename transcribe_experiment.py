# transcribe_experiment.py
# Transcribing the prepared clips with MLX Whisper for every chosen model x condition x partition, saving each run to results/<model>/<condition>/<partition>/ (raw_predictions.jsonl, predictions.json, run_metadata.json).
# Interrupted runs resume where they stopped.

import argparse
import json
import platform
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from musdb_lyrics import parse_lyrics_file
from pydub import AudioSegment


# Starting the config, manifest and cache helpers part of the program.
def load_experiment(path: str | Path) -> dict[str, Any]:
    """
    Loads experiment.json and checks it has the sections transcription needs.

    :param path: path to experiment.json
    :return: the experiment definition
    """
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    for key in ("models", "conditions", "decoding"):
        if key not in config:
            raise ValueError(f"experiment definition is missing {key!r}")
    return config


def _package_version(package: str) -> str | None:
    """
    :param package: installed package name
    :return: its version, or None if it isn't installed
    """
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _read_manifest(
    manifest_path: Path,
    prepared_root: Path,
    partition: str,
    condition: str,
) -> list[dict[str, Any]]:
    """
    Reads the manifest records for one partition/condition and checks that each clip exists on disk.

    :param manifest_path: path to segments.jsonl
    :param prepared_root: folder containing the prepared clips
    :param partition: partition to read
    :param condition: condition to read
    :return: the matching records
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preparation manifest not found: {manifest_path}")

    records = []
    with manifest_path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{manifest_path}, line {line_number}: invalid JSON"
                ) from error
            if (
                record.get("partition") != partition
                or record.get("condition") != condition
            ):
                continue
            snippet_name = record.get("snippet_name")
            if not isinstance(snippet_name, str) or not snippet_name:
                raise ValueError(
                    f"{manifest_path}, line {line_number}: invalid snippet_name"
                )

            # Rebuilding the clip path from prepared_root, so the manifest still works if the folder was moved.
            audio_path = (
                prepared_root / partition / condition / f"{snippet_name}.wav"
            )
            if not audio_path.is_file():
                raise FileNotFoundError(f"Prepared clip not found: {audio_path}")
            record["audio_path"] = str(audio_path)
            records.append(record)

    names = [record["snippet_name"] for record in records]
    if len(names) != len(set(names)):
        raise ValueError(
            f"{manifest_path} contains duplicate snippets for "
            f"{partition}/{condition}"
        )
    return records


def _load_cached_records(path: Path) -> dict[str, dict[str, Any]]:
    """
    Loads the clips already transcribed in an earlier run, which is what makes runs resumable.

    :param path: path to raw_predictions.jsonl
    :return: {snippet name: cached record}, empty if the file doesn't exist
    """
    if not path.exists():
        return {}
    cached: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {line_number}: invalid JSON") from error
            snippet_name = record.get("snippet_name")
            if not isinstance(snippet_name, str) or not isinstance(
                record.get("text"), str
            ):
                raise ValueError(
                    f"{path}, line {line_number}: cache record needs snippet_name and text"
                )
            cached[snippet_name] = record
    return cached


# Starting the transcription and output-file part of the program.
def _transcribe_with_mlx(
    audio_path: str,
    repository: str,
    decoding: dict[str, Any],
) -> dict[str, Any]:
    """
    Transcribes one clip with mlx-whisper.
    Its transcribe() doesn't accept beam_size, best_of or task, so those are removed; MLX decoding is greedy, which matches beam_size=1 and best_of=1.

    :param audio_path: path to the clip
    :param repository: Hugging Face repository of the Whisper model
    :param decoding: decoding settings from experiment.json
    :return: the raw mlx-whisper result (text, segments, ...)
    """
    try:
        import mlx_whisper
    except ImportError as error:
        raise RuntimeError(
            "mlx-whisper is required to transcribe clips; install it before running "
            "the batch runner"
        ) from error

    mlx_decoding = dict(decoding)
    mlx_decoding.pop("beam_size", None)
    mlx_decoding.pop("best_of", None)
    mlx_decoding.pop("task", None)

    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo=repository,
        **mlx_decoding,
    )
    if not isinstance(result, dict):
        raise TypeError("mlx-whisper returned a non-dictionary result")
    return result


def _write_predictions(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """
    Writes predictions.json, the format evaluate.py reads, through a temporary file so it is never half-written.

    :param path: path to predictions.json
    :param records: transcribed records
    """
    predictions = {
        record["snippet_name"]: record["text"]
        for record in records
    }
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary_path.replace(path)


def _write_run_metadata(
    run_dir: Path,
    config: dict[str, Any],
    model_id: str,
    model: dict[str, Any],
    condition: str,
    partition: str,
    records: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    decoding: dict[str, Any],
    force: bool,
) -> None:
    """
    Writes run_metadata.json with the run's settings, software versions and timing.
    Keeps the first run's timestamp when resuming, since a resumed run with nothing pending used to overwrite when the clips were actually transcribed.

    :param run_dir: the run's results folder
    :param config: the experiment definition
    :param model_id: model id from experiment.json
    :param model: the model's entry in experiment.json
    :param condition: condition id
    :param partition: partition name
    :param records: every record requested in this run
    :param pending: records transcribed in this run
    :param selected: cached records for every requested clip
    :param decoding: decoding settings used
    :param force: True if the run ignored the cache
    """
    now = datetime.now(timezone.utc).isoformat()
    metadata_path = run_dir / "run_metadata.json"
    previous: dict[str, Any] = {}
    if not force and metadata_path.is_file():
        try:
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = {}
    first_created = (
        previous.get("first_created_at_utc")
        or previous.get("created_at_utc")
        or now
    )
    elapsed = [
        record.get("elapsed_seconds")
        for record in selected
        if isinstance(record.get("elapsed_seconds"), (int, float))
    ]
    metadata = {
        "experiment_id": config.get("experiment_id"),
        "model_id": model_id,
        "repository": model["repository"],
        "condition": condition,
        "partition": partition,
        "requested_segments": len(records),
        "new_segments_transcribed": len(pending),
        "segments_from_cache": len(records) - len(pending),
        "transcription_seconds_total": round(sum(elapsed), 3),
        "segments_with_timing": len(elapsed),
        "decoding": decoding,
        "mlx_decoding_applied": {
            "temperature": 0.0,
            "beam_size": None,
            "best_of": None,
            "greedy": True,
            "task": None,
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mlx_whisper_version": _package_version("mlx-whisper"),
        "first_created_at_utc": first_created,
        "created_at_utc": now,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


# Starting the direct-media pilot (no stems) part of the program.
def prepare_media_pilot(
    media_path: str | Path,
    lyrics_path: str | Path,
    output_root: str | Path,
    partition: str = "pilot",
    include_rejected: bool = False,
) -> int:
    """
    Prepares a pilot straight from one audio/video file and its lyrics, without MUSDB18 stems (condition "original").
    Timestamped lyrics are cut line by line, and plain-text lyrics become one full-length segment.
    Note: this overwrites <output_root>/segments.jsonl, so point --prepared-root somewhere other than prepared/ when using it.

    :param media_path: path to the MP4/WAV/other media file
    :param lyrics_path: timestamped MUSDB-style lyrics or plain-text lyrics
    :param output_root: folder the clips and segments.jsonl are written to
    :param partition: partition name for the pilot
    :param include_rejected: True to also include rejected lines
    :return: number of clips prepared
    """
    media_path = Path(media_path)
    lyrics_path = Path(lyrics_path)
    output_root = Path(output_root)
    condition = "original"

    if not media_path.is_file():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    if not lyrics_path.is_file():
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_path}")

    # Decoding the media with ffmpeg (through pydub) and converting it to 16 kHz mono 16-bit, like every other clip.
    try:
        media = AudioSegment.from_file(media_path)
    except Exception as error:
        raise RuntimeError(
            f"Could not decode media file {media_path}. "
            "Verify that FFmpeg is installed."
        ) from error

    media = media.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    duration_seconds = len(media) / 1000

    # Trying to parse the lyrics as timestamped first; any line that doesn't match the format means they are plain text.
    lines = lyrics_path.read_text(encoding="utf-8").splitlines()
    timestamped = False
    segments = []
    if lines:
        try:
            segments = [
                segment
                for segment in parse_lyrics_file(lyrics_path, partition)
                if include_rejected or not segment.rejected
            ]
            timestamped = True
        except ValueError:
            timestamped = False

    if not lines:
        text = lyrics_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Lyrics file is empty: {lyrics_path}")
        timestamped = False

    # Building (name, start, end, text, vocals type) for each clip, checking every timestamped line fits inside the media.
    if timestamped:
        prepared_segments = []
        for segment in segments:
            if segment.start < 0 or segment.start >= segment.end:
                raise ValueError(
                    f"Invalid lyric bounds for {segment.snippet_name}: "
                    f"{segment.start}-{segment.end}"
                )
            if segment.end > duration_seconds:
                raise ValueError(
                    f"Lyric end {segment.end:.1f}s exceeds media duration "
                    f"{duration_seconds:.2f}s"
                )
            prepared_segments.append(
                (
                    segment.snippet_name,
                    segment.start,
                    segment.end,
                    segment.text,
                    segment.vocals_type,
                )
            )
    else:
        prepared_segments = [
            (
                f"{media_path.stem}_0",
                0,
                duration_seconds,
                lyrics_path.read_text(encoding="utf-8").strip(),
                "pilot",
            )
        ]

    if not prepared_segments:
        raise ValueError("No eligible lyric segments found")

    destination_root = output_root / partition / condition
    destination_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "segments.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Saving each clip and a manifest record that carries its reference text, since these clips have no MUSDB lyrics entry.
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for snippet_name, start, end, text, vocals_type in prepared_segments:
            audio_path = destination_root / f"{snippet_name}.wav"
            clip = media[int(start * 1000):int(end * 1000)]
            clip.export(audio_path, format="wav")
            manifest.write(
                json.dumps(
                    {
                        "snippet_name": snippet_name,
                        "track": media_path.stem,
                        "partition": partition,
                        "condition": condition,
                        "target_snr_db": None,
                        "measured_snr_db": None,
                        "vocals_type": vocals_type,
                        "start_seconds": start,
                        "end_seconds": end,
                        "reference_text": text,
                        "source_media": str(media_path),
                        "audio_path": str(audio_path),
                    }
                )
                + "\n"
            )
    return len(prepared_segments)


# Starting the batch runner part of the program.
def run_transcriptions(
    config: dict[str, Any],
    prepared_root: str | Path,
    results_root: str | Path,
    model_ids: tuple[str, ...],
    conditions: tuple[str, ...],
    partitions: tuple[str, ...],
    limit: int | None = None,
    force: bool = False,
    transcriber: Callable[[str, str, dict[str, Any]], dict[str, Any]]
    | None = None,
) -> int:
    """
    Runs every selected model x condition x partition, saving results to results/<model>/<condition>/<partition>/.

    :param config: the experiment definition
    :param prepared_root: folder containing the prepared clips and segments.jsonl
    :param results_root: folder the results are written to
    :param model_ids: models to run
    :param conditions: conditions to run
    :param partitions: partitions to run
    :param limit: only transcribe the first N clips per run (for quick tests)
    :param force: True to ignore cached results and transcribe everything again
    :param transcriber: function used to transcribe a clip (swapped out in tests; defaults to MLX Whisper)
    :return: number of clips newly transcribed
    """
    prepared_root = Path(prepared_root)
    results_root = Path(results_root)
    transcriber = transcriber or _transcribe_with_mlx

    models = {model["id"]: model for model in config["models"]}
    configured_conditions = {
        condition["id"]: condition for condition in config["conditions"]
    }
    unknown_models = set(model_ids) - models.keys()
    unknown_conditions = set(conditions) - configured_conditions.keys()
    if unknown_models:
        raise ValueError(f"unknown model ids: {', '.join(sorted(unknown_models))}")
    if unknown_conditions:
        raise ValueError(
            f"unknown condition ids: {', '.join(sorted(unknown_conditions))}"
        )

    decoding = dict(config["decoding"])
    decoding.pop("backend", None)
    created = 0
    for model_id in model_ids:
        model = models[model_id]
        for condition in conditions:
            for partition in partitions:
                records = _read_manifest(
                    prepared_root / "segments.jsonl",
                    prepared_root,
                    partition,
                    condition,
                )
                if limit is not None:
                    records = records[:limit]

                # Finding which clips still need transcribing; --force ignores the cache and starts the raw file over.
                run_dir = results_root / model_id / condition / partition
                run_dir.mkdir(parents=True, exist_ok=True)
                raw_path = run_dir / "raw_predictions.jsonl"
                cached = {} if force else _load_cached_records(raw_path)
                pending = [
                    record for record in records
                    if record["snippet_name"] not in cached
                ]

                # Appending each result to raw_predictions.jsonl as soon as it finishes, so a crash loses at most one clip.
                raw_mode = "w" if force else "a"
                with raw_path.open(raw_mode, encoding="utf-8") as raw_file:
                    for record in pending:
                        started = time.monotonic()
                        result = transcriber(
                            record["audio_path"],
                            model["repository"],
                            decoding,
                        )
                        text = result.get("text")
                        if not isinstance(text, str):
                            raise ValueError(
                                f"transcription for {record['snippet_name']} "
                                "did not contain string text"
                            )
                        cached_record = {
                            **record,
                            "text": text,
                            "result": result,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        raw_file.write(json.dumps(cached_record, ensure_ascii=False) + "\n")
                        raw_file.flush()
                        cached[record["snippet_name"]] = cached_record
                        created += 1

                selected = [cached[record["snippet_name"]] for record in records]
                _write_predictions(run_dir / "predictions.json", selected)
                _write_run_metadata(
                    run_dir, config, model_id, model, condition, partition,
                    records, pending, selected, decoding, force,
                )
    return created


# Starting the command-line part of the program.
def main() -> None:
    """
    Reads the command-line options, prepares a direct-media pilot if asked, then transcribes.
    """
    parser = argparse.ArgumentParser(
        description="Batch-transcribe prepared experiment clips with MLX Whisper."
    )
    parser.add_argument("--config", default="experiment.json")
    parser.add_argument("--prepared-root", default="prepared")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--model", dest="models", nargs="+")
    parser.add_argument("--condition", dest="conditions", nargs="+")
    parser.add_argument(
        "--partition",
        dest="partitions",
        nargs="+",
        default=["train", "val", "test"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--media",
        help="Run a no-stems pilot directly from an MP4, WAV, or other FFmpeg media file",
    )
    parser.add_argument(
        "--lyrics",
        help="Timestamped MUSDB-style lyrics file or plain-text lyrics for --media",
    )
    args = parser.parse_args()

    config = load_experiment(args.config)
    if (args.media is None) != (args.lyrics is None):
        parser.error("--media and --lyrics must be provided together")

    # Switching to the direct-media pilot when --media is given: prepare its clips, then transcribe only that pilot.
    if args.media:
        count = prepare_media_pilot(
            args.media,
            args.lyrics,
            args.prepared_root,
            partition="pilot",
        )
        print(f"Prepared {count} direct-media lyric segments.")
        args.partitions = ["pilot"]
        args.conditions = ["original"]
        if not args.models:
            args.models = ["whisper-tiny"]

    # Defaulting to every model and condition in experiment.json when none are named.
    model_ids = tuple(args.models or [model["id"] for model in config["models"]])
    condition_ids = tuple(
        args.conditions or [condition["id"] for condition in config["conditions"]]
    )
    count = run_transcriptions(
        config,
        args.prepared_root,
        args.results_root,
        model_ids,
        condition_ids,
        tuple(args.partitions),
        args.limit,
        args.force,
    )
    print(f"Transcribed {count} new clips.")


if __name__ == "__main__":
    main()
