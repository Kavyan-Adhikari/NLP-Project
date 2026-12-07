"""Batch-transcribe prepared experiment clips with MLX Whisper.

Each model/condition/partition run gets its own directory:

    results/<model>/<condition>/<partition>/
      raw_predictions.jsonl
      predictions.json
      run_metadata.json

Existing raw records are reused, so an interrupted run can be restarted
without retranscribing completed clips.
"""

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


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load the shared experiment definition."""
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    for key in ("models", "conditions", "decoding"):
        if key not in config:
            raise ValueError(f"experiment definition is missing {key!r}")
    return config


def _package_version(package: str) -> str | None:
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


def _transcribe_with_mlx(
    audio_path: str,
    repository: str,
    decoding: dict[str, Any],
) -> dict[str, Any]:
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
    predictions = {
        record["snippet_name"]: record["text"]
        for record in records
    }
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary_path.replace(path)


def prepare_media_pilot(
    media_path: str | Path,
    lyrics_path: str | Path,
    output_root: str | Path,
    partition: str = "pilot",
    include_rejected: bool = False,
) -> int:
    """Prepare a no-stems pilot from an audio/video file and lyrics.

    Timestamped lyrics use the same ``MM:SS MM:SS type text`` format as
    MUSDB18_Lyrics. A plain-text lyrics file is treated as one full-media
    segment.
    """
    media_path = Path(media_path)
    lyrics_path = Path(lyrics_path)
    output_root = Path(output_root)
    condition = "original"

    if not media_path.is_file():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    if not lyrics_path.is_file():
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_path}")

    try:
        media = AudioSegment.from_file(media_path)
    except Exception as error:
        raise RuntimeError(
            f"Could not decode media file {media_path}. "
            "Verify that FFmpeg is installed."
        ) from error

    media = media.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    duration_seconds = len(media) / 1000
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
    """Run selected model/condition/partition combinations.

    ``transcriber`` is injectable for tests; production calls use MLX Whisper.
    Returns the number of newly transcribed clips.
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
                run_dir = results_root / model_id / condition / partition
                run_dir.mkdir(parents=True, exist_ok=True)
                raw_path = run_dir / "raw_predictions.jsonl"
                cached = {} if force else _load_cached_records(raw_path)
                pending = [
                    record for record in records
                    if record["snippet_name"] not in cached
                ]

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
                metadata = {
                    "experiment_id": config.get("experiment_id"),
                    "model_id": model_id,
                    "repository": model["repository"],
                    "condition": condition,
                    "partition": partition,
                    "requested_segments": len(records),
                    "new_segments_transcribed": len(pending),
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
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                (run_dir / "run_metadata.json").write_text(
                    json.dumps(metadata, indent=2) + "\n",
                    encoding="utf-8",
                )
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
