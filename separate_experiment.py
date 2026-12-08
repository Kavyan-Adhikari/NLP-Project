# separate_experiment.py
# Running Demucs source separation on the prepared mixture clips to create the separated-vocals conditions that experiment.json defines with a "separated_from" field (e.g. quiet_sep from quiet).
# Usage: python separate_experiment.py (add --limit 20 for a quick timing test).

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import julius
import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def load_experiment(path: str | Path) -> dict[str, Any]:
    """
    :param path: path to experiment.json
    :return: the experiment definition
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _package_version(package: str) -> str | None:
    """
    :param package: installed package name
    :return: its version, or None if it isn't installed
    """
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    """
    :param path: path to segments.jsonl
    :return: every record in the manifest
    """
    with path.open(encoding="utf-8") as manifest:
        return [json.loads(line) for line in manifest if line.strip()]


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    """
    Writes the manifest to a temporary file and then renames it, so an interrupted run can never leave a half-written manifest behind.

    :param path: path to segments.jsonl
    :param records: records to write
    """
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as manifest:
        for record in records:
            manifest.write(json.dumps(record) + "\n")
    temporary.replace(path)


def _pick_device(requested: str) -> str:
    """
    Picks the device to run Demucs on, preferring the Mac GPU (mps), then CUDA, then the CPU.

    :param requested: "auto", "mps", "cuda" or "cpu"
    :return: the device to use
    """
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def separate_vocals(model, path: Path, device: str) -> tuple[np.ndarray, int]:
    """
    Separates one clip and returns only the vocals estimate at the clip's original sample rate.
    Demucs expects 44.1 kHz stereo, so the 16 kHz mono clip is upsampled and duplicated into two channels first, then the vocals are averaged back to mono and downsampled to 16 kHz.

    :param model: the loaded Demucs model
    :param path: path to the mixture clip
    :param device: device to run on
    :return: (the vocals as a float array between -1 and 1, the sample rate)
    """
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = torch.from_numpy(audio.mean(axis=1))[None]
    stereo = julius.resample_frac(mono, sample_rate, model.samplerate).repeat(2, 1)

    with torch.no_grad():
        sources = apply_model(model, stereo[None].to(device), device=device, progress=False)[0]

    vocals = sources[model.sources.index("vocals")].mean(dim=0, keepdim=True).cpu()
    vocals = julius.resample_frac(vocals, model.samplerate, sample_rate)[0].numpy()
    return np.clip(vocals, -1.0, 1.0), sample_rate


def run_separation(
    config: dict[str, Any],
    prepared_root: Path,
    condition_ids: list[str],
    partitions: list[str],
    model_name: str,
    device: str,
    limit: int | None,
    force: bool,
) -> int:
    """
    Separates every clip of the source mixture for each separated condition and adds the new clips to the manifest.

    :param config: the experiment definition
    :param prepared_root: folder containing the prepared clips and segments.jsonl
    :param condition_ids: separated conditions to create
    :param partitions: partitions to process
    :param model_name: Demucs model to use (htdemucs by default)
    :param device: device to run on
    :param limit: only separate the first N clips per condition (for timing tests)
    :param force: True to re-separate clips that already exist
    :return: number of clips newly separated
    """
    conditions = {condition["id"]: condition for condition in config["conditions"]}
    manifest_path = prepared_root / "segments.jsonl"
    records = _read_manifest(manifest_path)

    # Loading the model once for the whole run, since reloading it per clip would cost far more than the separation itself.
    started = time.monotonic()
    model = get_model(model_name).to(device).eval()
    print(f"Loaded {model_name} on {device} in {time.monotonic() - started:.1f}s")

    new_records: list[dict[str, Any]] = []
    separated = 0
    try:
        for condition_id in condition_ids:
            source = conditions[condition_id]["separated_from"]
            jobs = [
                record for record in records
                if record["condition"] == source and record["partition"] in partitions
            ]
            if limit is not None:
                jobs = jobs[:limit]

            condition_started = time.monotonic()
            done_here = 0
            for index, record in enumerate(jobs, start=1):
                source_path = prepared_root / record["partition"] / source / f"{record['snippet_name']}.wav"
                destination = prepared_root / record["partition"] / condition_id / f"{record['snippet_name']}.wav"

                # Skipping clips that were already separated so an interrupted run picks up where it stopped.
                if force or not destination.is_file():
                    vocals, sample_rate = separate_vocals(model, source_path, device)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(destination, vocals, sample_rate, subtype="PCM_16")
                    separated += 1
                    done_here += 1

                # Copying the source record so the separated clip keeps its partition, vocals type and measured SNR, which lets analyze.py line it up against the mixture it came from.
                new_records.append({
                    **record,
                    "condition": condition_id,
                    "separated_from": source,
                    "separation_model": model_name,
                    "audio_path": str(destination),
                })

                if index % 200 == 0 or index == len(jobs):
                    elapsed = time.monotonic() - condition_started
                    rate = elapsed / done_here if done_here else 0.0
                    remaining = rate * (len(jobs) - index)
                    print(f"  {condition_id}: {index}/{len(jobs)} clips, {rate:.2f}s/clip, ~{remaining / 60:.0f} min left", flush=True)
    finally:
        # Rewriting the manifest even if the run is interrupted, keeping every original record and replacing the records for the conditions processed here, so reruns never create duplicates.
        kept = [record for record in records if record["condition"] not in condition_ids]
        finished = [record for record in new_records if Path(record["audio_path"]).is_file()]
        _write_manifest(manifest_path, kept + finished)

        metadata = {
            "experiment_id": config.get("experiment_id"),
            "separation_model": model_name,
            "device": device,
            "conditions": condition_ids,
            "partitions": partitions,
            "clips_in_manifest": len(finished),
            "clips_separated_this_run": separated,
            "demucs_version": _package_version("demucs"),
            "torch_version": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (prepared_root / "separation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return separated


def main() -> None:
    """
    Reads the command-line options and runs the separation.
    """
    parser = argparse.ArgumentParser(description="Create separated-vocals conditions with Demucs.")
    parser.add_argument("--config", default="experiment.json")
    parser.add_argument("--prepared-root", default="prepared")
    parser.add_argument("--condition", dest="conditions", nargs="+", help="Separated condition ids (default: every condition with separated_from)")
    parser.add_argument("--partition", dest="partitions", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--limit", type=int, help="Only separate the first N clips per condition (for timing tests)")
    parser.add_argument("--force", action="store_true", help="Re-separate clips that already exist")
    args = parser.parse_args()

    config = load_experiment(args.config)
    separated_conditions = [condition["id"] for condition in config["conditions"] if condition.get("separated_from")]
    condition_ids = args.conditions or separated_conditions
    unknown = set(condition_ids) - set(separated_conditions)
    if unknown:
        raise SystemExit(f"Not separated conditions in {args.config}: {', '.join(sorted(unknown))}")

    count = run_separation(
        config,
        Path(args.prepared_root),
        condition_ids,
        args.partitions,
        args.model,
        _pick_device(args.device),
        args.limit,
        args.force,
    )
    print(f"Separated {count} new clips.")


if __name__ == "__main__":
    main()
