"""Prepare reproducible MUSDB18 lyrics clips from the experiment definition.

Expected dataset layout::

    dataset_root/
      MUSDB18_Lyrics/{train_lyrics,test_lyrics}/*.txt
      MUSDB18/{train,test}/<track>/{vocals,drums,bass,other}.wav

The script measures SNR per segment using the vocal stem RMS. Instrumental
stems are summed and scaled to the target SNR, rather than assigning arbitrary
per-file volume percentages.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from pydub import AudioSegment

from musdb_lyrics import LyricsSegment, load_segments


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate the versioned experiment definition."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    required = ("models", "decoding", "conditions", "dataset", "audio")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"{config_path} is missing required keys: {', '.join(missing)}")
    if not config["models"] or not config["conditions"]:
        raise ValueError("experiment definition must contain models and conditions")
    return config


def _format_audio(audio: AudioSegment, config: dict[str, Any]) -> AudioSegment:
    audio_config = config["audio"]
    return audio.set_channels(audio_config["channels"]).set_frame_rate(
        audio_config["sample_rate_hz"]
    ).set_sample_width(audio_config["sample_width_bytes"])


def _segment(audio: AudioSegment, segment: LyricsSegment) -> AudioSegment:
    start_ms = segment.start * 1000
    end_ms = segment.end * 1000
    return audio[start_ms:end_ms]


def _mix_condition(
    vocal: AudioSegment,
    instrumentals: list[AudioSegment],
    target_snr_db: float | None,
) -> tuple[AudioSegment, float | None]:
    if target_snr_db is None:
        return vocal, None

    instrumental_mix = AudioSegment.silent(
        duration=len(vocal), frame_rate=vocal.frame_rate
    )
    for instrumental in instrumentals:
        instrumental_mix = instrumental_mix.overlay(instrumental)

    if vocal.rms == 0 or instrumental_mix.rms == 0:
        mixed = vocal.overlay(instrumental_mix)
        return mixed, None

    desired_instrumental_rms = vocal.rms * 10 ** (-target_snr_db / 20)
    gain_db = 20 * math.log10(desired_instrumental_rms / instrumental_mix.rms)
    scaled_instrumental = instrumental_mix.apply_gain(gain_db)
    mixed = vocal.overlay(scaled_instrumental)
    measured_snr = 20 * math.log10(vocal.rms / scaled_instrumental.rms)
    return mixed, measured_snr


def prepare_segments(
    config: dict[str, Any],
    dataset_root: str | Path,
    output_root: str | Path,
    partitions: tuple[str, ...],
    limit: int | None = None,
    include_rejected: bool = False,
) -> int:
    """Create all requested condition clips and a JSONL segment manifest."""
    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    lyrics_root = dataset_root / config["dataset"]["lyrics_root"]
    stems_root = dataset_root / config["dataset"]["stems_root"]
    segments = load_segments(
        partitions=partitions,
        vocals_types=tuple(config["preparation"]["include_vocals_types"]),
        include_rejected=include_rejected,
        root=lyrics_root,
    )
    if limit is not None:
        segments = segments[:limit]

    names = [segment.snippet_name for segment in segments]
    if len(names) != len(set(names)):
        raise ValueError("lyrics contain duplicate snippet names")

    conditions = {condition["id"]: condition for condition in config["conditions"]}
    stem_names = config["audio"]["stem_names"]
    manifest_path = output_root / "segments.jsonl"
    output_root.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for segment in segments:
            audio_partition = "test" if segment.partition == "test" else "train"
            track_root = stems_root / audio_partition / segment.track
            stems = {
                stem: _format_audio(
                    _segment(
                        AudioSegment.from_file(track_root / f"{stem}.wav"),
                        segment,
                    ),
                    config,
                )
                for stem in stem_names
            }
            vocal = stems["vocals"]
            for condition_id, condition in conditions.items():
                mixed, measured_snr = _mix_condition(
                    vocal,
                    [stems[stem] for stem in stem_names if stem != "vocals"],
                    condition["target_snr_db"],
                )
                destination = (
                    output_root
                    / segment.partition
                    / condition_id
                    / f"{segment.snippet_name}.wav"
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                mixed.export(
                    destination,
                    format="wav",
                    parameters=[
                        "-ac",
                        str(config["audio"]["channels"]),
                        "-ar",
                        str(config["audio"]["sample_rate_hz"]),
                    ],
                )
                manifest.write(
                    json.dumps(
                        {
                            "snippet_name": segment.snippet_name,
                            "track": segment.track,
                            "partition": segment.partition,
                            "condition": condition_id,
                            "target_snr_db": condition["target_snr_db"],
                            "measured_snr_db": measured_snr,
                            "vocals_type": segment.vocals_type,
                            "start_seconds": segment.start,
                            "end_seconds": segment.end,
                            "audio_path": str(destination),
                        }
                    )
                    + "\n"
                )
    return len(segments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiment.json")
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--output-root", default="prepared")
    parser.add_argument("--partition", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-rejected", action="store_true")
    args = parser.parse_args()

    config = load_experiment(args.config)
    count = prepare_segments(
        config,
        args.dataset_root,
        args.output_root,
        tuple(args.partition),
        args.limit,
        args.include_rejected,
    )
    print(f"Prepared {count} segments across {len(config['conditions'])} conditions.")


if __name__ == "__main__":
    main()
