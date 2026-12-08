# main.py
# Early helper functions from the start of the project: clipping an audio file and mixing vocals with instrumentals.
# The experiment pipeline now does both inside prepare_experiment.py; word_error_rate is re-exported here so older imports keep working.

import math
from collections.abc import Iterable
from pathlib import Path

from pydub import AudioSegment

from wer import word_error_rate  # noqa: F401  (re-exported for existing imports)


def clip(file_path: str, start_seconds: float, stop_seconds: float) -> str:
    """
    Cuts the audio between start_seconds and stop_seconds and saves it next to the original as <name>_<start>_<stop>.wav.

    :param file_path: path to the audio file to cut
    :param start_seconds: where the clip starts (seconds)
    :param stop_seconds: where the clip ends (seconds), which must be after start_seconds and within the audio
    :return: path to the saved clip
    """
    input_path = Path(file_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    if start_seconds < 0:
        raise ValueError("start_seconds cannot be negative")

    if stop_seconds <= start_seconds:
        raise ValueError("stop_seconds must be greater than start_seconds")

    audio = AudioSegment.from_file(input_path)
    duration_seconds = len(audio) / 1000

    if stop_seconds > duration_seconds:
        raise ValueError(
            f"stop_seconds ({stop_seconds}) exceeds audio duration "
            f"({duration_seconds:.2f} seconds)"
        )

    # Converting seconds to milliseconds, since pydub slices audio by milliseconds.
    start_ms = int(start_seconds * 1000)
    stop_ms = int(stop_seconds * 1000)
    clipped_audio = audio[start_ms:stop_ms]

    output_path = input_path.with_name(
        f"{input_path.stem}_{start_seconds:g}_{stop_seconds:g}.wav"
    )
    clipped_audio.export(output_path, format="wav")
    return str(output_path)


def _apply_level(audio: AudioSegment, level: float, label: str) -> AudioSegment:
    """
    Scales a track's volume to a percentage of its original amplitude (100 = unchanged, 0 = effectively silent at -120 dB).

    :param audio: the track to scale
    :param level: volume as a percentage from 0 to 100
    :param label: name used in the error message if level is out of range
    :return: the scaled track
    """
    if not 0 <= level <= 100:
        raise ValueError(f"{label} must be between 0 and 100")
    if level == 0:
        return audio - 120
    return audio + (20 * math.log10(level / 100))


def combine_wav_files(
    vocals_path: str,
    instrumental_paths: Iterable[str],
    vocals_level: float = 100,
    instrumental_levels: float | Iterable[float] = 100,
    output_dir: str = "songs",
) -> str:
    """
    Mixes a vocal track with any number of instrumental tracks into one WAV file.
    Instrumentals are overlaid from time zero, and pydub's overlay pads or truncates them to the vocal track's length.

    :param vocals_path: path to the vocal track
    :param instrumental_paths: paths to the instrumental tracks
    :param vocals_level: vocal volume as a percentage of its original amplitude
    :param instrumental_levels: one volume percentage for every instrumental, or one per instrumental file
    :param output_dir: folder the mixed file is saved in
    :return: path to the mixed file
    """
    vocal_file = Path(vocals_path)
    if not vocal_file.is_file():
        raise FileNotFoundError(f"Audio file not found: {vocals_path}")

    instrumental_files = [Path(path) for path in instrumental_paths]
    missing_files = [path for path in instrumental_files if not path.is_file()]
    if missing_files:
        missing = ", ".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Audio file(s) not found: {missing}")

    # Allowing one level for every instrumental, or a separate level per instrumental file.
    if isinstance(instrumental_levels, (int, float)):
        levels = [float(instrumental_levels)] * len(instrumental_files)
    else:
        levels = [float(level) for level in instrumental_levels]
        if len(levels) != len(instrumental_files):
            raise ValueError(
                "instrumental_levels must contain one level per instrumental file"
            )

    # Starting from the scaled vocals and layering each scaled instrumental on top.
    mixed = _apply_level(
        AudioSegment.from_file(vocal_file), float(vocals_level), "vocals_level"
    )
    for path, level in zip(instrumental_files, levels):
        mixed = mixed.overlay(
            _apply_level(AudioSegment.from_file(
                path), level, f"level for {path}")
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / f"{vocal_file.stem}_combined.wav"
    mixed.export(output_path, format="wav")
    return str(output_path)


# Running a small demo: clipping harvard.wav and transcribing the clip with Whisper large-v3-turbo.
if __name__ == "__main__":
    import mlx_whisper

    output_file = clip("harvard.wav", 3, 5)
    print(f"Created clip: {output_file}")
    result = mlx_whisper.transcribe(
        output_file,
        path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        word_timestamps=True,
    )
    print(result["text"])
