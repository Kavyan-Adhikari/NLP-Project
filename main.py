import math
from collections.abc import Iterable
from pathlib import Path

from pydub import AudioSegment


def clip(file_path: str, start_seconds: float, stop_seconds: float) -> str:
    input_path = Path(file_path)

    # check whether file exsits or not
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # check whether start(stop) time correct or not
    if start_seconds < 0:
        raise ValueError("start_seconds cannot be negative")

    if stop_seconds <= start_seconds:
        raise ValueError("stop_seconds must be greater than start_seconds")

    # load audio
    audio = AudioSegment.from_file(input_path)

    duration_seconds = len(audio) / 1000

    if stop_seconds > duration_seconds:
        raise ValueError(
            f"stop_seconds ({stop_seconds}) exceeds audio duration "
            f"({duration_seconds:.2f} seconds)"
        )
    # convert s to ms
    start_ms = int(start_seconds * 1000)
    stop_ms = int(stop_seconds * 1000)

    # clip audio
    clipped_audio = audio[start_ms:stop_ms]

    output_path = input_path.with_name(
        f"{input_path.stem}_{start_seconds:g}_{stop_seconds:g}.wav"
    )
    clipped_audio.export(output_path, format="wav")
    return str(output_path)


def word_error_rate(
    reference: str, hypothesis: str
) -> tuple[float, int, int, int]:
    """Return WER and the substitution, deletion, and insertion counts.

    The counts are returned separately so callers can aggregate them across
    multiple utterances before calculating a corpus-level WER.
    """
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    rows = len(reference_words) + 1
    columns = len(hypothesis_words) + 1
    distances = [[0] * columns for _ in range(rows)]
    substitutions = [[0] * columns for _ in range(rows)]
    deletions = [[0] * columns for _ in range(rows)]
    insertions = [[0] * columns for _ in range(rows)]

    for row in range(1, rows):
        distances[row][0] = row
        deletions[row][0] = row

    for column in range(1, columns):
        distances[0][column] = column
        insertions[0][column] = column

    for row, reference_word in enumerate(reference_words, start=1):
        for column, hypothesis_word in enumerate(hypothesis_words, start=1):
            if reference_word == hypothesis_word:
                distances[row][column] = distances[row - 1][column - 1]
                substitutions[row][column] = substitutions[row - 1][column - 1]
                deletions[row][column] = deletions[row - 1][column - 1]
                insertions[row][column] = insertions[row - 1][column - 1]
                continue

            choices = (
                (
                    distances[row - 1][column - 1] + 1,
                    substitutions[row - 1][column - 1] + 1,
                    deletions[row - 1][column - 1],
                    insertions[row - 1][column - 1],
                ),
                (
                    distances[row - 1][column] + 1,
                    substitutions[row - 1][column],
                    deletions[row - 1][column] + 1,
                    insertions[row - 1][column],
                ),
                (
                    distances[row][column - 1] + 1,
                    substitutions[row][column - 1],
                    deletions[row][column - 1],
                    insertions[row][column - 1] + 1,
                ),
            )
            distances[row][column], substitutions[row][column], deletions[row][
                column
            ], insertions[row][column] = min(choices)

    reference_length = len(reference_words)
    if reference_length == 0:
        if not hypothesis_words:
            return 0.0, 0, 0, 0
        return math.inf, 0, 0, len(hypothesis_words)

    return (
        distances[-1][-1] / reference_length,
        substitutions[-1][-1],
        deletions[-1][-1],
        insertions[-1][-1],
    )


def _apply_level(audio: AudioSegment, level: float, label: str) -> AudioSegment:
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
    """Mix vocals and any number of instrumentals into a WAV file.

    Levels are percentages of each source's original amplitude. Instrumental
    tracks are overlaid from time zero and are padded or truncated by pydub's
    overlay behavior to match the vocal track.
    """
    vocal_file = Path(vocals_path)
    if not vocal_file.is_file():
        raise FileNotFoundError(f"Audio file not found: {vocals_path}")

    instrumental_files = [Path(path) for path in instrumental_paths]
    missing_files = [path for path in instrumental_files if not path.is_file()]
    if missing_files:
        missing = ", ".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"Audio file(s) not found: {missing}")

    if isinstance(instrumental_levels, (int, float)):
        levels = [float(instrumental_levels)] * len(instrumental_files)
    else:
        levels = [float(level) for level in instrumental_levels]
        if len(levels) != len(instrumental_files):
            raise ValueError(
                "instrumental_levels must contain one level per instrumental file"
            )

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
