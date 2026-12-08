# evaluate.py
# Scoring one predictions file (JSON of {snippet name: predicted text}) against the MUSDB18 lyrics with word error rate (WER).
# Usage: python evaluate.py results/whisper-small/loud/test/predictions.json --partition test

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from wer import word_error_rate
from musdb_lyrics import VOCALS_TYPES, LyricsSegment, load_segments


# Starting the text normalization and error counting part of the program.
def normalize(text: str) -> list[str]:
    """
    Lowercases and strips punctuation so Whisper's output matches the reference style before comparing words.
    References are lowercase with no punctuation except apostrophes ("i'm"), while Whisper writes "I'm here, okay?".

    :param text: reference or predicted text
    :return: the normalized words
    """
    text = text.lower().replace("’", "'")
    # Splitting hyphenated words ("twenty-one" -> "twenty one") and removing every other punctuation mark.
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    # Keeping apostrophes inside words ("don't") but dropping quote marks around them ('hey').
    return [word.strip("'") for word in text.split() if word.strip("'")]


@dataclass
class ErrorCounts:
    """
    Error counts that can be added together, so corpus WER is total errors / total reference words across segments.
    """
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_words: int = 0

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        """
        :param other: counts to add
        :return: the combined counts
        """
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_words + other.reference_words,
        )

    @property
    def errors(self) -> int:
        """
        :return: total errors (substitutions + deletions + insertions)
        """
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        """
        :return: errors / reference words, or infinity if there are errors but no reference words
        """
        if self.reference_words == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.reference_words


def word_errors(reference: str, hypothesis: str) -> ErrorCounts:
    """
    Normalizes both texts and counts their errors with wer.word_error_rate.

    :param reference: the correct lyric text
    :param hypothesis: the predicted text
    :return: the error counts for this segment
    """
    reference_words = normalize(reference)
    _, substitutions, deletions, insertions = word_error_rate(
        " ".join(reference_words), " ".join(normalize(hypothesis))
    )
    return ErrorCounts(substitutions, deletions, insertions, len(reference_words))


def evaluate(
    segments: list[LyricsSegment], predictions: dict[str, str]
) -> dict[str, ErrorCounts]:
    """
    Adds up error counts overall ("all") and for each vocals type.
    Segments without a prediction are scored as empty output (all deletions), so a partial predictions file can't make WER look better.

    :param segments: the lyric segments to score
    :param predictions: {snippet name: predicted text}
    :return: {"all" or vocals type: error counts}
    """
    totals = defaultdict(ErrorCounts)

    for segment in segments:
        counts = word_errors(segment.text, predictions.get(segment.snippet_name, ""))
        totals["all"] += counts
        totals[segment.vocals_type] += counts

    return dict(totals)


# Starting the runaway (repetition loop) metrics: Whisper sometimes repeats a phrase until it hits its token limit ("get up get up get up ..."), and a few of these clips can dominate corpus WER.
# An output counts as a runaway when it is more than RUNAWAY_RATIO times the reference length and at least RUNAWAY_MIN_EXTRA words longer.
RUNAWAY_RATIO = 2.0
RUNAWAY_MIN_EXTRA = 5


def is_runaway(reference_words: int, hypothesis_words: int) -> bool:
    """
    Checks whether an output is a runaway (repetition loop) by the RUNAWAY_RATIO and RUNAWAY_MIN_EXTRA thresholds.

    :param reference_words: number of words in the reference
    :param hypothesis_words: number of words in the output
    :return: True if the output is a runaway
    """
    return (
        hypothesis_words > RUNAWAY_RATIO * reference_words
        and hypothesis_words - reference_words >= RUNAWAY_MIN_EXTRA
    )


@dataclass
class RobustnessStats:
    """
    Per-segment metrics that are less sensitive to a handful of runaway outputs than corpus WER is.
    """
    segments: int
    median_segment_wer: float
    runaway_segments: int
    wer_without_runaways: float

    @property
    def runaway_rate(self) -> float:
        """
        :return: share of segments that are runaways
        """
        return self.runaway_segments / self.segments if self.segments else 0.0


def robustness_stats(
    segments: list[LyricsSegment], predictions: dict[str, str]
) -> RobustnessStats:
    """
    Computes the median per-segment WER, the number of runaway segments, and corpus WER with the runaways left out.

    :param segments: the lyric segments to score
    :param predictions: {snippet name: predicted text}
    :return: the robustness metrics
    """
    segment_wers = []
    kept = ErrorCounts()
    runaways = 0
    for segment in segments:
        hypothesis = predictions.get(segment.snippet_name, "")
        counts = word_errors(segment.text, hypothesis)
        if counts.reference_words:
            segment_wers.append(counts.wer)
        if is_runaway(counts.reference_words, len(normalize(hypothesis))):
            runaways += 1
        else:
            kept += counts

    # Taking the middle value of the sorted per-segment WERs (or the average of the two middle values for an even count).
    segment_wers.sort()
    n = len(segment_wers)
    if n == 0:
        median = 0.0
    elif n % 2:
        median = segment_wers[n // 2]
    else:
        median = (segment_wers[n // 2 - 1] + segment_wers[n // 2]) / 2
    return RobustnessStats(len(segments), median, runaways, kept.wer)


def print_robustness(stats: RobustnessStats) -> None:
    """
    Prints the robustness metrics on one line below the WER table.

    :param stats: the metrics to print
    """
    print(
        f"median segment WER {stats.median_segment_wer:.2%} | "
        f"runaway segments {stats.runaway_segments}/{stats.segments} "
        f"({stats.runaway_rate:.1%}) | "
        f"WER without runaways {stats.wer_without_runaways:.2%}"
    )


# Starting the direct-media pilot scoring part of the program.
def evaluate_manifest(
    manifest_path: str | Path,
    predictions: dict[str, str],
) -> tuple[
    dict[str, ErrorCounts],
    dict[str, int],
    set[str],
    set[str],
    dict[str, int],
]:
    """
    Scores a direct-media pilot (one MP4 + lyrics) from its prepared manifest, since those clips have no MUSDB LyricsSegment entries.
    Type d lines have no singing, so instead of WER they count how many of those clips Whisper still "heard" words in.

    :param manifest_path: path to the pilot's segments.jsonl
    :param predictions: {snippet name: predicted text}
    :return: (error counts, segment counts, missing names, unknown names, type d hallucination counts)
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preparation manifest not found: {manifest_path}")

    totals = defaultdict(ErrorCounts)
    segment_counts = defaultdict(int)
    names: set[str] = set()
    hallucinations = {
        "d_segments": 0,
        "d_segments_with_hallucinations": 0,
        "d_hallucinated_words": 0,
    }
    with manifest_path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            # Validating each manifest record before using it, so a malformed manifest fails with the line number.
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{manifest_path}, line {line_number}: invalid JSON"
                ) from error
            name = record.get("snippet_name")
            reference = record.get("reference_text")
            if not isinstance(name, str) or not isinstance(reference, str):
                raise ValueError(
                    f"{manifest_path}, line {line_number}: "
                    "snippet_name and reference_text must be strings"
                )
            if name in names:
                raise ValueError(f"Duplicate snippet name in manifest: {name}")
            names.add(name)

            vocals_type = record.get("vocals_type")
            hypothesis = predictions.get(name, "")
            if vocals_type == "d":
                hallucinations["d_segments"] += 1
                segment_counts["all"] += 1
                segment_counts["d"] += 1
                hallucinated_words = normalize(hypothesis)
                if hallucinated_words:
                    hallucinations["d_segments_with_hallucinations"] += 1
                    hallucinations["d_hallucinated_words"] += len(hallucinated_words)
                continue

            counts = word_errors(reference, hypothesis)
            totals["all"] += counts
            segment_counts["all"] += 1
            if isinstance(vocals_type, str):
                totals[vocals_type] += counts
                segment_counts[vocals_type] += 1

    missing = names - predictions.keys()
    unknown = predictions.keys() - names
    return dict(totals), dict(segment_counts), missing, unknown, hallucinations


# Starting the report and command-line part of the program.
def print_report(totals: dict[str, ErrorCounts], segment_counts: dict[str, int]) -> None:
    """
    Prints one row per vocals type (plus "all") with segment count, reference words, WER and each error type.

    :param totals: error counts from evaluate()
    :param segment_counts: number of segments per row
    """
    print(f"{'type':5} {'segments':>8} {'words':>6} {'WER':>7} {'sub':>6} {'del':>6} {'ins':>6}")
    keys = ("all", *[key for key in VOCALS_TYPES if key in totals],
            *[key for key in sorted(totals) if key not in {"all", *VOCALS_TYPES}])
    for key in keys:
        if key not in totals:
            continue
        c = totals[key]
        print(
            f"{key:5} {segment_counts[key]:8} {c.reference_words:6} {c.wer:7.2%} "
            f"{c.substitutions:6} {c.deletions:6} {c.insertions:6}"
        )


def main() -> None:
    """
    Reads the command-line options, scores the predictions file, and prints the report.
    """
    parser = argparse.ArgumentParser(
        description="Word error rate (WER) of predicted transcriptions against the MUSDB18 lyrics."
    )
    parser.add_argument("predictions", help="JSON file: {snippet name: predicted text}")
    parser.add_argument("--partition", nargs="+", default=["test"], choices=["train", "val", "test"])
    parser.add_argument("--types", nargs="+", default=["a", "b", "c"], choices=VOCALS_TYPES)
    parser.add_argument("--include-rejected", action="store_true")
    parser.add_argument(
        "--only-predicted",
        action="store_true",
        help="Score only segments that have a prediction (for partial runs, e.g. --limit). "
        "By default missing segments are scored as empty output.",
    )
    parser.add_argument(
        "--manifest",
        help="Prepared segment manifest for direct-media pilot evaluation",
    )
    args = parser.parse_args()

    with open(args.predictions, encoding="utf-8") as f:
        predictions = json.load(f)

    if not isinstance(predictions, dict):
        raise ValueError("Predictions JSON must contain an object keyed by snippet name")
    for name, text in predictions.items():
        if not isinstance(name, str) or not isinstance(text, str):
            raise ValueError("Prediction keys and values must be strings")

    # Scoring a direct-media pilot against its manifest instead of the MUSDB lyrics when --manifest is given.
    if args.manifest:
        totals, segment_counts, missing, unknown, hallucinations = evaluate_manifest(
            args.manifest, predictions
        )
        if missing:
            print(
                f"Warning: {len(missing)} of {segment_counts['all']} "
                "manifest segments have no prediction"
            )
        if unknown:
            print(f"Warning: {len(unknown)} predictions don't match manifest segments (ignored)")
        print_report(totals, segment_counts)
        if hallucinations["d_segments"]:
            print(
                "d (no singing): "
                f"{hallucinations['d_segments_with_hallucinations']} hallucinated clips / "
                f"{hallucinations['d_segments']} clips; "
                f"{hallucinations['d_hallucinated_words']} hallucinated words"
            )
        return

    segments = load_segments(
        partitions=tuple(args.partition),
        vocals_types=tuple(args.types),
        include_rejected=args.include_rejected,
    )

    # Handling segments with no prediction: either drop them (--only-predicted) or score them as empty and warn that WER is inflated.
    names = {s.snippet_name for s in segments}
    missing = names - predictions.keys()
    unknown = predictions.keys() - names
    if missing and args.only_predicted:
        segments = [s for s in segments if s.snippet_name in predictions]
        print(
            f"Note: scoring only the {len(segments)} of {len(names)} segments that have a "
            "prediction (--only-predicted); not comparable to full-partition WER"
        )
        if not segments:
            raise SystemExit("No selected segment has a prediction; nothing to score.")
    elif missing:
        print(
            f"Warning: {len(missing)} of {len(names)} segments have no prediction "
            "(scored as empty, so WER is inflated). If this is a partial run, "
            "rerun with --only-predicted."
        )
    if unknown:
        print(f"Warning: {len(unknown)} predictions don't match any selected segment (ignored)")

    segment_counts = defaultdict(int)
    for s in segments:
        segment_counts["all"] += 1
        segment_counts[s.vocals_type] += 1

    print_report(evaluate(segments, predictions), segment_counts)
    print_robustness(robustness_stats(segments, predictions))


if __name__ == "__main__":
    main()
