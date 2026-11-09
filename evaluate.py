"""
Word error rate (WER) of predicted transcriptions against the MUSDB18 lyrics.

Predictions are a JSON file mapping snippet names to predicted text, e.g.
    {"Al James - Schoolboy Facination_0": "I don't know what to say", ...}
Snippet names are "<track>_<line index>", the same names musdb_lyrics_cut_audio.py
gives the cut audio files (see LyricsSegment.snippet_name).

Usage:
    python evaluate.py predictions.json --partition test
"""
import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass

from main import word_error_rate
from musdb_lyrics import VOCALS_TYPES, LyricsSegment, load_segments


def normalize(text: str) -> list[str]:
    """Lowercase and drop punctuation so model output matches the reference style.

    References are lowercase with no punctuation except apostrophes ("i'm"),
    while Whisper output has capitals and punctuation ("I'm here, okay?").
    """
    text = text.lower().replace("’", "'")
    # hyphens split words ("twenty-one" -> "twenty one"); other punctuation is removed
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    # keep apostrophes inside words ("don't") but not quotes around them ('hey')
    return [word.strip("'") for word in text.split() if word.strip("'")]


@dataclass
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_words: int = 0

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_words + other.reference_words,
        )

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_words == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.reference_words


def word_errors(reference: str, hypothesis: str) -> ErrorCounts:
    """Normalize both texts, then count errors with main.word_error_rate."""
    reference_words = normalize(reference)
    _, substitutions, deletions, insertions = word_error_rate(
        " ".join(reference_words), " ".join(normalize(hypothesis))
    )
    return ErrorCounts(substitutions, deletions, insertions, len(reference_words))


def evaluate(
    segments: list[LyricsSegment], predictions: dict[str, str]
) -> dict[str, ErrorCounts]:
    """Corpus-level error counts, overall ("all") and for each vocals type.

    Segments without a prediction are scored as empty output (all deletions),
    so a partial predictions file can't make the WER look better than it is.
    """
    totals = defaultdict(ErrorCounts)

    for segment in segments:
        counts = word_errors(segment.text, predictions.get(segment.snippet_name, ""))
        totals["all"] += counts
        totals[segment.vocals_type] += counts

    return dict(totals)


def print_report(totals: dict[str, ErrorCounts], segment_counts: dict[str, int]) -> None:
    print(f"{'type':5} {'segments':>8} {'words':>6} {'WER':>7} {'sub':>6} {'del':>6} {'ins':>6}")
    for key in ("all", *VOCALS_TYPES):
        if key not in totals:
            continue
        c = totals[key]
        print(
            f"{key:5} {segment_counts[key]:8} {c.reference_words:6} {c.wer:7.2%} "
            f"{c.substitutions:6} {c.deletions:6} {c.insertions:6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("predictions", help="JSON file: {snippet name: predicted text}")
    parser.add_argument("--partition", nargs="+", default=["test"], choices=["train", "val", "test"])
    parser.add_argument("--types", nargs="+", default=["a", "b", "c"], choices=VOCALS_TYPES)
    parser.add_argument("--include-rejected", action="store_true")
    args = parser.parse_args()

    with open(args.predictions, encoding="utf-8") as f:
        predictions = json.load(f)

    segments = load_segments(
        partitions=tuple(args.partition),
        vocals_types=tuple(args.types),
        include_rejected=args.include_rejected,
    )

    names = {s.snippet_name for s in segments}
    missing = names - predictions.keys()
    unknown = predictions.keys() - names
    if missing:
        print(f"Warning: {len(missing)} of {len(names)} segments have no prediction (scored as empty)")
    if unknown:
        print(f"Warning: {len(unknown)} predictions don't match any selected segment (ignored)")

    segment_counts = defaultdict(int)
    for s in segments:
        segment_counts["all"] += 1
        segment_counts[s.vocals_type] += 1

    print_report(evaluate(segments, predictions), segment_counts)


if __name__ == "__main__":
    main()
