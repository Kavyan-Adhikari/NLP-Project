import re
from dataclasses import dataclass
from pathlib import Path

LYRICS_ROOT = Path(__file__).parent / "MUSDB18_Lyrics"

# Vocals types from MUSDB18_Lyrics/README.txt:
#   a: one singer
#   b: several singers, same phonemes at the same time
#   c: several singers, different phonemes at the same time
#   d: no singing (lyrics are "-")
VOCALS_TYPES = ("a", "b", "c", "d")

# Same validation split as musdb_lyrics_cut_audio.py (the original MUSDB18 split,
# with the two non-English tracks swapped for other tracks by the same artist)
VALIDATION_TRACKS = {
    "Actions - One Minute Smile",
    "Clara Berry And Wooldog - Waltz For My Victims",
    "Johnny Lokke - Promises & Lies",
    "Patrick Talbot - A Reason To Leave",
    "Triviul - Angelsaint",
    "Alexander Ross - Goodbye Bolero",
    "Fergessen - The Wind",
    "Leaf - Summerghost",
    "Skelpolu - Human Mistakes",
    "Young Griffo - Pennies",
    "ANiMAL - Rockshow",
    "James May - On The Line",
    "Meaxic - You Listen",
    "Traffic Experiment - Sirens",
}

LINE_PATTERN = re.compile(
    r"^(?P<rejected>\* )?(?P<start>\d+:\d\d) (?P<end>\d+:\d\d) (?P<type>[abcd]) (?P<text>.*)$"
)


@dataclass(frozen=True)
class LyricsSegment:
    track: str
    partition: str  # "train", "val" or "test"
    index: int  # line number in the lyrics file (0-based)
    start: int  # seconds
    end: int  # seconds
    vocals_type: str
    text: str
    rejected: bool  # marked with '*': authors recommend not using these

    @property
    def snippet_name(self) -> str:
        # matches the file names written by musdb_lyrics_cut_audio.py
        return f"{self.track}_{self.index}"

    @property
    def duration(self) -> int:
        return self.end - self.start


def _to_seconds(timestamp: str) -> int:
    minutes, seconds = timestamp.split(":")
    return int(minutes) * 60 + int(seconds)


def parse_lyrics_file(path: str | Path, partition: str) -> list[LyricsSegment]:
    path = Path(path)
    segments = []

    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue

        match = LINE_PATTERN.match(line)
        if match is None:
            raise ValueError(f"{path.name}, line {index + 1}: can't parse {line!r}")

        segments.append(
            LyricsSegment(
                track=path.stem,
                partition=partition,
                index=index,
                start=_to_seconds(match["start"]),
                end=_to_seconds(match["end"]),
                vocals_type=match["type"],
                # some lines have double spaces between words
                text=" ".join(match["text"].split()),
                rejected=match["rejected"] is not None,
            )
        )

    return segments


def load_segments(
    partitions: tuple[str, ...] = ("train", "val", "test"),
    vocals_types: tuple[str, ...] = ("a", "b", "c"),
    include_rejected: bool = False,
    root: str | Path = LYRICS_ROOT,
) -> list[LyricsSegment]:
    root = Path(root)

    for vocals_type in vocals_types:
        if vocals_type not in VOCALS_TYPES:
            raise ValueError(f"Unknown vocals type: {vocals_type}")

    segments = []
    for folder in ("train_lyrics", "test_lyrics"):
        lyrics_dir = root / folder
        if not lyrics_dir.is_dir():
            raise FileNotFoundError(f"Lyrics folder not found: {lyrics_dir}")

        for path in sorted(lyrics_dir.glob("*.txt")):
            if folder == "test_lyrics":
                partition = "test"
            elif path.stem in VALIDATION_TRACKS:
                partition = "val"
            else:
                partition = "train"

            if partition not in partitions:
                continue

            segments.extend(
                segment
                for segment in parse_lyrics_file(path, partition)
                if segment.vocals_type in vocals_types
                and (include_rejected or not segment.rejected)
            )

    return segments


if __name__ == "__main__":
    from collections import Counter

    all_segments = load_segments(vocals_types=VOCALS_TYPES, include_rejected=True)
    print(f"{len(all_segments)} segments total\n")

    for partition in ("train", "val", "test"):
        part = [s for s in all_segments if s.partition == partition]
        tracks = {s.track for s in part}
        types = Counter(s.vocals_type for s in part if not s.rejected)
        rejected = sum(s.rejected for s in part)
        print(
            f"{partition:5}: {len(tracks):3} tracks, {len(part):4} segments  "
            + "  ".join(f"{t}={types[t]}" for t in VOCALS_TYPES)
            + f"  rejected={rejected}"
        )
