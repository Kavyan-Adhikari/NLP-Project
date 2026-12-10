# test_lyrics_eval.py
# Testing lyrics parsing, WER scoring, and the direct-media pilot.

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Making the project's modules importable when the tests are run from the tests folder.
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluate import (  # noqa: E402
    ErrorCounts,
    evaluate,
    evaluate_manifest,
    normalize,
    word_errors,
)
from musdb_lyrics import (
    VALIDATION_TRACKS,
    load_segments,
    parse_lyrics_file,
)  # noqa: E402
from transcribe_experiment import prepare_media_pilot, run_transcriptions  # noqa: E402
from pydub import generators  # noqa: E402


class TestParsing(unittest.TestCase):
    """
    Tests that lyrics lines (normal, rejected and no-singing) parse into the right segments and snippet names.
    """

    def write_lyrics(self, text: str) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "Some Artist - Some Song.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def test_parses_normal_rejected_and_no_singing_lines(self):
        path = self.write_lyrics(
            "00:00 00:07 a you hold my hand\n"
            "* 01:04 01:14 c maxout  maxout\n"
            "01:24 01:30 d -"
        )
        normal, rejected, silent = parse_lyrics_file(path, "train")

        self.assertEqual(normal.track, "Some Artist - Some Song")
        self.assertEqual((normal.start, normal.end, normal.duration), (0, 7, 7))
        self.assertEqual(normal.vocals_type, "a")
        self.assertFalse(normal.rejected)

        self.assertTrue(rejected.rejected)
        self.assertEqual(rejected.start, 64)
        self.assertEqual(rejected.text, "maxout maxout")  # double space collapsed

        self.assertEqual(silent.vocals_type, "d")
        self.assertEqual(silent.text, "-")

    def test_index_matches_cut_script_file_names(self):
        path = self.write_lyrics("00:00 00:05 d -\n00:05 00:10 a hello there\n")
        segment = parse_lyrics_file(path, "test")[1]
        self.assertEqual(segment.snippet_name, "Some Artist - Some Song_1")

    def test_malformed_line_raises(self):
        path = self.write_lyrics("00:00 00:07 hello\n")
        with self.assertRaises(ValueError):
            parse_lyrics_file(path, "train")

    def test_loads_synthetic_train_validation_and_test_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train_lyrics"
            test = root / "test_lyrics"
            train.mkdir()
            test.mkdir()
            (train / "Synthetic Train.txt").write_text(
                "00:00 00:02 a train words\n"
                "* 00:02 00:03 b rejected words\n"
                "00:03 00:04 d -\n",
                encoding="utf-8",
            )
            validation_track = sorted(VALIDATION_TRACKS)[0]
            (train / f"{validation_track}.txt").write_text(
                "00:00 00:01 b validation words\n", encoding="utf-8"
            )
            (test / "Synthetic Test.txt").write_text(
                "00:00 00:01 c test words\n", encoding="utf-8"
            )

            segments = load_segments(root=root)
            self.assertEqual(
                {segment.partition: segment.text for segment in segments},
                {
                    "train": "train words",
                    "val": "validation words",
                    "test": "test words",
                },
            )
            self.assertEqual(len(segments), 3)
            all_train = load_segments(
                partitions=("train",),
                vocals_types=("a", "b", "d"),
                include_rejected=True,
                root=root,
            )
            self.assertEqual(
                [
                    (segment.index, segment.vocals_type, segment.rejected)
                    for segment in all_train
                ],
                [(0, "a", False), (1, "b", True), (2, "d", False)],
            )


@unittest.skipUnless(
    os.environ.get("RUN_MUSDB18_INTEGRATION") == "1",
    "set RUN_MUSDB18_INTEGRATION=1 to test the local MUSDB18 lyrics dataset",
)
class TestRealDataset(unittest.TestCase):
    def test_tagged_example_has_vocals_types_and_overlaps(self):
        path = (
            PROJECT_ROOT
            / "MUSDB18_Lyrics"
            / "test_lyrics"
            / "Cristina Vane - So Easy.txt"
        )
        segments = parse_lyrics_file(path, "test")
        self.assertEqual({segment.vocals_type for segment in segments}, {"a", "b", "d"})
        self.assertEqual(segments[0].start, 0)
        self.assertEqual(segments[-1].end, 249)

    def test_split_sizes(self):
        segments = load_segments(
            vocals_types=("a", "b", "c", "d"), include_rejected=True
        )
        tracks = {
            p: {s.track for s in segments if s.partition == p}
            for p in ("train", "val", "test")
        }

        # Expecting the README's counts: 96 English training tracks and 45 English test tracks.
        self.assertEqual(len(tracks["train"]) + len(tracks["val"]), 96)
        self.assertEqual(len(tracks["test"]), 45)
        self.assertEqual(tracks["val"], VALIDATION_TRACKS)

    def test_defaults_exclude_rejected_and_no_singing(self):
        segments = load_segments()
        self.assertTrue(segments)
        self.assertFalse(any(s.rejected for s in segments))
        self.assertFalse(any(s.vocals_type == "d" for s in segments))


class TestNormalize(unittest.TestCase):
    """
    Tests that normalization turns Whisper-style text into the reference style.
    """

    def test_matches_reference_style(self):
        self.assertEqual(normalize("I'm here, OKAY?"), ["i'm", "here", "okay"])
        self.assertEqual(normalize("“Don’t” stop—now"), ["don't", "stop", "now"])
        self.assertEqual(normalize("twenty-one 'quoted'"), ["twenty", "one", "quoted"])
        self.assertEqual(normalize("  "), [])


class TestWordErrors(unittest.TestCase):
    """
    Tests substitution, deletion and insertion counts, including empty texts and WER above 100%.
    """

    def test_perfect_match_after_normalizing(self):
        counts = word_errors("i don't know", "I don't know.")
        self.assertEqual(counts, ErrorCounts(0, 0, 0, 3))
        self.assertEqual(counts.wer, 0.0)

    def test_each_error_type(self):
        self.assertEqual(word_errors("a b c", "a x c"), ErrorCounts(1, 0, 0, 3))
        self.assertEqual(word_errors("a b c", "a c"), ErrorCounts(0, 1, 0, 3))
        self.assertEqual(word_errors("a b", "a x b"), ErrorCounts(0, 0, 1, 2))

    def test_empty_sides(self):
        self.assertEqual(word_errors("a b", ""), ErrorCounts(0, 2, 0, 2))
        self.assertEqual(word_errors("", "a").wer, float("inf"))
        self.assertEqual(word_errors("", "").wer, 0.0)

    def test_wer_can_exceed_one(self):
        counts = word_errors("hi", "oh no hey")
        self.assertEqual(counts.errors, 3)
        self.assertEqual(counts.wer, 3.0)


class TestEvaluate(unittest.TestCase):
    """
    Tests corpus totals, scoring of missing predictions, and that the evaluate.py command runs.
    """

    def test_per_type_totals_and_missing_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            lyrics = Path(directory) / "Test Track.txt"
            lyrics.write_text(
                "00:00 00:01 a two words\n00:01 00:02 b three more words\n",
                encoding="utf-8",
            )
            segments = parse_lyrics_file(lyrics, "test")
            totals = evaluate(segments, {segments[0].snippet_name: "two words"})

        self.assertEqual(totals["all"], ErrorCounts(0, 3, 0, 5))
        self.assertEqual(totals["a"], ErrorCounts(0, 0, 0, 2))
        self.assertEqual(totals["b"], ErrorCounts(0, 3, 0, 3))


class TestMediaPilot(unittest.TestCase):
    """
    Tests the direct-media pilot: plain and timestamped lyrics, and scoring type d (no singing) separately.
    """

    def test_plain_lyrics_create_full_media_clip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = root / "song.wav"
            lyrics = root / "song.txt"
            generators.Sine(440).to_audio_segment(duration=1000).set_frame_rate(
                16000
            ).set_channels(1).set_sample_width(2).export(media, format="wav")
            lyrics.write_text("hello world\n", encoding="utf-8")

            count = prepare_media_pilot(media, lyrics, root / "prepared")
            manifest = root / "prepared" / "segments.jsonl"
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]

            self.assertEqual(count, 1)
            self.assertEqual(rows[0]["condition"], "original")
            self.assertEqual(rows[0]["reference_text"], "hello world")
            self.assertTrue(Path(rows[0]["audio_path"]).is_file())

    def test_timestamped_lyrics_skip_no_singing_and_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = root / "song.wav"
            lyrics = root / "song.txt"
            generators.Sine(440).to_audio_segment(duration=3000).set_frame_rate(
                16000
            ).set_channels(1).set_sample_width(2).export(media, format="wav")
            lyrics.write_text(
                "00:00 00:01 a hello\n" "00:01 00:02 d -\n" "* 00:02 00:03 c skip me\n",
                encoding="utf-8",
            )

            count = prepare_media_pilot(media, lyrics, root / "prepared")
            rows = [
                json.loads(line)
                for line in (root / "prepared" / "segments.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(count, 2)
            self.assertEqual(rows[0]["reference_text"], "hello")
            self.assertEqual(rows[0]["vocals_type"], "a")
            self.assertEqual(rows[1]["vocals_type"], "d")

    def test_preparation_transcription_and_scoring_end_to_end(self):
        config = json.loads(
            (PROJECT_ROOT / "experiment.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media, lyrics = root / "song.wav", root / "song.txt"
            prepared, results = root / "prepared", root / "results"
            with generators.Sine(440).to_audio_segment(duration=2000).export(
                media, format="wav"
            ):
                pass
            lyrics.write_text(
                "00:00 00:01 a turn it up\n00:01 00:02 b sing again\n",
                encoding="utf-8",
            )
            self.assertEqual(prepare_media_pilot(media, lyrics, prepared), 2)

            fake_predictions = {"song_0": "Turn it UP!", "song_1": "sing"}

            def transcribe(audio_path, repository, decoding):
                path = Path(audio_path)
                self.assertTrue(path.is_file())
                return {"text": fake_predictions[path.stem]}

            args = (
                config,
                prepared,
                results,
                ("whisper-tiny",),
                ("original",),
                ("pilot",),
            )
            self.assertEqual(run_transcriptions(*args, transcriber=transcribe), 2)
            self.assertEqual(run_transcriptions(*args, transcriber=transcribe), 0)
            predictions = (
                results / "whisper-tiny" / "original" / "pilot" / "predictions.json"
            )
            self.assertEqual(
                json.loads(predictions.read_text(encoding="utf-8")), fake_predictions
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "evaluate.py"),
                    str(predictions),
                    "--manifest",
                    str(prepared / "segments.jsonl"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            overall = next(
                line for line in result.stdout.splitlines() if line.startswith("all ")
            )
            self.assertEqual(
                overall.split(), ["all", "2", "5", "20.00%", "0", "1", "0"]
            )
            self.assertNotIn("Warning", result.stdout)

    def test_manifest_evaluation_excludes_d_from_wer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "segments.jsonl"
            manifest.write_text(
                "\n".join(
                    (
                        json.dumps(
                            {
                                "snippet_name": "singing",
                                "reference_text": "hello there",
                                "vocals_type": "a",
                            }
                        ),
                        json.dumps(
                            {
                                "snippet_name": "silent",
                                "reference_text": "-",
                                "vocals_type": "d",
                            }
                        ),
                    )
                ),
                encoding="utf-8",
            )
            totals, counts, missing, unknown, hallucinations = evaluate_manifest(
                manifest,
                {"singing": "hello there", "silent": "unexpected lyrics"},
            )
            self.assertEqual(totals["all"].wer, 0.0)
            self.assertEqual(counts["all"], 2)
            self.assertEqual(hallucinations["d_segments"], 1)
            self.assertEqual(hallucinations["d_segments_with_hallucinations"], 1)


if __name__ == "__main__":
    unittest.main()
