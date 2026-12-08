import csv
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import analyze
from musdb_lyrics import load_segments


class SeparationBenefitTests(unittest.TestCase):
    def test_cli_writes_paired_track_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lyrics = root / "lyrics"
            (lyrics / "train_lyrics").mkdir(parents=True)
            (lyrics / "test_lyrics").mkdir()
            (lyrics / "test_lyrics" / "First.txt").write_text(
                "0:00 0:02 a one two three four\n0:02 0:04 a go now\n", encoding="utf-8"
            )
            (lyrics / "test_lyrics" / "Second.txt").write_text(
                "0:00 0:02 a hold on\n0:02 0:04 a come back\n", encoding="utf-8"
            )
            results = root / "results"
            predictions = {
                "quiet": {"First_0": "one two", "First_1": "go " * 7,
                          "Second_0": "hold on", "Second_1": "come back"},
                "quiet_sep": {"First_0": "one two three four", "First_1": "go now",
                              "Second_0": "hold", "Second_1": "come " * 7},
                "loud": {"First_0": "one two"},
                "loud_sep": {"First_0": "one two three four", "First_1": "go now",
                             "Second_0": "hold on", "Second_1": "come back"},
            }
            for condition, hypothesis in predictions.items():
                run = results / "whisper-tiny" / condition / "test"
                run.mkdir(parents=True)
                (run / "predictions.json").write_text(json.dumps(hypothesis), encoding="utf-8")

            out = root / "summary"
            config = Path(analyze.__file__).with_name("experiment.json")
            args = ["analyze.py", "--config", str(config), "--results-root", str(results),
                    "--out", str(out), "--partition", "test", "--no-figures"]
            with patch("sys.argv", args), redirect_stdout(StringIO()), patch.object(
                analyze, "load_segments", partial(load_segments, root=lyrics)
            ):
                analyze.main()

            with (out / "separation_benefit.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            all_segments, non_runaways = rows
            for row in rows:
                self.assertEqual(row["model"], "whisper-tiny")
                self.assertEqual(row["mixture_condition"], "quiet")
                self.assertEqual(row["separated_condition"], "quiet_sep")
                self.assertEqual(row["tracks"], "2")
            self.assertEqual(all_segments["cohort"], "all")
            self.assertEqual(all_segments["segments"], "4")
            self.assertEqual(all_segments["reference_words"], "10")
            self.assertAlmostEqual(float(all_segments["wer_benefit"]), 0.1)
            self.assertAlmostEqual(float(all_segments["ci_95_low"]), -7 / 4)
            self.assertAlmostEqual(float(all_segments["ci_95_high"]), 8 / 6)
            self.assertEqual(non_runaways["cohort"], "paired_non_runaway")
            self.assertEqual(non_runaways["segments"], "2")
            self.assertEqual(non_runaways["reference_words"], "6")
            self.assertAlmostEqual(float(non_runaways["wer_benefit"]), 1 / 6)
            self.assertAlmostEqual(float(non_runaways["ci_95_low"]), -0.5)
            self.assertAlmostEqual(float(non_runaways["ci_95_high"]), 0.5)

    def test_interval_requires_two_tracks_with_reference_words(self):
        tracks = [analyze.TrackBenefit(2, 3, 1), analyze.TrackBenefit(1, 0, 1)]
        self.assertEqual(analyze.bootstrap_interval(tracks, random.Random(0)), (None, None))


if __name__ == "__main__":
    unittest.main()
