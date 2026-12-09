# test_prepare_experiment.py
# Testing the command-line defaults and stem loading of prepare_experiment.py and transcribe_experiment.py with small synthetic audio.

import math
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from pydub import AudioSegment, generators

import prepare_experiment
from musdb_lyrics import LyricsSegment
import transcribe_experiment


class TestAudioPreparation(unittest.TestCase):
    def test_cut_uses_lyric_bounds(self):
        audio = (
            generators.Sine(220).to_audio_segment(duration=1000)
            + generators.Sine(440).to_audio_segment(duration=1000)
            + generators.Sine(880).to_audio_segment(duration=1000)
        )
        line = LyricsSegment("Synthetic Song", "test", 0, 1, 2, "a", "sample", False)
        clip = prepare_experiment._segment(audio, line)
        expected = generators.Sine(440).to_audio_segment(duration=1000)
        self.assertEqual(len(clip), 1000)
        self.assertEqual(clip.raw_data, expected.raw_data)

    def test_mixes_to_each_target_snr(self):
        vocal = generators.Sine(440).to_audio_segment(duration=1000, volume=-18)
        stems = [
            generators.Sine(220).to_audio_segment(duration=1000, volume=-24),
            generators.Sine(880).to_audio_segment(duration=1000, volume=-24),
        ]
        vocal_samples = vocal.get_array_of_samples()
        source_samples = [stem.get_array_of_samples() for stem in stems]
        for target in (20, 10, 0):
            with self.subTest(target_snr_db=target):
                mixed, reported = prepare_experiment._mix_condition(
                    vocal, stems, target
                )
                self.assertEqual(len(mixed), len(vocal))
                residual = array(
                    "i",
                    (
                        mix_sample - vocal_sample
                        for mix_sample, vocal_sample in zip(
                            mixed.get_array_of_samples(), vocal_samples
                        )
                    ),
                )
                self.assertEqual(len(residual), len(vocal_samples))
                rms_vocal = math.sqrt(
                    sum(x * x for x in vocal_samples) / len(vocal_samples)
                )
                rms_residual = math.sqrt(sum(x * x for x in residual) / len(residual))
                measured = 20 * math.log10(rms_vocal / rms_residual)
                self.assertAlmostEqual(measured, target, delta=0.1)
                self.assertAlmostEqual(reported, measured, delta=0.1)
                # Each tone must survive the mix, with the same gain applied to both stems.
                gains = [
                    sum(a * b for a, b in zip(residual, tone))
                    / sum(b * b for b in tone)
                    for tone in source_samples
                ]
                self.assertGreater(min(gains), 0)
                self.assertAlmostEqual(gains[0], gains[1], delta=0.01)

    def test_clean_and_silent_accompaniment_leave_vocals_unchanged(self):
        vocal = generators.Sine(440).to_audio_segment(duration=1000, volume=-18)
        silence = AudioSegment.silent(duration=1000, frame_rate=vocal.frame_rate)
        accompaniment = generators.Sine(220).to_audio_segment(duration=1000, volume=-24)
        for stems, target in (([accompaniment], None), ([silence], 10)):
            with self.subTest(target_snr_db=target):
                mixed, measured = prepare_experiment._mix_condition(
                    vocal, stems, target
                )
                self.assertEqual(mixed.raw_data, vocal.raw_data)
                self.assertIsNone(measured)


class TestPrepareExperimentCli(unittest.TestCase):
    """
    Tests that clip preparation defaults to every partition and reads stems from MUSDB18/<split>/<track>/.
    """

    def test_defaults_to_all_partitions(self):
        with (
            patch.object(sys, "argv", ["prepare_experiment.py"]),
            patch.object(
                prepare_experiment, "prepare_segments", return_value=0
            ) as prepare,
        ):
            prepare_experiment.main()

        self.assertEqual(prepare.call_args.args[3], ("train", "val", "test"))

    def test_reads_stems_from_split_track_directories(self):
        config = {
            "dataset": {"lyrics_root": "MUSDB18_Lyrics", "stems_root": "MUSDB18"},
            "preparation": {"include_vocals_types": ["a"]},
            "audio": {
                "stem_names": ["vocals", "drums", "bass", "other"],
                "channels": 1,
                "sample_rate_hz": 16000,
                "sample_width_bytes": 2,
            },
            "conditions": [{"id": "clean", "target_snr_db": None}],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            tracks = {
                "train": "Actions - Devil's Words",
                "test": "AM Contra - Heart Peripheral",
            }
            for partition, track in tracks.items():
                lyrics_directory = root / "MUSDB18_Lyrics" / f"{partition}_lyrics"
                lyrics_directory.mkdir(parents=True)
                (lyrics_directory / f"{track}.txt").write_text(
                    "00:00 00:01 a sample lyrics\n",
                    encoding="utf-8",
                )
                track_directory = root / "MUSDB18" / partition / track
                track_directory.mkdir(parents=True)

            with (
                patch.object(
                    AudioSegment,
                    "from_file",
                    return_value=AudioSegment.silent(duration=1000),
                ) as load_audio,
                patch.object(
                    AudioSegment,
                    "export",
                    side_effect=lambda destination, **kwargs: Path(
                        destination
                    ).write_bytes(b"test"),
                ),
            ):
                count = prepare_experiment.prepare_segments(
                    config,
                    root,
                    root / "prepared",
                    ("train", "test"),
                )

            self.assertEqual(count, 2)
            expected_sources = {
                root / "MUSDB18" / partition / track / f"{stem}.wav"
                for partition, track in tracks.items()
                for stem in config["audio"]["stem_names"]
            }
            self.assertEqual(
                {call.args[0] for call in load_audio.call_args_list},
                expected_sources,
            )
            for partition, track in tracks.items():
                output_path = root / "prepared" / partition / "clean" / f"{track}_0.wav"
                self.assertTrue(output_path.is_file())


class TestTranscribeExperimentCli(unittest.TestCase):
    """
    Tests that transcription defaults to every partition.
    """

    def test_defaults_to_all_partitions(self):
        with (
            patch.object(sys, "argv", ["transcribe_experiment.py"]),
            patch.object(
                transcribe_experiment, "run_transcriptions", return_value=0
            ) as run,
        ):
            transcribe_experiment.main()

        self.assertEqual(run.call_args.args[5], ("train", "val", "test"))


if __name__ == "__main__":
    unittest.main()
