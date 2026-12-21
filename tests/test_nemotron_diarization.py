from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from meeting_summarizer.config import Config
from meeting_summarizer.diarize_nemotron import _model_turns, diarize_nemotron
from meeting_summarizer.transcribe import diarize
from meeting_summarizer.voices import VoiceLibrary, write_clip_from_window


class NemotronIntegrationTests(unittest.TestCase):
    def test_speaker_numbers_follow_first_arrival(self):
        turns = _model_turns(["4.0 5.0 7", "1.0 2.0 3", "6.0 7.0 3"], 10.0, remote=True)
        self.assertEqual([turn.speaker for turn in turns], ["Other 1", "Other 2", "Other 1"])

    def test_stereo_mic_and_remote_remain_separate(self):
        left = np.full(32000, 0.4, dtype=np.float32)
        right = np.full(32000, 0.0001, dtype=np.float32)
        stereo = np.column_stack((left, right))
        cfg = Config()
        with (
            patch("meeting_summarizer.diarize_nemotron._load_audio", return_value=((left + right) / 2, stereo, 16000)),
            patch("meeting_summarizer.diarize_nemotron._vad_segments", return_value=[(0.0, 1.0)]),
            patch("meeting_summarizer.diarize_nemotron._run_model", return_value=["0.5 1.5 0"]) as run,
            patch("meeting_summarizer.diarize_nemotron._voice_clusters", return_value=[]),
        ):
            result = diarize_nemotron(Path("unused.flac"), cfg)
        np.testing.assert_array_equal(run.call_args.args[0], right)
        self.assertEqual([(t.speaker, t.start, t.end) for t in result.turns],
                         [("You", 0.0, 1.0), ("Other 1", 0.5, 1.5)])

    def test_nemotron_failure_does_not_use_ecapa(self):
        cfg = Config()
        with (
            patch("meeting_summarizer.diarize_nemotron.diarize_nemotron", side_effect=RuntimeError("model failed")),
            patch("meeting_summarizer.transcribe.diarize_local") as old_backend,
        ):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                diarize(Path("unused.flac"), cfg)
        old_backend.assert_not_called()

    def test_voice_clips_use_selected_channel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "stereo.wav"
            stereo = np.column_stack((np.full(16000, 0.4), np.full(16000, -0.2)))
            sf.write(source, stereo, 16000)
            left_path = root / "left.wav"
            right_path = root / "right.wav"
            self.assertTrue(write_clip_from_window(source, 0, 1, left_path, side="L"))
            self.assertTrue(write_clip_from_window(source, 0, 1, right_path, side="R"))
            left, _ = sf.read(left_path)
            right, _ = sf.read(right_path)
            self.assertAlmostEqual(float(np.mean(left)), 0.4, places=2)
            self.assertAlmostEqual(float(np.mean(right)), -0.2, places=2)

    def test_distinct_turn_labels_keep_distinct_voice_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            library = VoiceLibrary(replace(Config(), voices_dir=root / "voices"))
            embedding = [1.0, 0.0]
            first = library.match_or_register_pending(
                embedding, root, "You", None, 0.55, "2026-09-28T12:00:00"
            )
            second = library.match_or_register_pending(
                embedding, root, "Other 1", None, 0.55, "2026-09-28T12:00:00",
                exclude_ids={first},
            )
            self.assertEqual((first, second), ("voice_1", "voice_2"))
            self.assertEqual(len(library.pending), 2)


if __name__ == "__main__":
    unittest.main()
