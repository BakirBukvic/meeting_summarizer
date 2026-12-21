"""Model recommendation by hardware: one test per tier boundary."""
from __future__ import annotations

import tomllib
import unittest

from meeting_summarizer.recommend import Hardware, recommend
from meeting_summarizer.setup_tools import render_config


def hw(vram=0.0, ram=16.0, system="linux", apple=False, disk=500.0, macos=0) -> Hardware:
    return Hardware(system=system, nvidia_vram_gb=vram, gpu_name="test gpu" if vram else "", ram_gb=ram, apple_silicon=apple,
                    free_disk_gb=disk, macos_major=macos)


def summary(rec):
    return (rec.mode, rec.speech_model, rec.speech_device, rec.speech_compute, rec.speakers_backend, rec.llm_model, rec.summary_model)


class NvidiaTiers(unittest.TestCase):
    def test_24gb(self):
        self.assertEqual(summary(recommend(hw(24))), ("local", "large-v3", "cuda", "float16", "nemotron", "qwen3:8b", "qwen3:30b"))

    def test_16gb(self):
        self.assertEqual(summary(recommend(hw(16))), ("local", "large-v3", "cuda", "float16", "nemotron", "qwen3:8b", "qwen3:14b"))

    def test_12gb(self):
        self.assertEqual(summary(recommend(hw(12))), ("local", "large-v3", "cuda", "float16", "nemotron", "qwen3:8b", "qwen3:14b"))

    def test_8gb(self):
        self.assertEqual(summary(recommend(hw(8))), ("local", "large-v3", "cuda", "float16", "nemotron", "qwen3:8b", ""))

    def test_6gb(self):
        self.assertEqual(summary(recommend(hw(6))), ("local", "large-v3", "cuda", "float16", "ecapa", "qwen3:4b", ""))

    def test_4gb(self):
        self.assertEqual(summary(recommend(hw(4))), ("local", "large-v3", "cuda", "int8_float16", "ecapa", "qwen3:1.7b", ""))

    def test_2gb_goes_to_cloud(self):
        rec = recommend(hw(2))
        self.assertEqual((rec.mode, rec.local_possible), ("cloud", False))

    def test_nemotron_only_on_linux(self):
        self.assertEqual(recommend(hw(24, system="win32")).speakers_backend, "ecapa")

    def test_every_choice_fits_the_card(self):
        from meeting_summarizer.recommend import LLM_MODELS, LLM_OVERHEAD_GB, SPEECH_FLOAT16_GB, SPEECH_INT8_GB
        sizes = dict(LLM_MODELS)
        for vram in (4, 5, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48):
            rec = recommend(hw(vram))
            for model in filter(None, (rec.llm_model, rec.summary_model)):
                self.assertLessEqual(sizes[model] + LLM_OVERHEAD_GB, vram, (vram, model))
            speech = SPEECH_FLOAT16_GB if rec.speech_compute == "float16" else SPEECH_INT8_GB
            self.assertLess(speech, vram, vram)


class OtherMachines(unittest.TestCase):
    def test_no_gpu_goes_to_cloud(self):
        rec = recommend(hw(0, ram=32))
        self.assertEqual((rec.mode, rec.local_possible), ("cloud", False))

    def test_apple_silicon_16gb(self):
        rec = recommend(hw(0, ram=16, system="darwin", apple=True))
        self.assertEqual(summary(rec), ("local", "small", "cpu", "int8", "ecapa", "qwen3:8b", ""))
        self.assertTrue(any("CPU" in n for n in rec.notes))

    def test_apple_silicon_8gb(self):
        self.assertEqual(recommend(hw(0, ram=8, system="darwin", apple=True)).llm_model, "qwen3:4b")

    def test_intel_mac_cannot_install_local(self):
        rec = recommend(hw(0, ram=32, system="darwin", apple=False, macos=14))
        self.assertEqual((rec.mode, rec.local_possible), ("cloud", False))
        self.assertIn("Intel", rec.local_blocker)

    def test_old_macos_cannot_install_local(self):
        rec = recommend(hw(0, ram=16, system="darwin", apple=True, macos=13))
        self.assertEqual((rec.mode, rec.local_possible), ("cloud", False))
        self.assertIn("macOS 14", rec.local_blocker)

    def test_macos_14_can(self):
        rec = recommend(hw(0, ram=16, system="darwin", apple=True, macos=14))
        self.assertEqual((rec.mode, rec.local_blocker), ("local", ""))

    def test_windows_speakers_run_on_cpu(self):
        rec = recommend(hw(12, system="win32"))
        self.assertEqual((rec.speech_device, rec.speakers_backend, rec.speakers_device), ("cuda", "ecapa", "cpu"))

    def test_low_disk_goes_to_cloud_but_keeps_local_settings(self):
        rec = recommend(hw(24, disk=20))
        self.assertEqual((rec.mode, rec.local_possible, rec.llm_model), ("cloud", True, "qwen3:8b"))
        self.assertTrue(any("disk" in r for r in rec.reasons))


class GeneratedSettings(unittest.TestCase):
    def test_local_settings_carry_the_recommendation(self):
        rec = recommend(hw(12))
        data = tomllib.loads(render_config("local", "/m", rec.llm_model, "openai", "pulse", rec))
        self.assertEqual(data["transcription"], {"model": "large-v3", "device": "cuda", "compute": "float16"})
        self.assertEqual(data["speakers"], {"backend": "nemotron", "device": "cuda"})
        self.assertEqual((data["llm"]["model"], data["models"]["summary"]), ("qwen3:8b", "qwen3:14b"))

    def test_own_model_choice_drops_the_summary_model(self):
        rec = recommend(hw(24))
        data = tomllib.loads(render_config("local", "/m", "llama-own", "openai", "pulse", rec))
        self.assertNotIn("models", data)

    def test_cloud_settings_have_no_local_models(self):
        data = tomllib.loads(render_config("cloud", "/m", "m", "openai", "pulse", recommend(hw(24))))
        self.assertEqual(data["transcription"], {"backend": "openai"})
        self.assertNotIn("speakers", data)


if __name__ == "__main__":
    unittest.main()
