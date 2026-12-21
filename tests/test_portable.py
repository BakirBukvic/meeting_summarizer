"""Cross-platform parts: lock, control channel, audio inputs, hosted speech-to-text, channel speakers, mode."""
from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
import soundfile as sf

from meeting_summarizer import cloud_stt, control
from meeting_summarizer.audio import AudioError, list_devices_command, recording_inputs
from meeting_summarizer.config import Config
from meeting_summarizer.diarize_channel import diarize_channel
from meeting_summarizer.proc_lock import pipeline_lock
from meeting_summarizer.transcribe import Segment, Word, _detect_mixed_languages, assign_speakers, transcribe

REPO = Path(__file__).resolve().parents[1]


def _cfg(**over) -> Config:
    return dataclasses.replace(Config(), **over)


class LockTests(unittest.TestCase):
    def test_second_process_waits_then_times_out_then_acquires(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "pipeline.lock"
            holder = subprocess.Popen(
                [sys.executable, "-c",
                 "import sys,time\nfrom pathlib import Path\nfrom meeting_summarizer.proc_lock import pipeline_lock\n"
                 "with pipeline_lock(Path(sys.argv[1])):\n    print('held', flush=True)\n    time.sleep(4)\n", str(lock)],
                stdout=subprocess.PIPE, text=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
            )
            try:
                self.assertEqual(holder.stdout.readline().strip(), "held")
                with mock.patch("meeting_summarizer.proc_lock._POLL_SECONDS", 0.1):
                    with self.assertRaises(TimeoutError):
                        with pipeline_lock(lock, timeout_s=0.5):
                            pass
                    t0 = time.monotonic()
                    with pipeline_lock(lock, timeout_s=20):
                        waited = time.monotonic() - t0
                self.assertGreater(waited, 1.0)
            finally:
                holder.wait(timeout=10)
                holder.stdout.close()

    def test_lock_is_reusable_after_release(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "pipeline.lock"
            for _ in range(2):
                with pipeline_lock(lock, timeout_s=1):
                    pass


class ControlTests(unittest.TestCase):
    def test_commands_reach_handlers_and_token_is_required(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            hit = threading.Event()
            server = control.ControlServer(state, {"toggle": hit.set})
            server.start()
            try:
                self.assertEqual(control.send(state, "ping"), {"ok": True, "pid": os.getpid()})
                self.assertTrue(control.send(state, "toggle")["ok"])
                self.assertTrue(hit.wait(2))
                self.assertFalse(control.send(state, "pause")["ok"])  # no handler registered
                info = json.loads(control.control_file(state).read_text())
                control.control_file(state).write_text(json.dumps({**info, "token": "wrong"}))
                self.assertEqual(control.send(state, "ping"), {"ok": False, "error": "bad token"})
            finally:
                server.close()
            self.assertFalse(control.control_file(state).exists())
            self.assertIsNone(control.send(state, "ping"))

    def test_no_daemon_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(control.send(Path(td), "toggle"))


class AudioInputTests(unittest.TestCase):
    def test_pulse_uses_given_devices(self):
        args, mic, system = recording_inputs("pulse", "mic0", "out0.monitor")
        self.assertEqual(args, ["-f", "pulse", "-i", "mic0", "-f", "pulse", "-i", "out0.monitor"])

    def test_macos_requires_a_system_device(self):
        with self.assertRaises(AudioError):
            recording_inputs("avfoundation", "", "")
        args, mic, system = recording_inputs("avfoundation", "", "BlackHole 2ch")
        self.assertEqual(args, ["-f", "avfoundation", "-i", ":default", "-f", "avfoundation", "-i", ":BlackHole 2ch"])

    def test_windows_requires_both_devices(self):
        with self.assertRaises(AudioError):
            recording_inputs("dshow", "Microphone", "")
        args, _, _ = recording_inputs("dshow", "Microphone", "Stereo Mix")
        self.assertEqual(args, ["-f", "dshow", "-i", "audio=Microphone", "-f", "dshow", "-i", "audio=Stereo Mix"])

    def test_mic_only_is_explicit(self):
        args, _, system = recording_inputs("dshow", "Microphone", "none")
        self.assertEqual((args, system), (["-f", "dshow", "-i", "audio=Microphone"], ""))

    def test_unknown_backend_is_an_error(self):
        with self.assertRaises(AudioError):
            recording_inputs("alsa", "", "")
        with self.assertRaises(AudioError):
            list_devices_command("alsa")


class ChannelSpeakerTests(unittest.TestCase):
    def test_louder_channel_names_the_speaker(self):
        sr = 16000
        t = np.arange(sr * 4) / sr
        tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
        stereo = np.zeros((sr * 4, 2), dtype="float32")
        stereo[: sr * 2, 0] = tone[: sr * 2]      # 0-2 s microphone
        stereo[sr * 2 :, 1] = tone[sr * 2 :]      # 2-4 s computer sound
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "r.wav"
            sf.write(wav, stereo, sr)
            segs = [Segment(0.2, 1.8, "hello there"), Segment(2.2, 3.8, "hi back")]
            diar = diarize_channel(wav, _cfg(), segs)
            assign_speakers(segs, diar)
            self.assertEqual([s.speaker for s in segs], ["You", "Others"])
            self.assertEqual(diar.clusters, [])
            sf.write(wav, stereo[:, 0], sr)
            self.assertIsNone(diarize_channel(wav, _cfg(), segs))


class _FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _FakeClient:
    calls: list[dict] = []
    reply = _FakeResponse(200, {})

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, data=None, files=None, headers=None):
        type(self).calls.append({"url": url, "data": data, "headers": headers, "bytes": len(files["file"][1].read())})
        return type(self).reply


def _tone_file(td: str, seconds: int = 3) -> Path:
    sr = 16000
    t = np.arange(sr * seconds) / sr
    path = Path(td) / "meeting.flac"
    sf.write(path, np.stack([0.2 * np.sin(2 * np.pi * 300 * t)] * 2, axis=1).astype("float32"), sr)
    return path


class CloudSpeechTests(unittest.TestCase):
    def setUp(self):
        _FakeClient.calls = []
        self.patch = mock.patch("meeting_summarizer.cloud_stt.httpx.Client", _FakeClient)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _cfg(self, td, **over):
        return _cfg(**{"asr_backend": "openai", "stt_api_key": "k", "glossary_path": Path(td) / "g.json", "qwen_translate": False, **over})

    def test_openai_segments_become_transcript_lines(self):
        _FakeClient.reply = _FakeResponse(200, {"language": "english", "duration": 3.0, "segments": [
            {"start": 0.0, "end": 1.5, "text": " Hello everyone."}, {"start": 1.5, "end": 3.0, "text": " Let us start."}]})
        with tempfile.TemporaryDirectory() as td:
            result = transcribe(_tone_file(td), self._cfg(td))
        self.assertEqual([s.text for s in result.segments], ["Hello everyone.", "Let us start."])
        self.assertEqual((result.primary_language, result.duration), ("en", 3.0))
        call = _FakeClient.calls[0]
        self.assertEqual(call["url"], "https://api.openai.com/v1/audio/transcriptions")
        self.assertEqual(call["headers"], {"Authorization": "Bearer k"})
        self.assertEqual((call["data"]["model"], call["data"]["response_format"]), ("whisper-1", "verbose_json"))
        self.assertGreater(call["bytes"], 1000)

    def test_text_without_timestamps_is_an_error(self):
        _FakeClient.reply = _FakeResponse(200, {"text": "Hello everyone."})
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(cloud_stt.CloudSTTError):
                transcribe(_tone_file(td), self._cfg(td))

    def test_http_error_is_raised_with_the_service_message(self):
        _FakeClient.reply = _FakeResponse(401, {"error": {"message": "Incorrect API key"}})
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(cloud_stt.CloudSTTError, "HTTP 401.*Incorrect API key"):
                transcribe(_tone_file(td), self._cfg(td))

    def test_elevenlabs_words_are_grouped_and_spacing_skipped(self):
        words = []
        for i, w in enumerate("We agreed to ship the first version on Friday.".split()):
            words.append({"text": w, "start": i * 0.3, "end": i * 0.3 + 0.25, "type": "word"})
            words.append({"text": " ", "start": i * 0.3 + 0.25, "end": i * 0.3 + 0.3, "type": "spacing"})
        _FakeClient.reply = _FakeResponse(200, {"language_code": "eng", "text": "x", "words": words})
        with tempfile.TemporaryDirectory() as td:
            result = transcribe(_tone_file(td), self._cfg(td, asr_backend="elevenlabs"))
        self.assertEqual([s.text for s in result.segments], ["We agreed to ship the first version on Friday."])
        self.assertEqual(result.primary_language, "en")
        call = _FakeClient.calls[0]
        self.assertEqual((call["url"], call["headers"]), ("https://api.elevenlabs.io/v1/speech-to-text", {"xi-api-key": "k"}))
        self.assertEqual(call["data"]["model_id"], "scribe_v2")

    def test_non_english_keeps_source_for_the_llm_translation_step(self):
        _FakeClient.reply = _FakeResponse(200, {"language": "german", "duration": 2.0, "segments": [
            {"start": 0.0, "end": 2.0, "text": "Guten Morgen zusammen."}]})
        with tempfile.TemporaryDirectory() as td:
            result = transcribe(_tone_file(td), self._cfg(td, qwen_translate=True))
        self.assertEqual((result.primary_language, result.is_translation), ("en", True))
        self.assertEqual((result.secondary.primary_language, result.secondary.segments[0].text), ("de", "Guten Morgen zusammen."))

    def test_long_recordings_are_uploaded_in_pieces_with_shifted_times(self):
        _FakeClient.reply = _FakeResponse(200, {"language": "english", "duration": 2.0, "segments": [
            {"start": 0.5, "end": 1.5, "text": "Part."}]})
        with tempfile.TemporaryDirectory() as td, mock.patch("meeting_summarizer.cloud_stt._OPENAI_CHUNK_SECONDS", 2):
            result = transcribe(_tone_file(td, seconds=5), self._cfg(td))
        self.assertEqual(len(_FakeClient.calls), 3)
        self.assertEqual([s.start for s in result.segments], [0.5, 2.5, 4.5])

    def test_missing_key_is_an_error(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(cloud_stt.CloudSTTError, "OPENAI_API_KEY"):
                cloud_stt.settings(_cfg(asr_backend="openai", stt_api_key=""))

    def test_unknown_backend_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                transcribe(_tone_file(td), _cfg(asr_backend="omni"))


class MixLanguageTests(unittest.TestCase):
    def test_skipped_without_candidates(self):
        self.assertEqual(_detect_mixed_languages([Segment(0, 1, "Guten Morgen zusammen, wie geht es euch?")]), ([], False))

    def test_detects_configured_languages(self):
        segs = [Segment(0, 1, "Good morning everyone, let us begin the weekly review."),
                Segment(1, 2, "Guten Morgen zusammen, wir fangen mit dem Wochenbericht an.")]
        codes, mixed = _detect_mixed_languages(segs, ("en", "de"))
        self.assertEqual((sorted(codes), mixed), (["de", "en"], True))

    def test_bad_code_is_an_error(self):
        with self.assertRaises(ValueError):
            _detect_mixed_languages([Segment(0, 1, "Good morning everyone")], ("en", "zz"))


class PlatformTests(unittest.TestCase):
    def test_keyboard_led_indicator_is_linux_only(self):
        from meeting_summarizer.daemon import indicator_channels
        with mock.patch.object(sys, "platform", "win32"):
            with self.assertRaisesRegex(ValueError, "Linux only"):
                indicator_channels(_cfg(indicator_mode="led"))
            self.assertEqual(indicator_channels(_cfg(indicator_mode="screen")), {"screen"})

    def test_mac_defaults_to_cpu_speech(self):
        from meeting_summarizer import config
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertEqual(config._default_speech(), ("cpu", "int8"))
        with mock.patch.object(sys, "platform", "win32"):
            self.assertEqual(config._default_speech(), ("cuda", "float16"))

    def test_no_text_file_io_without_encoding(self):
        import re
        bad = []
        for path in sorted((REPO / "meeting_summarizer").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for m in re.finditer(r"\.(read_text|write_text)\(", text):
                depth, j = 1, m.end()
                while depth:
                    depth += {"(": 1, ")": -1}.get(text[j], 0)
                    j += 1
                if "encoding" not in text[m.end():j]:
                    bad.append(f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}")
        self.assertEqual(bad, [])


class ModeTests(unittest.TestCase):
    def _run(self, toml: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.toml").write_text(toml)
            # A copy of the package, so the developer's own repo .env is not read.
            src = Path(td) / "src"
            shutil.copytree(REPO / "meeting_summarizer", src / "meeting_summarizer", ignore=shutil.ignore_patterns("__pycache__"))
            env = {k: v for k, v in os.environ.items() if not k.startswith(("MS_", "OLLAMA_"))}
            env.update({"MS_CONFIG_DIR": td, "PYTHONPATH": str(src),
                        "MS_STATE_DIR": td, "MS_CACHE_DIR": td, "MS_WORK_DIR": td, "MS_VOICES_DIR": td, "MS_STORAGE_ROOT": td})
            env.update(extra_env or {})
            code = ("from meeting_summarizer.config import CONFIG as c;"
                    "print(c.mode, c.asr_backend, c.diarize_backend, c.llm_provider)")
            return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=td)

    def test_cloud_mode_sets_hosted_defaults(self):
        out = self._run('mode = "cloud"\n')
        self.assertEqual(out.stdout.split(), ["cloud", "openai", "channel", "openai"], out.stderr)

    def test_cloud_mode_keeps_explicit_choices(self):
        out = self._run('mode = "cloud"\n[transcription]\nbackend = "elevenlabs"\n[llm]\nprovider = "openrouter"\n')
        self.assertEqual(out.stdout.split(), ["cloud", "elevenlabs", "channel", "openrouter"], out.stderr)

    def test_local_is_the_default(self):
        out = self._run("")
        self.assertEqual(out.stdout.split()[:2], ["local", "whisper"], out.stderr)

    def test_unknown_mode_is_an_error(self):
        out = self._run('mode = "hybrid"\n')
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("hybrid", out.stderr)


if __name__ == "__main__":
    unittest.main()
