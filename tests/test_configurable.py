from __future__ import annotations

import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from meeting_summarizer import client_learning, clients, details, llm, naming, reminder
from meeting_summarizer.config import Config
from meeting_summarizer.daemon import indicator_channels

EXAMPLES = Path(clients.__file__).resolve().parent / "examples"
REPO = Path(__file__).resolve().parent.parent


class _Stub(BaseHTTPRequestHandler):
    """Records each request and answers like Ollama or an OpenAI-compatible server."""

    calls: list[dict] = []
    reply_text = '{"ok": true}'
    status = 200

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        if type(self).status != 200:
            payload = b"model exploded"
        elif self.path.endswith("/api/generate"):
            payload = json.dumps({"response": type(self).reply_text}).encode()
        else:
            payload = json.dumps({"choices": [{"message": {"content": type(self).reply_text}}]}).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class StubServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Stub)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        _Stub.calls = []
        _Stub.reply_text = '{"ok": true}'
        _Stub.status = 200


class LLMTests(StubServerCase):
    PAYLOAD = {
        "model": "local-model",
        "prompt": "hello",
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {"temperature": 0.2, "num_predict": 60, "num_gpu": 999, "num_ctx": 4096},
    }

    def test_ollama_payload_is_posted_unchanged(self):
        cfg = replace(Config(), llm_provider="ollama", llm_base_url="", llm_api_key="", llm_providers={}, llm_tasks={}, ollama_url=self.base)
        out = llm.generate(cfg, "naming", dict(self.PAYLOAD), timeout=5)
        self.assertEqual(out["response"], '{"ok": true}')
        self.assertEqual(_Stub.calls[0]["path"], "/api/generate")
        self.assertEqual(_Stub.calls[0]["body"], self.PAYLOAD)

    def test_openai_provider_translates_payload(self):
        cfg = replace(
            Config(), llm_provider="mine", llm_base_url="", llm_api_key="",
            llm_providers={"mine": {"type": "openai", "base_url": self.base + "/v1", "api_key": "sk-test"}}, llm_tasks={},
        )
        payload = dict(self.PAYLOAD, images=["iVBORw0KGgo="])
        out = llm.generate(cfg, "ocr", payload, timeout=5)
        self.assertEqual(out["response"], '{"ok": true}')
        call = _Stub.calls[0]
        self.assertEqual(call["path"], "/v1/chat/completions")
        self.assertEqual(call["auth"], "Bearer sk-test")
        body = call["body"]
        self.assertEqual(body["model"], "local-model")
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["max_tokens"], 60 + 2000)  # answer budget + reasoning allowance
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("options", body)
        content = body["messages"][0]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "hello"})
        self.assertEqual(content[1]["image_url"]["url"], "data:image/png;base64,iVBORw0KGgo=")

    def test_task_override_changes_provider_and_model(self):
        cfg = replace(
            Config(), llm_provider="ollama", llm_base_url="", llm_api_key="", ollama_url="http://127.0.0.1:9",
            llm_providers={"mine": {"type": "openai", "base_url": self.base + "/v1"}},
            llm_tasks={"summary": {"provider": "mine", "model": "big-model"}},
        )
        llm.generate(cfg, "summary", dict(self.PAYLOAD), timeout=5)
        self.assertEqual(_Stub.calls[0]["path"], "/v1/chat/completions")
        self.assertEqual(_Stub.calls[0]["body"]["model"], "big-model")

    def test_empty_answer_at_token_limit_raises(self):
        class _Empty(_Stub):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                payload = json.dumps({"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer(("127.0.0.1", 0), _Empty)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            cfg = replace(
                Config(), llm_provider="mine", llm_base_url="", llm_api_key="", llm_tasks={},
                llm_providers={"mine": {"type": "openai", "base_url": f"http://127.0.0.1:{server.server_port}/v1"}},
            )
            with self.assertRaisesRegex(llm.LLMError, "without answering"):
                llm.generate(cfg, "naming", dict(self.PAYLOAD), timeout=5)
        finally:
            server.shutdown()

    def test_error_status_raises_and_does_not_fall_back(self):
        _Stub.status = 500
        cfg = replace(Config(), llm_provider="ollama", llm_base_url="", llm_api_key="", llm_providers={}, llm_tasks={}, ollama_url=self.base)
        with self.assertRaises(llm.LLMError) as ctx:
            llm.generate(cfg, "naming", dict(self.PAYLOAD), timeout=5)
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("model exploded", str(ctx.exception))
        self.assertEqual(len(_Stub.calls), 1)

    def test_hosted_provider_without_key_is_refused(self):
        cfg = replace(Config(), llm_provider="openrouter", llm_base_url="", llm_api_key="", llm_providers={}, llm_tasks={})
        saved = os.environ.pop("OPENROUTER_API_KEY", None)
        try:
            with self.assertRaisesRegex(ValueError, "needs an API key"):
                llm.resolve(cfg, "naming", "some-model")
        finally:
            if saved is not None:
                os.environ["OPENROUTER_API_KEY"] = saved

    def test_unknown_provider_and_task_are_refused(self):
        cfg = replace(Config(), llm_provider="nope", llm_providers={}, llm_tasks={})
        with self.assertRaisesRegex(ValueError, "not defined"):
            llm.resolve(cfg, "naming", "m")
        with self.assertRaisesRegex(ValueError, "unknown LLM task"):
            llm.resolve(replace(cfg, llm_provider="ollama"), "nonsense", "m")


class ClientRulesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "clients.md"
        self.path.write_text((EXAMPLES / "clients.example.md").read_text())

    def tearDown(self):
        self.tmp.cleanup()

    def test_example_parses(self):
        rules = clients.load(self.path)
        self.assertEqual(rules.slugs, ("acme", "globex"))
        acme = rules.get("acme")
        self.assertEqual(acme.domains, ("acme.com",))
        self.assertIn("Jane Doe", acme.strong_terms)
        self.assertTrue(acme.description.startswith("Acme Industries."))
        self.assertEqual(rules.alias_map()["acme-inc"], "acme")
        self.assertIn("acme vs globex", rules.guidance)

    def test_missing_file_means_no_known_clients(self):
        rules = clients.load(Path(self.tmp.name) / "absent.md")
        self.assertEqual(rules.profiles, ())

    def test_malformed_file_raises(self):
        self.path.write_text("# Clients\n\n## Bad Name\n")
        with self.assertRaises(clients.ClientRulesError):
            clients.load(self.path)
        self.path.write_text("# Clients\n\n## a\n\n## a\n")
        with self.assertRaises(clients.ClientRulesError):
            clients.load(self.path)

    def test_detection_uses_the_file(self):
        rules = clients.load(self.path)
        self.assertEqual(naming._detect_known_client("we reviewed the ERP rollout with Jane Doe", None, rules), "acme")
        self.assertEqual(naming._detect_known_client("someone@globex.io joined", None, rules), "globex")
        self.assertIsNone(naming._detect_known_client("nothing relevant here", None, rules))
        self.assertIsNone(naming._detect_known_client("ERP rollout", None, clients.ClientRules()))
        self.assertEqual(naming._normalize_company_slug("Acme Inc", rules), "acme")

    def test_prompt_lists_clients_from_the_file_only(self):
        prompt = naming.build_company_prompt(clients.load(self.path), "", "EXCERPT")
        self.assertIn("- acme: Acme Industries.", prompt)
        self.assertIn("(`acme`, `globex`)", prompt)
        self.assertIn("acme vs globex", prompt)
        empty = naming.build_company_prompt(clients.ClientRules(), "", "EXCERPT")
        self.assertNotIn("Known recurring clients", empty)
        self.assertIn('"UNFOUND"', empty)

    def test_add_value_edits_one_line(self):
        before = self.path.read_text().splitlines()
        self.assertTrue(clients.add_value(self.path, "globex", "strong_terms", "Hank Scorpio"))
        self.assertFalse(clients.add_value(self.path, "globex", "strong_terms", "hank scorpio"))
        self.assertTrue(clients.add_value(self.path, "globex", "decisive_names", "Zbigniew"))
        after = self.path.read_text().splitlines()
        self.assertEqual(clients.load(self.path).get("globex").strong_terms, ("globex", "Hank Scorpio"))
        self.assertEqual(clients.load(self.path).get("globex").decisive_names, ("Zbigniew",))
        changed = [l for l in after if l not in before]
        self.assertEqual(changed, ["- Strong terms: globex, Hank Scorpio", "- Decisive names: Zbigniew"])
        self.assertEqual(clients.load(self.path).get("acme"), clients.parse("\n".join(before)).get("acme"))

    def test_add_client_keeps_guidance_last(self):
        self.assertTrue(clients.add_client(self.path, "initech"))
        self.assertFalse(clients.add_client(self.path, "initech"))
        rules = clients.load(self.path)
        self.assertEqual(rules.slugs, ("acme", "globex", "initech"))
        self.assertIn("acme vs globex", rules.guidance)

    def test_rejected_suggestion_is_not_queued_again(self):
        self.assertEqual(clients.queue_suggestions(self.path, [("acme", "term", "Bluebook")], "m1", "2026-01-01"), 1)
        items = clients.load_suggestions(self.path)
        items[0].status = "rejected"
        clients.save_suggestions(self.path, items)
        self.assertEqual(clients.queue_suggestions(self.path, [("acme", "term", "bluebook")], "m2", "2026-01-02"), 0)


class ClientLearningTests(StubServerCase):
    def test_only_clues_present_in_the_meeting_are_queued(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clients.md"
            path.write_text((EXAMPLES / "clients.example.md").read_text())
            cfg = replace(Config(), clients_file=path, llm_provider="ollama", llm_base_url="", llm_api_key="", llm_providers={}, llm_tasks={}, ollama_url=self.base)
            _Stub.reply_text = json.dumps({"people": ["Priya Raman", "Invented Person", "Jane Doe"], "terms": ["Bluebook"], "domains": []})
            text = "Priya Raman walked us through the Bluebook migration for the ERP rollout."
            queued = client_learning.propose(cfg, "acme", text, None, "meeting-1", "2026-01-01")
            got = {(s.kind, s.value) for s in clients.load_suggestions(path)}
            self.assertEqual(queued, 2)
            self.assertEqual(got, {("person", "Priya Raman"), ("term", "Bluebook")})
            self.assertEqual(clients.load(path).get("acme").strong_terms, ("acme", "erp rollout", "Jane Doe"))  # file untouched

    def test_unknown_client_is_offered_as_new_and_unfound_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clients.md"
            path.write_text((EXAMPLES / "clients.example.md").read_text())
            cfg = replace(Config(), clients_file=path)
            self.assertEqual(client_learning.propose(cfg, "UNFOUND", "x", None, "m", "d"), 0)
            self.assertEqual(client_learning.propose(cfg, "initech", "x", None, "m", "d"), 1)
            self.assertEqual(clients.load_suggestions(path)[0].kind, "client")
            self.assertEqual(_Stub.calls, [])


class ConfigFileTests(unittest.TestCase):
    def _run(self, toml: str, extra_env: dict | None = None) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "config.toml"
            cfg.write_text(toml)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("MS_", "OLLAMA_"))}
            env.update({"MS_CONFIG": str(cfg), "PYTHONPATH": str(REPO), **(extra_env or {})})
            code = (
                "import json; from meeting_summarizer.config import CONFIG as c; "
                "print(json.dumps({'root': str(c.storage_root), 'mode': c.indicator_mode, 'provider': c.llm_provider, "
                "'model': c.naming_model, 'notes': c.auto_notes, 'providers': c.llm_providers, 'tasks': c.llm_tasks, 'beam': c.whisper_beam_size}))"
            )
            # cwd = a folder without a .env beside the package is not possible (the repo .env
            # is found by package location), so the test asserts only keys it sets itself.
            return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    def test_file_sets_values(self):
        r = self._run(
            '[storage]\nroot = "/tmp/ms-test-root"\n[indicator]\nmodes = ["screen", "command"]\ncommand = "x {state}"\n'
            '[llm]\nprovider = "lm"\nmodel = "m1"\n[llm.providers.lm]\ntype = "openai"\nbase_url = "http://127.0.0.1:1234/v1"\n'
            '[llm.tasks.summary]\nprovider = "lm"\nmodel = "m2"\n[features]\nnotes = false\n[env]\nMS_WHISPER_BEAM = 3\n',
            {"MS_STORAGE_ROOT": "/tmp/ms-env-wins"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(r.stdout)
        self.assertEqual(got["root"], "/tmp/ms-env-wins")  # environment beats the file
        self.assertEqual(got["providers"], {"lm": {"type": "openai", "base_url": "http://127.0.0.1:1234/v1"}})
        self.assertEqual(got["tasks"], {"summary": {"provider": "lm", "model": "m2"}})

    def test_typos_are_errors(self):
        for toml, needle in (
            ('[storage]\nrooot = "/x"\n', "unknown key storage.rooot"),
            ('[storrage]\nroot = "/x"\n', "unknown section [storrage]"),
            ('[llm.tasks.sumary]\nmodel = "x"\n', "is not a task"),
            ('[llm.providers.p]\ntyp = "openai"\n', "unknown key(s): typ"),
        ):
            r = self._run(toml)
            self.assertNotEqual(r.returncode, 0, toml)
            self.assertIn(needle, r.stderr)

    def test_example_config_loads(self):
        r = self._run((EXAMPLES / "config.example.toml").read_text())
        self.assertEqual(r.returncode, 0, r.stderr)


class IndicatorTests(unittest.TestCase):
    def test_modes(self):
        base = Config()
        self.assertEqual(indicator_channels(replace(base, indicator_mode="led,openrgb")), {"led", "openrgb"})
        self.assertEqual(indicator_channels(replace(base, indicator_mode="both")), {"screen", "led"})
        self.assertEqual(indicator_channels(replace(base, indicator_mode="none")), set())
        self.assertEqual(indicator_channels(replace(base, indicator_mode="command", indicator_command="x {state}")), {"command"})
        with self.assertRaisesRegex(ValueError, "unknown recording indicator"):
            indicator_channels(replace(base, indicator_mode="screeen"))
        with self.assertRaisesRegex(ValueError, "needs MS_INDICATOR_COMMAND"):
            indicator_channels(replace(base, indicator_mode="command", indicator_command=""))


def _plain_config() -> Config:
    """Built-in reminder and details settings, whatever the user's own config.toml says."""
    return replace(
        Config(), reminder_after_minutes=0.0, reminder_repeat_minutes=0.0, reminder_types="screen",
        reminder_title="Still recording", reminder_message="{minutes} min recorded.", reminder_sound="",
        reminder_color="00FF00", reminder_flash_seconds=4.0, reminder_command="", details_icon=False,
    )


class ReminderTests(unittest.TestCase):
    def _hw(self, calls: list) -> "reminder.Hardware":
        return reminder.Hardware(
            light_color=lambda c: calls.append(("light", c)),
            light_restore=lambda: calls.append(("light_restore",)),
            led_set=lambda on: calls.append(("led", on)),
            led_restore=lambda: calls.append(("led_restore",)),
        )

    def test_off_by_default(self):
        self.assertEqual(reminder.reminder_types(_plain_config()), set())
        self.assertFalse(reminder.due(10_000, 0, 0, 0))

    def test_due_once_and_repeating(self):
        self.assertFalse(reminder.due(59 * 60, 0, 60, 0))
        self.assertTrue(reminder.due(60 * 60, 0, 60, 0))
        self.assertFalse(reminder.due(500 * 60, 1, 60, 0))  # repeat off: one reminder only
        self.assertFalse(reminder.due(74 * 60, 1, 60, 15))
        self.assertTrue(reminder.due(75 * 60, 1, 60, 15))
        self.assertFalse(reminder.due(89 * 60, 2, 60, 15))
        self.assertTrue(reminder.due(90 * 60, 2, 60, 15))

    def test_settings_that_cannot_work_are_errors(self):
        base = replace(_plain_config(), reminder_after_minutes=30)
        with mock.patch("shutil.which", return_value="/usr/bin/x"):
            self.assertEqual(reminder.reminder_types(replace(base, reminder_types="screen")), {"screen"})
            for cfg, needle in (
                (replace(base, reminder_types="scren"), "unknown reminder type"),
                (replace(base, reminder_types=""), "types is empty"),
                (replace(base, reminder_types="command", reminder_command=""), "needs \\[reminder\\] command"),
                (replace(base, reminder_types="sound", reminder_sound="/nonexistent/x.wav"), "does not exist"),
                (replace(base, reminder_types="openrgb", openrgb_path="/nonexistent/openrgb"), "OpenRGB not found"),
                (replace(base, reminder_repeat_minutes=-1), "cannot be negative"),
            ):
                with self.assertRaisesRegex(ValueError, needle):
                    reminder.reminder_types(cfg)
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            reminder.reminder_types(replace(_plain_config(), reminder_after_minutes=-5))

    def test_words_of_the_screen_reminder(self):
        cfg = replace(_plain_config(), reminder_after_minutes=1, reminder_title="Stop? {minutes} min", reminder_message='It\'s "on" {{air}}')
        self.assertEqual(reminder.text(cfg, 61), ("Stop? 61 min", 'It\'s "on" {air}'))
        self.assertEqual(reminder.text(replace(_plain_config(), reminder_title="Still recording", reminder_message="{minutes} min recorded."), 5),
                         ("Still recording", "5 min recorded."))
        with mock.patch("shutil.which", return_value="/usr/bin/x"):
            for bad, needle in (
                (replace(cfg, reminder_message="{mins} gone"), "only {minutes}"),
                (replace(cfg, reminder_message="open { brace"), "only {minutes}"),
                (replace(cfg, reminder_title="  "), "title is empty"),
            ):
                with self.assertRaisesRegex(ValueError, needle):
                    reminder.reminder_types(bad)
            with mock.patch.object(sys, "platform", "win32"):
                with self.assertRaisesRegex(ValueError, "at most 63 and 255"):
                    reminder.reminder_types(replace(cfg, reminder_title="x" * 64))
                self.assertEqual(reminder.reminder_types(replace(cfg, reminder_title="x" * 63)), {"screen"})
        calls: list = []
        with mock.patch.object(reminder, "notify", return_value=True) as shown:
            self.assertEqual(reminder.fire(cfg, {"screen"}, 7, self._hw(calls)), [])
        self.assertEqual(shown.call_args.args[:2], ("Stop? 7 min", 'It\'s "on" {air}'))

    def test_notification_command_keeps_quotes_on_every_system(self):
        from meeting_summarizer import notify as n

        title, body = 'Say "stop"', "it's 5 o'clock"
        with mock.patch.object(sys, "platform", "darwin"):
            cmd = n._command(title, body, False, None)
            self.assertEqual(cmd[:2], ["osascript", "-e"])
            self.assertIn('with title "Say \\"stop\\""', cmd[2])
        with mock.patch.object(sys, "platform", "win32"):
            cmd = n._command(title, body, False, None)
            self.assertEqual(cmd[0], "powershell")
            self.assertIn("'it''s 5 o''clock'", cmd[-1])
        with mock.patch.object(sys, "platform", "linux"), mock.patch("shutil.which", return_value="/usr/bin/notify-send"):
            self.assertEqual(n._command(title, body, False, ["--urgency=normal"]), ["notify-send", "--urgency=normal", "--", title, body])
            self.assertEqual(n._command("-x", "R&D <now>", False, [])[-2:], ["-x", "R&amp;D &lt;now&gt;"])

    def test_openrgb_color_must_be_hex(self):
        with tempfile.NamedTemporaryFile() as binary:
            cfg = replace(_plain_config(), reminder_after_minutes=1, reminder_types="openrgb", openrgb_path=binary.name)
            self.assertEqual(reminder.reminder_types(replace(cfg, reminder_color="00ff00")), {"openrgb"})
            with self.assertRaisesRegex(ValueError, "six hex digits"):
                reminder.reminder_types(replace(cfg, reminder_color="green"))

    def test_led_and_missing_tools_per_platform(self):
        cfg = replace(_plain_config(), reminder_after_minutes=1, reminder_types="led")
        with mock.patch.object(sys, "platform", "darwin"):
            with self.assertRaisesRegex(ValueError, "Linux only"):
                reminder.reminder_types(cfg)
        with mock.patch.object(sys, "platform", "linux"), mock.patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "needs notify-send"):
                reminder.reminder_types(replace(cfg, reminder_types="screen"))

    def test_sound_command_per_platform(self):
        with tempfile.TemporaryDirectory() as td:
            wav, oga = Path(td) / "a.wav", Path(td) / "a.oga"
            wav.write_bytes(b"x")
            oga.write_bytes(b"x")
            with mock.patch.object(sys, "platform", "darwin"):
                self.assertEqual(reminder.sound_command(replace(_plain_config(), reminder_sound=str(oga))), ["afplay", str(oga)])
            with mock.patch.object(sys, "platform", "win32"):
                cmd = reminder.sound_command(replace(_plain_config(), reminder_sound=str(wav)))
                self.assertEqual(cmd[0], "powershell")
                self.assertIn(str(wav), cmd[-1])
                with self.assertRaisesRegex(ValueError, "wav files only"):
                    reminder.sound_command(replace(_plain_config(), reminder_sound=str(oga)))
            with mock.patch.object(sys, "platform", "linux"):
                with mock.patch("shutil.which", side_effect=lambda n: "/usr/bin/pw-play" if n == "pw-play" else None):
                    self.assertEqual(reminder.sound_command(replace(_plain_config(), reminder_sound=str(oga))), ["/usr/bin/pw-play", str(oga)])
                with mock.patch("shutil.which", return_value=None):
                    with self.assertRaisesRegex(ValueError, "on PATH"):
                        reminder.sound_command(replace(_plain_config(), reminder_sound=str(oga)))

    def test_fire_runs_every_type_and_restores_the_light(self):
        calls: list = []
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "ran.txt"
            code = "import sys, os; open(sys.argv[1], 'w').write(sys.argv[2] + ' ' + os.environ['MS_MINUTES'])"
            cfg = replace(
                _plain_config(), reminder_flash_seconds=0.05,
                reminder_command=f"{shlex.quote(sys.executable)} -c {shlex.quote(code)} {shlex.quote(str(marker))} {{minutes}}",
            )
            with mock.patch.object(reminder, "notify", return_value=True) as shown, \
                    mock.patch.object(reminder, "_BLINK_SECONDS", 0.01):
                failed = reminder.fire(cfg, {"screen", "openrgb", "led", "command"}, 61, self._hw(calls))
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not (
                    marker.exists() and marker.read_text() and ("light_restore",) in calls and ("led_restore",) in calls
                ):
                    time.sleep(0.02)
            self.assertEqual(failed, [])
            self.assertIn("61 min", shown.call_args.args[1])
            self.assertEqual(marker.read_text(), "61 61")
        self.assertEqual(calls[0], ("light", "00FF00"))
        self.assertIn(("light_restore",), calls)
        self.assertIn(("led_restore",), calls)
        self.assertIn(("led", False), calls)

    def test_fire_reports_what_failed(self):
        cfg = replace(_plain_config(), reminder_sound="/nonexistent/x.wav", reminder_command="/nonexistent/binary")
        with mock.patch.object(reminder, "notify", return_value=False):
            failed = reminder.fire(cfg, {"screen", "sound", "command"}, 5, self._hw([]))
        self.assertEqual(sorted(failed), ["command", "screen", "sound"])

    def test_recorded_time_leaves_out_pauses(self):
        from meeting_summarizer.daemon import _Session

        s = _Session(_plain_config())
        with mock.patch("time.monotonic", return_value=100.0):
            self.assertEqual(s.recorded_seconds(), 0.0)
        s.recorded_before, s.recording_since = 40.0, 100.0
        with mock.patch("time.monotonic", return_value=130.0):
            self.assertEqual(s.recorded_seconds(), 70.0)
        s.recorded_before, s.recording_since = 70.0, None  # paused
        with mock.patch("time.monotonic", return_value=900.0):
            self.assertEqual(s.recorded_seconds(), 70.0)

    def test_settings_file_and_init(self):
        import tomllib

        from meeting_summarizer.config import _TOML_KEYS
        from meeting_summarizer.setup_tools import render_config

        self.assertEqual(
            set(_TOML_KEYS["reminder"]),
            {"after_minutes", "repeat_minutes", "types", "title", "message", "sound", "color", "flash_seconds", "command"},
        )
        data = tomllib.loads(render_config("cloud", "/m", "m", "openai", "pulse", None, 45))
        self.assertEqual(data["reminder"], {"after_minutes": 45, "types": ["screen"]})
        self.assertNotIn("reminder", tomllib.loads(render_config("local", "/m", "m", "openai", "pulse")))


class MeetingDetailsTests(unittest.TestCase):
    RULES = (
        "# Clients\n\n## acme\nAcme.\n\n- People: Jane Doe, John Roe\n\n"
        "## globex\nGlobex.\n\n- People: Maria Poe, Jane Doe\n\n## initech\nInitech.\n"
    )

    def test_people_are_part_of_the_client_rules(self):
        rules = clients.parse(self.RULES)
        self.assertEqual(rules.get("acme").people, ("Jane Doe", "John Roe"))
        self.assertEqual(rules.get("initech").people, ())
        self.assertIn("- People: Jane Doe, John Roe", clients.render(rules))
        self.assertEqual(clients.load(EXAMPLES / "clients.example.md").get("acme").people, ("Jane Doe", "John Roe"))

    def test_people_of_the_ticked_clients_come_first(self):
        from meeting_summarizer.details_window import people_in_order

        rules = clients.parse(self.RULES)
        self.assertEqual(people_in_order(rules, []), ["Jane Doe", "John Roe", "Maria Poe"])
        self.assertEqual(people_in_order(rules, ["globex"]), ["Maria Poe", "Jane Doe", "John Roe"])
        self.assertEqual(people_in_order(rules, ["globex"], ("Guest One",))[-1], "Guest One")
        self.assertEqual(people_in_order(rules, ["gone-client"]), ["Jane Doe", "John Roe", "Maria Poe"])

    def test_save_load_and_what_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            audio = Path(td) / "20260101-100000-abc123.flac"
            path = details.sidecar(audio)
            self.assertEqual(path.name, "20260101-100000-abc123.details.json")
            self.assertTrue(details.load(path).empty)  # nothing said
            said = details.build(["globex", "acme", "globex"], [" Jane  Doe ", "Žana Ćosić"], "  Renewal call.\n")
            self.assertEqual(said.clients, ("globex", "acme"))
            self.assertEqual(said.people, ("Jane Doe", "Žana Ćosić"))
            details.save(path, said)
            self.assertEqual(details.load(path), said)
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(details.DetailsError):
                details.load(path)
            for bad in (["../etc"], ["Acme Inc"], "acme"):
                with self.assertRaises(details.DetailsError):
                    details.build(bad, [], "")

    def test_details_file_follows_the_running_recording(self):
        with tempfile.TemporaryDirectory() as td:
            session = Path(td) / "session.json"
            self.assertIsNone(details.active_sidecar(session))
            session.write_text(json.dumps({"audio_path": f"{td}/work/rec1.flac"}), encoding="utf-8")
            self.assertEqual(details.active_sidecar(session), Path(td) / "work" / "rec1.details.json")
            session.write_text("{}", encoding="utf-8")
            with self.assertRaises(details.DetailsError):
                details.active_sidecar(session)

    def test_text_for_the_llm_and_for_the_folder(self):
        self.assertEqual(details.context_block(details.MeetingDetails()), "")
        said = details.build(["globex", "acme"], ["Jane Doe"], "Renewal\ncall")
        block = details.context_block(said)
        self.assertIn("- Client: globex, acme", block)
        self.assertIn("- People in the meeting: Jane Doe", block)
        self.assertIn("- Note about the meeting: Renewal call", block)
        md = details.markdown(said)
        self.assertIn("## Clients\n\n- globex\n- acme", md)
        self.assertIn("## Note\n\nRenewal\ncall", md)
        self.assertEqual(details.attendees_markdown(said), "# Attendees\n\n- Jane Doe\n")

    def test_title_and_notes_prompts_get_the_details(self):
        from meeting_summarizer import enrich

        said = details.build(["acme"], ["Jane Doe"], "Budget review")
        seen: dict = {}

        def fake_generate(cfg, task, payload, timeout=0):
            seen["prompt"] = payload["prompt"]
            return {"response": json.dumps({"title": "Budget review"})}

        with mock.patch.object(naming.llm, "generate", side_effect=fake_generate):
            naming.name_meeting("hello there", Config(), details.context_block(said))
        self.assertIn("- Client: acme", seen["prompt"])
        self.assertIn("hello there", seen["prompt"])

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "meta.json").write_text(json.dumps({"details": said.to_dict()}), encoding="utf-8")
            context = enrich._details_context(Path(td))
            self.assertIn("- People in the meeting: Jane Doe", context)
            self.assertEqual(enrich._details_context(Path(td) / "missing"), "")
            (Path(td) / "meta.json").write_text(json.dumps({"details": None}), encoding="utf-8")
            self.assertEqual(enrich._details_context(Path(td)), "")
        with mock.patch.object(enrich, "_call_overview", side_effect=lambda prompt, *a: seen.update(overview=prompt) or "ok"):
            self.assertEqual(enrich._overview_single_pass(context + "- [00:00] You: budget", 4096, "m", Config()), "ok")
        self.assertIn("- Note about the meeting: Budget review", seen["overview"])

    def _process(self, td: str, said) -> tuple[Path, mock.Mock]:
        """Run the processing pipeline with speech-to-text and the LLM replaced."""
        from meeting_summarizer import pipeline
        from meeting_summarizer.transcribe import Segment, TranscriptResult

        root = Path(td)
        audio = root / "work" / "rec1.flac"
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"audio")
        cfg = replace(
            Config(), storage_root=root / "meetings", state_dir=root / "state", voices_dir=root / "voices",
            auto_redact=False, auto_notes=False, auto_enrich=False, clients_learn=False,
            qwen_correct=False, qwen_translate=False, review_translation=False,
        )
        (root / "state").mkdir(exist_ok=True)
        result = TranscriptResult(
            segments=[Segment(0.0, 2.0, "we agreed on the budget")], primary_language="en",
            languages=["en"], duration=2.0, source_language="en",
        )
        detect = mock.Mock(return_value="globex")
        with mock.patch.object(pipeline, "transcribe", return_value=result), \
                mock.patch.object(pipeline, "diarize", return_value=None), \
                mock.patch.object(pipeline, "_unload_ollama"), \
                mock.patch.object(pipeline, "name_meeting", return_value=naming.MeetingTitle("Budget review", "budget-review")) as named, \
                mock.patch.object(pipeline, "detect_company", detect):
            target = pipeline.finalize(audio, [], cfg, dt.datetime(2026, 1, 5, 10, 0), said)
        self.title_context = named.call_args.args[2]
        return target, detect

    def test_processing_files_under_the_client_the_user_named(self):
        with tempfile.TemporaryDirectory() as td:
            said = details.build(["acme", "globex"], ["Jane Doe"], "Budget review")
            target, detect = self._process(td, said)
            detect.assert_not_called()  # the LLM is not asked to guess
            self.assertEqual(target.parent.name, "acme")
            self.assertTrue(target.name.endswith("__acme"))
            self.assertIn("- Client: acme, globex", self.title_context)
            self.assertEqual((target / "attendees.md").read_text(encoding="utf-8"), "# Attendees\n\n- Jane Doe\n")
            self.assertIn("## Note\n\nBudget review", (target / "details.md").read_text(encoding="utf-8"))
            meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["client_source"], "user")
            self.assertEqual(meta["details"], said.to_dict())
            self.assertEqual(details.from_meta(target), said)

    def test_processing_without_details_is_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            target, detect = self._process(td, None)
            detect.assert_called_once()
            self.assertEqual(target.parent.name, "globex")
            self.assertEqual(self.title_context, "")
            self.assertFalse((target / "details.md").exists())
            self.assertIn("Fill in manually", (target / "attendees.md").read_text(encoding="utf-8"))
            meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["client_source"], meta["details"]), ("detected", None))

    def test_window_saves_what_is_ticked(self):
        """Drives the real window without showing it: the window is withdrawn at
        creation and its event loop is replaced by the clicks below."""
        try:
            import tkinter as tk
            from tkinter import ttk

            tk.Tk().destroy()
        except Exception as exc:  # no tkinter, or no display on this machine
            self.skipTest(f"no display for the window: {exc}")
        from meeting_summarizer import details_window

        def widgets(w):
            for child in w.winfo_children():
                yield child
                yield from widgets(child)

        def tick(root, text_start):
            box = next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton) and str(w.cget("text")).startswith(text_start))
            box.invoke()

        seen: dict = {}

        def drive(root):
            tick(root, "globex")
            tick(root, "acme")
            seen["clients"] = [str(w.cget("text")) for w in widgets(root) if isinstance(w, ttk.Checkbutton)][:3]
            seen["people"] = [str(w.cget("text")) for w in widgets(root) if isinstance(w, ttk.Checkbutton)][3:]
            tick(root, "Jane Doe")
            entry = next(w for w in widgets(root) if isinstance(w, ttk.Entry))
            entry.insert(0, "  Guest   One ")
            next(w for w in widgets(root) if isinstance(w, ttk.Button) and w.cget("text") == "Add person").invoke()
            next(w for w in widgets(root) if isinstance(w, tk.Text)).insert("1.0", "Renewal call")
            next(w for w in widgets(root) if isinstance(w, ttk.Button) and w.cget("text") == "Save").invoke()

        original_init = tk.Tk.__init__

        def hidden_init(self, *a, **k):
            original_init(self, *a, **k)
            self.withdraw()

        with tempfile.TemporaryDirectory() as td:
            root_dir = Path(td)
            rules = root_dir / "clients.md"
            rules.write_text(self.RULES, encoding="utf-8")
            session = root_dir / "session.json"
            cfg = replace(Config(), clients_file=rules, session_file=session)
            self.assertEqual(details_window.run(cfg), 1)  # nothing is recording
            session.write_text(json.dumps({"audio_path": str(root_dir / "work" / "rec1.flac")}), encoding="utf-8")
            with mock.patch.object(tk.Tk, "__init__", hidden_init), mock.patch.object(tk.Tk, "mainloop", drive):
                self.assertEqual(details_window.run(cfg), 0)
            saved = details.load(root_dir / "work" / "rec1.details.json")
        self.assertEqual(seen["clients"], ["acme", "globex  ·  folder", "initech"])
        self.assertEqual(seen["people"], ["Maria Poe", "Jane Doe", "John Roe"])  # the first ticked client's people lead
        self.assertEqual(saved, details.build(["globex", "acme"], ["Jane Doe", "Guest One"], "Renewal call"))

    def test_process_refuses_a_bad_client_name(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
            r = subprocess.run(
                [sys.executable, "-m", "meeting_summarizer.cli", "process", audio.name, "--client", "Not A Slug"],
                capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)},
            )
        self.assertEqual(r.returncode, 1)
        self.assertIn("must be a client name from the rules file", r.stderr)

    def test_details_setting_and_icon_check(self):
        from meeting_summarizer import tray
        from meeting_summarizer.config import _TOML_KEYS

        self.assertEqual(_TOML_KEYS["details"], {"icon": "MS_DETAILS_ICON"})
        with mock.patch.object(sys, "platform", "darwin"), mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIn("tkinter", tray.problem())
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch("importlib.util.find_spec", side_effect=lambda n: None if n == "pystray" else object()):
            self.assertIn("pystray", tray.problem())
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(tray, "_linux_python", return_value=None), \
                mock.patch.dict(os.environ, {"DISPLAY": ":0"}):
            self.assertIn("AppIndicator", tray.problem())
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(tray, "_linux_python", return_value="/usr/bin/python3"), \
                mock.patch.dict(os.environ, {"DISPLAY": ":0"}):
            self.assertIsNone(tray.problem())
        self.assertEqual(tray.window_command()[1:], ["-m", "meeting_summarizer.cli", "details"])


if __name__ == "__main__":
    unittest.main()
