from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from meeting_summarizer import client_learning, clients, llm, naming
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


if __name__ == "__main__":
    unittest.main()
