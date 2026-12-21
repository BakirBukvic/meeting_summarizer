"""First-time setup (`init`), self-check (`doctor`) and start-at-login (`autostart`)."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

from .config import Config, config_file

# ---------------------------------------------------------------- init


def _ask(question: str, default: str, choices: tuple[str, ...] | None = None) -> str:
    if not sys.stdin.isatty():
        return default
    while True:
        suffix = f" [{default}]" if default else ""
        answer = input(f"{question}{suffix}: ").strip() or default
        if choices and answer not in choices:
            print(f"  choose one of: {', '.join(choices)}")
            continue
        if answer:
            return answer


def _toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_config(mode: str, meetings: str, llm_model: str, speech: str, audio_backend: str, rec=None,
                  remind_after: float = 0) -> str:
    """config.toml text. `rec` (a recommend.Recommendation) fills in the local
    models that fit this machine; without it the built-in defaults apply.
    `remind_after` above 0 adds an on-screen reminder after that many minutes."""
    body = _render_models(mode, meetings, llm_model, speech, audio_backend, rec)
    if remind_after > 0:
        body += "\n" + "\n".join([
            "[reminder]",
            f"after_minutes = {remind_after:g}       # reminds you that a recording is still running",
            'types = ["screen"]        # also: "sound", "openrgb", "led", "command"',
            "",
        ])
    return body


def _render_models(mode: str, meetings: str, llm_model: str, speech: str, audio_backend: str, rec=None) -> str:
    lines = [
        "# meeting-summarizer settings. Every key is optional; see config.example.toml",
        "# (printed by `meeting-summarizer config`) for everything that can be set.",
        "",
        f"mode = {_toml_str(mode)}",
        "",
        "[storage]",
        f"root = {_toml_str(meetings)}",
        "",
    ]
    if audio_backend != "pulse":
        lines += [
            "[audio]",
            "# Names from `meeting-summarizer devices`. system = the device that carries the",
            '# computer\'s sound; "none" records the microphone only.',
            'mic = ""' if audio_backend == "dshow" else 'mic = "default"',
            'system = ""',
            "",
        ]
    if mode == "cloud":
        lines += [
            "[transcription]",
            f"backend = {_toml_str(speech)}",
            "",
            "[llm]",
            'provider = "openai"',
            f"model = {_toml_str(llm_model)}",
            "",
        ]
        return "\n".join(lines)
    if rec is not None and rec.local_possible:
        lines += [
            "# Models chosen for this machine by `meeting-summarizer recommend`.",
            "[transcription]",
            f"model = {_toml_str(rec.speech_model)}",
            f"device = {_toml_str(rec.speech_device)}",
            f"compute = {_toml_str(rec.speech_compute)}",
            "",
            "[speakers]",
            f"backend = {_toml_str(rec.speakers_backend)}",
            f"device = {_toml_str(rec.speakers_device)}",
            "",
        ]
    lines += [
        "[llm]",
        'provider = "ollama"',
        f"model = {_toml_str(llm_model)}",
        "",
    ]
    if rec is not None and rec.summary_model and llm_model == rec.llm_model:
        lines += [
            "[models]",
            f"summary = {_toml_str(rec.summary_model)}       # larger model for the meeting summary",
            "",
        ]
    return "\n".join(lines)


def run_init(args: argparse.Namespace) -> int:
    from . import clients, recommend
    from .config import _default_audio_backend, config_dir

    path = config_file()
    if path.exists() and not args.force:
        print(f"{path} already exists. Edit it, or run again with --force to replace it.", file=sys.stderr)
        return 1

    hw = recommend.detect()
    rec = recommend.recommend(hw)
    print(recommend.describe(hw, rec))
    print()

    mode = args.mode or _ask("Run models on this computer (local) or at a hosted service (cloud)", rec.mode, ("local", "cloud"))
    meetings = args.meetings or _ask("Folder for finished meetings", str(Path.home() / "Meetings"))
    speech = "openai"
    if mode == "cloud":
        speech = args.speech or _ask("Speech-to-text service", "openai", ("openai", "elevenlabs"))
        llm_model = args.llm_model or _ask("LLM model name at OpenAI (used for titles, translation, notes)", "")
        if not llm_model:
            print("cloud mode needs an LLM model name: pass --llm-model NAME", file=sys.stderr)
            return 1
    else:
        if rec.local_blocker:
            print(f"Local mode cannot be installed on this machine: {rec.local_blocker}.\nUse --mode cloud.", file=sys.stderr)
            return 1
        if not rec.local_possible and not args.llm_model:
            print(
                "No local LLM fits this machine's GPU memory, so local mode would be very slow.\n"
                "Use --mode cloud, or pass --llm-model NAME to choose an Ollama model yourself.",
                file=sys.stderr,
            )
            return 1
        llm_model = args.llm_model or _ask("Ollama model for titles, translation and notes", rec.llm_model)

    remind_after = args.remind_after
    if remind_after is None:
        answer = _ask("Remind you after how many minutes of recording (0 = never)", "0")
        try:
            remind_after = float(answer)
        except ValueError:
            print(f"{answer!r} is not a number of minutes", file=sys.stderr)
            return 1
    if remind_after < 0:
        print("--remind-after cannot be negative", file=sys.stderr)
        return 1

    audio_backend = _default_audio_backend()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_suffix(".toml.bak")
        shutil.copy2(path, backup)
        print(f"kept the previous settings as {backup}")
    path.write_text(render_config(mode, str(Path(meetings).expanduser()), llm_model, speech, audio_backend, rec, remind_after), encoding="utf-8")
    print(f"wrote {path}")

    rules = config_dir() / "clients.md"
    if not rules.exists():
        example = Path(__file__).resolve().parent / "examples" / "clients.example.md"
        rules.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        clients.load(rules)
        print(f"wrote {rules} - describe your clients there so meetings are filed per client")

    print("\nNext:")
    step = 1
    if mode == "cloud":
        keys = ["OPENAI_API_KEY"] + (["ELEVENLABS_API_KEY"] if speech == "elevenlabs" else [])
        print(f"  {step}. set the environment variable{'s' if len(keys) > 1 else ''} {' and '.join(keys)}")
    else:
        pulls = [llm_model] + ([rec.summary_model] if rec.summary_model and llm_model == rec.llm_model else [])
        print(f"  {step}. install Ollama (https://ollama.com), then: " + "  &&  ".join(f"ollama pull {m}" for m in pulls))
    step += 1
    if audio_backend != "pulse":
        print(f"  {step}. run `meeting-summarizer devices` and fill in [audio] mic / system")
    print("  then `meeting-summarizer doctor`, and `meeting-summarizer daemon` to start.")
    return 0


def run_recommend() -> int:
    from . import recommend

    hw = recommend.detect()
    print(recommend.describe(hw, recommend.recommend(hw)))
    return 0


# ---------------------------------------------------------------- doctor


class _Report:
    def __init__(self) -> None:
        self.failed = 0

    def ok(self, what: str, detail: str = "") -> None:
        print(f"  ok    {what}{': ' + detail if detail else ''}")

    def fail(self, what: str, fix: str) -> None:
        self.failed += 1
        print(f"  FAIL  {what}: {fix}")

    def note(self, what: str, detail: str) -> None:
        print(f"  note  {what}: {detail}")


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _check_ollama(r: _Report, base_url: str, models: set[str]) -> None:
    try:
        tags = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=5.0)
        tags.raise_for_status()
    except httpx.HTTPError as exc:
        r.fail(f"Ollama at {base_url}", f"not reachable ({exc.__class__.__name__}); start Ollama")
        return
    have = {m.get("name", "") for m in tags.json().get("models", [])}
    have |= {n.removesuffix(":latest") for n in have}
    for model in sorted(models):
        if model in have:
            r.ok(f"Ollama model {model}")
        else:
            r.fail(f"Ollama model {model}", f"not pulled; run `ollama pull {model}`")


def run_doctor(cfg: Config) -> int:
    from . import llm
    from .audio import AudioError, recording_inputs
    from .llm_tasks import TASKS

    r = _Report()
    path = config_file()
    print(f"mode: {cfg.mode}    settings: {path}{'' if path.exists() else ' (not created; run `meeting-summarizer init`)'}")

    print("Recording")
    if shutil.which("ffmpeg"):
        r.ok("ffmpeg")
    else:
        r.fail("ffmpeg", "not on PATH; install ffmpeg")
    try:
        _, mic, system = recording_inputs(cfg.audio_backend, cfg.audio_mic, cfg.audio_system)
        r.ok(f"audio ({cfg.audio_backend})", f"mic={mic}  system={system or 'none (microphone only)'}")
    except AudioError as exc:
        r.fail(f"audio ({cfg.audio_backend})", str(exc))
    if _has("pynput"):
        r.ok("hotkeys", f"{cfg.hotkey} start/stop, {cfg.pause_hotkey} pause")
    else:
        r.fail("hotkeys", "package pynput is missing; reinstall meeting-summarizer")
    if sys.platform.startswith("linux") and os.environ.get("XDG_SESSION_TYPE") == "wayland":
        r.note("hotkeys", "on Wayland, global hotkeys only reach the daemon from X11 apps; `meeting-summarizer toggle` bound to a system shortcut always works")
    if sys.platform == "darwin":
        r.note("hotkeys", "macOS asks for Input Monitoring and Microphone permission for the terminal or app that runs the daemon")
    try:
        cfg.storage_root.mkdir(parents=True, exist_ok=True)
        probe = cfg.storage_root / ".write-test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        r.ok("meetings folder", str(cfg.storage_root))
    except OSError as exc:
        r.fail("meetings folder", f"{cfg.storage_root} is not writable ({exc})")

    print("Speech to text")
    if cfg.asr_backend == "whisper":
        if not _has("faster_whisper"):
            r.fail("local Whisper", 'packages missing; install with the "local" extra, or set mode = "cloud"')
        else:
            r.ok("local Whisper", f"{cfg.whisper_model} on {cfg.whisper_device}")
            if cfg.whisper_device == "cuda":
                import ctranslate2

                if ctranslate2.get_cuda_device_count() < 1:
                    r.fail("GPU", 'no CUDA GPU found; set [transcription] device = "cpu" and compute = "int8"')
                else:
                    r.ok("GPU", "CUDA available")
    elif cfg.asr_backend in ("openai", "elevenlabs"):
        from .cloud_stt import CloudSTTError, settings

        try:
            s = settings(cfg)
            r.ok("hosted speech-to-text", f"{s['backend']} {s['model']} at {s['base_url']} (key present; not called)")
        except CloudSTTError as exc:
            r.fail("hosted speech-to-text", str(exc))
    else:
        r.fail("speech backend", f"{cfg.asr_backend!r} is unknown; use whisper, openai or elevenlabs")

    print("Speakers")
    if not cfg.enable_diarization:
        r.note("speakers", "disabled")
    elif cfg.diarize_backend == "channel":
        r.ok("speakers", 'by channel: microphone = "You", computer sound = "Others" (no voice recognition)')
    elif cfg.diarize_backend == "nemotron":
        r.ok("speakers", "nemotron") if _has("nemo") else r.fail("speakers", 'nemo-toolkit missing; install the "local" extra or set [speakers] backend = "channel"')
    elif cfg.diarize_backend == "ecapa":
        r.ok("speakers", "ecapa") if _has("speechbrain") else r.fail("speakers", 'speechbrain missing; install the "local" extra or set [speakers] backend = "channel"')
    else:
        r.fail("speakers", f"backend {cfg.diarize_backend!r} is unknown; use nemotron, ecapa or channel")

    print("LLM")
    defaults = {
        "naming": cfg.naming_model, "clients": cfg.naming_model, "ocr": cfg.ocr_model,
        "translate": cfg.translate_model, "correct": cfg.naming_model, "redact": cfg.naming_model,
        "sweep": cfg.sweeper_model or cfg.naming_model,
        "review": cfg.review_model or cfg.translate_model or cfg.naming_model,
        "summary": cfg.summary_model or cfg.enrich_model, "enrich": cfg.enrich_model,
        "conclusions": cfg.conclusions_model or cfg.summary_model or cfg.enrich_model,
    }
    in_use = {
        "naming": True, "clients": True, "ocr": bool(cfg.ocr_model) or "ocr" in cfg.llm_tasks,
        "translate": cfg.qwen_translate, "correct": cfg.qwen_correct, "redact": cfg.auto_redact,
        "sweep": cfg.auto_redact, "review": cfg.auto_redact, "summary": cfg.auto_notes,
        "enrich": cfg.auto_enrich, "conclusions": cfg.conclusions_enabled,
    }
    ollama: dict[str, set[str]] = {}
    hosted: set[tuple[str, str]] = set()
    problems: dict[str, list[str]] = {}
    for task in TASKS:
        if not in_use[task]:
            continue
        try:
            provider, model = llm.resolve(cfg, task, defaults[task])
        except ValueError as exc:
            problems.setdefault(str(exc), []).append(task)
            continue
        if provider.kind == "ollama":
            ollama.setdefault(provider.base_url, set()).add(model)
        else:
            hosted.add((provider.name, model))
    for message, tasks in problems.items():
        r.fail(f"tasks {', '.join(tasks)}" if len(tasks) > 1 else f"task {tasks[0]}", message)
    for base_url, models in ollama.items():
        _check_ollama(r, base_url, models)
    for name, model in sorted(hosted):
        r.ok(f"{name} model {model}", "key present; not called")

    print("Reminder")
    if cfg.reminder_after_minutes <= 0:
        r.note("reminder", "off; set [reminder] after_minutes to be told that a recording is still running")
    else:
        from . import reminder

        types, problems = reminder.check(cfg)
        for problem in problems:
            r.fail("reminder", problem)
        if not problems:
            repeat = f", then every {cfg.reminder_repeat_minutes:g} min" if cfg.reminder_repeat_minutes > 0 else ", once"
            r.ok("reminder", f"after {cfg.reminder_after_minutes:g} recorded min{repeat}; types: {', '.join(sorted(types))}")
        if "sound" in types:
            r.note("reminder", "the sound is also captured in the recording, as computer sound")

    print("Meeting details")
    if cfg.details_icon:
        from . import tray

        reason = tray.problem()
        if reason:
            r.fail("details icon", reason)
        else:
            r.ok("details icon", "shown next to the clock while recording")
    else:
        r.note("details icon", "off; set [details] icon = true to pick clients, people and a note while recording")

    print("Screenshots")
    if shutil.which("tesseract"):
        r.ok("tesseract (reads text from screenshots)")
    else:
        r.note("tesseract", "not installed; text in screenshots is read only if a vision model is set in [models] ocr")

    print(f"\n{r.failed} problem{'s' if r.failed != 1 else ''} found." if r.failed else "\nEverything this setup needs is in place.")
    return 1 if r.failed else 0


# ---------------------------------------------------------------- autostart


def _daemon_command() -> list[str]:
    return [sys.executable, "-m", "meeting_summarizer.cli", "daemon"]


def _autostart_target() -> tuple[Path, str]:
    cmd = _daemon_command()
    if sys.platform == "darwin":
        path = Path.home() / "Library/LaunchAgents/com.meeting-summarizer.daemon.plist"
        args = "\n".join(f"        <string>{a}</string>" for a in cmd)
        body = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>com.meeting-summarizer.daemon</string>
    <key>ProgramArguments</key>
    <array>
{args}
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
</dict>
</plist>
"""
        return path, body
    if sys.platform == "win32":
        startup = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup"
        pythonw = Path(sys.executable).with_name("pythonw.exe")
        exe = pythonw if pythonw.exists() else Path(sys.executable)
        return startup / "meeting-summarizer.cmd", f'@echo off\r\nstart "" "{exe}" -m meeting_summarizer.cli daemon\r\n'
    path = Path.home() / ".config/systemd/user/meeting-summarizer.service"
    body = f"""[Unit]
Description=Meeting Summarizer daemon (hotkey recorder + transcriber)
After=graphical-session.target sound.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart={' '.join(cmd)}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical-session.target
"""
    return path, body


def run_autostart(args: argparse.Namespace) -> int:
    path, body = _autostart_target()
    if args.action == "show":
        print(f"# {path}{'' if path.exists() else '  (not installed)'}\n{body}")
        return 0
    if args.action == "install":
        if path.exists():
            print(f"{path} already exists and was left untouched. Remove it first with `meeting-summarizer autostart remove`.", file=sys.stderr)
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        print(f"wrote {path}")
        if sys.platform == "darwin":
            subprocess.run(["launchctl", "load", "-w", str(path)], check=True)
        elif sys.platform.startswith("linux"):
            subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "--user", "enable", "--now", path.name], check=True)
        else:
            print("The daemon starts at your next login. Start it now with `meeting-summarizer daemon`.")
        return 0
    if not path.exists():
        print(f"not installed ({path} does not exist)")
        return 1
    if sys.platform == "darwin":
        subprocess.run(["launchctl", "unload", "-w", str(path)], check=False)
    elif sys.platform.startswith("linux"):
        subprocess.run(["systemctl", "--user", "disable", "--now", path.name], check=False)
    path.unlink()
    print(f"removed {path}")
    return 0
