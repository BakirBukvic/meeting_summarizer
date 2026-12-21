from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """The config file is wrong. Raised at startup so a typo never runs silently."""


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from <repo>/.env into os.environ if present.

    Existing env vars win (so a shell override still works). Tiny parser, no
    dotenv dep — supports `KEY=value`, `KEY="quoted value"`, comments, blank lines.
    """
    here = Path(__file__).resolve().parent.parent  # project root
    env_file = here / ".env"
    if not env_file.exists():
        return
    try:
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if val and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def config_dir() -> Path:
    """Where config.toml and clients.md live. MS_CONFIG_DIR overrides the
    per-OS default (~/.config/meeting_summarizer on Linux)."""
    override = os.environ.get("MS_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path(_dirs().user_config_dir)


def _dirs():
    """Per-OS folders for config, data, state and cache. On Linux these are the
    XDG folders (~/.config, ~/.local/share, ~/.local/state, ~/.cache)."""
    import platformdirs

    return platformdirs.PlatformDirs("meeting_summarizer", appauthor=False)


def config_file() -> Path:
    override = os.environ.get("MS_CONFIG")
    return Path(override).expanduser() if override else config_dir() / "config.toml"


# config.toml key -> the setting it drives. Every setting keeps its MS_* environment
# variable; the file is the readable way to set the same thing.
_TOML_KEYS: dict[str, dict[str, str]] = {
    "storage": {
        "root": "MS_STORAGE_ROOT",
    },
    "hotkeys": {
        "toggle": "MS_HOTKEY",
        "pause": "MS_PAUSE_HOTKEY",
        "debounce_ms": "MS_HOTKEY_DEBOUNCE_MS",
    },
    "audio": {
        "codec": "MS_AUDIO_CODEC",
        "bitrate": "MS_AUDIO_BITRATE",
        "sample_rate": "MS_SAMPLE_RATE",
        "backend": "MS_AUDIO_BACKEND",
        "mic": "MS_AUDIO_MIC",
        "system": "MS_AUDIO_SYSTEM",
        "segment_seconds": "MS_SEGMENT_ROTATION_SECONDS",
        "min_seconds": "MS_MIN_RECORDING_SECONDS",
        "pause_timeout_seconds": "MS_PAUSE_TIMEOUT_SECONDS",
    },
    "transcription": {
        "backend": "MS_ASR_BACKEND",
        "service_url": "MS_STT_BASE_URL",
        "service_key_env": "MS_STT_API_KEY_ENV",
        "service_model": "MS_STT_MODEL",
        "model": "MS_WHISPER_MODEL",
        "device": "MS_WHISPER_DEVICE",
        "compute": "MS_WHISPER_COMPUTE",
        "language": "MS_WHISPER_LANG",
        "output_language": "MS_OUTPUT_LANG",
        "beam_size": "MS_WHISPER_BEAM",
        "vad": "MS_WHISPER_VAD",
        "vad_threshold": "MS_WHISPER_VAD_THRESHOLD",
        "hint": "MS_BILINGUAL_HINT",
        "mix_languages": "MS_MIX_LANGUAGES",
        "prompt": "MS_PROMPT",
    },
    "speakers": {
        "enabled": "MS_DIARIZE",
        "backend": "MS_DIARIZE_BACKEND",
        "device": "MS_DIARIZE_DEVICE",
        "count": "MS_NUM_SPEAKERS",
        "match_threshold": "MS_VOICE_MATCH",
    },
    "llm": {
        "provider": "MS_LLM_PROVIDER",
        "base_url": "MS_LLM_BASE_URL",
        "api_key": "MS_LLM_API_KEY",
        "model": "MS_NAMING_MODEL",
        "ollama_url": "OLLAMA_HOST",
    },
    "models": {
        "translate": "MS_TRANSLATE_MODEL",
        "summary": "MS_SUMMARY_MODEL",
        "enrich": "MS_ENRICH_MODEL",
        "conclusions": "MS_CONCLUSIONS_MODEL",
        "review": "MS_REVIEW_MODEL",
        "sweep": "MS_SWEEPER_MODEL",
        "ocr": "MS_OCR_MODEL",
    },
    "features": {
        "translate": "MS_QWEN_TRANSLATE",
        "correct": "MS_QWEN_CORRECT",
        "redact": "MS_AUTO_REDACT",
        "review": "MS_REVIEW_TRANSLATION",
        "notes": "MS_AUTO_NOTES",
        "enrich": "MS_AUTO_ENRICH",
        "conclusions": "MS_CONCLUSIONS_ENABLED",
    },
    "notes": {
        "owner": "MS_TASK_OWNER",
    },
    "clients": {
        "file": "MS_CLIENTS_FILE",
        "learn": "MS_CLIENTS_LEARN",
    },
    "screenshots": {
        "dirs": "MS_SCREENSHOT_DIRS",
    },
    "indicator": {
        "modes": "MS_INDICATOR_MODE",
        "led": "MS_INDICATOR_LED",
        "command": "MS_INDICATOR_COMMAND",
        "quiet_toast": "MS_TOAST_QUIET",
        "openrgb_path": "MS_OPENRGB_PATH",
        "openrgb_device": "MS_OPENRGB_DEVICE",
        "openrgb_zone": "MS_OPENRGB_ZONE",
        "openrgb_color": "MS_OPENRGB_COLOR",
        "openrgb_color_paused": "MS_OPENRGB_COLOR_PAUSED",
        "openrgb_idle_mode": "MS_OPENRGB_IDLE_MODE",
    },
    "details": {
        "icon": "MS_DETAILS_ICON",
    },
    "reminder": {
        "after_minutes": "MS_REMINDER_AFTER_MINUTES",
        "repeat_minutes": "MS_REMINDER_REPEAT_MINUTES",
        "types": "MS_REMINDER_TYPES",
        "title": "MS_REMINDER_TITLE",
        "message": "MS_REMINDER_MESSAGE",
        "sound": "MS_REMINDER_SOUND",
        "color": "MS_REMINDER_COLOR",
        "flash_seconds": "MS_REMINDER_FLASH_SECONDS",
        "command": "MS_REMINDER_COMMAND",
    },
}

_PROVIDER_KEYS = {"type", "base_url", "api_key", "api_key_env", "max_tokens_field", "reasoning_tokens"}
_TASK_KEYS = {"provider", "model"}

# Filled by _load_toml(); read by the Config defaults below.
_LLM_PROVIDERS: dict[str, dict[str, Any]] = {}
_LLM_TASKS: dict[str, dict[str, Any]] = {}


def _env_value(value: Any, where: str) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float, str)):
        return str(value)
    if isinstance(value, list) and all(isinstance(v, (str, int, float)) for v in value):
        sep = os.pathsep if where == "screenshots.dirs" else ","
        return sep.join(str(v) for v in value)
    raise ConfigError(f"{where}: unsupported value {value!r}")


def _load_toml(path: Path | None = None) -> None:
    """Apply config.toml. Environment variables and the repo .env win over it.

    Unknown sections and keys are errors: a misspelled setting that silently did
    nothing would leave the old behaviour in place without anyone noticing.
    """
    path = path or config_file()
    if not path.exists():
        if os.environ.get("MS_CONFIG"):
            raise ConfigError(f"MS_CONFIG points to {path}, which does not exist")
        return
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from exc

    from .llm_tasks import TASKS

    for section, table in data.items():
        if section == "mode":
            os.environ.setdefault("MS_MODE", _env_value(table, "mode"))
            continue
        if section == "env":
            # Escape hatch for the advanced MS_* settings that have no named key.
            for key, value in table.items():
                if not key.startswith(("MS_", "OLLAMA_", "HF_")):
                    raise ConfigError(f"{path}: [env] {key}: only MS_*, OLLAMA_* and HF_* variables belong here")
                os.environ.setdefault(key, _env_value(value, f"env.{key}"))
            continue
        if section not in _TOML_KEYS:
            raise ConfigError(f"{path}: unknown section [{section}] (known: {', '.join(sorted(_TOML_KEYS))}, env)")
        if not isinstance(table, dict):
            raise ConfigError(f"{path}: [{section}] must be a table")
        for key, value in table.items():
            where = f"{section}.{key}"
            if section == "llm" and key == "providers":
                for name, spec in value.items():
                    bad = set(spec) - _PROVIDER_KEYS
                    if bad:
                        raise ConfigError(f"{path}: [llm.providers.{name}] unknown key(s): {', '.join(sorted(bad))}")
                    _LLM_PROVIDERS[name] = dict(spec)
                continue
            if section == "llm" and key == "tasks":
                for name, spec in value.items():
                    if name not in TASKS:
                        raise ConfigError(f"{path}: [llm.tasks.{name}] is not a task (tasks: {', '.join(TASKS)})")
                    bad = set(spec) - _TASK_KEYS
                    if bad:
                        raise ConfigError(f"{path}: [llm.tasks.{name}] unknown key(s): {', '.join(sorted(bad))}")
                    _LLM_TASKS[name] = dict(spec)
                continue
            env_name = _TOML_KEYS[section].get(key)
            if env_name is None:
                raise ConfigError(
                    f"{path}: unknown key {where} (known in [{section}]: {', '.join(sorted(_TOML_KEYS[section]))})"
                )
            os.environ.setdefault(env_name, _env_value(value, where))


MODES = ("local", "cloud")

# What "cloud" means when nothing more specific is set: speech-to-text and the
# LLM run at a hosted service, speakers come from the recording's two channels,
# and no local model is loaded. Every one of these can still be set explicitly.
_CLOUD_DEFAULTS = {
    "MS_ASR_BACKEND": "openai",
    "MS_DIARIZE_BACKEND": "channel",
    "MS_LLM_PROVIDER": "openai",
}


def _apply_mode() -> None:
    mode = os.environ.get("MS_MODE", "local").strip().lower() or "local"
    if mode not in MODES:
        raise ConfigError(f"mode = {mode!r} is not valid; use \"local\" or \"cloud\"")
    os.environ["MS_MODE"] = mode
    if mode == "cloud":
        for key, value in _CLOUD_DEFAULTS.items():
            os.environ.setdefault(key, value)


_load_dotenv()
_load_toml()
_apply_mode()


def _env_path(key: str, default: Path) -> Path:
    val = os.environ.get(key)
    return Path(val).expanduser() if val else default


HOME = Path.home()


def _default_diarize_backend() -> str:
    """Nemotron (best quality) runs on Linux with an NVIDIA GPU; the ECAPA
    backend runs anywhere the local extra installs."""
    import sys

    return "nemotron" if sys.platform.startswith("linux") else "ecapa"


def _default_speech() -> tuple[str, str]:
    import sys

    return ("cpu", "int8") if sys.platform == "darwin" else ("cuda", "float16")


def _default_audio_backend() -> str:
    import sys

    return {"darwin": "avfoundation", "win32": "dshow"}.get(sys.platform, "pulse")


def _screenshot_dirs() -> tuple[Path, ...]:
    raw = os.environ.get("MS_SCREENSHOT_DIRS", "").strip()
    if raw:
        dirs = tuple(Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip())
        missing = [str(d) for d in dirs if not d.exists()]
        if missing:
            raise ConfigError(f"MS_SCREENSHOT_DIRS: folder(s) do not exist: {', '.join(missing)}")
        return dirs
    return tuple(
        d
        for d in (
            HOME / "Pictures/Screenshots",
            HOME / "OneDrive/Pictures/Screenshots",  # Windows with OneDrive backup on
            HOME / "Pictures",
            HOME / "Desktop",
            Path(os.environ.get("XDG_PICTURES_DIR", str(HOME / "Pictures"))),
        )
        if d.exists()
    )


@dataclass(frozen=True)
class Config:
    storage_root: Path = field(default_factory=lambda: _env_path("MS_STORAGE_ROOT", HOME / "Meetings"))
    state_dir: Path = field(default_factory=lambda: _env_path("MS_STATE_DIR", Path(_dirs().user_state_dir)))
    cache_dir: Path = field(default_factory=lambda: _env_path("MS_CACHE_DIR", Path(_dirs().user_cache_dir)))
    voices_dir: Path = field(default_factory=lambda: _env_path("MS_VOICES_DIR", Path(_dirs().user_data_dir) / "voices"))
    voice_match_threshold: float = field(default_factory=lambda: float(os.environ.get("MS_VOICE_MATCH", "0.35")))
    voice_clip_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_VOICE_CLIP_SECS", "12.0")))

    # Recording session lives here while active; moved on finalize.
    work_dir: Path = field(default_factory=lambda: _env_path("MS_WORK_DIR", Path(_dirs().user_cache_dir) / "active"))

    # Folders watched for new screenshots while recording. MS_SCREENSHOT_DIRS is an
    # os.pathsep-separated list that replaces the defaults.
    screenshot_dirs: tuple[Path, ...] = field(default_factory=lambda: _screenshot_dirs())

    # Hotkey: pynput format. Default Ctrl+Alt+R.
    hotkey: str = field(default_factory=lambda: os.environ.get("MS_HOTKEY", "<ctrl>+<alt>+r"))
    # Pause/resume hotkey. Default Ctrl+Alt+P. Only effective while a recording is active.
    pause_hotkey: str = field(default_factory=lambda: os.environ.get("MS_PAUSE_HOTKEY", "<ctrl>+<alt>+p"))

    # "local" = models run on this machine. "cloud" = hosted services (see _CLOUD_DEFAULTS).
    mode: str = field(default_factory=lambda: os.environ.get("MS_MODE", "local"))

    # Speech-to-text backend. "whisper" = the local faster-whisper model (needs the
    # `local` install extra). "openai" / "elevenlabs" = a hosted service; see
    # cloud_stt.py. MS_STT_* override the service's endpoint, key and model.
    asr_backend: str = field(default_factory=lambda: os.environ.get("MS_ASR_BACKEND", "whisper").strip().lower() or "whisper")
    stt_base_url: str = field(default_factory=lambda: os.environ.get("MS_STT_BASE_URL", "").strip())
    stt_api_key: str = field(default_factory=lambda: os.environ.get("MS_STT_API_KEY", "").strip())
    stt_api_key_env: str = field(default_factory=lambda: os.environ.get("MS_STT_API_KEY_ENV", "").strip())
    stt_model: str = field(default_factory=lambda: os.environ.get("MS_STT_MODEL", "").strip())

    # Whisper.
    whisper_model: str = field(default_factory=lambda: os.environ.get("MS_WHISPER_MODEL", "large-v3"))
    glossary_path: Path = field(default_factory=lambda: _env_path("MS_GLOSSARY", Path(_dirs().user_data_dir) / "glossary.json"))
    extra_prompt: str = field(default_factory=lambda: os.environ.get("MS_PROMPT", ""))
    # macOS has no CUDA, so the defaults there are the CPU ones.
    whisper_device: str = field(default_factory=lambda: os.environ.get("MS_WHISPER_DEVICE", "") or _default_speech()[0])
    whisper_compute: str = field(default_factory=lambda: os.environ.get("MS_WHISPER_COMPUTE", "") or _default_speech()[1])
    # Whisper VAD (silero) drops audio it scores as non-speech before decoding. On noisy
    # mic mixes it can drop real speech (2026-09-15 meeting: 15:10 of 16:52 removed).
    # Threshold = silero speech probability (faster-whisper default 0.5); lower keeps more.
    # MS_WHISPER_VAD=0 disables VAD entirely (more hallucination risk on long silence).
    whisper_vad: bool = field(default_factory=lambda: os.environ.get("MS_WHISPER_VAD", "1") != "0")
    whisper_vad_threshold: float = field(default_factory=lambda: float(os.environ.get("MS_WHISPER_VAD_THRESHOLD", "0.5")))
    # CUDA OOM retry for whisper. another GPU app may hold memory on the same card;
    # a transient VRAM spike must delay the meeting, not lose it. Retries = extra attempts.
    gpu_oom_retries: int = field(default_factory=lambda: int(os.environ.get("MS_GPU_OOM_RETRIES", "3")))
    gpu_oom_wait_s: float = field(default_factory=lambda: float(os.environ.get("MS_GPU_OOM_WAIT_S", "60")))
    # Force whisper to a specific language (ISO 639-1 code, e.g. "bs", "hr", "en").
    # Empty/"auto" = let whisper detect (default). Forcing skips low-confidence detection
    # flicker for known-source audio. Whisper still emits English tokens for English speech
    # in code-switched audio — language hint biases style, not vocabulary.
    whisper_language: str = field(default_factory=lambda: os.environ.get("MS_WHISPER_LANG", ""))
    # Beam size for whisper decoding. 5 = default. 8 = ~30% slower, marginally better
    # on noisy / accented / code-switched audio.
    whisper_beam_size: int = field(default_factory=lambda: int(os.environ.get("MS_WHISPER_BEAM", "5")))
    # condition_on_previous_text feeds prior segments back as context. faster-whisper
    # default is True. Whisper large-v3 has a known hallucination loop bug here:
    # the model echoes prior text into the current segment, especially on long files
    # with low-confidence regions. Default OFF.
    whisper_condition_on_prev: bool = field(default_factory=lambda: os.environ.get("MS_WHISPER_CONDITION_ON_PREV", "0") != "0")
    # A sentence given to the recognizer as context: names and jargon to expect, or
    # "this meeting mixes German and English". Empty by default. ([transcription] hint)
    bilingual_hint: str = field(default_factory=lambda: os.environ.get("MS_BILINGUAL_HINT", ""))
    # Languages your meetings switch between, e.g. "en,de". With two or more, a
    # meeting that mixes them is tagged like `_de-en_` in its folder name.
    mix_languages: tuple[str, ...] = field(default_factory=lambda: tuple(
        c.strip().lower() for c in os.environ.get("MS_MIX_LANGUAGES", "").split(",") if c.strip()
    ))
    # Output language. "en" = always produce English transcript.md (translates non-English audio
    # via Whisper task=translate). When source is non-English, the source-language transcript is
    # ALSO written as a secondary file (e.g. bosnian_transcription.md for bs/hr/sr sources).
    # "auto" = preserve source language only, single transcript.md (legacy behavior).
    # Whisper only translates to English; no other targets are supported.
    output_language: str = field(default_factory=lambda: os.environ.get("MS_OUTPUT_LANG", "en"))

    # Diarization (fully local, no token).
    enable_diarization: bool = field(default_factory=lambda: os.environ.get("MS_DIARIZE", "1") != "0")
    # Modes: "channel" (mic=You, monitor=Others, deterministic), "embeddings" (ECAPA clustering on mono),
    # "channel+embeddings" (channel split + ECAPA on monitor side to subdivide multiple remote speakers).
    diarize_mode: str = field(default_factory=lambda: os.environ.get("MS_DIARIZE_MODE", "channel+embeddings"))
    # Nemotron labels speakers on the monitor channel; ECAPA embeddings still
    # identify those speakers across meetings. ecapa remains an explicit
    # comparison backend and is never used on Nemotron failure.
    diarize_backend: str = field(default_factory=lambda: os.environ.get("MS_DIARIZE_BACKEND", "").lower() or _default_diarize_backend())
    nemotron_model: str = field(default_factory=lambda: os.environ.get("MS_NEMOTRON_MODEL", "nvidia/Nemotron-3-Diarization"))
    speaker_embedding_model: str = field(default_factory=lambda: os.environ.get("MS_SPK_MODEL", "speechbrain/spkrec-ecapa-voxceleb"))
    diarization_device: str = field(default_factory=lambda: os.environ.get("MS_DIARIZE_DEVICE", "cuda"))
    num_speakers: str = field(default_factory=lambda: os.environ.get("MS_NUM_SPEAKERS", "auto"))
    # Loudness threshold (RMS) below which a channel is considered silent in that segment.
    channel_silence_rms: float = field(default_factory=lambda: float(os.environ.get("MS_CH_SILENCE_RMS", "0.005")))

    # LLM provider for every text/vision task. "ollama" (default), "openai",
    # "openrouter", or a name defined under [llm.providers.<name>] in config.toml.
    # MS_LLM_BASE_URL / MS_LLM_API_KEY override the default provider's endpoint and
    # key. Per-task provider/model overrides live in [llm.tasks.<task>]. See llm.py.
    llm_provider: str = field(default_factory=lambda: os.environ.get("MS_LLM_PROVIDER", "ollama").strip() or "ollama")
    llm_base_url: str = field(default_factory=lambda: os.environ.get("MS_LLM_BASE_URL", "").strip())
    llm_api_key: str = field(default_factory=lambda: os.environ.get("MS_LLM_API_KEY", "").strip())
    llm_providers: dict = field(default_factory=lambda: {k: dict(v) for k, v in _LLM_PROVIDERS.items()})
    llm_tasks: dict = field(default_factory=lambda: {k: dict(v) for k, v in _LLM_TASKS.items()})

    # Client rules: who your clients are and how to recognize them. Read by naming.py
    # for filing meetings into client folders. Missing file = no known clients, the
    # LLM names the client from the meeting alone.
    clients_file: Path = field(default_factory=lambda: _env_path("MS_CLIENTS_FILE", config_dir() / "clients.md"))
    # After each meeting, ask the LLM for new people/terms/domains that identify the
    # detected client and queue them for review (`meeting-summarizer clients pending`).
    # Nothing is added to the rules until accepted.
    clients_learn: bool = field(default_factory=lambda: os.environ.get("MS_CLIENTS_LEARN", "0") != "0")

    # Ollama endpoint (used when a provider of type "ollama" has no base_url).
    ollama_url: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    naming_model: str = field(default_factory=lambda: os.environ.get("MS_NAMING_MODEL", "qwen3:8b"))
    # Screenshot OCR. Empty string -> tesseract (default, no GPU). Set to an Ollama
    # vision model name to OCR via VLM instead; tesseract still used as fallback if
    # the VLM call fails. Suggestions:
    #   gemma3:4b    (~3GB, fast, decent on clean UI text — needs pull)
    #   qwen2.5vl:7b (~6GB, strong OCR specialist — needs pull)
    #   gemma3:27b   (~17GB, already on-hand, best quality, slower)
    ocr_model: str = field(default_factory=lambda: os.environ.get("MS_OCR_MODEL", ""))
    # Translation model — used by translate.py for hr/bs/sr → en post-translation.
    # Defaults to naming_model. Override with a multilingual-strong model:
    #   eurollm:9b-instruct          (~5.5GB Q4 — explicit hr/bs/sr training, beats qwen3:8b on 5/5 verified cases)
    #   qwen3:30b-a3b-instruct-2507  (MoE, 256k ctx, ~19GB Q4)
    #   gemma3:27b                   (~17GB Q4, sliding-window attn)
    #   gpt-oss:20b                  (~13GB)
    translate_model: str = field(default_factory=lambda: os.environ.get("MS_TRANSLATE_MODEL", os.environ.get("MS_NAMING_MODEL", "qwen3:8b")))
    # Summary model — used for long-context summarization passes. Must fit weights
    # AND KV cache for full transcript (30k–80k tokens) on 24GB GPU. Recommended:
    #   gemma3:27b                   (SWA → small KV cache, best fit for long ctx)
    #   qwen3:30b-a3b-instruct-2507  (256k native, MoE, set OLLAMA_KV_CACHE_TYPE=q8_0)
    # Defaults to naming_model.
    summary_model: str = field(default_factory=lambda: os.environ.get("MS_SUMMARY_MODEL", os.environ.get("MS_NAMING_MODEL", "qwen3:8b")))
    # Person whose own task list should be separated into meeting_tasks.md.
    # "You" is the label of the microphone side in transcripts; set your own name
    # (the one your voice is registered under) to get "Tasks for <name>".
    task_owner: str = field(default_factory=lambda: os.environ.get("MS_TASK_OWNER", "You").strip() or "You")

    # Auto-redact: after the meeting folder is finalized, run the classifier and write
    # transcript.redacted.md + redaction_report.json. Original transcript.md is untouched.
    # Set MS_AUTO_REDACT=0 to disable.
    auto_redact: bool = field(default_factory=lambda: os.environ.get("MS_AUTO_REDACT", "1") != "0")

    # Auto-notes: after redaction writes transcript.redacted.md, make one overview
    # LLM call and split it into meeting_summary.md, meeting_tasks.md,
    # meeting_topics.md, and meeting_overview.md.
    auto_notes: bool = field(default_factory=lambda: os.environ.get("MS_AUTO_NOTES", "1") != "0")

    # Auto-enrich: optional expensive memory-search path. It semantic-chunks the
    # redacted transcript and asks the LLM to rewrite each chunk into standalone
    # bullets. Off by default; enable with MS_AUTO_ENRICH=1 when memory_sentences /
    # transcript.enriched.md are worth the extra LLM calls.
    auto_enrich: bool = field(default_factory=lambda: os.environ.get("MS_AUTO_ENRICH", "0") != "0")
    enrich_model: str = field(default_factory=lambda: os.environ.get("MS_ENRICH_MODEL", os.environ.get("MS_NAMING_MODEL", "qwen3:8b")))
    enrich_output_name: str = field(default_factory=lambda: os.environ.get("MS_ENRICH_OUTPUT", "transcript.enriched.md"))
    enrich_embedding_backend: str = field(default_factory=lambda: os.environ.get("MS_ENRICH_EMBED_BACKEND", "sentence-transformers"))
    enrich_embedding_model: str = field(default_factory=lambda: os.environ.get("MS_ENRICH_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    enrich_atom_chars: int = field(default_factory=lambda: int(os.environ.get("MS_ENRICH_ATOM_CHARS", "260")))
    enrich_min_chars: int = field(default_factory=lambda: int(os.environ.get("MS_ENRICH_MIN_CHARS", "900")))
    enrich_max_chars: int = field(default_factory=lambda: int(os.environ.get("MS_ENRICH_MAX_CHARS", "4200")))
    enrich_similarity_threshold: float = field(default_factory=lambda: float(os.environ.get("MS_ENRICH_SIM_THRESHOLD", "0.42")))
    # Number of preceding/following chunks fed as context into each enrichment
    # call. Past chunks help resolve back-references ("the project we discussed
    # earlier"). Next chunks help resolve forward-references where the subject
    # is named only later — e.g. "She was so right about her, but you never know
    # what Karisa will say about Jamie."
    enrich_past_chunks: int = field(default_factory=lambda: int(os.environ.get("MS_ENRICH_PAST_CHUNKS", "3")))
    enrich_next_chunks: int = field(default_factory=lambda: int(os.environ.get("MS_ENRICH_NEXT_CHUNKS", "2")))
    # Enable thinking mode on the enrich call. qwen3:8b in plain JSON mode is
    # too shallow for cross-bullet pronoun resolution. With thinking enabled it
    # gets real reasoning steps before emitting JSON. Costs 2-4× per-call
    # latency. Disable with MS_ENRICH_THINK=0 if your enrich_model doesn't
    # support thinking (e.g. eurollm).
    enrich_think: bool = field(default_factory=lambda: os.environ.get("MS_ENRICH_THINK", "1") != "0")
    # Two-pass enrichment. Pass 1 translates + resolves pronouns/references.
    # Pass 2 walks the result and adds domain anchors ("in the CRM", "in the
    # time tracker") to bullets that are ambiguous in isolation. Each pass
    # has a single, focused prompt — qwen3:8b can do one job well, two jobs
    # at once degrades both. Costs ~2× total enrich time. Disable with
    # MS_ENRICH_ANCHOR_PASS=0.
    enrich_anchor_pass: bool = field(default_factory=lambda: os.environ.get("MS_ENRICH_ANCHOR_PASS", "0") != "0")
    # Pre-pass overview: one LLM call reads the whole redacted transcript and
    # emits a "themes + topics + entities" markdown document. The result is
    # written as meeting_overview.md AND fed into every chunk-enrichment call as
    # global context. num_ctx for this call is auto-sized to fit the whole
    # transcript, capped at the model's safe-quality native context window.
    # Uses summary_model if set, else enrich_model. Set MS_ENRICH_OVERVIEW=0 to skip.
    enrich_overview: bool = field(default_factory=lambda: os.environ.get("MS_ENRICH_OVERVIEW", "1") != "0")

    # Optional deep notetaker pass: writes discussion_conclusions.md. This is a
    # second LLM pass after the overview, so it is off by default.
    conclusions_enabled: bool = field(default_factory=lambda: os.environ.get("MS_CONCLUSIONS_ENABLED", "0") != "0")
    conclusions_model: str = field(default_factory=lambda: os.environ.get("MS_CONCLUSIONS_MODEL", os.environ.get("MS_SUMMARY_MODEL", os.environ.get("MS_NAMING_MODEL", "qwen3:8b"))))
    conclusions_think: bool = field(default_factory=lambda: os.environ.get("MS_CONCLUSIONS_THINK", "1") != "0")

    # Conservative LLM review of transcript.redacted.md. Runs after auto-redact,
    # before auto-enrich. Rewrites ONLY clearly broken bullets (untranslated
    # chunks, gender flips, mistranslated proper nouns, broken syntax).
    # OFF BY DEFAULT — needs a model that can both reason about context AND
    # resist the urge to translate already-English text. qwen3:8b is too passive,
    # eurollm:9b-instruct is too eager (treats English as something to translate
    # and shifts ids). Recommended: qwen3:14b or gpt-oss:20b.
    # Enable: MS_REVIEW_TRANSLATION=1  Override model: MS_REVIEW_MODEL=qwen3:14b
    review_translation: bool = field(default_factory=lambda: os.environ.get("MS_REVIEW_TRANSLATION", "0") != "0")
    review_model: str = field(default_factory=lambda: os.environ.get("MS_REVIEW_MODEL", ""))

    # Replace whisper task=translate output with a qwen3 translation of the
    # source-language transcript. Whisper is mediocre at translating Slavic
    # langs (hr/bs/sr) — output reads as word-salad. qwen3:8b via ollama
    # produces natural English. Adds ~1-2 min per 30-min meeting.
    # Set MS_QWEN_TRANSLATE=0 to fall back to whisper-translate.
    qwen_translate: bool = field(default_factory=lambda: os.environ.get("MS_QWEN_TRANSLATE", "1") != "0")

    # LLM post-correction of source-language whisper output. Sends each segment +
    # neighbors to qwen3 with a domain prompt that fixes whisper's recurring errors
    # (invented words, phoneticized English, profanity hallucinations) BEFORE the
    # translate step. Adds ~3 min per 30-min meeting via batched ollama calls.
    # Set MS_QWEN_CORRECT=0 to disable.
    qwen_correct: bool = field(default_factory=lambda: os.environ.get("MS_QWEN_CORRECT", "1") != "0")

    # Sweeper: second-pass review of every `redact` decision the first redactor made.
    # First pass flags aggressively (cap effectively off); sweeper sees each flagged
    # bullet + neighbors + first-pass reason, and reverts false positives. Adds ~30s
    # per 5 flagged bullets via batched ollama calls.
    sweeper_enabled: bool = field(default_factory=lambda: os.environ.get("MS_SWEEPER_ENABLED", "1") != "0")
    # Defaults to naming_model (qwen3:8b — already loaded). Override to a thinking-
    # capable model when you have one pulled: qwen3:14b, qwen3:30b-a3b, gpt-oss:20b.
    sweeper_model: str = field(default_factory=lambda: os.environ.get("MS_SWEEPER_MODEL", ""))

    # How you are shown that a recording is running. Comma-separated, combinable:
    #   screen   = a red dot in a screen corner (works on any desktop; visible if
    #              you share your whole screen)
    #   led      = a keyboard LED (Linux; Caps Lock by default) — nothing on screen
    #   openrgb  = motherboard / case lighting through OpenRGB — nothing on screen
    #   command  = your own command, run on every change with {state} replaced by
    #              recording / paused / off (MS_INDICATOR_COMMAND)
    #   none     = no indicator
    indicator_mode: str = field(default_factory=lambda: os.environ.get("MS_INDICATOR_MODE", "screen").lower())
    indicator_command: str = field(default_factory=lambda: os.environ.get("MS_INDICATOR_COMMAND", ""))
    # Which LED to toggle when mode includes "led". Valid: "Scroll Lock", "Num Lock", "Caps Lock".
    indicator_led: str = field(default_factory=lambda: os.environ.get("MS_INDICATOR_LED", "Caps Lock"))
    # Suppress the icon-only desktop toast on start/stop (visible if you screen-share).
    toast_quiet: bool = field(default_factory=lambda: os.environ.get("MS_TOAST_QUIET", "0") == "1")
    # OpenRGB (motherboard / ARGB) settings.
    openrgb_path: str = field(default_factory=lambda: os.environ.get(
        "MS_OPENRGB_PATH",
        str(Path.home() / ".local/share/openrgb/squashfs-root/AppRun"),
    ))
    openrgb_device: int = field(default_factory=lambda: int(os.environ.get("MS_OPENRGB_DEVICE", "0")))
    openrgb_zone: int = field(default_factory=lambda: int(os.environ.get("MS_OPENRGB_ZONE", "0")))
    openrgb_color_recording: str = field(default_factory=lambda: os.environ.get("MS_OPENRGB_COLOR", "FF0000"))
    openrgb_color_paused: str = field(default_factory=lambda: os.environ.get("MS_OPENRGB_COLOR_PAUSED", "0066FF"))
    # Mode used to restore lighting when stopped: "off" turns it dark; or any OpenRGB
    # mode name like "Spectrum Cycle" / "Static" / "Rainbow" / "Breathing".
    # Empty / "off" → off. Otherwise we set Mode to that name (no color) so the user's
    # default cycling effect resumes.
    openrgb_idle_mode: str = field(default_factory=lambda: os.environ.get("MS_OPENRGB_IDLE_MODE", "off"))

    # Icon next to the clock while recording; it opens the meeting details window
    # (clients, people, note). Off by default: it needs tray support on the desktop.
    details_icon: bool = field(default_factory=lambda: os.environ.get("MS_DETAILS_ICON", "0") == "1")

    # Reminder that a recording is still running. after_minutes = 0 means no
    # reminder. Minutes count recorded time only; paused time is left out.
    # repeat_minutes = 0 means the reminder comes once. Types (comma-separated):
    # screen, sound, openrgb, led, command. See reminder.py.
    reminder_after_minutes: float = field(default_factory=lambda: float(os.environ.get("MS_REMINDER_AFTER_MINUTES", "0")))
    reminder_repeat_minutes: float = field(default_factory=lambda: float(os.environ.get("MS_REMINDER_REPEAT_MINUTES", "0")))
    reminder_types: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_TYPES", "screen").lower())
    # What the on-screen reminder says. {minutes} becomes the recorded minutes.
    reminder_title: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_TITLE", "Still recording"))
    reminder_message: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_MESSAGE", "{minutes} min recorded."))
    # Sound file for type "sound"; empty = a stock sound of the operating system.
    reminder_sound: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_SOUND", ""))
    # Colour and duration of the lighting flash for type "openrgb".
    reminder_color: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_COLOR", "00FF00"))
    reminder_flash_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_REMINDER_FLASH_SECONDS", "4")))
    # Command for type "command"; {minutes} becomes the recorded minutes.
    reminder_command: str = field(default_factory=lambda: os.environ.get("MS_REMINDER_COMMAND", ""))

    # Hotkey debounce + min-recording-duration filter. Prevents tiny garbage meetings
    # from spam-pressing Ctrl+Alt+R. Two presses within `hotkey_debounce_ms` are
    # collapsed into one (second press ignored). A recording shorter than
    # `min_recording_seconds` skips finalize entirely (segment files deleted, no
    # transcription / no folder). Set MS_HOTKEY_DEBOUNCE_MS=0 to disable debounce.
    hotkey_debounce_ms: int = field(default_factory=lambda: int(os.environ.get("MS_HOTKEY_DEBOUNCE_MS", "350")))
    min_recording_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_MIN_RECORDING_SECONDS", "2.0")))

    # Production hardening:
    # - Auto-stop a paused session after this many seconds. Forgotten pauses (user
    #   meant to resume but moved on) silently drop into "active" forever otherwise.
    pause_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_PAUSE_TIMEOUT_SECONDS", "1800")))  # 30 min
    # - Pre-flight disk space check (in GB) before starting a recording.
    min_free_disk_gb: float = field(default_factory=lambda: float(os.environ.get("MS_MIN_FREE_DISK_GB", "1.0")))
    # - ffmpeg liveness watchdog: poll the recording subprocess every N seconds and
    #   auto-stop+finalize if it died unexpectedly (mic unplugged, pulse glitch, etc).
    ffmpeg_watchdog_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_FFMPEG_WATCHDOG_SECONDS", "5")))
    # - Run finalize in a subprocess instead of the daemon thread. Each pipeline
    #   run gets fresh memory and is fully reclaimed on exit. Fixes the slow RAM
    #   bloat after multiple back-to-back meetings. Set MS_FINALIZE_SUBPROCESS=0 to
    #   keep the legacy in-process behavior.
    finalize_subprocess: bool = field(default_factory=lambda: os.environ.get("MS_FINALIZE_SUBPROCESS", "1") != "0")

    # Segment rotation: every N seconds, close the current ffmpeg and start a new
    # segment. Each closed segment is a fully-finalized audio file on disk. A crash
    # mid-segment loses at most this many seconds of audio; everything prior is safe.
    # Set to 0 to disable rotation (single-segment recording, all-or-nothing on crash).
    segment_rotation_seconds: float = field(default_factory=lambda: float(os.environ.get("MS_SEGMENT_ROTATION_SECONDS", "600")))

    # Where sound comes from. Backend "pulse" (Linux: default mic and default
    # output are found automatically), "avfoundation" (macOS) or "dshow" (Windows);
    # the default follows the operating system. On macOS and Windows name the
    # devices: MS_AUDIO_MIC and MS_AUDIO_SYSTEM (a loopback device that carries the
    # computer's sound; "none" records the microphone only). List device names
    # with `meeting-summarizer devices`.
    audio_backend: str = field(default_factory=lambda: os.environ.get("MS_AUDIO_BACKEND", "").strip().lower() or _default_audio_backend())
    audio_mic: str = field(default_factory=lambda: os.environ.get("MS_AUDIO_MIC", "").strip())
    audio_system: str = field(default_factory=lambda: os.environ.get("MS_AUDIO_SYSTEM", "").strip())

    # Audio. Default codec is FLAC (lossless, ~30 MB per 30-min stereo meeting). FLAC
    # captures the pulse source at native sample rate without lossy resample, which
    # measurably reduces whisper hallucinations on accented / fast speech.
    # Set MS_AUDIO_CODEC=mp3 to fall back to compressed mp3 (smaller files, slight
    # quality hit). MS_AUDIO_CODEC=opus gives better speech compression than mp3 at
    # similar size — but flac is preferred when disk isn't a concern.
    audio_codec: str = field(default_factory=lambda: os.environ.get("MS_AUDIO_CODEC", "flac").lower())
    audio_bitrate: str = field(default_factory=lambda: os.environ.get("MS_AUDIO_BITRATE", "128k"))
    # FLAC captures at native pulse rate (typically 48 kHz). mp3 at 16 kHz is the
    # historical default — whisper-native, no resample. Override via MS_SAMPLE_RATE.
    sample_rate: int = field(default_factory=lambda: int(os.environ.get(
        "MS_SAMPLE_RATE",
        "48000" if os.environ.get("MS_AUDIO_CODEC", "flac").lower() == "flac" else "16000",
    )))

    pid_file: Path = field(default_factory=lambda: _env_path("MS_PID_FILE", Path(_dirs().user_state_dir) / "daemon.pid"))
    record_pid_file: Path = field(default_factory=lambda: _env_path("MS_REC_PID_FILE", Path(_dirs().user_state_dir) / "recorder.pid"))
    session_file: Path = field(default_factory=lambda: _env_path("MS_SESSION_FILE", Path(_dirs().user_state_dir) / "session.json"))
    log_file: Path = field(default_factory=lambda: _env_path("MS_LOG_FILE", Path(_dirs().user_state_dir) / "daemon.log"))

    def ensure_dirs(self) -> None:
        for p in (self.storage_root, self.state_dir, self.cache_dir, self.work_dir, self.voices_dir, self.voices_dir / "samples"):
            p.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
