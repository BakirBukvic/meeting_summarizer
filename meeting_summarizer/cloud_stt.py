"""Speech-to-text through a hosted service instead of the local Whisper model.

Two request styles:

- "openai": `POST <base_url>/audio/transcriptions` with `response_format=verbose_json`.
  OpenAI, Groq and self-hosted Whisper servers speak it.
- "elevenlabs": `POST <base_url>/speech-to-text` (Scribe).

The recording is converted to small mono MP3 before upload. The service returns
text with timestamps; speaker labels then come from the recording's channels
(see diarize_channel.py). A failed request raises: there is no silent switch to
another service or to the local model.
"""
from __future__ import annotations

import copy
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from .config import Config
from .transcribe import Segment, TranscriptResult, Word, _detect_mixed_languages, _post_process

log = logging.getLogger(__name__)

BACKENDS = ("openai", "elevenlabs")

_DEFAULTS = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "model": "whisper-1"},
    "elevenlabs": {"base_url": "https://api.elevenlabs.io/v1", "key_env": "ELEVENLABS_API_KEY", "model": "scribe_v2"},
}

# 32 kbit/s mono MP3 is 14.4 MB per hour. OpenAI-style endpoints cap uploads at
# 25 MB, so longer recordings go up in 50-minute pieces.
_UPLOAD_BITRATE = "32k"
_OPENAI_CHUNK_SECONDS = 3000

_LANG_NAMES = {
    "english": "en", "german": "de", "french": "fr", "spanish": "es", "italian": "it", "portuguese": "pt",
    "dutch": "nl", "polish": "pl", "czech": "cs", "slovak": "sk", "slovenian": "sl", "bosnian": "bs",
    "croatian": "hr", "serbian": "sr", "macedonian": "mk", "bulgarian": "bg", "romanian": "ro",
    "hungarian": "hu", "greek": "el", "turkish": "tr", "russian": "ru", "ukrainian": "uk", "swedish": "sv",
    "norwegian": "no", "danish": "da", "finnish": "fi", "arabic": "ar", "hebrew": "he", "hindi": "hi",
    "chinese": "zh", "japanese": "ja", "korean": "ko", "indonesian": "id", "vietnamese": "vi", "thai": "th",
}
_ISO3 = {
    "eng": "en", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr", "spa": "es", "ita": "it", "por": "pt",
    "nld": "nl", "dut": "nl", "pol": "pl", "ces": "cs", "cze": "cs", "slk": "sk", "slv": "sl", "bos": "bs",
    "hrv": "hr", "srp": "sr", "mkd": "mk", "bul": "bg", "ron": "ro", "rum": "ro", "hun": "hu", "ell": "el",
    "tur": "tr", "rus": "ru", "ukr": "uk", "swe": "sv", "nor": "no", "dan": "da", "fin": "fi", "ara": "ar",
    "heb": "he", "hin": "hi", "zho": "zh", "chi": "zh", "jpn": "ja", "kor": "ko", "ind": "id", "vie": "vi", "tha": "th",
}


class CloudSTTError(RuntimeError):
    pass


def _language_code(raw: str | None) -> str:
    value = (raw or "").strip().lower()
    if not value:
        return "und"
    if value in _LANG_NAMES:
        return _LANG_NAMES[value]
    if value in _ISO3:
        return _ISO3[value]
    if len(value) == 2 and value.isalpha():
        return value
    log.warning("speech service reported language %r, which has no known 2-letter code", raw)
    return "und"


def settings(cfg: Config) -> dict[str, str]:
    """Endpoint, key and model for the configured service. Raises when incomplete."""
    backend = cfg.asr_backend
    if backend not in BACKENDS:
        raise CloudSTTError(f"speech backend {backend!r} is not a hosted service (choose from {', '.join(BACKENDS)})")
    d = _DEFAULTS[backend]
    base_url = (cfg.stt_base_url or d["base_url"]).rstrip("/")
    key_env = cfg.stt_api_key_env or d["key_env"]
    api_key = cfg.stt_api_key or os.environ.get(key_env, "").strip()
    host = httpx.URL(base_url).host
    if not api_key and host not in ("127.0.0.1", "localhost", "::1"):
        raise CloudSTTError(f"speech service {backend!r} needs an API key: environment variable {key_env} is empty")
    return {"backend": backend, "base_url": base_url, "api_key": api_key, "model": cfg.stt_model or d["model"]}


def _prepare_uploads(audio_path: Path, work: Path, chunk_seconds: int | None) -> list[Path]:
    if shutil.which("ffmpeg") is None:
        raise CloudSTTError("ffmpeg not found on PATH; it is needed to prepare the upload")
    base = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-i", str(audio_path),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", _UPLOAD_BITRATE]
    if chunk_seconds:
        cmd = base + ["-f", "segment", "-segment_time", str(chunk_seconds), "-reset_timestamps", "1", str(work / "part_%03d.mp3")]
    else:
        cmd = base + [str(work / "part_000.mp3")]
    subprocess.run(cmd, check=True)
    parts = sorted(work.glob("part_*.mp3"))
    if not parts:
        raise CloudSTTError(f"ffmpeg produced no audio from {audio_path}")
    return parts


def _raise_for_status(r: httpx.Response, what: str) -> None:
    if r.status_code >= 400:
        raise CloudSTTError(f"{what} failed: HTTP {r.status_code}: {r.text[:400].strip()}")


def _words_to_segments(words: list[Word], language: str) -> list[Segment]:
    """Group timestamped words into transcript lines: break on a pause, on the
    end of a sentence, or when a line gets long."""
    segments: list[Segment] = []
    current: list[Word] = []

    def flush() -> None:
        if current:
            text = " ".join(w.text for w in current).strip()
            segments.append(Segment(start=current[0].start, end=current[-1].end, text=text, language=language, words=list(current)))
            current.clear()

    for w in words:
        if current and (w.start - current[-1].end > 0.8 or len(current) >= 40):
            flush()
        current.append(w)
        if w.text.endswith((".", "?", "!")) and len(current) >= 8:
            flush()
    flush()
    return segments


def _openai(part: Path, offset: float, s: dict[str, str], cfg: Config, language: str | None) -> tuple[list[Segment], str, float]:
    data: dict[str, object] = {"model": s["model"], "response_format": "verbose_json", "timestamp_granularities[]": "segment"}
    if language:
        data["language"] = language
    hint = " ".join(b.strip() for b in (cfg.bilingual_hint, cfg.extra_prompt) if b and b.strip())
    if hint:
        data["prompt"] = hint
    headers = {"Authorization": f"Bearer {s['api_key']}"} if s["api_key"] else {}
    with part.open("rb") as fh, httpx.Client(timeout=1800.0) as client:
        r = client.post(f"{s['base_url']}/audio/transcriptions", data=data, files={"file": (part.name, fh, "audio/mpeg")}, headers=headers)
    _raise_for_status(r, "speech-to-text request")
    body = r.json()
    lang = _language_code(body.get("language")) if not language else language
    raw_segments = body.get("segments") or []
    if raw_segments:
        segments = [
            Segment(start=float(x["start"]) + offset, end=float(x["end"]) + offset, text=str(x.get("text", "")).strip(), language=lang)
            for x in raw_segments if str(x.get("text", "")).strip()
        ]
    elif body.get("words"):
        words = [Word(start=float(w["start"]) + offset, end=float(w["end"]) + offset, text=str(w.get("word", "")).strip()) for w in body["words"]]
        segments = _words_to_segments([w for w in words if w.text], lang)
    elif str(body.get("text", "")).strip():
        raise CloudSTTError(
            f"model {s['model']!r} returned text without timestamps; a meeting transcript needs them. "
            "Use a model that supports response_format=verbose_json (for example whisper-1)."
        )
    else:
        segments = []
    return segments, lang, float(body.get("duration") or 0.0)


def _elevenlabs(part: Path, offset: float, s: dict[str, str], cfg: Config, language: str | None) -> tuple[list[Segment], str, float]:
    data = {"model_id": s["model"], "timestamps_granularity": "word", "diarize": "false", "tag_audio_events": "false"}
    if language:
        data["language_code"] = language
    with part.open("rb") as fh, httpx.Client(timeout=1800.0) as client:
        r = client.post(f"{s['base_url']}/speech-to-text", data=data, files={"file": (part.name, fh, "audio/mpeg")}, headers={"xi-api-key": s["api_key"]})
    _raise_for_status(r, "speech-to-text request")
    body = r.json()
    lang = _language_code(body.get("language_code")) if not language else language
    words = [
        Word(start=float(w["start"]) + offset, end=float(w["end"]) + offset, text=str(w.get("text", "")).strip())
        for w in body.get("words") or []
        if w.get("type", "word") == "word" and w.get("start") is not None and w.get("end") is not None
    ]
    words = [w for w in words if w.text]
    if not words and str(body.get("text", "")).strip():
        raise CloudSTTError("the speech service returned text without word timestamps")
    return _words_to_segments(words, lang), lang, (words[-1].end - offset) if words else 0.0


def transcribe_cloud(audio_path: Path, cfg: Config) -> TranscriptResult:
    from .glossary import Glossary

    s = settings(cfg)
    forced = cfg.whisper_language.strip().lower()
    language = None if forced in ("", "auto") else forced
    call = _openai if s["backend"] == "openai" else _elevenlabs
    chunk = _OPENAI_CHUNK_SECONDS if s["backend"] == "openai" else None

    segments: list[Segment] = []
    source_lang = language or ""
    duration = 0.0
    with tempfile.TemporaryDirectory(prefix="meeting-summarizer-upload-") as td:
        parts = _prepare_uploads(audio_path, Path(td), chunk)
        log.info("speech-to-text via %s model=%s (%d upload%s)", s["backend"], s["model"], len(parts), "" if len(parts) == 1 else "s")
        for i, part in enumerate(parts):
            offset = float(i * chunk) if chunk else 0.0
            part_segments, lang, part_duration = call(part, offset, s, cfg, language)
            segments.extend(part_segments)
            source_lang = source_lang or lang
            duration = max(duration, offset + part_duration)

    source_lang = source_lang or "und"
    for seg in segments:
        seg.language = seg.language or source_lang
    codes, mixed = _detect_mixed_languages(segments, cfg.mix_languages)
    result = TranscriptResult(
        segments=segments,
        primary_language=source_lang,
        languages=codes or [source_lang],
        is_mixed=mixed,
        duration=duration or (segments[-1].end if segments else 0.0),
        source_language=source_lang,
        is_translation=False,
    )
    _post_process(result, audio_path, cfg, Glossary.load(cfg))

    # English output for a non-English meeting: hand the pipeline the same
    # primary/secondary pair the local path produces; its LLM translation step
    # turns the primary into English and keeps the source-language transcript.
    if cfg.output_language.lower() == "en" and source_lang not in ("en", "und"):
        if cfg.qwen_translate:
            primary = copy.deepcopy(result)
            primary.primary_language = "en"
            primary.languages = ["en"]
            primary.is_mixed = False
            primary.is_translation = True
            primary.secondary = result
            return primary
        log.warning(
            "transcript stays in %s: English output needs the LLM translation step ([features] translate = true)",
            source_lang,
        )
    return result
