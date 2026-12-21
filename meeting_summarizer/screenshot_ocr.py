"""OCR every screenshot and weave it into the transcript as visual context.

Each captured screenshot becomes a synthetic transcript block at the moment it
was taken (mtime - meeting start). The block uses the same `### Speaker` + `- [HH:MM:SS] text`
shape the redact/review/enrich pipelines already parse, so screenshot content
flows through them with no special-casing.

Two OCR backends:
- tesseract (default, no GPU): fast, mediocre on JPEG-compressed UI screen-shares.
- Ollama VLM (when `cfg.ocr_model` is set): far better on noisy UI text. Falls
  back to tesseract if the VLM call fails — we never let OCR be a hard dependency.
"""
from __future__ import annotations

import base64
import datetime as dt
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path


from .attendees import _clean_ocr_text, ocr_image
from . import llm
from .config import Config

log = logging.getLogger(__name__)


_VLM_PROMPT = (
    "Extract ALL visible text from this screenshot exactly as shown. "
    "Preserve line breaks. Include UI labels, menu text, names, emails, code, "
    "captions — everything legible. Do NOT describe the image, do NOT add "
    "commentary, headers, or summaries. Output ONLY the raw text."
)


def _ollama_vision_ocr(image_path: Path, cfg: Config) -> str:
    """Call an Ollama vision model to OCR `image_path`. Returns cleaned text or ''.

    Empty string means: caller should fall back to tesseract. Any failure mode
    (model not loaded, network, malformed response) returns '' rather than
    raising — OCR is best-effort context, never a pipeline blocker.
    """
    try:
        img_bytes = image_path.read_bytes()
    except OSError as e:
        log.warning("VLM OCR: could not read %s: %s", image_path, e)
        return ""
    img_b64 = base64.b64encode(img_bytes).decode("ascii")

    payload = {
        "model": cfg.ocr_model,
        "prompt": _VLM_PROMPT,
        "images": [img_b64],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_predict": 1024,
            "num_gpu": 999,
            "num_ctx": 4096,
        },
    }
    try:
        raw = llm.generate(cfg, "ocr", payload, timeout=180.0).get("response", "")
    except Exception as e:
        log.warning("VLM OCR failed on %s via %s: %s", image_path, cfg.ocr_model, e)
        return ""

    return _clean_ocr_text(raw)


def ocr_screenshot(image_path: Path, cfg: Config) -> str:
    """OCR a single image. VLM if `cfg.ocr_model` is set (with tesseract fallback),
    else tesseract directly. Public entry point — pipeline calls this on src paths
    BEFORE the meeting folder exists so the resulting text can feed company detection."""
    if cfg.ocr_model:
        text = _ollama_vision_ocr(image_path, cfg)
        if text:
            return text
        log.info("VLM OCR returned empty; falling back to tesseract for %s", image_path.name)
    return ocr_image(image_path)


def _format_offset(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


@dataclass
class ScreenshotEntry:
    filename: str            # final on-disk name in the meeting folder
    taken_at: dt.datetime    # absolute timestamp (from file mtime)
    offset_seconds: float    # taken_at - meeting_started_at, clamped to >= 0
    offset_hms: str          # HH:MM:SS for transcript bullet rendering
    ocr_text: str            # cleaned OCR output (may be empty)

    def to_meta(self) -> dict:
        return {
            "filename": self.filename,
            "taken_at": self.taken_at.isoformat(timespec="seconds"),
            "offset_seconds": round(self.offset_seconds, 3),
            "offset_hms": self.offset_hms,
            "ocr_text": self.ocr_text,
        }


@dataclass
class ScreenshotOCRReport:
    entries: list[ScreenshotEntry] = field(default_factory=list)
    injected: int = 0  # how many entries actually appeared in the transcript


def build_entries(
    items: list[tuple[Path, str, str]],
    started_at: dt.datetime,
) -> list[ScreenshotEntry]:
    """Assemble screenshot entries from pre-OCR'd data.

    `items` is a list of (src_path_for_mtime, dest_filename, ocr_text) tuples.
    Splitting OCR from entry construction lets the pipeline OCR upfront (before
    the meeting folder name is known) so the resulting text can inform
    `detect_company` — and the dest filename is only needed for the rendered
    `### Screenshot (filename.png)` block.
    """
    entries: list[ScreenshotEntry] = []
    for src, dest_name, ocr_text in items:
        try:
            taken_at = dt.datetime.fromtimestamp(src.stat().st_mtime)
        except OSError:
            taken_at = dt.datetime.now()
        offset = (taken_at - started_at).total_seconds()
        if offset < 0:
            offset = 0.0
        entries.append(
            ScreenshotEntry(
                filename=dest_name,
                taken_at=taken_at,
                offset_seconds=offset,
                offset_hms=_format_offset(offset),
                ocr_text=ocr_text,
            )
        )
    entries.sort(key=lambda e: e.offset_seconds)
    return entries


# Matches `- [HH:MM:SS] ...` bullet lines emitted by transcribe.render_markdown.
_BULLET_TS_RE = re.compile(r"^\s*-\s*\[(\d{1,2}):(\d{2}):(\d{2})\]")


def _bullet_seconds(line: str) -> float | None:
    m = _BULLET_TS_RE.match(line)
    if not m:
        return None
    h, mi, s = (int(x) for x in m.groups())
    return h * 3600 + mi * 60 + s


def _render_block(entry: ScreenshotEntry) -> list[str]:
    """One transcript section per screenshot. Empty OCR still gets a marker so
    the LLM knows a visual was shared at that moment even when text didn't OCR."""
    body = entry.ocr_text.strip() if entry.ocr_text else "(no text extracted)"
    # Collapse newlines into a single bullet so the redactor doesn't see this
    # as multiple separate bullets — they all share one timestamp anyway.
    body = re.sub(r"\s*\n+\s*", " / ", body)
    return [
        "",
        f"### Screenshot ({entry.filename})",
        f"- [{entry.offset_hms}] {body}",
        "",
    ]


def inject_into_transcript(
    transcript_md: str,
    entries: list[ScreenshotEntry],
) -> tuple[str, int]:
    """Walk transcript lines, insert each screenshot block before the first
    bullet whose timestamp >= screenshot offset. Trailing screenshots are
    appended at the end. Returns (new_markdown, count_injected)."""
    if not entries:
        return transcript_md, 0

    pending = list(entries)  # already sorted by offset
    out_lines: list[str] = []
    injected = 0

    for line in transcript_md.splitlines():
        bullet_secs = _bullet_seconds(line)
        if bullet_secs is not None:
            while pending and pending[0].offset_seconds <= bullet_secs:
                out_lines.extend(_render_block(pending.pop(0)))
                injected += 1
        out_lines.append(line)

    # Any screenshots taken after the last transcript bullet — flush at end.
    while pending:
        out_lines.extend(_render_block(pending.pop(0)))
        injected += 1

    return "\n".join(out_lines), injected
