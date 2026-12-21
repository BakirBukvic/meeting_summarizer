"""Extract attendee/company context from meeting screenshots.

Every captured screenshot can contribute roster or invite text. We surface the
raw OCR plus any emails/domains as a hint for `naming.detect_company`, which is
much better at client detection when it sees people, domains, and meeting titles
that never appear in the transcript.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

# Preferred Tesseract language stack: English UI chrome + Latin-script Balkan
# packs for native invites/agendas. Sorted in priority order; we keep whichever
# packs are actually installed locally and skip the rest.
_PREFERRED_LANGS = ("eng", "bos", "hrv", "srp_latn", "srp", "deu")


@lru_cache(maxsize=1)
def _available_langs() -> str:
    """Return the `+`-joined tesseract lang string built from installed packs.

    Cached: tesseract --list-langs forks a process; we only need it once per
    daemon lifetime. Falls back to `eng` if anything goes sideways.
    """
    try:
        import pytesseract
        installed = set(pytesseract.get_languages(config=""))
    except Exception as e:
        log.warning("could not query tesseract langs (%s); defaulting to eng", e)
        return "eng"
    keep = [lng for lng in _PREFERRED_LANGS if lng in installed]
    if not keep:
        return "eng"
    log.info("tesseract OCR using lang stack: %s", "+".join(keep))
    return "+".join(keep)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Personal-mail domains we never want the LLM to treat as "the client".
_PERSONAL_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "live.com", "icloud.com", "me.com", "proton.me", "protonmail.com",
    "aol.com", "fastmail.com", "gmx.com", "gmx.de", "web.de", "yandex.com",
}

# Hard cap on hint length sent to the LLM — keeps prompt budget tight even if
# OCR went haywire on a busy screenshot.
_MAX_HINT_CHARS = 1500


def _clean_ocr_text(raw: str) -> str:
    lines: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        # Drop lines that are mostly punctuation/noise (common OCR artifact).
        letters = sum(c.isalnum() for c in s)
        if letters < 2:
            continue
        lines.append(s)
    # Deduplicate consecutive identical lines (Meet often double-renders).
    out: list[str] = []
    for s in lines:
        if not out or out[-1] != s:
            out.append(s)
    return "\n".join(out)


def _extract_emails(text: str) -> list[str]:
    seen: set[str] = set()
    emails: list[str] = []
    for m in _EMAIL_RE.findall(text):
        e = m.lower()
        if e in seen:
            continue
        seen.add(e)
        emails.append(e)
    return emails


def _org_domains(emails: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for e in emails:
        dom = e.split("@", 1)[1].lower()
        if dom in _PERSONAL_DOMAINS or dom in seen:
            continue
        seen.add(dom)
        out.append(dom)
    return out


def ocr_image(image_path: Path, lang: str | None = None) -> str:
    """Run tesseract on an image and return cleaned text (or empty on failure).

    `lang` overrides the auto-detected stack (e.g. `"eng"` for a strict-English
    pass). When omitted, picks up every installed preferred pack — English plus
    any other installed language packs, for invites/agendas in those languages.
    """
    try:
        from PIL import Image
        import pytesseract
    except ImportError:
        log.warning("pytesseract/Pillow not installed; skipping OCR")
        return ""

    if not image_path.exists():
        log.warning("screenshot not found: %s", image_path)
        return ""

    lang_arg = lang or _available_langs()
    try:
        with Image.open(image_path) as img:
            raw = pytesseract.image_to_string(img, lang=lang_arg)
    except Exception as e:
        # If a requested lang pack is missing tesseract raises TesseractError;
        # retry once with pure English so we still salvage roman characters.
        if lang_arg != "eng":
            log.warning("OCR failed on %s with lang=%s (%s); retrying with eng", image_path, lang_arg, e)
            try:
                with Image.open(image_path) as img:
                    raw = pytesseract.image_to_string(img, lang="eng")
            except Exception as e2:
                log.warning("OCR retry failed on %s: %s", image_path, e2)
                return ""
        else:
            log.warning("OCR failed on %s: %s", image_path, e)
            return ""

    return _clean_ocr_text(raw)


def attendees_hint_from_texts(ocr_texts: list[str]) -> str | None:
    """Build a roster hint from OCR text across N screenshots (any order).

    Replaces the old `first screenshot = roster` convention. Users keep
    forgetting to screenshot the participants panel first, so we now scan
    EVERY screenshot's OCR for emails and surface the union as a hint.
    A calendar invite, Slack thread, or even a presenter caption grabbed
    mid-meeting will contribute its emails.
    """
    combined = "\n".join(t for t in ocr_texts if t and t.strip())
    if not combined:
        return None

    cleaned = _clean_ocr_text(combined)
    emails = _extract_emails(combined)
    domains = _org_domains(emails)
    if not emails and not cleaned:
        return None

    parts = ["Attendees roster (OCR across all screenshots):"]
    if emails:
        parts.append("Emails: " + ", ".join(emails))
    if domains:
        parts.append("Likely client domains: " + ", ".join(domains))
    if cleaned:
        parts.append("Roster text:")
        parts.append(cleaned)

    hint = "\n".join(parts)
    if len(hint) > _MAX_HINT_CHARS:
        hint = hint[:_MAX_HINT_CHARS].rstrip() + "\n...[truncated]"
    log.info(
        "attendees hint (aggregate): emails=%d domains=%d chars=%d sources=%d",
        len(emails), len(domains), len(hint), sum(1 for t in ocr_texts if t and t.strip()),
    )
    return hint


def extract_attendees_hint(image_path: Path) -> str | None:
    """OCR the attendees screenshot and return a compact hint string, or None.

    Returned format (when useful info is found):

        Attendees roster (OCR from first screenshot):
        Emails: alice@acme.com, bob@acme.com
        Likely client domains: acme.com
        Raw text:
        <cleaned OCR lines>

    Returns None on any failure or when OCR yields nothing usable — callers
    can treat None as "no extra context, fall back to transcript-only".
    """
    cleaned = ocr_image(image_path)
    if not cleaned:
        log.info("attendees OCR yielded no text: %s", image_path)
        return None

    emails = _extract_emails(cleaned)
    domains = _org_domains(emails)

    parts = ["Attendees roster (OCR from first screenshot):"]
    if emails:
        parts.append("Emails: " + ", ".join(emails))
    if domains:
        parts.append("Likely client domains: " + ", ".join(domains))
    parts.append("Raw text:")
    parts.append(cleaned)

    hint = "\n".join(parts)
    if len(hint) > _MAX_HINT_CHARS:
        hint = hint[:_MAX_HINT_CHARS].rstrip() + "\n...[truncated]"
    log.info(
        "attendees hint: emails=%d domains=%d chars=%d",
        len(emails), len(domains), len(hint),
    )
    return hint
