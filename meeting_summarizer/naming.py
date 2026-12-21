from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from . import llm
from .clients import ClientRules, plain, slugify
from .clients import load as load_rules
from .config import Config

log = logging.getLogger(__name__)


@dataclass
class MeetingTitle:
    title: str
    slug: str


_PROMPT = """You name meetings. Read the transcript excerpt and produce ONE short title.

Rules:
- 3 to 7 words.
- Describe the topic, not the format.
- No quotes, no period, no emoji.
- Match the transcript's language. If mixed, prefer English.
- Output ONLY a JSON object: {"title": "..."}.

Transcript excerpt:
---
%s
---
"""


_COMPANY_PROMPT_HEAD = """You extract the client/company a meeting is about.

You have two sources of evidence, in order of trust:

1. ATTENDEES ROSTER (OCR across captured screenshots: names, emails, sometimes
   the meeting title). A non-personal email domain among attendees is a STRONG signal:
   `@acme.com` -> "Acme". Ignore personal domains (gmail/yahoo/outlook/etc).
   If multiple non-personal domains appear, pick the one that is NOT the user's own
   employer (the user is the host/recorder, so their domain repeats across meetings).
2. TRANSCRIPT EXCERPT. The user often names the client in the first minute:
   - "The company is Acme." / "company: Acme Industries"
   - "we are working with Acme today" / "this meeting is about <company>"
   - equivalents in other languages ("firma je Acme", "kompanija je Acme")
"""

_COMPANY_PROMPT_TAIL = """- Return the company name ONLY if at least one source clearly identifies it. Do NOT
  guess from passing mentions, product names, tools, or generic brand drops.
- If neither source is clear, return "UNFOUND".
- Do not invent. Do not fall back to a person, project, or product name.
- Strip legal suffixes like "Inc.", "LLC", "d.o.o.", "GmbH" only if clearly appended.
- Output ONLY a JSON object: {"company": "..."} where the value is either the name
  or the literal string "UNFOUND".
"""


def build_company_prompt(rules: ClientRules, roster_block: str, excerpt: str) -> str:
    """The client-detection prompt. Everything specific to the user's clients comes
    from the rules file: one line per client and the free-text guidance."""
    parts = [_COMPANY_PROMPT_HEAD]
    described = [p for p in rules.profiles if p.description]
    if described:
        parts.append("Known recurring clients and strong clues:")
        for p in described:
            parts.append(f"- {p.slug}: " + p.description.replace("\n", "\n  "))
        parts.append("")
    parts.append("Rules:")
    parts.append("- Prefer the roster's email domain when it's unambiguous; otherwise use the transcript.")
    if rules.slugs:
        names = ", ".join(f"`{s}`" for s in rules.slugs)
        parts.append(f"- If evidence matches a known recurring client, return its canonical slug exactly\n  ({names}).")
    if rules.guidance:
        parts.append(rules.guidance)
    parts.append(_COMPANY_PROMPT_TAIL)
    parts.append(f"{roster_block}Transcript excerpt:\n---\n{excerpt}\n---\n")
    return "\n".join(parts)


_slugify = slugify
_plain = plain


def _term_matches(haystack: str, term: str) -> bool:
    term = _plain(term).strip()
    if not term:
        return False
    if re.fullmatch(r"[a-z0-9]+", term):
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", haystack))
    return term in haystack


def _normalize_company_slug(name: str, rules: ClientRules) -> str:
    slug = _slugify(name)
    return rules.alias_map().get(slug, slug)


def _client_from_speakers(speaker_names: Sequence[str] | None, rules: ClientRules) -> str | None:
    """Client implied by an identified voice-library speaker, or None."""
    speaker_clients = rules.speaker_map()
    for name in speaker_names or ():
        slug = speaker_clients.get(_plain(str(name)).strip())
        if slug:
            log.info("client from identified speaker %r: %s", name, slug)
            return slug
    return None


def _detect_known_client(transcript_text: str, attendees_hint: str | None, rules: ClientRules) -> str | None:
    haystack = _plain("\n".join(part for part in (attendees_hint or "", transcript_text) if part))
    if not haystack.strip():
        return None

    for name, slug in rules.decisive_map().items():
        if _term_matches(haystack, name):
            log.info("known client detected: %s via decisive name %r", slug, name)
            return slug

    domain_hits: list[str] = []
    for profile in rules.profiles:
        if any(_term_matches(haystack, domain) for domain in profile.domains):
            domain_hits.append(profile.slug)
    if len(set(domain_hits)) == 1:
        return domain_hits[0]

    scored: list[tuple[int, str, list[str]]] = []
    for profile in rules.profiles:
        evidence: list[str] = []
        score = 0
        for term in profile.strong_terms:
            if _term_matches(haystack, term):
                score += 8
                evidence.append(term)
        for term in profile.medium_terms:
            if _term_matches(haystack, term):
                score += 3
                evidence.append(term)
        if score:
            scored.append((score, profile.slug, evidence))

    scored.sort(key=lambda row: row[0], reverse=True)
    if not scored:
        return None
    best_score, best_slug, best_evidence = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0
    if best_score >= 8 and best_score >= runner_up + 3:
        log.info("known client detected: %s via %s", best_slug, ", ".join(best_evidence[:4]))
        return best_slug
    return None


def _clean_title(title: str) -> str:
    title = title.strip().strip("\"'`").rstrip(".")
    title = re.sub(r"\s+", " ", title)
    words = title.split()
    if len(words) > 8:
        title = " ".join(words[:8])
    return title or "Meeting"


def _excerpt(transcript_text: str, max_chars: int = 4000) -> str:
    if len(transcript_text) <= max_chars:
        return transcript_text
    head = transcript_text[: max_chars // 2]
    tail = transcript_text[-max_chars // 2 :]
    return f"{head}\n...\n{tail}"


def name_meeting(transcript_text: str, cfg: Config, context: str = "") -> MeetingTitle:
    """`context` is what the user said about the meeting (details.context_block)."""
    excerpt = _excerpt(transcript_text)
    if context:
        excerpt = f"{context}\n\n{excerpt}"
    payload = {
        "model": cfg.naming_model,
        "prompt": _PROMPT % excerpt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",  # keep qwen3:8b warm for 10 minutes between meetings
        "options": {
            "temperature": 0.2,
            "num_predict": 60,
            "num_gpu": 999,  # force full GPU offload; KV cache stays in VRAM, not RAM
            "num_ctx": 4096,  # small excerpt; cap KV cache footprint
        },
    }
    log.info("naming meeting via model=%s", cfg.naming_model)
    try:
        body = llm.generate(cfg, "naming", payload, timeout=120.0)
        raw = body.get("response", "").strip()
        data = json.loads(raw) if raw else {}
        title = _clean_title(str(data.get("title", "")) or "Meeting")
    except Exception as e:
        log.warning("naming failed (%s); falling back to first words", e)
        first_words = " ".join(transcript_text.split()[:6]) or "Meeting"
        title = _clean_title(first_words)

    return MeetingTitle(title=title, slug=_slugify(title))


def detect_company(
    transcript_text: str,
    cfg: Config,
    attendees_hint: str | None = None,
    speaker_names: Sequence[str] | None = None,
) -> str:
    """Return slug of the company explicitly named in the transcript, or 'UNFOUND'.

    `attendees_hint` is an optional pre-formatted block from screenshot OCR that
    gives the LLM email-domain + roster evidence the transcript alone may not
    contain.

    `speaker_names` are voice-library names already matched in pipeline phase 1. A
    name listed under a client's `Speakers` in the rules file decides the client
    outright, before any transcript evidence.

    The rules file is read on every call, so an edit applies to the next meeting.
    A malformed rules file raises: filing by half-read rules would be silent damage.
    """
    rules = load_rules(cfg.clients_file)
    speaker_client = _client_from_speakers(speaker_names, rules)
    if speaker_client:
        return speaker_client

    known_client = _detect_known_client(transcript_text, attendees_hint, rules)
    if known_client:
        return known_client

    excerpt = _excerpt(transcript_text)
    roster_block = (attendees_hint.strip() + "\n\n") if attendees_hint else ""
    # OCR roster can blow past 4k tokens together with the transcript excerpt;
    # bump ctx when the hint is present so neither gets truncated mid-thought.
    num_ctx = 6144 if attendees_hint else 4096
    payload = {
        "model": cfg.naming_model,
        "prompt": build_company_prompt(rules, roster_block, excerpt),
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_predict": 40,
            "num_gpu": 999,
            "num_ctx": num_ctx,
        },
    }
    log.info("detecting company via model=%s", cfg.naming_model)
    try:
        body = llm.generate(cfg, "clients", payload, timeout=120.0)
        raw = body.get("response", "").strip()
        data = json.loads(raw) if raw else {}
        name = str(data.get("company", "")).strip()
    except Exception as e:
        log.warning("company detection failed (%s); marking UNFOUND", e)
        return "UNFOUND"

    if not name or name.upper() == "UNFOUND":
        return "UNFOUND"
    slug = _normalize_company_slug(name, rules)
    if not slug or slug == "meeting":
        return "UNFOUND"
    return slug
