"""Learn new client clues from meetings, for the user to accept or reject.

After a meeting is filed under a known client, the LLM is asked which people,
product/project terms and email domains in that meeting identify the client and
are not in the rules yet. Each answer is checked against the meeting text (the
model may not invent a clue) and queued in `clients.pending.json`. The rules file
changes only when the user accepts a suggestion
(`meeting-summarizer clients accept <id>`), because one wrong rule would misfile
every later meeting.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from . import clients, llm
from .config import Config

log = logging.getLogger(__name__)

_MAX_PER_KIND = 3

_PROMPT = """A meeting was filed under the client "{slug}".

What is already known about this client:
{known}

From the meeting text below, list clues that would help recognize FUTURE meetings
with this same client and that are NOT already known:
- "people": full or first names of people who belong to the client's side.
- "terms": product, project, system or team names specific to this client.
- "domains": email or website domains of the client.

Rules:
- Copy each clue exactly as it is written in the text. Never invent or translate.
- A clue must be a proper name. Skip ordinary words (apps, charts, server, site,
  catalogue, invoice, dashboard), technology anyone uses (CRM, DNS, WordPress,
  Excel, Teams), hosting providers, IP addresses, and anything that would also
  fit another company.
- "domains" holds only things shaped like `name.tld`.
- Skip the person recording the meeting and their own company.
- At most {limit} per list, each clue once. Most meetings have nothing new:
  empty lists are the expected answer.
- Output ONLY a JSON object: {{"people": [], "terms": [], "domains": []}}

{roster}Meeting text:
---
{text}
---
"""

_DOMAIN = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")

_KIND_BY_KEY = {"people": "person", "terms": "term", "domains": "domain"}

_SCHEMA = {
    "type": "object",
    "properties": {
        key: {"type": "array", "items": {"type": "string"}, "maxItems": _MAX_PER_KIND} for key in _KIND_BY_KEY
    },
    "required": list(_KIND_BY_KEY),
}


def _known_block(profile: clients.ClientProfile) -> str:
    lines = [profile.description] if profile.description else []
    for label, values in (
        ("domains", profile.domains),
        ("terms", profile.strong_terms + profile.medium_terms),
        ("names", profile.speakers + profile.decisive_names),
    ):
        if values:
            lines.append(f"{label}: {', '.join(values)}")
    return "\n".join(lines) or "(nothing yet)"


def _already_known(value: str, rules: clients.ClientRules) -> bool:
    needle = clients.plain(value).strip()
    for p in rules.profiles:
        for v in p.domains + p.strong_terms + p.medium_terms + p.aliases + p.speakers + p.decisive_names + (p.slug,):
            if clients.plain(v).strip() == needle:
                return True
    return False


def propose(
    cfg: Config,
    slug: str,
    transcript_text: str,
    attendees_hint: str | None,
    meeting: str,
    date: str,
) -> int:
    """Queue suggestions for one filed meeting. Returns how many were queued.

    Raises on LLM or file errors; the caller decides that a failed suggestion
    pass must not fail the meeting.
    """
    rules_path: Path = cfg.clients_file
    rules = clients.load(rules_path)
    if not slug or slug.upper() == "UNFOUND":
        return 0

    profile = rules.get(slug)
    if profile is None:
        # The LLM named a client the rules do not have. Offer it as a new client.
        return clients.queue_suggestions(rules_path, [(slug, "client", slug)], meeting, date)

    text = transcript_text[:12000]
    roster = (attendees_hint.strip() + "\n\n") if attendees_hint else ""
    payload = {
        "model": cfg.naming_model,
        "prompt": _PROMPT.format(slug=slug, known=_known_block(profile), limit=_MAX_PER_KIND, roster=roster, text=text),
        "stream": False,
        # A schema with maxItems, not plain "json": small local models otherwise
        # list dozens of repeated items until the output budget runs out.
        "format": _SCHEMA,
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_predict": 300, "num_gpu": 999, "num_ctx": 8192},
    }
    body = llm.generate(cfg, "clients", payload, timeout=180.0)
    raw = body.get("response", "").strip()
    data = json.loads(raw) if raw else {}
    if not isinstance(data, dict):
        raise ValueError(f"client suggestions: expected a JSON object, got {raw[:200]!r}")

    haystack = clients.plain(roster + "\n" + text)
    found: list[tuple[str, str, str]] = []
    for key, kind in _KIND_BY_KEY.items():
        values = data.get(key) or []
        if not isinstance(values, list):
            continue
        for value in values[:_MAX_PER_KIND]:
            value = str(value).strip().strip(".,;:")
            if len(value) < 3 or "," in value:
                continue
            if kind == "domain" and not _DOMAIN.fullmatch(value.lower()):
                continue
            if kind != "domain" and value == value.lower():
                continue  # proper names carry a capital; all-lowercase is an ordinary word
            if clients.plain(value).strip() not in haystack:
                log.info("client suggestion %r dropped: not in the meeting text", value)
                continue
            if _already_known(value, rules):
                continue
            found.append((slug, kind, value))
    return clients.queue_suggestions(rules_path, found, meeting, date)
