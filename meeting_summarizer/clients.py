"""Client rules: who the user's clients are and how a meeting is recognized as theirs.

The rules live in one Markdown file the user owns (default
`<config dir>/clients.md`, see `Config.clients_file`). Nothing about any client is
in the code. Format:

    # Clients

    ## acme
    Acme Industries, the ERP rollout. Weekly calls with their finance team.

    - Domains: acme.com
    - Strong terms: acme, erp rollout, Jane Doe
    - Medium terms: purchase order, ledger
    - Aliases: acme-industries, acme-inc
    - Speakers: Jane
    - Decisive names: Zbigniew
    - People: Jane Doe, John Roe

    # Guidance

    - acme vs globex: Globex is Acme's reseller, so ...

`## <slug>` starts a client; the slug is the folder name meetings are filed under.
Free text under it is shown to the LLM. The `- Key: a, b, c` lines are matched in
code, before the LLM is asked:

- Speakers: voice-library names. That voice in the meeting settles the client.
- Decisive names: a name that settles the client when it appears in the
  transcript or on a screenshot.
- Domains: an email/web domain seen on a screenshot. A single client's domain wins.
- Strong terms (8 points) / Medium terms (3 points): the client with at least 8
  points and a lead of 3 over the runner-up wins.
- Aliases: other spellings the LLM may return, mapped to the slug.
- People: who you meet at this client. They are offered in the meeting details
  window (details_window.py) to tick while recording; they are not matched in
  the transcript.

`# Guidance` is free text added to the LLM's rules, for telling similar clients apart.
"""
from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# `- Key:` line label -> ClientProfile attribute.
_LIST_KEYS = {
    "domains": "domains",
    "strong terms": "strong_terms",
    "medium terms": "medium_terms",
    "aliases": "aliases",
    "speakers": "speakers",
    "decisive names": "decisive_names",
    "people": "people",
}
_LABELS = {attr: label for label, attr in _LIST_KEYS.items()}
_KEY_LINE = re.compile(r"^-\s*([A-Za-z ]+?)\s*:\s*(.*)$")


class ClientRulesError(ValueError):
    """clients.md cannot be understood. Raised instead of filing meetings by half-read rules."""


@dataclass(frozen=True)
class ClientProfile:
    slug: str
    description: str = ""
    domains: tuple[str, ...] = ()
    strong_terms: tuple[str, ...] = ()
    medium_terms: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    speakers: tuple[str, ...] = ()
    decisive_names: tuple[str, ...] = ()
    people: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClientRules:
    profiles: tuple[ClientProfile, ...] = ()
    guidance: str = ""
    path: Path | None = None

    @property
    def slugs(self) -> tuple[str, ...]:
        return tuple(p.slug for p in self.profiles)

    def get(self, slug: str) -> ClientProfile | None:
        return next((p for p in self.profiles if p.slug == slug), None)

    def alias_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for p in self.profiles:
            out[slugify(p.slug)] = p.slug
            for alias in p.aliases:
                out[slugify(alias)] = p.slug
        return out

    def speaker_map(self) -> dict[str, str]:
        return {plain(name).strip(): p.slug for p in self.profiles for name in p.speakers}

    def decisive_map(self) -> dict[str, str]:
        return {plain(name).strip(): p.slug for p in self.profiles for name in p.decisive_names}


def slugify(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "meeting"


def plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s)


def _split_values(raw: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in raw.split(",") if v.strip())


def parse(text: str, path: Path | None = None) -> ClientRules:
    where = str(path) if path else "client rules"
    section = ""  # "clients" | "guidance"
    profiles: list[dict] = []
    current: dict | None = None
    guidance: list[str] = []

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        if line.startswith("# "):
            title = line[2:].strip().lower()
            if title not in ("clients", "guidance"):
                raise ClientRulesError(f"{where}:{lineno}: unknown section '# {line[2:].strip()}' (use '# Clients' or '# Guidance')")
            section, current = title, None
            continue
        if line.startswith("## "):
            if section != "clients":
                raise ClientRulesError(f"{where}:{lineno}: '## {line[3:].strip()}' must be under '# Clients'")
            slug = line[3:].strip()
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug):
                raise ClientRulesError(f"{where}:{lineno}: client name {slug!r} must be lowercase letters, digits, '-' or '_'")
            if any(p["slug"] == slug for p in profiles):
                raise ClientRulesError(f"{where}:{lineno}: client {slug!r} is defined twice")
            current = {"slug": slug, "description": []}
            profiles.append(current)
            continue
        if section == "guidance":
            guidance.append(line)
            continue
        if current is None:
            if line.strip() and section == "clients":
                raise ClientRulesError(f"{where}:{lineno}: text before the first '## <client>' heading")
            if line.strip() and not section:
                raise ClientRulesError(f"{where}:{lineno}: text before '# Clients'")
            continue
        m = _KEY_LINE.match(line.strip())
        attr = _LIST_KEYS.get(m.group(1).strip().lower()) if m else None
        if attr:
            if attr in current:
                raise ClientRulesError(f"{where}:{lineno}: '{m.group(1).strip()}' appears twice for client {current['slug']!r}")
            current[attr] = _split_values(m.group(2))
        else:
            current["description"].append(line)

    built = tuple(
        ClientProfile(
            slug=p["slug"],
            description="\n".join(p["description"]).strip(),
            **{attr: p.get(attr, ()) for attr in _LIST_KEYS.values()},
        )
        for p in profiles
    )
    return ClientRules(profiles=built, guidance="\n".join(guidance).strip(), path=path)


_warned_missing: set[str] = set()


def load(path: Path) -> ClientRules:
    """Read the rules file. A missing file means "no known clients" (a new install);
    an unreadable or malformed one raises."""
    if not path.exists():
        if str(path) not in _warned_missing:
            _warned_missing.add(str(path))
            log.warning("no client rules at %s; clients are named by the LLM from each meeting alone", path)
        return ClientRules(path=path)
    return parse(path.read_text(encoding="utf-8"), path)


def render(rules: ClientRules) -> str:
    """Rules -> Markdown. Used to create a file; edits to an existing file go
    through add_value/add_client so the user's wording is left alone."""
    out = ["# Clients", ""]
    for p in rules.profiles:
        out.append(f"## {p.slug}")
        if p.description:
            out += [p.description, ""]
        for attr, label in _LABELS.items():
            values = getattr(p, attr)
            if values:
                out.append(f"- {label.capitalize()}: {', '.join(values)}")
        out.append("")
    if rules.guidance:
        out += ["# Guidance", "", rules.guidance, ""]
    return "\n".join(out)


def _write(path: Path, text: str) -> None:
    parse(text, path)  # never save a file that would not load
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def add_value(path: Path, slug: str, attr: str, value: str) -> bool:
    """Append `value` to one `- Key:` list of client `slug`, editing only that line.
    Returns False when the value is already there."""
    if attr not in _LABELS:
        raise ValueError(f"unknown rule kind {attr!r}")
    value = value.strip()
    if not value or "," in value:
        raise ValueError(f"value {value!r} must be non-empty and contain no comma")
    rules = load(path)
    profile = rules.get(slug)
    if profile is None:
        raise ClientRulesError(f"{path}: no client {slug!r}")
    if plain(value) in {plain(v) for v in getattr(profile, attr)}:
        return False

    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.rstrip() == f"## {slug}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(("## ", "# "))), len(lines))
    label = _LABELS[attr]
    for i in range(start + 1, end):
        m = _KEY_LINE.match(lines[i].strip())
        if m and m.group(1).strip().lower() == label:
            existing = m.group(2).strip()
            lines[i] = f"- {label.capitalize()}: {existing + ', ' if existing else ''}{value}"
            break
    else:
        insert_at = end
        while insert_at > start + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        lines.insert(insert_at, f"- {label.capitalize()}: {value}")
    _write(path, "\n".join(lines) + "\n")
    return True


def add_client(path: Path, slug: str, description: str = "") -> bool:
    """Add an empty client section. Returns False when it already exists."""
    slug = slug.strip()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", slug):
        raise ValueError(f"client name {slug!r} must be lowercase letters, digits, '-' or '_'")
    rules = load(path)
    if rules.get(slug) is not None:
        return False
    block = [f"## {slug}"] + ([description.strip(), ""] if description.strip() else [""])
    if not path.exists():
        _write(path, "\n".join(["# Clients", ""] + block) + "\n")
        return True
    lines = path.read_text(encoding="utf-8").splitlines()
    if not any(l.rstrip().lower() == "# clients" for l in lines):
        lines = ["# Clients", ""] + lines
    guidance_at = next((i for i, l in enumerate(lines) if l.rstrip().lower() == "# guidance"), len(lines))
    head = lines[:guidance_at]
    while head and not head[-1].strip():
        head.pop()
    lines = head + [""] + block + lines[guidance_at:]
    _write(path, "\n".join(lines).rstrip("\n") + "\n")
    return True


# ---------------------------------------------------------------------------
# Suggestions waiting for the user's yes/no.

@dataclass
class Suggestion:
    id: int
    slug: str
    kind: str  # "person" | "term" | "domain" | "client"
    value: str
    meeting: str = ""
    date: str = ""
    status: str = "pending"  # "pending" | "accepted" | "rejected"
    extra: dict = field(default_factory=dict)


def pending_path(rules_path: Path) -> Path:
    return rules_path.with_name(rules_path.stem + ".pending.json")


def load_suggestions(rules_path: Path) -> list[Suggestion]:
    p = pending_path(rules_path)
    if not p.exists():
        return []
    return [Suggestion(**row) for row in json.loads(p.read_text(encoding="utf-8"))]


def save_suggestions(rules_path: Path, items: list[Suggestion]) -> None:
    p = pending_path(rules_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps([s.__dict__ for s in items], indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def queue_suggestions(rules_path: Path, new: list[tuple[str, str, str]], meeting: str, date: str) -> int:
    """Queue (slug, kind, value) items. Anything already queued, accepted or
    rejected before is skipped, so a rejected clue is not proposed again."""
    items = load_suggestions(rules_path)
    seen = {(s.slug, s.kind, plain(s.value)) for s in items}
    next_id = max((s.id for s in items), default=0) + 1
    added = 0
    for slug, kind, value in new:
        key = (slug, kind, plain(value))
        if key in seen:
            continue
        seen.add(key)
        items.append(Suggestion(id=next_id, slug=slug, kind=kind, value=value.strip(), meeting=meeting, date=date))
        next_id += 1
        added += 1
    if added:
        save_suggestions(rules_path, items)
    return added
