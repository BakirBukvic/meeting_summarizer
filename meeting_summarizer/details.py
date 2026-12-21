"""What the user says about a meeting while it is recorded: clients, people, a note.

The details window (details_window.py) writes them next to the recording as
`<recording>.details.json`. Processing reads that file: the first client is where
the meeting is filed, so the LLM is not asked to guess, and the people and the
note are given to the LLM that writes the title and the notes. They end up in the
meeting folder as `details.md` and in `meta.json`.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]*")


class DetailsError(ValueError):
    """A details file that cannot be used. Raised instead of filing the meeting
    as if the user had said nothing."""


@dataclass(frozen=True)
class MeetingDetails:
    clients: tuple[str, ...] = ()  # client slugs, in the order ticked; the first is the folder
    people: tuple[str, ...] = ()
    note: str = ""

    @property
    def empty(self) -> bool:
        return not (self.clients or self.people or self.note.strip())

    def to_dict(self) -> dict:
        return {"clients": list(self.clients), "people": list(self.people), "note": self.note}


def _names(value: object, what: str, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise DetailsError(f"{where}: {what} must be a list of names")
    out: list[str] = []
    for v in value:
        v = " ".join(v.split())
        if v and v not in out:
            out.append(v)
    return tuple(out)


def build(clients: object, people: object, note: object, where: str = "meeting details") -> MeetingDetails:
    clients_t = _names(clients, "clients", where)
    for slug in clients_t:
        if not _SLUG.fullmatch(slug):
            raise DetailsError(f"{where}: client {slug!r} must be a client name from the rules file (lowercase letters, digits, '-' or '_')")
    if not isinstance(note, str):
        raise DetailsError(f"{where}: note must be text")
    return MeetingDetails(clients=clients_t, people=_names(people, "people", where), note=note.strip())


def sidecar(audio_path: Path) -> Path:
    """Where the details of the recording `audio_path` are kept until it is processed."""
    return audio_path.with_name(audio_path.stem + ".details.json")


def active_sidecar(session_file: Path) -> Path | None:
    """Details file of the recording that is running now, or None when nothing records."""
    try:
        state = json.loads(session_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise DetailsError(f"{session_file}: cannot read the running recording ({exc})") from exc
    audio = state.get("audio_path")
    if not audio:
        raise DetailsError(f"{session_file}: no audio_path in the running recording")
    return sidecar(Path(audio))


def load(path: Path) -> MeetingDetails:
    """Read a details file. A missing file means the user said nothing; a file that
    cannot be read or understood raises."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return MeetingDetails()
    except (OSError, ValueError) as exc:
        raise DetailsError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DetailsError(f"{path}: expected an object with clients, people and note")
    return build(data.get("clients", []), data.get("people", []), data.get("note", ""), str(path))


def save(path: Path, details: MeetingDetails) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(details.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def from_meta(meeting_dir: Path) -> MeetingDetails:
    """Details saved with a finished meeting (meta.json), for notes written later."""
    try:
        meta = json.loads((meeting_dir / "meta.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return MeetingDetails()
    except (OSError, ValueError) as exc:
        raise DetailsError(f"{meeting_dir / 'meta.json'}: {exc}") from exc
    saved = meta.get("details")
    if not saved:
        return MeetingDetails()
    return build(saved.get("clients", []), saved.get("people", []), saved.get("note", ""), str(meeting_dir / "meta.json"))


def context_block(details: MeetingDetails) -> str:
    """Text for an LLM prompt. Empty when the user said nothing."""
    if details.empty:
        return ""
    lines = ["Facts stated by the person who recorded this meeting. Treat them as true:"]
    if details.clients:
        lines.append(f"- Client: {', '.join(details.clients)}")
    if details.people:
        lines.append(f"- People in the meeting: {', '.join(details.people)}")
    if details.note.strip():
        lines.append("- Note about the meeting: " + " ".join(details.note.split()))
    return "\n".join(lines)


def markdown(details: MeetingDetails) -> str:
    """`details.md` in the meeting folder."""
    out = ["# Meeting details", ""]
    if details.clients:
        out += ["## Clients", "", *[f"- {c}" for c in details.clients], ""]
    if details.people:
        out += ["## People", "", *[f"- {p}" for p in details.people], ""]
    if details.note.strip():
        out += ["## Note", "", details.note.strip(), ""]
    return "\n".join(out)


def attendees_markdown(details: MeetingDetails) -> str:
    return "# Attendees\n\n" + "\n".join(f"- {p}" for p in details.people) + "\n"
