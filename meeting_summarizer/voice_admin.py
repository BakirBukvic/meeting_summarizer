from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .config import Config
from .meeting_dirs import iter_meeting_dirs
from .voices import VoiceLibrary, _slug


VOICE_ID_RE = re.compile(r"^voice_\d+$")


@dataclass
class RescanEvent:
    meeting: str
    label: str
    pending_id: str
    clip: str
    matched_name: str | None = None
    matched_score: float = 0.0


@dataclass
class RescanReport:
    seen: int = 0
    registered: int = 0
    matched_named: int = 0
    skipped_named: int = 0
    skipped_empty: int = 0
    skipped_duplicate: int = 0
    missing_root: bool = False
    events: list[RescanEvent] = field(default_factory=list)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _is_anonymous(label: str) -> bool:
    return bool(VOICE_ID_RE.match(label.strip()))


def _candidate_clip_paths(meeting_dir: Path, raw_label: str, current_label: str, clip: str | None) -> Iterable[Path]:
    voices_dir = meeting_dir / "voices"
    if clip:
        yield meeting_dir / clip
    for label in (current_label, raw_label):
        if not label:
            continue
        yield voices_dir / f"{_slug(label)}.wav"
        yield voices_dir / f"{label}.wav"


def _existing_clip(meeting_dir: Path, raw_label: str, current_label: str, clip: str | None) -> Path | None:
    seen: set[Path] = set()
    for candidate in _candidate_clip_paths(meeting_dir, raw_label, current_label, clip):
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _voice_entries(meeting_dir: Path) -> Iterable[dict[str, Any]]:
    emb_entries = _read_json(meeting_dir / ".voice_embeddings.json", [])
    if not isinstance(emb_entries, list):
        return

    meta = _read_json(meeting_dir / "meta.json", {})
    if not isinstance(meta, dict):
        meta = {}
    voice_clips = meta.get("voice_clips") if isinstance(meta.get("voice_clips"), list) else []
    started_at = str(meta.get("started_at") or meeting_dir.name)

    for idx, entry in enumerate(emb_entries):
        if not isinstance(entry, dict):
            continue
        raw_label = str(entry.get("label") or "").strip()
        meta_clip = voice_clips[idx] if idx < len(voice_clips) and isinstance(voice_clips[idx], dict) else {}
        current_label = str(meta_clip.get("label") or raw_label).strip()
        clip_rel = str(entry.get("clip") or meta_clip.get("clip") or "").strip() or None
        yield {
            "label": current_label or raw_label,
            "raw_label": raw_label or current_label,
            "embedding": entry.get("embedding") or [],
            "clip_path": _existing_clip(meeting_dir, raw_label, current_label, clip_rel),
            "started_at": str(entry.get("started_at") or started_at),
        }


def rescan_meetings(
    cfg: Config,
    *,
    include_named: bool = False,
    separate: bool = False,
    threshold: float | None = None,
) -> RescanReport:
    """Rebuild pending voices from meeting-level embedding files.

    include_named=True is the recovery path after bad auto-labels: it sends
    clusters currently labeled as real names back to the review UI.
    separate=True creates one pending row per cluster for audit; otherwise similar
    clusters are grouped using the pending voice threshold.
    """
    report = RescanReport()
    root = cfg.storage_root
    if not root.exists():
        report.missing_root = True
        return report

    lib = VoiceLibrary(cfg)
    threshold = cfg.voice_match_threshold if threshold is None else threshold
    processed: set[tuple[str, str, str]] = set()

    for meeting_dir in iter_meeting_dirs(root):
        for entry in _voice_entries(meeting_dir):
            report.seen += 1
            label = entry["label"]
            raw_label = entry["raw_label"]
            emb = entry["embedding"]
            if not emb:
                report.skipped_empty += 1
                continue
            if not include_named and not (_is_anonymous(label) or _is_anonymous(raw_label)):
                report.skipped_named += 1
                continue
            clip_path = entry["clip_path"]
            dedupe_key = (str(meeting_dir), label, str(clip_path or ""))
            if dedupe_key in processed:
                report.skipped_duplicate += 1
                continue
            processed.add(dedupe_key)

            named, score = lib.best_match(emb)
            if named and score >= threshold and not separate:
                report.matched_named += 1
                continue

            pending_id = lib.match_or_register_pending(
                emb,
                meeting_dir,
                label,
                clip_path,
                threshold=2.0 if separate else threshold,
                timestamp=entry["started_at"],
            )
            report.registered += 1
            report.events.append(
                RescanEvent(
                    meeting=meeting_dir.name,
                    label=label,
                    pending_id=pending_id,
                    clip=str(clip_path.relative_to(meeting_dir)) if clip_path else "",
                    matched_name=named,
                    matched_score=round(float(score), 3),
                )
            )
    return report
