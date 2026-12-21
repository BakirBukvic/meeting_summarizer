from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .config import Config

log = logging.getLogger(__name__)


@dataclass
class Voice:
    name: str
    embedding: list[float]                       # legacy mean-of-samples; kept for backwards compat
    samples: list[str] = field(default_factory=list)
    # Per-sample embeddings: parallel list to `samples`. Match against best-of-samples
    # instead of the mean centroid, so a single contaminated sample can't poison the
    # voice's match score for everything else. Lazy-populated on demand.
    sample_embeddings: list[list[float]] = field(default_factory=list)
    notes: str = ""


@dataclass
class PendingVoice:
    id: str
    embedding: list[float]
    samples: list[str] = field(default_factory=list)
    meetings: list[dict] = field(default_factory=list)
    first_seen: str = ""
    last_seen: str = ""


def _slug(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_") or "voice"


def _write_atomic(path: Path, text: str) -> None:
    """Tmp-write + os.replace. POSIX rename is atomic on the same filesystem,
    so a torn write can never produce a half-written `library.json` that the
    next `_load` would silently treat as empty. Required because the daemon
    and the voices CLI/web UI can write voice JSON files concurrently."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _cosine(a, b) -> float:
    import numpy as np
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    denom = (float(np.linalg.norm(a)) * float(np.linalg.norm(b))) + 1e-9
    return float(np.dot(a, b) / denom)


def _embed_clip(audio_path: Path, cfg: Config):
    import numpy as np
    import soundfile as sf
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    import torchaudio.functional as AF

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        t = torch.from_numpy(mono).unsqueeze(0)
        t = AF.resample(t, sr, 16000)
        mono = t.squeeze(0).numpy()
        sr = 16000

    if cfg.diarization_device.startswith("cuda") and torch.cuda.is_available():
        device = "cuda:0" if cfg.diarization_device == "cuda" else cfg.diarization_device
    else:
        device = "cpu"
    classifier = EncoderClassifier.from_hparams(
        source=cfg.speaker_embedding_model,
        run_opts={"device": device},
        savedir=str(cfg.cache_dir / "speechbrain" / cfg.speaker_embedding_model.replace("/", "_")),
    )
    with torch.no_grad():
        emb = classifier.encode_batch(torch.from_numpy(mono).unsqueeze(0).to(device)).squeeze().cpu().numpy()
    n = float(np.linalg.norm(emb))
    return (emb / (n + 1e-9)).astype("float32")


def write_clip_from_window(audio_src: Path, start: float, end: float, dest: Path,
                           side: str | None = None) -> bool:
    """Use ffmpeg to clip audio to a short WAV. Returns True on success."""
    if side not in {None, "L", "R"}:
        raise ValueError(f"invalid audio side: {side!r}")
    if shutil.which("ffmpeg") is None:
        log.warning("ffmpeg missing; cannot extract voice clip")
        return False
    duration = max(0.5, end - start)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Put -ss/-t after -i. With long FLAC inputs, input-side seeking can
    # produce header-only WAV files for some valid windows.
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(audio_src),
        "-ss", f"{start:.2f}",
        "-t", f"{duration:.2f}",
        *(["-af", f"pan=mono|c0=c{'0' if side == 'L' else '1'}"] if side in {"L", "R"} else []),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(dest),
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL)
    return r.returncode == 0 and dest.exists() and dest.stat().st_size > 1024


class VoiceLibrary:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = cfg.voices_dir / "library.json"
        self.samples_dir = cfg.voices_dir / "samples"
        self.pending_path = cfg.voices_dir / "pending.json"
        self.pending_samples_dir = cfg.voices_dir / "pending_samples"
        self.cfg.ensure_dirs()
        self.voices: list[Voice] = []
        self.pending: list[PendingVoice] = []
        self._load()
        self._load_pending()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            # Don't silently empty — the next save() would wipe the on-disk
            # library forever. Quarantine the corrupt file with a timestamped
            # suffix and raise so the caller knows recovery is needed.
            ts = time.strftime("%Y%m%d-%H%M%S")
            quarantine = self.path.with_suffix(f".corrupt-{ts}.json")
            try:
                self.path.rename(quarantine)
            except OSError:
                pass
            log.error("voice library is corrupt (%s); quarantined → %s", e, quarantine)
            raise RuntimeError(
                f"voice library {self.path} is corrupt; moved to {quarantine}. "
                "Restore from a backup under voices/backups/, or delete the quarantined file to start fresh."
            ) from e
        for v in data.get("voices", []):
            self.voices.append(Voice(**v))

    def save(self) -> None:
        _write_atomic(
            self.path,
            json.dumps({"voices": [asdict(v) for v in self.voices]}, indent=2),
        )

    def reset(self, *, backup: bool = True, delete_samples: bool = True) -> dict:
        """Clear the active known + pending voice library.

        When backup=True, active JSON indexes and sample folders are moved under
        voices/backups/<timestamp>/ before the fresh empty indexes are written.
        Meeting folders and their per-meeting voice clips are not touched.
        """
        ts = time.strftime("%Y%m%d-%H%M%S")
        backup_dir = self.cfg.voices_dir / "backups" / ts
        known_count = len(self.voices)
        pending_count = len(self.pending)
        sample_count = sum(1 for _ in self.samples_dir.rglob("*") if _.is_file()) if self.samples_dir.exists() else 0
        pending_sample_count = (
            sum(1 for _ in self.pending_samples_dir.rglob("*") if _.is_file())
            if self.pending_samples_dir.exists()
            else 0
        )

        paths: list[Path] = [self.path, self.pending_path]
        if delete_samples:
            paths.extend([self.samples_dir, self.pending_samples_dir])

        if backup:
            backup_dir.mkdir(parents=True, exist_ok=True)
            for path in paths:
                if not path.exists():
                    continue
                dest = backup_dir / path.name
                if dest.exists():
                    dest = backup_dir / f"{path.name}.{ts}"
                shutil.move(str(path), str(dest))
        else:
            for path in paths:
                if not path.exists():
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()

        self.voices = []
        self.pending = []
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.pending_samples_dir.mkdir(parents=True, exist_ok=True)
        self.save()
        self._save_pending()
        return {
            "backup_dir": str(backup_dir) if backup else "",
            "known": known_count,
            "pending": pending_count,
            "samples": sample_count,
            "pending_samples": pending_sample_count,
        }

    def _re_mean(self, voice: Voice) -> None:
        import numpy as np
        if not voice.samples:
            return
        embs = []
        for s in voice.samples:
            p = self.cfg.voices_dir / s if not Path(s).is_absolute() else Path(s)
            if p.exists():
                embs.append(_embed_clip(p, self.cfg))
        if embs:
            mean = np.stack(embs).mean(axis=0)
            voice.embedding = (mean / (float(np.linalg.norm(mean)) + 1e-9)).astype("float32").tolist()

    def add(self, name: str, source_clip: Path, notes: str = "") -> Voice:
        if not source_clip.exists():
            raise FileNotFoundError(source_clip)
        slug = _slug(name)
        ts = time.strftime("%Y%m%d-%H%M%S")
        suffix = source_clip.suffix.lower() or ".wav"
        if suffix not in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}:
            suffix = ".wav"
        dest_name = f"{slug}_{ts}{suffix}"
        dest = self.samples_dir / dest_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_clip, dest)

        rel = f"samples/{dest_name}"
        existing = next((v for v in self.voices if v.name == name), None)
        if existing is None:
            emb = _embed_clip(dest, self.cfg)
            voice = Voice(name=name, embedding=emb.tolist(), samples=[rel], notes=notes)
            self.voices.append(voice)
        else:
            existing.samples.append(rel)
            if notes:
                existing.notes = notes
            self._re_mean(existing)
            voice = existing
        self.save()
        return voice

    def remove(self, name: str) -> bool:
        before = len(self.voices)
        self.voices = [v for v in self.voices if v.name != name]
        self.save()
        return len(self.voices) < before

    def rename(self, old_name: str, new_name: str) -> bool:
        """Rename a known voice. Caller is responsible for relabeling past meeting
        transcripts (use voices_web._retroactive_relabel_name)."""
        old_name = old_name.strip()
        new_name = new_name.strip()
        if not old_name or not new_name or old_name == new_name:
            return False
        v = next((x for x in self.voices if x.name == old_name), None)
        if v is None:
            return False
        # If new_name already exists, merge samples + re-mean embedding.
        existing = next((x for x in self.voices if x.name == new_name), None)
        if existing is not None and existing is not v:
            existing.samples.extend(v.samples)
            self._re_mean(existing)
            self.voices = [x for x in self.voices if x is not v]
        else:
            v.name = new_name
        self.save()
        return True

    def list_names(self) -> list[str]:
        return [v.name for v in self.voices]

    def reassign_sample(self, source_clip: Path, from_name: str, to_name: str) -> bool:
        """Active-learning: when the user corrects 'this clip is actually X, not Y',
        move the sample from voice Y to voice X. Y's contaminating sample is
        removed; X gains a real sample. Both voices' sample_embeddings get rebuilt
        on next match.
        """
        if not source_clip.exists():
            return False
        from_v = next((v for v in self.voices if v.name == from_name), None)
        to_v = next((v for v in self.voices if v.name == to_name), None)
        if from_v is None and to_v is None:
            return False
        # Locate the sample inside from_v by content match (path or stem) — but
        # for active-learning use we usually pass an absolute path; copy into
        # to_v's samples and remove the matching entry from from_v.
        try:
            slug = _slug(to_name)
            ts = time.strftime("%Y%m%d-%H%M%S")
            dest_name = f"{slug}_{ts}{source_clip.suffix or '.wav'}"
            dest = self.samples_dir / dest_name
            self.samples_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_clip, dest)
        except OSError as e:
            log.warning("reassign_sample copy failed: %s", e)
            return False
        rel = f"samples/{dest_name}"
        if to_v is None:
            # New voice
            emb = _embed_clip(dest, self.cfg)
            to_v = Voice(
                name=to_name, embedding=emb.tolist(),
                samples=[rel], sample_embeddings=[emb.tolist()], notes="",
            )
            self.voices.append(to_v)
        else:
            to_v.samples.append(rel)
            # Force re-compute of per-sample embeddings on next match
            to_v.sample_embeddings = []
        # Remove a similar-stem sample from from_v if any
        if from_v is not None:
            stem = source_clip.stem
            kept_samples: list[str] = []
            removed = False
            for s in from_v.samples:
                if not removed and stem in s:
                    p = self.cfg.voices_dir / s
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    removed = True
                    continue
                kept_samples.append(s)
            from_v.samples = kept_samples
            from_v.sample_embeddings = []  # rebuild on next match
            # If voice has no samples left, remove it entirely
            if not from_v.samples:
                self.voices = [v for v in self.voices if v is not from_v]
        self.save()
        return True

    def best_match(self, embedding: Sequence[float]) -> tuple[str | None, float]:
        """Per-sample best-of matching. For each named voice, score this embedding
        against every individual sample's embedding and take the MAX. Robust to
        contamination — one bad sample doesn't drag the centroid in a wrong
        direction. Falls back to legacy `voice.embedding` (mean) if per-sample
        embeddings haven't been populated yet for that voice.
        """
        if not self.voices:
            return None, 0.0
        best_name: str | None = None
        best_score = -1.0
        for v in self.voices:
            self._ensure_sample_embeddings(v)
            if v.sample_embeddings:
                # Best-of-samples — what the new system uses.
                v_score = max(_cosine(embedding, e) for e in v.sample_embeddings)
            else:
                # No per-sample data (no clips on disk) — fall back to mean.
                v_score = _cosine(embedding, v.embedding) if v.embedding else 0.0
            if v_score > best_score:
                best_score = v_score
                best_name = v.name
        return best_name, best_score

    def _ensure_sample_embeddings(self, v: Voice) -> None:
        """Compute (and persist) per-sample embeddings if missing or stale."""
        import numpy as np
        if len(v.sample_embeddings) == len(v.samples) and v.sample_embeddings:
            return  # already populated
        embs: list[list[float]] = []
        for s in v.samples:
            p = self.cfg.voices_dir / s if not Path(s).is_absolute() else Path(s)
            if not p.exists():
                continue
            try:
                e = _embed_clip(p, self.cfg)
                embs.append(e.tolist() if hasattr(e, "tolist") else list(e))
            except Exception as exc:
                log.warning("failed to embed sample %s: %s", p, exc)
        if embs:
            v.sample_embeddings = embs
            self.save()

    # ---- Pending voices (cross-meeting, unnamed) ----

    def _load_pending(self) -> None:
        if not self.pending_path.exists():
            return
        try:
            data = json.loads(self.pending_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            ts = time.strftime("%Y%m%d-%H%M%S")
            quarantine = self.pending_path.with_suffix(f".corrupt-{ts}.json")
            try:
                self.pending_path.rename(quarantine)
            except OSError:
                pass
            log.error("pending voice index is corrupt (%s); quarantined → %s", e, quarantine)
            raise RuntimeError(
                f"pending voice index {self.pending_path} is corrupt; moved to {quarantine}. "
                "Delete the quarantined file to start the pending list fresh."
            ) from e
        for v in data.get("voices", []):
            self.pending.append(PendingVoice(**v))

    def _save_pending(self) -> None:
        _write_atomic(
            self.pending_path,
            json.dumps({"voices": [asdict(v) for v in self.pending]}, indent=2),
        )

    def _next_pending_id(self) -> str:
        used = set()
        for p in self.pending:
            if p.id.startswith("voice_"):
                try:
                    used.add(int(p.id.split("_", 1)[1]))
                except ValueError:
                    pass
        n = 1
        while n in used:
            n += 1
        return f"voice_{n}"

    def best_match_pending(
        self, embedding: Sequence[float], exclude_ids: set[str] | None = None
    ) -> tuple[str | None, float]:
        if not self.pending:
            return None, 0.0
        best_id: str | None = None
        best_score = -1.0
        for p in self.pending:
            if exclude_ids and p.id in exclude_ids:
                continue
            score = _cosine(embedding, p.embedding)
            if score > best_score:
                best_score = score
                best_id = p.id
        return best_id, best_score

    def match_or_register_pending(
        self,
        embedding: Sequence[float],
        meeting_path: Path,
        original_label: str,
        clip_path: Path | None,
        threshold: float,
        timestamp: str,
        exclude_ids: set[str] | None = None,
    ) -> str:
        """Return a stable voice id (creating a new pending entry if needed)."""
        import numpy as np

        match_id, score = self.best_match_pending(embedding, exclude_ids=exclude_ids)

        def copy_sample(prefix: str) -> str | None:
            if clip_path is None or not clip_path.exists():
                return None
            self.pending_samples_dir.mkdir(parents=True, exist_ok=True)
            dest_name = f"{prefix}_{Path(meeting_path).name}_{clip_path.name}"
            dest = self.pending_samples_dir / dest_name
            try:
                shutil.copy2(clip_path, dest)
                return f"pending_samples/{dest_name}"
            except OSError as e:
                log.warning("could not copy pending sample %s: %s", clip_path, e)
                return None

        if match_id and score >= threshold:
            voice = next(p for p in self.pending if p.id == match_id)
            previous_count = max(1, len(voice.meetings))
            new_clip_rel = copy_sample(match_id)
            voice.meetings.append(
                {"path": str(meeting_path), "label": original_label, "started_at": timestamp}
            )
            if new_clip_rel:
                voice.samples.append(new_clip_rel)
            voice.last_seen = timestamp
            # Update mean embedding (running average across saved embedding + new one).
            existing = np.asarray(voice.embedding, dtype="float32")
            new = np.asarray(embedding, dtype="float32")
            mean = (existing * previous_count + new) / (previous_count + 1)
            voice.embedding = (mean / (float(np.linalg.norm(mean)) + 1e-9)).tolist()
            self._save_pending()
            return voice.id

        new_id = self._next_pending_id()
        new_clip_rel = copy_sample(new_id)
        pv = PendingVoice(
            id=new_id,
            embedding=list(embedding),
            samples=[new_clip_rel] if new_clip_rel else [],
            meetings=[{"path": str(meeting_path), "label": original_label, "started_at": timestamp}],
            first_seen=timestamp,
            last_seen=timestamp,
        )
        self.pending.append(pv)
        self._save_pending()
        return new_id

    def list_pending(self) -> list[PendingVoice]:
        return list(self.pending)

    def promote_pending(self, voice_id: str, name: str) -> Voice:
        """Move a pending voice into the named library. Returns the new Voice.

        Stage-then-commit:
        1. Copy every sample to the named samples/ dir. If any copy fails, roll back
           by unlinking the staged copies so we never leave the library half-populated.
        2. Only after all copies succeed do we mutate the named voice + write
           `library.json` (additive — gaining the voice).
        3. THEN drop from pending + write `pending.json` (destructive).
        4. If pending-save fails after library-save, the voice exists in both
           places — the next save() cycle clears that. Acceptable: pending duplicate
           &gt; lost voice.
        """
        pv = next((p for p in self.pending if p.id == voice_id), None)
        if pv is None:
            raise KeyError(f"no pending voice with id={voice_id}")

        staged: list[tuple[Path, str]] = []  # (dest_path, rel_path)
        try:
            self.samples_dir.mkdir(parents=True, exist_ok=True)
            for rel in pv.samples:
                src = self.cfg.voices_dir / rel
                if not src.exists():
                    continue
                dest_name = f"{_slug(name)}_{src.name}"
                dest = self.samples_dir / dest_name
                shutil.copy2(src, dest)
                staged.append((dest, f"samples/{dest_name}"))
        except Exception:
            # Roll back partial staging so the named samples dir doesn't grow
            # orphan files on a half-failed promote.
            for dest, _ in staged:
                try:
                    dest.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        moved_samples = [rel for _, rel in staged]
        existing = next((v for v in self.voices if v.name == name), None)
        if existing is None:
            voice = Voice(name=name, embedding=list(pv.embedding), samples=moved_samples)
            self.voices.append(voice)
        else:
            existing.samples.extend(moved_samples)
            self._re_mean(existing)
            voice = existing
        # Library first (additive). Pending second (destructive).
        self.save()
        self.pending = [p for p in self.pending if p.id != voice_id]
        self._save_pending()
        return voice

    def relabel_meetings_for(self, voice_id: str, new_label: str) -> int:
        """Retroactively replace `voice_id` with `new_label` in every meeting where it appeared.

        Updates transcript.md and meta.json. Best-effort; idempotent.
        Returns the number of meetings touched.
        """
        pv = next((p for p in self.pending if p.id == voice_id), None)
        meetings: list[dict] = pv.meetings if pv else []
        # If the pending voice was already promoted, recover meetings from its samples paths.
        if not meetings:
            voice = next((v for v in self.voices if v.name == new_label), None)
            # Promotion has already wiped pending; nothing to retro-update if we don't know paths.
            return 0
        touched = 0
        for m in meetings:
            mpath = Path(m["path"])
            if not mpath.exists():
                continue
            transcript = mpath / "transcript.md"
            meta = mpath / "meta.json"
            if transcript.exists():
                text = transcript.read_text(encoding="utf-8")
                # Replace headings and references both as exact word + label form ("voice_4" or original anonymous label).
                replacements = [voice_id, m.get("label") or ""]
                changed = False
                for old in replacements:
                    if not old:
                        continue
                    if old in text:
                        text = text.replace(old, new_label)
                        changed = True
                if changed:
                    transcript.write_text(text, encoding="utf-8")
                    touched += 1
            if meta.exists():
                try:
                    md = json.loads(meta.read_text(encoding="utf-8"))
                    for entry in md.get("speakers", []):
                        if entry.get("label") in (voice_id, m.get("label")):
                            entry["label"] = new_label
                    for entry in md.get("voice_clips", []):
                        if entry.get("label") in (voice_id, m.get("label")):
                            entry["label"] = new_label
                    meta.write_text(json.dumps(md, indent=2), encoding="utf-8")
                except json.JSONDecodeError:
                    pass
        return touched
