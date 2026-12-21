from __future__ import annotations

import datetime as dt
import gc
import json
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import llm
from .attendees import attendees_hint_from_texts
from .details import MeetingDetails, attendees_markdown, context_block, markdown as details_markdown
from .config import Config
from .diarize import refine_with_words, relabel_clusters
from .enrich import enrich_redacted_transcript, write_meeting_notes
from .naming import detect_company, name_meeting
from .proc_lock import pipeline_lock

from .screenshot_ocr import build_entries, inject_into_transcript, ocr_screenshot
from .redact import redact_transcript
from .transcribe import (
    TranscriptResult,
    assign_speakers,
    diarize,
    render_markdown,
    transcribe,
)
from .correct import correct_segments
from .translate import translate_segments
from .review import review_redacted_transcript
from .voices import VoiceLibrary, write_clip_from_window

log = logging.getLogger(__name__)


@dataclass
class SessionState:
    started_at: str
    audio_path: str
    work_dir: str
    screenshots: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "SessionState":
        return cls(**json.loads(s))


def _unload_ollama(cfg: Config) -> None:
    """Force-evict the naming model from VRAM before whisper allocates.

    Best-effort: the `ollama` CLI may be missing, the daemon may be unreachable,
    or no model may be loaded. Any failure is logged at warning and ignored;
    the worst case is whisper still has to fight ollama for VRAM as before.
    """
    # Only models served by Ollama hold local VRAM; hosted ones are left alone.
    models = llm.ollama_models(cfg, {
        "naming": cfg.naming_model,
        "translate": cfg.translate_model,
        "summary": cfg.summary_model,
        "enrich": cfg.enrich_model,
        "conclusions": cfg.conclusions_model,
        "ocr": cfg.ocr_model,
    })
    for model in models:
        try:
            subprocess.run(
                ["ollama", "stop", model],
                check=False, capture_output=True, timeout=10,
            )
            log.info("ollama: requested unload of %s before whisper", model)
        except Exception:
            log.warning("ollama unload skipped for %s", model, exc_info=True)


def _is_cuda_oom(exc: BaseException) -> bool:
    # ctranslate2: "CUDA failed with error out of memory"; torch: "CUDA out of memory".
    return "out of memory" in str(exc).lower()


def _retry_cuda_oom(fn, what: str, cfg: Config):
    """Run a GPU step, retrying on CUDA OOM.

    Another GPU process can hold VRAM when a
    meeting finalizes. Waiting and retrying beats losing the meeting. Non-OOM errors,
    and an OOM on the last attempt, re-raise so the failure stays loud.
    """
    attempts = max(0, cfg.gpu_oom_retries) + 1
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_cuda_oom(exc) or attempt == attempts:
                raise
            log.warning(
                "%s: CUDA out of memory (attempt %d/%d); freeing VRAM, retrying in %.0fs",
                what, attempt, attempts, cfg.gpu_oom_wait_s,
            )
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                log.warning("torch.cuda.empty_cache failed", exc_info=True)
            _unload_ollama(cfg)
            time.sleep(cfg.gpu_oom_wait_s)
    raise AssertionError("unreachable: loop returns or raises")


def _unique_dir(base: Path) -> Path:
    if not base.exists():
        return base
    i = 2
    while True:
        cand = base.with_name(f"{base.name}-{i}")
        if not cand.exists():
            return cand
        i += 1


def _timestamped_screenshot_path(target: Path, src: Path) -> Path:
    try:
        taken_at = dt.datetime.fromtimestamp(src.stat().st_mtime)
    except OSError:
        taken_at = dt.datetime.now()
    stamp = taken_at.strftime("%Y-%m-%d_%H-%M-%S")
    suffix = src.suffix.lower() or ".png"
    base = target / f"screenshot-{stamp}{suffix}"
    if not base.exists():
        return base
    i = 2
    while True:
        cand = target / f"screenshot-{stamp}-{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def _attendees_template() -> str:
    return (
        "# Attendees\n\n"
        "<!-- Fill in manually. One per line. -->\n\n"
        "- \n"
    )


def _join_segments_text(result: TranscriptResult) -> str:
    return "\n".join(seg.text for seg in result.segments if seg.text.strip())


def _slug(label: str) -> str:
    return label.lower().replace(" ", "_")


# Whisper conflates Bosnian/Croatian/Serbian into a single Balkan cluster — group them
# under one filename label so the secondary file is predictable for the user.
_BALKAN = {"bs", "hr", "sr"}


def _secondary_filename(source_lang: str) -> str:
    if source_lang in _BALKAN:
        return "bosnian_transcription.md"
    return f"transcript.{source_lang}.md"


def _company_directory(company_slug: str) -> str:
    slug = (company_slug or "").strip()
    if not slug or slug.upper() == "UNFOUND":
        return "_unfound"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in slug.lower())
    return safe.strip("-_") or "_unfound"


def finalize(
    audio_path: Path, screenshots: list[Path], cfg: Config, started_at: dt.datetime,
    details: MeetingDetails | None = None,
) -> Path:
    """Run the pipeline for one recording, one recording at a time across processes.

    `details` is what the user said about the meeting (clients, people, note).

    Two daemons (or daemon + manual `process FILE`) running finalize at the same
    time would each load the speech and LLM models and run out of memory. The
    second waits up to an hour for the first; the OS frees the lock if the
    holder dies.
    """
    with pipeline_lock(cfg.state_dir / "pipeline.lock", timeout_s=3600):
        return _finalize_locked(audio_path, screenshots, cfg, started_at, details or MeetingDetails())


def _finalize_locked(
    audio_path: Path, screenshots: list[Path], cfg: Config, started_at: dt.datetime, details: MeetingDetails,
) -> Path:
    log.info("finalizing meeting from %s", audio_path)
    if not details.empty:
        log.info("details from the user: clients=%s people=%d note=%s",
                 list(details.clients), len(details.people), "yes" if details.note else "no")

    # Free VRAM before whisper allocates: ollama keeps qwen3:8b warm (~16 GB) which
    # combined with whisper-large-v3 (~5 GB) and any other GPU process can OOM a 24 GB card.
    # Ollama auto-reloads on the next /api/generate call (naming/translate/redact).
    if cfg.asr_backend == "whisper":
        _unload_ollama(cfg)

    result = _retry_cuda_oom(lambda: transcribe(audio_path, cfg), "whisper transcribe", cfg)

    # LLM correction pass on the source-language transcript. Runs BEFORE translate so
    # any fixes (invented words → real words, phoneticized English → proper English,
    # etc.) propagate into both the source file (bosnian_transcription.md) and the
    # qwen-translated English transcript.md.
    qwen_corrected = False
    if (
        cfg.qwen_correct
        and result.secondary is not None
        and result.source_language
        and result.source_language != "en"
    ):
        try:
            n = correct_segments(result.secondary.segments, result.source_language, cfg)
            if n > 0:
                qwen_corrected = True
                log.info("qwen correct: rewrote %d source segments before translate", n)
        except Exception:
            log.exception("qwen correct failed; using raw whisper output")

    # Whisper task=translate is mediocre on Slavic langs (hr/bs/sr) — discard its
    # mangled English and rebuild the primary result from the source-language
    # secondary (much higher quality), translated segment-by-segment via qwen3.
    qwen_translated = False
    if (
        cfg.qwen_translate
        and result.is_translation
        and result.secondary is not None
        and result.source_language
        and result.source_language != "en"
    ):
        try:
            import copy as _copy
            # Snapshot source BEFORE in-place translation, otherwise the secondary
            # would be promoted-to-English with no source text left.
            source_copy = _copy.deepcopy(result.secondary)
            n = translate_segments(
                result.secondary.segments,
                source_lang=result.source_language,
                target_lang="en",
                cfg=cfg,
            )
            if n > 0:
                # The (formerly source) secondary is now English. Promote it to primary.
                # Word timestamps come from the transcribe pass, which is more accurate
                # for source audio than the translate pass anyway.
                result.segments = result.secondary.segments
                result.languages = ["en"]
                result.primary_language = "en"
                result.is_mixed = False
                # Reattach the snapshotted source as the secondary so the source-language
                # transcript file (e.g. bosnian_transcription.md) still gets written.
                result.secondary = source_copy
                qwen_translated = True
                log.info("qwen translate: rebuilt primary from %d translated source segments", n)
        except Exception:
            log.exception("qwen translate failed; falling back to whisper-translate output")

    diar = diarize(audio_path, cfg, result.segments)

    if (
        diar is not None
        and diar.clusters
        and result.words
        and cfg.diarize_backend == "ecapa"
    ):
        diar = refine_with_words(audio_path, diar, result.words, cfg)
    elif diar is not None and diar.clusters and result.words:
        log.info("word-level ECAPA diarization refinement skipped for %s backend", cfg.diarize_backend)

    # qwen translation/correction operate at segment.text level; the per-word tokens
    # (Word.text) still hold the raw whisper tokens. render_markdown prefers word-level
    # rendering when words exist — strip words now (after diarization used them) so
    # render falls back to seg.text on whichever side actually got rewritten.
    if qwen_translated:
        for seg in result.segments:
            seg.words = []
    if qwen_corrected and result.secondary is not None:
        for seg in result.secondary.segments:
            seg.words = []

    library = VoiceLibrary(cfg)
    cluster_match: list[dict] = []
    # Names matched against the voice library — fed to detect_company below, where a
    # known person settles the client outright.
    identified_speakers: list[str] = []

    # Phase 1: named library identification.
    if diar is not None and diar.clusters:
        rename: dict[str, str] = {}
        claimed_names: set[str] = set()
        for c in diar.clusters:
            name, score = library.best_match(c.embedding)
            if name in claimed_names and score >= cfg.voice_match_threshold:
                log.warning("refusing duplicate named voice %s for %s in one meeting", name, c.label)
                name = None
            cluster_match.append({"label": c.label, "match": name, "score": round(score, 3), "side": c.side})
            if name and score >= cfg.voice_match_threshold:
                claimed_names.add(name)
                identified_speakers.append(name)
                if name != c.label:
                    rename[c.label] = name
        if rename:
            log.info("named library matches: %s", rename)
            relabel_clusters(diar, rename)

    # OCR every screenshot from its src path BEFORE the meeting folder exists.
    # No "first screenshot is the roster" convention anymore (easy to forget):
    # we scan all OCR text for emails/domains and feed the union to detect_company.
    # Texts are reused later when assembling per-screenshot transcript blocks, so
    # this is the only OCR pass — never run twice on the same image.
    ocr_results: list[tuple[Path, str]] = []  # (src_path, ocr_text)
    for src in screenshots:
        if not src.exists():
            continue
        try:
            text = ocr_screenshot(src, cfg)
        except Exception:
            log.exception("OCR raised on %s; using empty text", src)
            text = ""
        ocr_results.append((src, text))
    attendees_hint = attendees_hint_from_texts([t for _, t in ocr_results])

    # Build target folder now (title doesn't depend on labels).
    full_text = _join_segments_text(result)
    title_obj = name_meeting(full_text, cfg, context_block(details))
    if details.clients:
        # The user named the client: file there, and do not ask the LLM to guess.
        company_slug = details.clients[0]
        log.info("client %s set by the user; detection skipped", company_slug)
    else:
        company_slug = detect_company(
            full_text,
            cfg,
            attendees_hint=attendees_hint,
            speaker_names=identified_speakers,
        )
    date_str = started_at.strftime("%Y-%m-%d")
    if result.is_translation:
        # Audio was non-English, transcript is English; tag both: `_<src>-en_`.
        lang_tag = f"{result.source_language}-en"
    elif result.is_mixed:
        lang_tag = "-".join(result.languages)
    else:
        lang_tag = result.primary_language
    folder_name = f"{title_obj.slug}_{lang_tag}_{date_str}__{company_slug}"
    company_dir = _company_directory(company_slug)
    target = _unique_dir(cfg.storage_root / company_dir / folder_name)
    target.mkdir(parents=True, exist_ok=True)

    # Optional: queue new clues about this client for the user to accept or reject.
    # Never changes the rules file by itself, and never blocks the meeting save.
    if cfg.clients_learn:
        try:
            from .client_learning import propose
            queued = propose(cfg, company_slug, full_text, attendees_hint, folder_name, date_str)
            if queued:
                log.info("client rules: %d new suggestion(s) queued; review with `meeting-summarizer clients pending`", queued)
        except Exception:
            log.exception("client rule suggestions failed (the meeting itself is unaffected)")

    # Preserve the source extension (mp3, flac, opus) so callers / players know the codec.
    final_audio = target / f"recording{audio_path.suffix or '.mp3'}"
    shutil.move(str(audio_path), str(final_audio))

    moved_screenshots: list[str] = []
    entry_items: list[tuple[Path, str, str]] = []  # (src_for_mtime, dest_name, ocr_text)
    for src, ocr_text in ocr_results:
        if not src.exists():
            continue
        dest = _timestamped_screenshot_path(target, src)
        try:
            shutil.copy2(src, dest)
            moved_screenshots.append(dest.name)
            entry_items.append((src, dest.name, ocr_text))
        except OSError as e:
            log.warning("could not copy screenshot %s: %s", src, e)

    screenshot_entries = build_entries(entry_items, started_at)

    # Write voice clips before pending matching so we can register samples.
    clip_paths_per_cluster: list[Path | None] = []
    if diar is not None and diar.clusters:
        clips_dir = target / "voices"
        for c in diar.clusters:
            slug = _slug(c.label)
            clip_path = clips_dir / f"{slug}.wav"
            ok = write_clip_from_window(final_audio, c.sample_window[0], c.sample_window[1], clip_path, side=c.side)
            clip_paths_per_cluster.append(clip_path if ok else None)

    # Phase 2: pending (cross-meeting) library — assign stable IDs to unmatched clusters.
    pending_rename: dict[str, str] = {}
    claimed_voice_ids: set[str] = set()
    if diar is not None and diar.clusters:
        named_voice_names = {v.name for v in library.voices}
        timestamp = started_at.isoformat(timespec="seconds")
        for c, clip_path in zip(diar.clusters, clip_paths_per_cluster):
            if c.label in named_voice_names:
                continue  # already promoted to a real name
            voice_id = library.match_or_register_pending(
                c.embedding,
                target,
                c.label,
                clip_path,
                threshold=cfg.voice_match_threshold,
                timestamp=timestamp,
                exclude_ids=claimed_voice_ids,
            )
            if voice_id in claimed_voice_ids:
                raise ValueError(f"duplicate pending voice ID {voice_id} in one meeting")
            claimed_voice_ids.add(voice_id)
            if voice_id and voice_id != c.label:
                pending_rename[c.label] = voice_id

    if pending_rename:
        log.info("pending library assignments: %s", pending_rename)
        relabel_clusters(diar, pending_rename)
        # Rename clip files on disk to match new label.
        if diar is not None and diar.clusters:
            new_paths: list[Path | None] = []
            clips_dir = target / "voices"
            for c, old_clip in zip(diar.clusters, clip_paths_per_cluster):
                if old_clip is None:
                    new_paths.append(None)
                    continue
                new_clip = clips_dir / f"{_slug(c.label)}.wav"
                if old_clip.exists() and old_clip != new_clip:
                    try:
                        old_clip.rename(new_clip)
                    except OSError as e:
                        log.warning("could not rename clip %s: %s", old_clip, e)
                        new_paths.append(old_clip)
                        continue
                new_paths.append(new_clip)
            clip_paths_per_cluster = new_paths

    # Phase 3: now that labels are final — write transcript + meta.
    assign_speakers(result.segments, diar)
    transcript_md = render_markdown(result, final_audio.name, diar=diar)
    transcript_md, injected = inject_into_transcript(transcript_md, screenshot_entries)
    if injected:
        log.info("injected %d screenshot OCR block(s) into transcript", injected)
    (target / "transcript.md").write_text(transcript_md, encoding="utf-8")
    (target / "attendees.md").write_text(
        attendees_markdown(details) if details.people else _attendees_template(), encoding="utf-8",
    )
    if not details.empty:
        (target / "details.md").write_text(details_markdown(details), encoding="utf-8")

    # Secondary source-language transcript (only when we translated non-English audio).
    secondary_filename: str | None = None
    if result.secondary is not None:
        assign_speakers(result.secondary.segments, diar)
        sec_md = render_markdown(result.secondary, final_audio.name, diar=diar)
        sec_md, sec_injected = inject_into_transcript(sec_md, screenshot_entries)
        if sec_injected:
            log.info("injected %d screenshot OCR block(s) into secondary transcript", sec_injected)
        secondary_filename = _secondary_filename(result.secondary.source_language)
        (target / secondary_filename).write_text(sec_md, encoding="utf-8")
        log.info("wrote secondary %s transcript: %s", result.secondary.source_language, secondary_filename)

    voice_clips_meta: list[dict] = []
    unknown_lines: list[str] = []
    named_names = {v.name for v in library.voices}
    if diar is not None and diar.clusters:
        for c, clip_path in zip(diar.clusters, clip_paths_per_cluster):
            slug = _slug(c.label)
            clip_rel = f"voices/{slug}.wav" if (clip_path and clip_path.exists()) else None
            entry = {
                "label": c.label,
                "side": c.side,
                "sample_start": c.sample_window[0],
                "sample_end": c.sample_window[1],
                "clip": clip_rel,
                "embedding": c.embedding,
            }
            voice_clips_meta.append(entry)
            if clip_rel and c.label not in named_names:
                unknown_lines.append(f"- `{c.label}` → `{clip_rel}`  (side: {c.side or '?'})")

    if unknown_lines:
        unknown_md = (
            "# Unknown voices\n\n"
            "Voices in this meeting that aren't yet named.\n"
            "Stable IDs (`voice_N`) follow the same person across meetings.\n\n"
            "Name them with:\n\n"
            "```\n"
            "meeting-summarizer voices pending     # list all\n"
            "meeting-summarizer voices name voice_4 \"Sarah\"\n"
            "meeting-summarizer voices review      # interactive\n"
            "```\n\n"
            + "\n".join(unknown_lines)
            + "\n"
        )
        (target / "unknown_voices.md").write_text(unknown_md, encoding="utf-8")

    meta = {
        "title": title_obj.title,
        "slug": title_obj.slug,
        "date": date_str,
        "started_at": started_at.isoformat(timespec="seconds"),
        "duration_seconds": result.duration,
        "primary_language": result.primary_language,
        "languages": result.languages,
        "is_mixed_language": result.is_mixed,
        "source_language": result.source_language or result.primary_language,
        "is_translation": result.is_translation,
        "secondary_transcript": secondary_filename,
        "audio_file": final_audio.name,
        "screenshots": moved_screenshots,
        "screenshot_ocr": [e.to_meta() for e in screenshot_entries],
        "attendees_hint": attendees_hint,
        "company_slug": company_slug,
        "client_source": "user" if details.clients else "detected",
        "details": None if details.empty else details.to_dict(),
        "company_directory": company_dir,
        "speakers": [
            {
                "label": cluster.label,
                "original_label": match["label"],
                "side": cluster.side,
                "match": match["match"],
                "score": match["score"],
            }
            for cluster, match in zip(diar.clusters if diar is not None else [], cluster_match)
        ],
        "voice_clips": [{"label": v["label"], "clip": v["clip"], "side": v["side"]} for v in voice_clips_meta],
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    (target / ".voice_embeddings.json").write_text(
        json.dumps(
            [
                {
                    "label": v["label"],
                    "embedding": v["embedding"],
                    "clip": v["clip"],
                    "side": v["side"],
                    "sample_start": v["sample_start"],
                    "sample_end": v["sample_end"],
                }
                for v in voice_clips_meta
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    log.info("meeting saved at %s", target)

    # Final stage: auto-redact. Runs on the English transcript.md regardless of source language.
    # Non-destructive: original is untouched; outputs transcript.redacted.md + redaction_report.json.
    if cfg.auto_redact:
        try:
            log.info("auto-redact: classifying transcript via %s", cfg.naming_model)
            report = redact_transcript(target, cfg)
            log.info(
                "auto-redact: %d/%d bullets flagged (%d failed chunks)",
                report.bullets_redacted,
                report.bullets_total,
                len(report.failed_chunks),
            )
        except Exception:
            log.exception("auto-redact failed; original transcript.md is intact, run `meeting-summarizer redact` manually")

    # Between redact and enrich: conservative LLM review of transcript.redacted.md.
    # Rewrites only obviously-broken bullets (untranslated chunks, gender flips,
    # mistranslated proper nouns, broken syntax). Backs up pre-review at
    # transcript.redacted.pre-review.md. Skipped if redaction didn't produce a file.
    if cfg.review_translation and (result.is_translation or (result.source_language and result.source_language != "en")):
        try:
            redacted = target / "transcript.redacted.md"
            if redacted.exists():
                model = cfg.review_model or cfg.translate_model or cfg.naming_model
                log.info("auto-review: scanning transcript.redacted.md via %s", model)
                review_report = review_redacted_transcript(target, cfg)
                log.info(
                    "auto-review: %d/%d bullets rewritten (%d failed chunks)",
                    review_report.bullets_rewritten,
                    review_report.bullets_total,
                    len(review_report.failed_chunks),
                )
            else:
                log.warning("auto-review skipped; transcript.redacted.md does not exist")
        except Exception:
            log.exception("auto-review failed; transcript.redacted.md is intact, run `meeting-summarizer review` manually")
    elif cfg.review_translation:
        log.info("auto-review skipped; transcript source language is English")

    # Default notes stage: one overview call writes summary/tasks/topics. This
    # replaces the older chunk-enrichment path for normal meeting capture.
    if cfg.auto_notes:
        try:
            source = target / "transcript.redacted.md"
            if not source.exists():
                source = target / "transcript.md"
            if source.exists():
                log.info("auto-notes: writing summary/tasks/topics via %s", cfg.summary_model or cfg.enrich_model)
                notes_report = write_meeting_notes(target, cfg)
                log.info("auto-notes: wrote notes from %d bullets", notes_report.bullets_total)
            else:
                log.warning("auto-notes skipped; transcript does not exist")
        except Exception:
            log.exception("auto-notes failed; transcripts are intact, run `meeting-summarizer notes` manually")

    # Optional memory/search enrichment. Expensive; disabled by default.
    if cfg.auto_enrich:
        try:
            redacted = target / "transcript.redacted.md"
            if redacted.exists():
                log.info("auto-enrich: resolving chunk context via %s", cfg.enrich_model)
                enrich_report = enrich_redacted_transcript(target, cfg)
                log.info(
                    "auto-enrich: %d chunks written (%d failed chunks)",
                    enrich_report.chunks,
                    len(enrich_report.failed_chunks),
                )
            else:
                log.warning("auto-enrich skipped; transcript.redacted.md does not exist")
        except Exception:
            log.exception("auto-enrich failed; redacted transcript is intact, run `meeting-summarizer enrich` manually")

    return target
