from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .config import Config
from .diarize import DiarizationResult, SpeakerTurn, diarize_local

log = logging.getLogger(__name__)

# Imported lazily inside transcribe() to avoid import cycles and allow optional dep.


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    language: str | None = None
    speaker: str | None = None
    words: list[Word] = field(default_factory=list)


@dataclass
class TranscriptResult:
    segments: list[Segment]
    primary_language: str
    languages: list[str] = field(default_factory=list)
    is_mixed: bool = False
    duration: float = 0.0
    # Audio's actual source language (Whisper detection). Differs from primary_language
    # when this transcript is a translation (task=translate) of non-English audio.
    source_language: str = ""
    is_translation: bool = False
    # If output_language=="en" and source≠en, the source-language transcript is computed
    # as a secondary pass and stashed here so the pipeline can write both files.
    secondary: "TranscriptResult | None" = None

    @property
    def words(self) -> list[Word]:
        out: list[Word] = []
        for s in self.segments:
            out.extend(s.words)
        return out


def _format_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _register_windows_cuda_dlls() -> None:
    """Windows only: make the cuBLAS and cuDNN DLLs from the `nvidia-*` wheels
    findable. Linux finds its copies without help; macOS has no CUDA."""
    if sys.platform != "win32":
        return
    import importlib.util

    spec = importlib.util.find_spec("nvidia")
    roots = list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    found = sorted({dll.parent for root in roots for dll in Path(root).rglob("*.dll")})
    if not found:
        log.warning("no NVIDIA DLL folders found in the environment; GPU speech-to-text needs the `local` extra")
        return
    for d in found:
        os.add_dll_directory(str(d))
    os.environ["PATH"] = os.pathsep.join([*(str(d) for d in found), os.environ.get("PATH", "")])


def _detect_mixed_languages(segments: Iterable[Segment], candidates: tuple[str, ...] = ()) -> tuple[list[str], bool]:
    """Which of the `candidates` (2-letter codes, [transcription] mix_languages)
    the transcript is written in, and whether it mixes several. With fewer than
    two candidates there is nothing to tell apart and the check is skipped."""
    if len(candidates) < 2:
        return [], False
    try:
        from lingua import IsoCode639_1, Language, LanguageDetectorBuilder
    except ImportError:
        log.warning("lingua not installed, skipping mix detection")
        return [], False

    try:
        languages = [Language.from_iso_code_639_1(getattr(IsoCode639_1, c.upper())) for c in candidates]
    except AttributeError as exc:
        raise ValueError(f"[transcription] mix_languages: {exc} is not a language code lingua knows") from exc
    detector = LanguageDetectorBuilder.from_languages(*languages).with_minimum_relative_distance(0.1).build()

    counts: Counter[str] = Counter()
    total_chars = 0
    for seg in segments:
        text = seg.text.strip()
        if len(text) < 12:
            continue
        lang = detector.detect_language_of(text)
        if lang is None:
            continue
        code = lang.iso_code_639_1.name.lower()
        counts[code] += len(text)
        total_chars += len(text)

    if total_chars == 0:
        return [], False

    threshold = 0.15
    significant = [(code, n) for code, n in counts.most_common() if n / total_chars >= threshold]
    codes = [c for c, _ in significant]
    return codes, len(codes) > 1


def _run_whisper_pass(model, audio_path: Path, task: str, initial_prompt: str | None,
                       language: str | None = None, beam_size: int = 5,
                       condition_on_prev: bool = False, vad: bool = True,
                       vad_threshold: float = 0.5):
    """Single Whisper forward pass. task = 'transcribe' (source lang) or 'translate' (→ English)."""
    log.info(
        "whisper task=%s lang=%s beam=%d cond_prev=%s vad=%s vad_threshold=%.2f on %s",
        task, language or "auto", beam_size, condition_on_prev, vad, vad_threshold, audio_path,
    )
    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language or None,
        task=task,
        vad_filter=vad,
        vad_parameters={"threshold": vad_threshold} if vad else None,
        beam_size=beam_size,
        word_timestamps=True,
        initial_prompt=initial_prompt or None,
        condition_on_previous_text=condition_on_prev,
    )
    out_segments: list[Segment] = []
    for s in segments_iter:
        words = [Word(start=float(w.start), end=float(w.end), text=w.word.strip()) for w in (s.words or [])]
        out_segments.append(
            Segment(
                start=float(s.start),
                end=float(s.end),
                text=s.text.strip(),
                language=info.language,
                words=words,
            )
        )
    return out_segments, info


def _post_process(
    result: TranscriptResult,
    audio_path: Path,
    cfg: Config,
    glossary,
    prompts: list[str] | None = None,
) -> None:
    from .glossary import apply_to_transcript
    n_glossed = apply_to_transcript(result, glossary)
    if n_glossed:
        log.info("glossary applied: %d substitutions", n_glossed)

    from .filters import strip_hallucinations, strip_initial_prompt_echo
    n_prompt = strip_initial_prompt_echo(
        result,
        prompts=prompts or [cfg.bilingual_hint, cfg.extra_prompt],
    )
    if n_prompt:
        log.info("initial prompt echo filter changed %d opening segments", n_prompt)

    n_dropped = strip_hallucinations(result)
    if n_dropped:
        log.info("hallucination filter dropped %d segments", n_dropped)


def _transcribe_whisper(audio_path: Path, cfg: Config) -> TranscriptResult:
    """Transcribe audio. When cfg.output_language == 'en' and source ≠ en, runs Whisper twice
    (translate + transcribe) so the primary result is English and a source-language secondary
    is attached via result.secondary.
    """
    from faster_whisper import WhisperModel

    from .glossary import Glossary, build_initial_prompt
    from .voices import VoiceLibrary

    glossary = Glossary.load(cfg)
    library = VoiceLibrary(cfg)
    # Combine the bilingual / domain hint with user's MS_PROMPT extra. The hint is in
    # Bosnian and lists common code-switched English terms — primes whisper to keep
    # English tokens inline rather than phonetically Bosnianizing them.
    extra_bits: list[str] = []
    if cfg.bilingual_hint:
        extra_bits.append(cfg.bilingual_hint.strip())
    if cfg.extra_prompt:
        extra_bits.append(cfg.extra_prompt.strip())
    initial_prompt = build_initial_prompt(
        glossary,
        voice_names=library.list_names(),
        extra=" ".join(b for b in extra_bits if b),
    )

    if cfg.whisper_device.startswith("cuda"):
        _register_windows_cuda_dlls()
    log.info("loading whisper model=%s device=%s compute=%s", cfg.whisper_model, cfg.whisper_device, cfg.whisper_compute)
    model = WhisperModel(cfg.whisper_model, device=cfg.whisper_device, compute_type=cfg.whisper_compute)
    if initial_prompt:
        log.info("whisper initial_prompt: %r", initial_prompt[:200])

    force_en = cfg.output_language.lower() == "en"
    forced_lang = cfg.whisper_language.strip().lower() or None
    if forced_lang in ("auto", ""):
        forced_lang = None
    beam = max(1, int(cfg.whisper_beam_size))

    # When qwen handles translation downstream, the whisper-translate primary pass is
    # discarded anyway — skip it. Saves ~3 min on a 30-min file and removes one source
    # of hallucinations. Only do the source-language transcribe pass; pipeline.py will
    # see is_translation=False and not invoke the qwen translation stub. Instead we
    # manually fabricate the same primary/secondary structure the rest of the pipeline
    # expects, so qwen can run as if whisper had translated.
    skip_whisper_translate = bool(force_en and cfg.qwen_translate)

    cond_prev = bool(cfg.whisper_condition_on_prev)
    if skip_whisper_translate:
        log.info("whisper-translate pass skipped (qwen_translate=on)")
        primary_segments, primary_info = _run_whisper_pass(
            model, audio_path, "transcribe", initial_prompt,
            language=forced_lang, beam_size=beam, condition_on_prev=cond_prev,
            vad=cfg.whisper_vad, vad_threshold=cfg.whisper_vad_threshold,
        )
    else:
        primary_task = "translate" if force_en else "transcribe"
        primary_segments, primary_info = _run_whisper_pass(
            model, audio_path, primary_task, initial_prompt,
            language=forced_lang, beam_size=beam, condition_on_prev=cond_prev,
            vad=cfg.whisper_vad, vad_threshold=cfg.whisper_vad_threshold,
        )
    source_lang = primary_info.language
    log.info("whisper detected source language=%s", source_lang)

    primary_codes, primary_mixed = _detect_mixed_languages(primary_segments, cfg.mix_languages)
    if not primary_codes:
        primary_codes = ["en" if force_en else source_lang]
    primary_duration = primary_segments[-1].end if primary_segments else 0.0
    primary_result = TranscriptResult(
        segments=primary_segments,
        primary_language="en" if force_en else source_lang,
        languages=primary_codes,
        is_mixed=primary_mixed,
        duration=primary_duration,
        source_language=source_lang,
        is_translation=(force_en and source_lang != "en"),
    )

    # Second pass / synthesized secondary depending on whether we ran translate.
    secondary_result: TranscriptResult | None = None
    if force_en and source_lang != "en":
        if skip_whisper_translate:
            # We only ran a transcribe pass. Primary segments are still in source language;
            # synthesize the secondary as a deep copy so pipeline.py's qwen translate step
            # can mutate the secondary into English without touching the primary's word
            # objects (which the diarization word-level refinement still needs).
            import copy as _copy
            sec_segments_copy = _copy.deepcopy(primary_segments)
            sec_codes_copy = list(primary_codes) if primary_codes != ["en"] else [source_lang]
            secondary_result = TranscriptResult(
                segments=sec_segments_copy,
                primary_language=source_lang,
                languages=sec_codes_copy,
                is_mixed=primary_mixed,
                duration=primary_duration,
                source_language=source_lang,
                is_translation=False,
            )
        else:
            sec_segments, sec_info = _run_whisper_pass(
                model, audio_path, "transcribe", initial_prompt,
                language=forced_lang, beam_size=beam, condition_on_prev=cond_prev,
            vad=cfg.whisper_vad, vad_threshold=cfg.whisper_vad_threshold,
            )
            sec_codes, sec_mixed = _detect_mixed_languages(sec_segments, cfg.mix_languages)
            if not sec_codes:
                sec_codes = [sec_info.language]
            sec_duration = sec_segments[-1].end if sec_segments else 0.0
            secondary_result = TranscriptResult(
                segments=sec_segments,
                primary_language=sec_info.language,
                languages=sec_codes,
                is_mixed=sec_mixed,
                duration=sec_duration,
                source_language=sec_info.language,
                is_translation=False,
            )

    # Free whisper VRAM before diarization loads.
    try:
        del model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    prompt_sources = [initial_prompt, cfg.bilingual_hint, cfg.extra_prompt]
    _post_process(primary_result, audio_path, cfg, glossary, prompts=prompt_sources)
    if secondary_result is not None:
        _post_process(secondary_result, audio_path, cfg, glossary, prompts=prompt_sources)
        primary_result.secondary = secondary_result

    return primary_result


def transcribe(audio_path: Path, cfg: Config) -> TranscriptResult:
    """Speech to text with the configured backend: the local Whisper model, or a
    hosted service. An unknown backend raises; one backend never stands in for another."""
    backend = (cfg.asr_backend or "whisper").strip().lower()
    if backend == "whisper":
        return _transcribe_whisper(audio_path, cfg)
    if backend in ("openai", "elevenlabs"):
        from .cloud_stt import transcribe_cloud
        return transcribe_cloud(audio_path, cfg)
    raise ValueError(f"unsupported speech backend {cfg.asr_backend!r}; use whisper, openai or elevenlabs")


def diarize(audio_path: Path, cfg: Config, segments: list[Segment] | None = None) -> DiarizationResult | None:
    """Who spoke when. `segments` (the transcript lines) are needed by the
    "channel" backend, which labels each line by the louder recording channel."""
    if not cfg.enable_diarization:
        return None
    backend = cfg.diarize_backend.lower()
    if backend == "nemotron":
        from .diarize_nemotron import diarize_nemotron
        return diarize_nemotron(audio_path, cfg)
    if backend == "ecapa":
        return diarize_local(audio_path, cfg)
    if backend == "channel":
        from .diarize_channel import diarize_channel
        return diarize_channel(audio_path, cfg, segments or [])
    raise ValueError(f"unsupported MS_DIARIZE_BACKEND={cfg.diarize_backend!r}; use nemotron, ecapa or channel")


def assign_speakers(segments: list[Segment], diar: DiarizationResult | None) -> None:
    if diar is None or not diar.turns:
        return
    turns = diar.turns
    for seg in segments:
        best = None
        best_overlap = 0.0
        mid = (seg.start + seg.end) / 2.0
        for t in turns:
            overlap = max(0.0, min(seg.end, t.end) - max(seg.start, t.start))
            if overlap > best_overlap:
                best_overlap = overlap
                best = t.speaker
            elif best is None and t.start <= mid <= t.end:
                best = t.speaker
        if best is not None:
            seg.speaker = best


def _word_turn_overlap(word: Word, turn: SpeakerTurn) -> float:
    ws = min(word.start, word.end)
    we = max(word.start, word.end)
    if we <= ws:
        we = ws + 0.05
    return max(0.0, min(we, turn.end) - max(ws, turn.start))


def _best_speaker_for_word(
    word: Word,
    turns: list[SpeakerTurn],
    previous_speaker: str | None,
) -> str:
    mid = (word.start + word.end) / 2.0
    candidates: list[tuple[SpeakerTurn, float]] = []
    for turn in turns:
        overlap = _word_turn_overlap(word, turn)
        if overlap > 0.0 or turn.start <= mid <= turn.end:
            candidates.append((turn, overlap))

    if candidates:
        best_overlap = max(overlap for _turn, overlap in candidates)
        if previous_speaker and best_overlap > 0:
            for turn, overlap in candidates:
                if turn.speaker == previous_speaker and overlap >= best_overlap * 0.75:
                    return previous_speaker

        def score(item: tuple[SpeakerTurn, float]) -> tuple[float, float, float]:
            turn, overlap = item
            center = (turn.start + turn.end) / 2.0
            duration = max(0.01, turn.end - turn.start)
            return (overlap, -abs(center - mid), -duration)

        return max(candidates, key=score)[0].speaker

    nearest = min(
        turns,
        key=lambda turn: min(abs(turn.start - mid), abs(turn.end - mid)),
    )
    return nearest.speaker


def _smooth_word_speakers(assignments: list[tuple[Word, str]]) -> list[tuple[Word, str]]:
    """Absorb tiny one-off speaker islands between the same surrounding speaker."""
    if len(assignments) < 3:
        return assignments

    smoothed = list(assignments)
    for _ in range(3):
        runs: list[tuple[int, int, str]] = []
        start = 0
        current = smoothed[0][1]
        for i, (_word, speaker) in enumerate(smoothed[1:], start=1):
            if speaker != current:
                runs.append((start, i, current))
                start = i
                current = speaker
        runs.append((start, len(smoothed), current))

        changed = False
        for idx in range(1, len(runs) - 1):
            run_start, run_end, speaker = runs[idx]
            prev_speaker = runs[idx - 1][2]
            next_speaker = runs[idx + 1][2]
            if prev_speaker != next_speaker or speaker == prev_speaker:
                continue
            words_in_run = run_end - run_start
            duration = smoothed[run_end - 1][0].end - smoothed[run_start][0].start
            if words_in_run <= 3 and duration <= 1.4:
                for pos in range(run_start, run_end):
                    smoothed[pos] = (smoothed[pos][0], prev_speaker)
                changed = True
        if not changed:
            break
    return smoothed


def _assign_words_to_speakers(words: list[Word], turns: list[SpeakerTurn]) -> list[tuple[Word, str]]:
    turns = sorted(turns, key=lambda t: (t.start, t.end, t.speaker))
    assignments: list[tuple[Word, str]] = []
    previous_speaker: str | None = None
    previous_end = -1e9
    for word in words:
        text = word.text.strip()
        if not text:
            continue
        previous_for_word = previous_speaker if word.start - previous_end <= 2.5 else None
        speaker = _best_speaker_for_word(word, turns, previous_for_word)
        assignments.append((word, speaker))
        previous_speaker = speaker
        previous_end = word.end
    return _smooth_word_speakers(assignments)


def render_markdown(result: TranscriptResult, audio_relpath: str, diar=None) -> str:
    lines: list[str] = []
    lines.append("# Transcript")
    lines.append("")
    lines.append(f"- audio: `{audio_relpath}`")
    lines.append(f"- duration: {_format_ts(result.duration)}")
    lines.append(f"- primary language: `{result.primary_language}`")
    if result.is_mixed:
        lines.append(f"- mixed languages: {', '.join(f'`{c}`' for c in result.languages)}")
    lines.append("")
    lines.append("---")
    lines.append("")

    words = result.words
    if diar is not None and getattr(diar, "turns", None) and words:
        # Word-level rendering assigns every word to exactly one diarization turn.
        # Pyannote can emit overlapping turns; iterating by turn duplicates words.
        # This single-word stream preserves speaker changes without repeating text.
        assignments = _assign_words_to_speakers(words, list(diar.turns))
        current_speaker: str | None = None
        last_end = -1e9
        bullet_buffer: list[str] = []
        bullet_start: float | None = None

        def _flush_bullet():
            if bullet_buffer and bullet_start is not None:
                lines.append(f"- [{_format_ts(bullet_start)}] {' '.join(bullet_buffer)}")

        for word, speaker in assignments:
            text = " ".join(word.text.strip().split())
            if not text:
                continue
            if speaker != current_speaker:
                _flush_bullet()
                bullet_buffer = []
                bullet_start = None
                lines.append("")
                lines.append(f"### {speaker}")
                current_speaker = speaker
            if bullet_start is None or word.start - last_end > 2.5:
                _flush_bullet()
                bullet_buffer = [text]
                bullet_start = word.start
            else:
                bullet_buffer.append(text)
            last_end = word.end
        _flush_bullet()
        lines.append("")
        return "\n".join(lines)

    # Fallback: segment-level (no diarization).
    current_speaker: str | None = None
    for seg in result.segments:
        ts = _format_ts(seg.start)
        speaker = seg.speaker or "Speaker"
        if speaker != current_speaker:
            lines.append("")
            lines.append(f"### {speaker}")
            current_speaker = speaker
        lines.append(f"- [{ts}] {seg.text}")
    lines.append("")
    return "\n".join(lines)
