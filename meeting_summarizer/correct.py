"""LLM post-correction of source-language transcripts via ollama (qwen3:8b).

Whisper makes systematic errors on conversational Bosnian/Croatian with English
code-switching: invented words ("rijednaca"→"jedna stvar"), profanity hallucinations
("od strane"→"od sasranih"), English terms phoneticized ("templates"→"temata"), and
domain vocabulary fumbles. This module sends each segment + a window of neighbors
to a local LLM with a sharp domain prompt, and returns a cleaned source-language
transcript that downstream qwen-translate can render into much better English.

Runs BEFORE translate.py. Output: same Segment list with `seg.text` corrected in
place. Word timestamps are NOT re-derived (still from whisper); they're only used
by diarization which doesn't need exact text.
"""
from __future__ import annotations

import json
import logging
from typing import Sequence


from . import llm
from .config import Config
from .transcribe import Segment

log = logging.getLogger(__name__)

# Smaller batch than translate (more context per item, more careful instructions).
BATCH_SIZE = 8
# Each item gets this many neighboring segments as context (left + right).
CONTEXT_BEFORE = 2
CONTEXT_AFTER = 2

_LANG_NAMES = {
    "bs": "Bosnian", "hr": "Croatian", "sr": "Serbian",
    "en": "English", "de": "German",
}


def _lang_name(code: str) -> str:
    return _LANG_NAMES.get(code, code)


def _build_prompt(source_lang: str, items: list[dict]) -> str:
    src = _lang_name(source_lang)
    return (
        f"You are correcting a speech-to-text transcript in {src}. The speaker is a "
        f"developer giving a software walkthrough, naturally mixing {src} with English "
        f"tech and business terms. Common English terms that appear inline: invoice, "
        f"template, project, client, contract, payment, payment terms, advance, "
        f"advance invoice, sub invoice, main invoice, status, country of operation, "
        f"client contact person, dashboard, CRM, Excel, PDF, owner, parent.\n\n"
        f"Whisper makes recurring transcription errors:\n"
        f"- Invents non-words from unclear audio (e.g. 'rijednaca' should usually be 'jedna stvar' or similar).\n"
        f"- Hallucinates profanity from neutral phrases ('od strane' → 'od sasranih').\n"
        f"- Phoneticizes English code-switches ('templates' → 'temata', 'designate' → 'idanite').\n"
        f"- Fragments numbers, names, and English compound terms.\n\n"
        f"For each item below: use the surrounding context (prior + next segments) "
        f"to infer what the speaker really said, and output the corrected {src} text. "
        f"Rules:\n"
        f"- Preserve English code-switches in English (do NOT translate them to {src}).\n"
        f"- Keep the same approximate length and meaning. Do not add information.\n"
        f"- If the segment is already fine or you cannot improve it, return it unchanged.\n"
        f"- Never refuse, never add commentary, never add disclaimers.\n\n"
        f"Input is a JSON array. Each item has integer id, prior context strings, "
        f"the target text, and next context strings. Respond with ONLY a JSON object: "
        f"{{\"corrections\": [{{\"id\": <int>, \"text\": \"<corrected>\"}}, ...]}} — "
        f"same ids, same order, one per input.\n\n"
        f"Items:\n{json.dumps(items, ensure_ascii=False)}"
    )


def _call_ollama(prompt: str, cfg: Config) -> dict:
    payload = {
        "model": cfg.naming_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "num_predict": 3000,
            "num_ctx": 8192,
            "num_gpu": 999,
        },
    }
    body = llm.generate(cfg, "correct", payload, timeout=300.0)
    raw = body.get("response", "").strip()
    return json.loads(raw) if raw else {}


def correct_segments(segments: Sequence[Segment], source_lang: str, cfg: Config) -> int:
    """Mutate segments[i].text in place with LLM-corrected versions. Returns count corrected."""
    indexed = [(i, s) for i, s in enumerate(segments) if s.text and s.text.strip()]
    if not indexed:
        return 0
    log.info(
        "qwen correct: %d segments, lang=%s, model=%s",
        len(indexed), source_lang, cfg.naming_model,
    )

    corrected = 0
    text_by_idx = {i: s.text for i, s in indexed}
    for batch_start in range(0, len(indexed), BATCH_SIZE):
        batch = indexed[batch_start : batch_start + BATCH_SIZE]
        items: list[dict] = []
        for i, seg in batch:
            prior = [text_by_idx.get(i - k, "") for k in range(CONTEXT_BEFORE, 0, -1) if text_by_idx.get(i - k)]
            following = [text_by_idx.get(i + k, "") for k in range(1, CONTEXT_AFTER + 1) if text_by_idx.get(i + k)]
            items.append({
                "id": i,
                "prior": prior,
                "text": seg.text,
                "next": following,
            })
        prompt = _build_prompt(source_lang, items)
        try:
            data = _call_ollama(prompt, cfg)
        except Exception as e:
            log.warning("qwen correct batch %d failed (%s); leaving original text", batch_start, e)
            continue

        corrections = data.get("corrections") if isinstance(data, dict) else None
        if not isinstance(corrections, list):
            log.warning("qwen correct batch %d: malformed response, leaving original", batch_start)
            continue

        by_id: dict[int, str] = {}
        for entry in corrections:
            if not isinstance(entry, dict):
                continue
            try:
                eid = int(entry.get("id"))
            except (TypeError, ValueError):
                continue
            txt = entry.get("text")
            if isinstance(txt, str) and txt.strip():
                by_id[eid] = txt.strip()

        for i, seg in batch:
            new_text = by_id.get(i)
            if new_text and new_text != seg.text:
                seg.text = new_text
                corrected += 1

        log.info(
            "qwen correct: chunk %d/%d done (%d/%d items rewritten)",
            batch_start // BATCH_SIZE + 1,
            (len(indexed) + BATCH_SIZE - 1) // BATCH_SIZE,
            sum(1 for i, _ in batch if by_id.get(i) and by_id[i] != text_by_idx[i]),
            len(batch),
        )

    log.info("qwen correct: %d/%d segments rewritten", corrected, len(indexed))
    return corrected
