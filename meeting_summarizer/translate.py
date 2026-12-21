"""Post-translation of source-language transcript via ollama (qwen3:8b).

Whisper's task=translate is mediocre on Slavic langs (hr/bs/sr) — it produces
word-salad English. This module translates the source-language transcript
segment-by-segment using a real LLM (qwen3:8b on the local ollama), keeping
the original segment timing/speaker structure intact.

Usage:
    from .translate import translate_segments
    translate_segments(result.segments, source_lang="hr", target_lang="en", cfg=cfg)
"""
from __future__ import annotations

import json
import logging
from typing import Sequence


from . import llm
from .config import Config
from .transcribe import Segment

log = logging.getLogger(__name__)

# Each request sends BATCH_SIZE segments. Smaller = lower per-call latency, but
# more requests. 12 fits comfortably in qwen3:8b's 4096-tok context here.
BATCH_SIZE = 12

_LANG_NAMES = {
    "en": "English", "hr": "Croatian", "bs": "Bosnian", "sr": "Serbian",
    "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
    "ru": "Russian", "uk": "Ukrainian", "tr": "Turkish",
}


def _lang_name(code: str) -> str:
    return _LANG_NAMES.get(code, code)


def _build_prompt(
    source_lang: str,
    target_lang: str,
    items: list[dict],
    preserve_terms: Sequence[str] = (),
) -> str:
    src = _lang_name(source_lang)
    tgt = _lang_name(target_lang)
    preserve_clause = ""
    if preserve_terms:
        preserve_clause = (
            f" The following are PROPER NOUNS (people, products, tools, companies) — "
            f"keep them spelled exactly as listed, do not translate or normalize: "
            f"{', '.join(preserve_terms)}."
        )
    return (
        f"You are a professional {src}-to-{tgt} translator working on a meeting transcript.\n"
        f"Translate each item's text from {src} to natural, fluent {tgt}. Preserve technical "
        f"terms (e.g. 'invoice', 'API', 'PDF', product names, English code/loanwords) as-is."
        f"{preserve_clause} "
        f"Do not paraphrase aggressively, do not omit content, do not add commentary. If an "
        f"item is already in {tgt} or is a fragment without meaning (filler, single word), "
        f"return it unchanged.\n\n"
        f"Input is JSON with one item per segment. Each has an integer id and a text.\n"
        f"Respond with ONLY a JSON object: {{\"translations\": [{{\"id\": <int>, "
        f"\"text\": \"<translated>\"}}, ...]}} — same ids, same order, one per input.\n\n"
        f"Items:\n{json.dumps(items, ensure_ascii=False)}"
    )


def _call_ollama(prompt: str, cfg: Config) -> dict:
    payload = {
        "model": cfg.translate_model,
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
    body = llm.generate(cfg, "translate", payload, timeout=300.0)
    raw = body.get("response", "").strip()
    return json.loads(raw) if raw else {}


def translate_segments(
    segments: Sequence[Segment],
    source_lang: str,
    target_lang: str,
    cfg: Config,
) -> int:
    """Translate `segments[i].text` in place. Returns count of segments translated.

    Empty / whitespace-only segments are skipped. On batch failure, leaves the
    affected segments untouched (logs warning) and continues with next batch.
    """
    indexed = [(i, s) for i, s in enumerate(segments) if s.text and s.text.strip()]
    if not indexed:
        return 0

    preserve_terms = _glossary_preserve_terms(cfg)
    log.info(
        "qwen translate: %d segments, %s → %s, model=%s, preserve=%d terms",
        len(indexed), source_lang, target_lang, cfg.translate_model, len(preserve_terms),
    )

    translated = _translate_chunks(
        indexed, source_lang, target_lang, cfg, BATCH_SIZE, preserve_terms=preserve_terms,
    )
    log.info("qwen translate: %d/%d segments translated", translated, len(indexed))
    return translated


def _glossary_preserve_terms(cfg: Config) -> tuple[str, ...]:
    """Read glossary right-side values (canonical names) to preserve during translation.
    Failure to load is non-fatal — returns empty tuple, translation proceeds without hints.
    """
    try:
        from .glossary import Glossary
        g = Glossary.load(cfg)
        return tuple(sorted({v for v in g.pairs.values() if v and v.strip()}))
    except Exception as e:
        log.debug("glossary unavailable for translate hints: %s", e)
        return ()


def _translate_chunks(
    indexed: list,
    source_lang: str,
    target_lang: str,
    cfg: Config,
    batch_size: int,
    depth: int = 0,
    preserve_terms: Sequence[str] = (),
) -> int:
    """Translate `indexed` in batches of `batch_size`. On batch failure, retry the
    batch once with half the size (recursive split-on-fail). Bottoms out at size 1;
    if even a single-segment call fails, that segment keeps its source text.
    """
    translated = 0
    n_batches = (len(indexed) + batch_size - 1) // batch_size
    for batch_start in range(0, len(indexed), batch_size):
        batch = indexed[batch_start : batch_start + batch_size]
        items = [{"id": i, "text": s.text} for i, s in batch]
        prompt = _build_prompt(source_lang, target_lang, items, preserve_terms=preserve_terms)
        try:
            data = _call_ollama(prompt, cfg)
        except Exception as e:
            log.warning("translate batch (size=%d, depth=%d, start=%d) failed (%s)",
                        batch_size, depth, batch_start, e)
            data = None

        translations = data.get("translations") if isinstance(data, dict) else None
        if not isinstance(translations, list):
            if batch_size > 1:
                half = max(1, batch_size // 2)
                log.warning("translate: malformed response, retrying %d items at batch_size=%d",
                            len(batch), half)
                translated += _translate_chunks(batch, source_lang, target_lang, cfg, half, depth + 1, preserve_terms)
            else:
                i, seg = batch[0]
                log.warning("translate: seg %d (text=%r) failed at batch_size=1, keeping source",
                            i, (seg.text or "")[:80])
            continue

        by_id = {}
        for entry in translations:
            if not isinstance(entry, dict):
                continue
            try:
                eid = int(entry.get("id"))
            except (TypeError, ValueError):
                continue
            txt = entry.get("text")
            if isinstance(txt, str) and txt.strip():
                by_id[eid] = txt.strip()

        missing = [(i, seg) for i, seg in batch if i not in by_id]
        for i, seg in batch:
            new_text = by_id.get(i)
            if new_text:
                seg.text = new_text
                translated += 1

        if missing and batch_size > 1:
            half = max(1, batch_size // 2)
            log.warning("translate: %d/%d items missing in response, retrying at batch_size=%d",
                        len(missing), len(batch), half)
            translated += _translate_chunks(missing, source_lang, target_lang, cfg, half, depth + 1, preserve_terms)
        elif missing:
            for i, seg in missing:
                log.warning("translate: seg %d (text=%r) lost at batch_size=1, keeping source",
                            i, (seg.text or "")[:80])

        if depth == 0:
            log.info(
                "translate: chunk %d/%d done (%d/%d items translated)",
                batch_start // batch_size + 1, n_batches, len(by_id), len(batch),
            )

    return translated
