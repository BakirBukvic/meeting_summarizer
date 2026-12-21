"""Conservative LLM review pass over transcript.redacted.md.

Runs AFTER auto-redact, BEFORE auto-enrich. Reads transcript.redacted.md, sends each
bullet + neighbors to a local LLM with a hard "leave it alone unless obviously
broken" rule, and rewrites only the bullets that match one of four narrow fix cases:

1. Untranslated Croatian/Bosnian/Serbian fragments still in the English text.
2. Pronoun gender contradicting the named subject in surrounding context.
3. Proper nouns rendered as common words (Fakturo → "receipt").
4. Syntax broken to the point of not parsing as English.

Anything else is returned verbatim. Conservative by design — false rewrites of
already-fine speech are worse than skipped fixes.

Output: transcript.redacted.md is overwritten in place (the pre-review version is
preserved at transcript.redacted.pre-review.md). A review_report.json records
which bullets were touched and how. Set MS_REVIEW_TRANSLATION=0 to disable.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


from . import llm
from .config import Config
from .redact import parse_transcript, Bullet

log = logging.getLogger(__name__)

BATCH_SIZE = 8
CONTEXT_BEFORE = 3
CONTEXT_AFTER = 3


@dataclass
class ReviewedBullet:
    idx: int
    speaker: str
    timestamp: str
    before: str
    after: str


@dataclass
class ReviewReport:
    bullets_total: int
    bullets_rewritten: int
    failed_chunks: list[int] = field(default_factory=list)
    rewrites: list[ReviewedBullet] = field(default_factory=list)
    model: str = ""
    generated_at: str = ""


def _source_language_name(meeting_dir: Path) -> str:
    """Name of the language the meeting was spoken in, from its meta.json."""
    import json

    from .translate import _lang_name

    try:
        code = str(json.loads((meeting_dir / "meta.json").read_text(encoding="utf-8")).get("source_language") or "")
    except (OSError, ValueError):
        code = ""
    if code in ("bs", "hr", "sr"):
        return "Croatian/Bosnian/Serbian"  # Whisper does not tell these three apart
    return _lang_name(code) if code and code != "en" else "another language"


def _build_prompt(items: list[dict], source: str = "Croatian/Bosnian/Serbian") -> str:
    return (
        "You are reviewing a machine-translated meeting transcript in English. "
        f"It was translated from {source}. Fix ONLY clearly broken "
        "bullets. Leave everything else exactly as written.\n\n"
        "FIX a bullet when:\n"
        f"1. It contains untranslated {source} words. Translate them "
        "to natural English using the prior/next context.\n"
        "   BROKEN: 'Ali to se može popraviti, samo moramo pametnije uzimati sate.'\n"
        "   FIXED:  'But that can be fixed, we just need to take hours more cleverly.'\n"
        "2. The pronoun gender contradicts the person named in `prior` or `next`.\n"
        "   BROKEN (prior names Dana): 'if we go to her user profile, he has some hours'\n"
        "   FIXED:                       'if we go to her user profile, she has some hours'\n"
        "3. A clearly proper noun (capitalized product/company/tool name in `prior` "
        "context) was rendered as a common word.\n"
        "   BROKEN (prior: 'Fakturo is our invoice tool'): 'We brought the receipt.'\n"
        "   FIXED:                                           'We added Fakturo.'\n"
        "4. Syntax is so broken the sentence does not parse as English at all.\n\n"
        "DO NOT change a bullet for any other reason. Specifically, DO NOT:\n"
        "- Rephrase for fluency, grammar, or style.\n"
        "- 'Clean up' filler, hedging, repetition, or short fragments — speech is messy.\n"
        "- Add or remove information.\n"
        "- Touch awkward but parseable English.\n"
        "- Touch a bullet unless certain it matches one of the four FIX cases.\n\n"
        "For every bullet that does NOT match a FIX case, return its `text` field "
        "VERBATIM, character-for-character identical. Same number of items in, same "
        "number out, same order, same ids.\n\n"
        "Input is a JSON array. Each item has integer `id`, `prior` (English context "
        "before), `text` (the bullet to review), and `next` (English context after).\n\n"
        "Respond with ONLY a JSON object: "
        "{\"reviewed\": [{\"id\": <int>, \"text\": \"<text>\"}, ...]}.\n\n"
        f"Items:\n{json.dumps(items, ensure_ascii=False)}"
    )


def _call_ollama(prompt: str, cfg: Config, model: str) -> dict:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_predict": 3000,
            "num_ctx": 8192,
            "num_gpu": 999,
        },
    }
    body = llm.generate(cfg, "review", payload, timeout=300.0)
    raw = body.get("response", "").strip()
    return json.loads(raw) if raw else {}


def _render_markdown(preamble: list[str], bullets: list[Bullet], rewrites: dict[int, str]) -> str:
    """Re-emit transcript markdown, applying rewrites by bullet idx. Other bullets emit
    via their original raw_line (byte-equal). Rewritten bullets keep the same
    `[HH:MM:SS]` prefix but get the new text. Speaker headings are reconstructed in
    place — every change of speaker between consecutive bullets emits a heading."""
    out: list[str] = list(preamble)
    if out and out[-1].strip() != "":
        out.append("")
    last_speaker: str | None = None
    for b in bullets:
        if b.speaker != last_speaker:
            if out and out[-1] != "":
                out.append("")
            out.append(f"### {b.speaker}")
            last_speaker = b.speaker
        new_text = rewrites.get(b.idx)
        if new_text is None:
            out.append(b.raw_line)
        else:
            out.append(f"- [{b.timestamp}] {new_text}")
    out.append("")
    return "\n".join(out)


def review_redacted_transcript(meeting_dir: Path, cfg: Config) -> ReviewReport:
    """Review transcript.redacted.md in place. Backs up the pre-review version."""
    src = meeting_dir / "transcript.redacted.md"
    if not src.exists():
        raise FileNotFoundError(src)

    model = cfg.review_model or cfg.translate_model or cfg.naming_model
    preamble, bullets = parse_transcript(src)
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    report = ReviewReport(
        bullets_total=len(bullets),
        bullets_rewritten=0,
        model=model,
        generated_at=generated_at,
    )
    if not bullets:
        log.info("review: no bullets in %s", src)
        return report

    text_by_idx = {b.idx: b.text for b in bullets}
    rewrites: dict[int, str] = {}
    source_name = _source_language_name(meeting_dir)
    n_batches = (len(bullets) + BATCH_SIZE - 1) // BATCH_SIZE

    log.info("review: %d bullets in %d batches, model=%s", len(bullets), n_batches, model)

    for batch_start in range(0, len(bullets), BATCH_SIZE):
        batch = bullets[batch_start : batch_start + BATCH_SIZE]
        items: list[dict] = []
        for b in batch:
            prior = [text_by_idx[b.idx - k] for k in range(CONTEXT_BEFORE, 0, -1)
                     if text_by_idx.get(b.idx - k)]
            following = [text_by_idx[b.idx + k] for k in range(1, CONTEXT_AFTER + 1)
                         if text_by_idx.get(b.idx + k)]
            items.append({"id": b.idx, "prior": prior, "text": b.text, "next": following})

        prompt = _build_prompt(items, source_name)
        try:
            data = _call_ollama(prompt, cfg, model)
        except Exception as e:
            log.warning("review batch %d failed (%s); leaving bullets untouched", batch_start, e)
            report.failed_chunks.append(batch_start)
            continue

        reviewed = data.get("reviewed") if isinstance(data, dict) else None
        if not isinstance(reviewed, list):
            log.warning("review batch %d: malformed response, leaving bullets untouched", batch_start)
            report.failed_chunks.append(batch_start)
            continue

        by_id: dict[int, str] = {}
        for entry in reviewed:
            if not isinstance(entry, dict):
                continue
            try:
                eid = int(entry.get("id"))
            except (TypeError, ValueError):
                continue
            txt = entry.get("text")
            if isinstance(txt, str) and txt.strip():
                by_id[eid] = txt.strip()

        chunk_rewrites = 0
        for b in batch:
            new_text = by_id.get(b.idx)
            if new_text and new_text != b.text:
                rewrites[b.idx] = new_text
                report.rewrites.append(ReviewedBullet(
                    idx=b.idx,
                    speaker=b.speaker,
                    timestamp=b.timestamp,
                    before=b.text,
                    after=new_text,
                ))
                chunk_rewrites += 1
                log.info("review: bullet %d (%s @ %s) rewritten\n  before: %s\n  after:  %s",
                         b.idx, b.speaker, b.timestamp, b.text[:160], new_text[:160])

        log.info("review: chunk %d/%d done (%d/%d rewritten)",
                 batch_start // BATCH_SIZE + 1, n_batches, chunk_rewrites, len(batch))

    report.bullets_rewritten = len(rewrites)

    if rewrites:
        backup = meeting_dir / "transcript.redacted.pre-review.md"
        if not backup.exists():
            shutil.copy2(src, backup)
        new_md = _render_markdown(preamble, bullets, rewrites)
        src.write_text(new_md, encoding="utf-8")
        log.info("review: wrote %d rewrites to %s (backup at %s)",
                 len(rewrites), src, backup)
    else:
        log.info("review: no rewrites needed; transcript.redacted.md unchanged")

    report_path = meeting_dir / "review_report.json"
    report_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False),
                           encoding="utf-8")
    return report
