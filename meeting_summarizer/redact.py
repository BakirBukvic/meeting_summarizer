"""Transcript redaction: classify-only, never rewrite.

Pipeline:
1. Parse transcript.md into ordered Bullet records (preserving speaker headings).
2. Chunk bullets (60 per chunk, 10-bullet overlap).
3. For each chunk, ask qwen3:8b: keep|redact + reason + topic per bullet.
4. Validator loop (3 attempts/chunk): byte-equal text on kept bullets, no drops, no dupes,
   redact ratio < cap. Failed chunks default to keep-all and are flagged for review.
5. Streak-bridger: if N and N+k share a redact-reason topic and k <= 3, the bridge bullets
   get re-flagged for review.
6. Write transcript.redacted.md (gaps in timestamps preserved) + redaction_report.json.
   Never modifies transcript.md.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import httpx

from . import llm
from .config import Config

log = logging.getLogger(__name__)

CHUNK_SIZE = 60
CHUNK_OVERLAP = 10
MAX_RETRIES = 3
DEFAULT_REDACT_CAP = 1.0  # cap effectively disabled — let the first pass flag aggressively.
# A second-pass `sweep.py` reviewer (with broader context) overturns false positives.
# Set MS_REDACT_CAP < 1.0 to re-enable a cap, e.g. for very long meetings.

_BULLET_RE = re.compile(r"^- \[(\d{2}:\d{2}:\d{2})\] (.*)$")
_HEADING_RE = re.compile(r"^### (.+)$")


@dataclass
class Bullet:
    idx: int          # global index (0-based) across the file
    speaker: str      # last seen ### heading
    timestamp: str    # "HH:MM:SS"
    text: str         # raw bullet text after the timestamp
    raw_line: str     # original line, byte-equal


@dataclass
class Decision:
    idx: int
    decision: str     # "keep" | "redact"
    reason: str = ""
    topic: str = ""
    source: str = "model"  # "model" | "bridge" | "fallback-keep" | "model+sweep" | "sweep-revert"


@dataclass
class RedactionReport:
    chunks: int
    bullets_total: int
    bullets_redacted: int
    failed_chunks: list[int] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)


# ─── parsing ──────────────────────────────────────────────────────────────────

def parse_transcript(path: Path) -> tuple[list[str], list[Bullet]]:
    """Return (preamble_lines, bullets).

    Preamble = everything up to and including the `---` separator line, plus the blank
    line after it. Bullets carry their speaker context and original raw line so we can
    re-emit byte-equal.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    preamble: list[str] = []
    i = 0
    saw_separator = False
    while i < len(lines):
        preamble.append(lines[i])
        if lines[i].strip() == "---":
            saw_separator = True
            i += 1
            break
        i += 1
    if not saw_separator:
        # Malformed: no `---`. Treat first heading as start.
        preamble = []
        i = 0

    bullets: list[Bullet] = []
    current_speaker = "Speaker"
    idx = 0
    while i < len(lines):
        line = lines[i]
        h = _HEADING_RE.match(line)
        if h:
            current_speaker = h.group(1).strip()
            i += 1
            continue
        b = _BULLET_RE.match(line)
        if b:
            bullets.append(
                Bullet(
                    idx=idx,
                    speaker=current_speaker,
                    timestamp=b.group(1),
                    text=b.group(2),
                    raw_line=line,
                )
            )
            idx += 1
        i += 1
    return preamble, bullets


# ─── chunking ─────────────────────────────────────────────────────────────────

def make_chunks(bullets: list[Bullet], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[list[Bullet]]:
    if not bullets:
        return []
    if len(bullets) <= size:
        return [bullets]
    step = size - overlap
    chunks = []
    i = 0
    while i < len(bullets):
        chunk = bullets[i : i + size]
        chunks.append(chunk)
        if i + size >= len(bullets):
            break
        i += step
    return chunks


# ─── prompt + classify ────────────────────────────────────────────────────────

_SYSTEM_RULES = """Classify each bullet of a meeting transcript: "keep" or "redact". You do not rewrite anything, only label.

THE SINGLE MOST IMPORTANT DISTINCTION:
  - Criticism of WORK ARTIFACTS (the app, the code, the UI, the product, the process, a system, a feature, a deadline, a meeting) = ALWAYS KEEP. Even with strong language and profanity. "This UI is fucking confusing" → KEEP. "The deploy pipeline is broken garbage" → KEEP. "Why are we doing it this stupid way" → KEEP.
  - Criticism of A PERSON (named OR referenced as "John", "the manager", "my boss", "she", "he", "this guy", "that intern", "Melinda", etc.) — their competence, character, behavior, work output — = ALWAYS REDACT. The ENTIRE thread, including brief filler and back-and-forth. "John is shit at his job" → REDACT. "I hate Melinda, she sucks" → REDACT. "yeah" said while the John rant continues → REDACT.

Apply these other rules:

1. Small talk and pleasantries → REDACT.
   Greetings, how-are-you, health, family, weekend, weather, vacation, "good to see you", "did you rest up", apologies for being away, end-of-call goodbyes.

2. Off-the-record / personal life rants not tied to work content → REDACT.

3. Banter / jokes / sarcasm at someone's expense → REDACT. Banter that's just a friendly aside between work topics → KEEP.

4. Anything else (feature discussion, technical talk, project planning, status updates, decisions, action items, neutral mentions of people, even passionate complaints about work artifacts) → KEEP.

KEY PRINCIPLE: information about WORK is precious — losing it is bad. Criticism of WORK is still WORK INFO. The only thing redaction is for is to remove personally-identifying-or-attacking statements about humans, plus pleasantries/small-talk.

For each input bullet output: {"i": <int>, "d": "keep"|"redact", "r": "<short reason>", "t": "<topic in 2-5 words>"}.

The "t" topic field names what the bullet is ABOUT. Bullets that continue the same thread share the same topic. If you redact one bullet of a topic, redact all bullets of that topic; if you keep, keep all.

Examples:
  "Hi, good to see you" → {"d": "redact", "r": "greeting / small talk", "t": "greeting"}
  "Did you rest up?" → {"d": "redact", "r": "small talk about health/vacation", "t": "vacation small talk"}
  "Joe really screwed up the deploy yesterday" → {"d": "redact", "r": "negative remark about Joe (person)", "t": "joe deploy criticism"}
  "yeah" (immediately following the Joe rant) → {"d": "redact", "r": "continuing Joe rant", "t": "joe deploy criticism"}
  "John is so shit, I hate him" → {"d": "redact", "r": "negative remark about John (person)", "t": "john criticism"}
  "My boss is toxic, she makes me shovel shit" → {"d": "redact", "r": "negative remark about boss (person)", "t": "boss complaint"}
  "This app is so shit, why do we even use it" → {"d": "keep", "r": "criticism of work artifact (app)", "t": "app criticism"}
  "The deploy pipeline is fucking broken" → {"d": "keep", "r": "criticism of work artifact (pipeline)", "t": "deploy issues"}
  "Why are we doing this stupid way" → {"d": "keep", "r": "questioning the work approach", "t": "process critique"}
  "Let's add async file uploads" → {"d": "keep", "r": "feature discussion", "t": "async uploads"}

Output ONLY a JSON object: {"decisions": [...]}. One entry per input bullet, in input order. No prose."""


def _build_prompt(chunk: list[Bullet], names_hint: list[str], prev_context: list[Decision], prev_bullets: dict[int, Bullet]) -> str:
    parts: list[str] = [_SYSTEM_RULES, ""]
    if names_hint:
        parts.append(f"Be especially careful with negative talk about: {', '.join(names_hint)}")
        parts.append("")

    if prev_context:
        parts.append("Previous decisions (for continuity — do NOT re-classify these):")
        for d in prev_context[-6:]:
            b = prev_bullets.get(d.idx)
            if b is None:
                continue
            tag = "KEPT" if d.decision == "keep" else f"REDACTED ({d.reason})"
            parts.append(f"  [{b.speaker} {b.timestamp}] {b.text[:120]}  → {tag}")
        parts.append("")

    parts.append("Classify these bullets:")
    for b in chunk:
        parts.append(f'{{"i": {b.idx}, "speaker": "{b.speaker}", "ts": "{b.timestamp}", "text": {json.dumps(b.text)}}}')
    parts.append("")
    parts.append('Respond with: {"decisions": [{"i": <int>, "d": "keep"|"redact", "r": "...", "t": "..."}, ...]}')
    return "\n".join(parts)


def _call_ollama(prompt: str, cfg: Config) -> dict:
    payload = {
        "model": cfg.naming_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "num_predict": 4000,
            "num_ctx": 16384,
            "num_gpu": 999,  # force full GPU offload; KV cache stays in VRAM, not RAM
        },
    }
    body = llm.generate(cfg, "redact", payload, timeout=300.0)
    raw = body.get("response", "").strip()
    return json.loads(raw) if raw else {}


def _validate_response(data: dict, chunk: list[Bullet], cap: float) -> tuple[list[Decision] | None, str]:
    """Return (decisions, error). decisions is None on failure."""
    if not isinstance(data, dict) or "decisions" not in data:
        return None, "missing 'decisions' key"
    items = data["decisions"]
    if not isinstance(items, list):
        return None, "'decisions' is not a list"
    expected_idxs = {b.idx for b in chunk}
    seen: set[int] = set()
    decisions: list[Decision] = []
    for it in items:
        if not isinstance(it, dict):
            return None, "non-dict decision entry"
        idx = it.get("i")
        d = it.get("d")
        if idx not in expected_idxs:
            return None, f"unexpected idx {idx}"
        if idx in seen:
            return None, f"duplicate idx {idx}"
        if d not in ("keep", "redact"):
            return None, f"bad decision {d!r} for idx {idx}"
        seen.add(idx)
        decisions.append(
            Decision(idx=idx, decision=d, reason=str(it.get("r", ""))[:200], topic=str(it.get("t", ""))[:80])
        )
    if seen != expected_idxs:
        missing = expected_idxs - seen
        return None, f"missing decisions for idxs {sorted(missing)[:5]}"
    redact_ratio = sum(1 for x in decisions if x.decision == "redact") / max(1, len(decisions))
    if redact_ratio > cap:
        return None, f"redact ratio {redact_ratio:.2f} > cap {cap:.2f}"
    return decisions, ""


def classify_chunk(
    chunk: list[Bullet],
    cfg: Config,
    names_hint: list[str],
    prev_context: list[Decision],
    prev_bullets: dict[int, Bullet],
    cap: float,
) -> tuple[list[Decision], bool]:
    """Returns (decisions, ok). On failure (3 retries), defaults to keep-all + ok=False."""
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        prompt = _build_prompt(chunk, names_hint, prev_context, prev_bullets)
        if attempt > 1:
            prompt += f"\n\n(Attempt {attempt}: previous attempt failed: {last_err}. Be strict. JSON only.)"
        try:
            data = _call_ollama(prompt, cfg)
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            last_err = f"{type(e).__name__}: {e}"
            log.warning("chunk classify attempt %d failed: %s", attempt, last_err)
            continue
        decisions, err = _validate_response(data, chunk, cap)
        if decisions is not None:
            return decisions, True
        last_err = err
        log.warning("chunk classify attempt %d invalid: %s", attempt, err)
    log.error("chunk failed all %d attempts (%s); defaulting to keep-all", MAX_RETRIES, last_err)
    return [Decision(idx=b.idx, decision="keep", reason="classifier-failed", topic="", source="fallback-keep") for b in chunk], False


# ─── streak bridge ────────────────────────────────────────────────────────────

def bridge_streaks(decisions: list[Decision], max_gap: int = 3) -> list[Decision]:
    """Re-flag bullets sandwiched between same-topic redactions.

    If decision[i] and decision[i+k] (k<=max_gap) are both redact with the same topic,
    the in-between bullets are likely part of the same thread (e.g. brief "yeah" mid-rant).
    Mark them as redact with source='bridge'.
    """
    by_idx = {d.idx: d for d in decisions}
    ordered = sorted(decisions, key=lambda d: d.idx)
    out_map = {d.idx: d for d in decisions}
    n = len(ordered)
    for i in range(n):
        a = ordered[i]
        if a.decision != "redact" or not a.topic:
            continue
        for k in range(2, max_gap + 2):
            j = i + k
            if j >= n:
                break
            b = ordered[j]
            if b.decision != "redact":
                continue
            if a.topic.lower() != b.topic.lower():
                continue
            # Bridge i+1 .. j-1
            for m in range(i + 1, j):
                mid = ordered[m]
                if mid.decision == "keep":
                    out_map[mid.idx] = Decision(
                        idx=mid.idx,
                        decision="redact",
                        reason=f"bridged: between redactions of topic {a.topic!r}",
                        topic=a.topic,
                        source="bridge",
                    )
            break
    return [out_map[d.idx] for d in ordered]


# ─── orchestrator ─────────────────────────────────────────────────────────────

def redact_transcript(
    meeting_dir: Path,
    cfg: Config,
    names_hint: list[str] | None = None,
    redact_cap: float = DEFAULT_REDACT_CAP,
) -> RedactionReport:
    transcript = meeting_dir / "transcript.md"
    if not transcript.exists():
        raise FileNotFoundError(transcript)

    preamble, bullets = parse_transcript(transcript)
    if not bullets:
        log.warning("no bullets parsed from %s", transcript)
        return RedactionReport(chunks=0, bullets_total=0, bullets_redacted=0)

    chunks = make_chunks(bullets)
    log.info("redact: %d bullets in %d chunks", len(bullets), len(chunks))

    # Run chunks. Overlap regions: first chunk's decisions win; later chunks re-confirm.
    decisions_by_idx: dict[int, Decision] = {}
    failed_chunk_indices: list[int] = []
    bullets_by_idx = {b.idx: b for b in bullets}

    for ci, chunk in enumerate(chunks):
        # Build prev_context from already-decided bullets just before this chunk.
        first_idx = chunk[0].idx
        prev_decisions = [decisions_by_idx[i] for i in range(max(0, first_idx - 6), first_idx) if i in decisions_by_idx]
        # Skip bullets in this chunk already decided by the prior chunk's overlap.
        already = [b for b in chunk if b.idx in decisions_by_idx]
        fresh = [b for b in chunk if b.idx not in decisions_by_idx]
        if not fresh:
            continue
        log.info("chunk %d/%d: %d fresh bullets (skipping %d overlap)", ci + 1, len(chunks), len(fresh), len(already))
        decisions, ok = classify_chunk(fresh, cfg, names_hint or [], prev_decisions, bullets_by_idx, redact_cap)
        if not ok:
            failed_chunk_indices.append(ci)
        for d in decisions:
            decisions_by_idx[d.idx] = d

    all_decisions = [decisions_by_idx[b.idx] for b in bullets if b.idx in decisions_by_idx]
    all_decisions = bridge_streaks(all_decisions)

    pre_sweep_redacted = sum(1 for d in all_decisions if d.decision == "redact")
    log.info("redact: first pass flagged %d / %d bullets (%.1f%%)",
             pre_sweep_redacted, len(bullets), 100 * pre_sweep_redacted / max(1, len(bullets)))

    # Second pass: review each `redact` decision with broader context. May revert
    # false positives. Defaults on; controlled by MS_SWEEPER_ENABLED.
    sweep_reverted = 0
    sweep_confirmed = 0
    if cfg.sweeper_enabled and pre_sweep_redacted > 0:
        from .sweep import sweep_decisions
        try:
            all_decisions, sweep_reverted, sweep_confirmed = sweep_decisions(
                all_decisions, bullets_by_idx, cfg,
            )
        except Exception:
            log.exception("sweep failed; using first-pass decisions")

    redacted_count = sum(1 for d in all_decisions if d.decision == "redact")
    if cfg.sweeper_enabled and pre_sweep_redacted > 0:
        log.info("redact: after sweep %d / %d bullets flagged (%.1f%%) — sweeper reverted %d",
                 redacted_count, len(bullets), 100 * redacted_count / max(1, len(bullets)),
                 sweep_reverted)
    else:
        log.info("redact: %d / %d bullets flagged (%.1f%%)",
                 redacted_count, len(bullets), 100 * redacted_count / max(1, len(bullets)))

    # Whole-file sanity: if effectively-everything is redacted, abort the rewrite.
    # Was 0.7; raised because aggressive first-pass + sweep second-pass is the new
    # normal. Only abort on pathological all-redact (>0.95).
    abort_rewrite = redacted_count / max(1, len(bullets)) > 0.95
    if abort_rewrite:
        log.error("redaction ratio %.2f > 0.95 — aborting rewrite, emitting report only", redacted_count / max(1, len(bullets)))

    # Emit redacted transcript.
    if not abort_rewrite:
        out_path = meeting_dir / "transcript.redacted.md"
        write_redacted(transcript, preamble, bullets, all_decisions, out_path)
        log.info("wrote %s", out_path)

    # Emit report.
    report = RedactionReport(
        chunks=len(chunks),
        bullets_total=len(bullets),
        bullets_redacted=redacted_count,
        failed_chunks=failed_chunk_indices,
        decisions=all_decisions,
    )
    report_path = meeting_dir / "redaction_report.json"
    report_path.write_text(
        json.dumps(
            {
                "chunks": report.chunks,
                "bullets_total": report.bullets_total,
                "bullets_redacted": report.bullets_redacted,
                "failed_chunks": report.failed_chunks,
                "rewrite_aborted": abort_rewrite,
                "decisions": [
                    {
                        "idx": d.idx,
                        "speaker": bullets_by_idx[d.idx].speaker,
                        "timestamp": bullets_by_idx[d.idx].timestamp,
                        "decision": d.decision,
                        "reason": d.reason,
                        "topic": d.topic,
                        "source": d.source,
                        "preview": bullets_by_idx[d.idx].text[:120] if d.decision == "redact" else "",
                    }
                    for d in all_decisions
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    log.info("wrote %s", report_path)
    return report


def write_redacted(
    transcript_path: Path,
    preamble: list[str],
    bullets: list[Bullet],
    decisions: list[Decision],
    out_path: Path,
) -> None:
    """Re-emit transcript with redacted bullets removed.

    Speaker headings emit only when the next kept bullet has a different speaker
    than the previous emitted bullet. Timestamps are NOT re-flowed — gaps remain
    as visible cut markers.
    """
    keep_idxs = {d.idx for d in decisions if d.decision == "keep"}
    out: list[str] = list(preamble)
    if out and out[-1].strip() != "":
        out.append("")

    last_speaker: str | None = None
    for b in bullets:
        if b.idx not in keep_idxs:
            continue
        if b.speaker != last_speaker:
            out.append("")
            out.append(f"### {b.speaker}")
            last_speaker = b.speaker
        out.append(b.raw_line)
    out.append("")
    out_path.write_text("\n".join(out), encoding="utf-8")


# ─── interactive review ───────────────────────────────────────────────────────

def review_decisions(meeting_dir: Path, cfg: Config) -> None:
    """Walk every redacted bullet, ask user keep/cut. Updates report + redacted file."""
    report_path = meeting_dir / "redaction_report.json"
    if not report_path.exists():
        raise FileNotFoundError(report_path)
    transcript = meeting_dir / "transcript.md"
    preamble, bullets = parse_transcript(transcript)
    bullets_by_idx = {b.idx: b for b in bullets}
    report = json.loads(report_path.read_text(encoding="utf-8"))

    flagged = [d for d in report["decisions"] if d["decision"] == "redact"]
    if not flagged:
        print("(nothing flagged for redaction)")
        return
    print(f"{len(flagged)} bullets flagged. For each: <Enter>=accept cut, k=keep, q=quit.")
    accepted = 0
    for d in flagged:
        b = bullets_by_idx[d["idx"]]
        print(f"\n[{b.timestamp}] {b.speaker}: {b.text}")
        print(f"  reason: {d['reason']}  (topic={d['topic']!r}, source={d['source']})")
        try:
            ans = input("cut? [Enter=yes / k=keep / q=quit]> ").strip().lower()
        except EOFError:
            break
        if ans == "q":
            break
        if ans == "k":
            d["decision"] = "keep"
            d["source"] = "user-kept"
            continue
        accepted += 1

    # Re-emit with updated decisions.
    decisions = [
        Decision(idx=d["idx"], decision=d["decision"], reason=d["reason"], topic=d["topic"], source=d["source"])
        for d in report["decisions"]
    ]
    out_path = meeting_dir / "transcript.redacted.md"
    write_redacted(transcript, preamble, bullets, decisions, out_path)
    report["bullets_redacted"] = sum(1 for d in report["decisions"] if d["decision"] == "redact")
    report["rewrite_aborted"] = False
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreviewed: {accepted} cuts accepted. Updated {out_path.name} + {report_path.name}.")
