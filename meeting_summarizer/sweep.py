"""Second-pass review of redaction decisions.

The first redaction pass (`redact.py`) operates with a chunk-bounded view and is
encouraged to flag aggressively. This module re-evaluates each `redact` decision
with broader context (the bullet itself + N neighbors on each side + the first
pass's stated reason), and reverts decisions where a more careful read says
"actually this is fine to keep."

Designed to be context-safe: sends one batch at a time, each batch contains
SWEEP_BATCH flagged bullets with NEIGHBOR_RADIUS bullets of context around each.
The whole transcript is never sent in one prompt.

Configurable model: defaults to `cfg.naming_model` (qwen3:8b — already loaded for
correct/translate/redact). Override via MS_SWEEPER_MODEL to run a bigger thinking
model like `qwen3:14b`, `qwen3:30b-a3b`, or `gpt-oss:20b` once you have it pulled.
"""
from __future__ import annotations

import json
import logging
from typing import Sequence


from . import llm
from .config import Config
from .redact import Bullet, Decision

log = logging.getLogger(__name__)

# Per-batch: how many flagged bullets to review at once. Smaller = more careful
# (more context per item), but more API calls. 6 is a good speed/quality tradeoff.
SWEEP_BATCH = 6
NEIGHBOR_RADIUS = 3   # bullets of context on each side of the flagged item.


def _build_prompt(items: list[dict]) -> str:
    return (
        "/think\n"
        "You are the sweeper — a careful second-pass reviewer of redaction decisions "
        "in a meeting transcript. The first pass flagged the items below for REMOVAL. "
        "Your job: confirm or overturn each, applying this sharp rule:\n\n"
        "REDACT (full removal) — anything negative about a PERSON:\n"
        "  Criticism, complaints, ridicule, or rants about a named person, a referenced "
        "person ('my boss', 'this guy', 'the intern', 'she', 'he', 'they'), a coworker, "
        "manager, client. Even hypothetical or framed-as-imaginary complaints if they "
        "reference a specific person ('imagine my boss does X' = still about the boss).\n"
        "  Also: small talk, greetings, weekend/health/family chatter, end-of-call goodbyes, "
        "off-topic personal life content, jokes at someone's expense.\n\n"
        "KEEP — work content, even if charged:\n"
        "  Criticism of the APP, code, UI, product, process, deadline, meeting, system, "
        "feature, pipeline — KEEP, even with profanity ('this UI is fucking confusing' = "
        "KEEP). Technical discussion, project planning, decisions, action items, neutral "
        "mention of names — all KEEP. Friendly banter that's an aside between work topics — "
        "KEEP.\n\n"
        "GUIDING PRINCIPLE: information about WORK is precious. Don't drop it. Drop only "
        "personal-attack content and pleasantries. When the bullet criticizes a thing "
        "(app, code, process), KEEP. When it criticizes a human, REDACT.\n\n"
        "If the first-pass flagged a work-criticism bullet, OVERTURN to keep. If the "
        "first-pass flagged a person-criticism bullet, CONFIRM redact. Brief filler "
        "('yeah', 'right', 'mm-hm') inherits the surrounding context — if surrounding is "
        "person criticism, keep it redacted; otherwise keep.\n\n"
        "Input: JSON array. Each item has id, speaker, timestamp, prior (context before), "
        "text (the flagged bullet), next (context after), first_pass_reason.\n"
        "Output: ONLY a JSON object. {\"reviews\": [{\"id\": <int>, "
        "\"d\": \"keep\"|\"redact\", \"r\": \"<short reason>\"}, ...]} — same ids, one "
        "per input. No prose outside the JSON.\n\n"
        f"Items:\n{json.dumps(items, ensure_ascii=False)}"
    )


def _call_ollama(prompt: str, cfg: Config, model: str) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.2,  # slightly higher than redact: encourage nuance
            "num_predict": 1500,
            "num_ctx": 8192,
            "num_gpu": 999,
        },
    }
    body = llm.generate(cfg, "sweep", payload, timeout=600.0)
    raw = body.get("response", "").strip()
    return json.loads(raw) if raw else {}


def sweep_decisions(
    decisions: Sequence[Decision],
    bullets_by_idx: dict[int, Bullet],
    cfg: Config,
) -> tuple[list[Decision], int, int]:
    """Re-review every `redact`-decisioned item. Returns (new_decisions, reverted_count,
    confirmed_count).

    `keep` decisions are passed through untouched. `redact` decisions are reviewed
    in batches of SWEEP_BATCH; the sweeper either confirms them or flips to keep.
    """
    flagged_idxs = [d.idx for d in decisions if d.decision == "redact"]
    if not flagged_idxs:
        log.info("sweep: nothing to review (no flagged bullets)")
        return list(decisions), 0, 0

    model = cfg.sweeper_model or cfg.naming_model
    log.info("sweep: %d flagged bullets, model=%s", len(flagged_idxs), model)

    decision_by_idx = {d.idx: d for d in decisions}
    reasons_by_idx = {d.idx: d.reason for d in decisions if d.decision == "redact"}

    sorted_idxs = sorted(bullets_by_idx.keys())

    def _neighbors(target_idx: int, radius: int, forward: bool) -> list[dict]:
        out: list[dict] = []
        if forward:
            picked = [i for i in sorted_idxs if i > target_idx][:radius]
        else:
            picked = [i for i in sorted_idxs if i < target_idx][-radius:]
        for i in picked:
            b = bullets_by_idx[i]
            out.append({"speaker": b.speaker, "timestamp": b.timestamp, "text": b.text})
        return out

    reverted = 0
    confirmed = 0
    for batch_start in range(0, len(flagged_idxs), SWEEP_BATCH):
        batch = flagged_idxs[batch_start : batch_start + SWEEP_BATCH]
        items = []
        for fi in batch:
            b = bullets_by_idx[fi]
            items.append({
                "id": fi,
                "speaker": b.speaker,
                "timestamp": b.timestamp,
                "prior": _neighbors(fi, NEIGHBOR_RADIUS, forward=False),
                "text": b.text,
                "next": _neighbors(fi, NEIGHBOR_RADIUS, forward=True),
                "first_pass_reason": reasons_by_idx.get(fi, ""),
            })
        prompt = _build_prompt(items)
        try:
            data = _call_ollama(prompt, cfg, model)
        except Exception as e:
            log.warning("sweep batch %d failed (%s); confirming first-pass decisions", batch_start, e)
            confirmed += len(batch)
            continue

        reviews = data.get("reviews") if isinstance(data, dict) else None
        if not isinstance(reviews, list):
            log.warning("sweep batch %d: malformed response, confirming first-pass", batch_start)
            confirmed += len(batch)
            continue

        by_id: dict[int, dict] = {}
        for entry in reviews:
            if not isinstance(entry, dict):
                continue
            try:
                rid = int(entry.get("id"))
            except (TypeError, ValueError):
                continue
            by_id[rid] = entry

        for fi in batch:
            review = by_id.get(fi)
            current = decision_by_idx[fi]
            if not review or review.get("d") not in ("keep", "redact"):
                # No usable review → keep first-pass decision.
                confirmed += 1
                continue
            if review["d"] == "redact":
                confirmed += 1
                # Augment reason with sweeper's reasoning for audit.
                sweeper_reason = str(review.get("r", "")).strip()
                if sweeper_reason:
                    decision_by_idx[fi] = Decision(
                        idx=fi,
                        decision="redact",
                        reason=current.reason,
                        topic=current.topic,
                        source="model+sweep",
                    )
            else:  # keep — sweeper overturns first-pass redact
                reverted += 1
                sweeper_reason = str(review.get("r", "")).strip() or "sweeper kept"
                decision_by_idx[fi] = Decision(
                    idx=fi,
                    decision="keep",
                    reason=f"sweep-revert: {sweeper_reason}",
                    topic=current.topic,
                    source="sweep-revert",
                )

        log.info(
            "sweep: chunk %d/%d done (kept %d, redacted %d in this batch)",
            batch_start // SWEEP_BATCH + 1,
            (len(flagged_idxs) + SWEEP_BATCH - 1) // SWEEP_BATCH,
            sum(1 for fi in batch if decision_by_idx[fi].decision == "keep"),
            sum(1 for fi in batch if decision_by_idx[fi].decision == "redact"),
        )

    log.info("sweep: %d reverted to keep, %d confirmed redact", reverted, confirmed)
    new_decisions = [decision_by_idx[d.idx] for d in decisions]
    return new_decisions, reverted, confirmed
