"""LLM notes and optional enrichment for redacted meeting transcripts.

The normal pipeline uses one overview call to write summary/tasks/topics.
Chunk-level transcript enrichment is kept as an explicit/manual memory-search
path because it is expensive and usually redundant for meeting notes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from . import llm
from .config import Config
from .redact import Bullet, parse_transcript

log = logging.getLogger(__name__)

STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "because",
    "before",
    "being",
    "between",
    "could",
    "first",
    "from",
    "have",
    "here",
    "into",
    "just",
    "like",
    "more",
    "need",
    "only",
    "other",
    "over",
    "same",
    "some",
    "than",
    "that",
    "then",
    "there",
    "these",
    "thing",
    "think",
    "this",
    "those",
    "through",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "will",
    "ćemo",
    "biti",
    "bilo",
    "bila",
    "bili",
    "kako",
    "koji",
    "koja",
    "koje",
    "kada",
    "neki",
    "neka",
    "neke",
    "ovo",
    "sada",
    "samo",
    "tamo",
    "toga",
    "treba",
    "zato",
}


@dataclass(frozen=True)
class SemanticAtom:
    bullets: list[Bullet]
    text: str
    char_count: int
    terms: set[str]


@dataclass
class EnrichmentChunk:
    ordinal: int
    start_time: str
    end_time: str
    speakers: list[str]
    bullets: list[Bullet]
    text: str
    word_count: int
    embedding: np.ndarray | None = None
    enriched_text: str = ""
    context_topic: str = ""
    context_domain: str = ""
    context_entities: list[str] = field(default_factory=list)
    context_summary: str = ""
    failed: bool = False
    error: str = ""


@dataclass
class EnrichmentReport:
    chunks: int
    bullets_total: int
    failed_chunks: list[int] = field(default_factory=list)
    source_transcript: str = ""
    output_path: str = ""
    report_path: str = ""
    summary_path: str = ""
    tasks_path: str = ""
    topics_path: str = ""
    conclusions_path: str = ""
    memory_sentences_path: str = ""
    model: str = ""
    embedding_backend: str = ""
    embedding_model: str = ""
    generated_at: str = ""


@dataclass
class MeetingNotesReport:
    bullets_total: int
    source_transcript: str = ""
    report_path: str = ""
    overview_path: str = ""
    summary_path: str = ""
    tasks_path: str = ""
    topics_path: str = ""
    model: str = ""
    generated_at: str = ""


def words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text, flags=re.UNICODE)


def word_count(text: str) -> int:
    return len(words(text))


def anchor_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[\w'-]{4,}", text.lower(), flags=re.UNICODE):
        if token not in STOPWORDS and not token.isdigit():
            terms.add(token)
    return terms


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def format_bullet(bullet: Bullet) -> str:
    return f"{bullet.speaker} [{bullet.timestamp}]: {bullet.text}"


_VOICE_LABEL_RE = re.compile(r"^voice_\d+$", re.IGNORECASE)


def _build_speaker_friendly_map(
    bullets: list[Bullet],
    meeting_dir: Path | None,
    threshold: float,
) -> dict[str, str]:
    """Build a `raw_label -> friendly_label` map for overview/tasks input.

    Confident voice-library matches (score >= threshold) become the matched
    person name. Everything else (including unmatched diarization placeholders
    like `voice_2` and any speaker that did not clear the threshold) becomes a
    stable `Speaker A`, `Speaker B`, ... label assigned in order of first
    appearance in the transcript. Speakers that already have a non-`voice_*`
    label (e.g. a real name from a manual rename) pass through unchanged.

    The original transcript bullets are not mutated; downstream artifacts that
    rely on raw voice labels stay intact.
    """
    confident_match: dict[str, str] = {}
    if meeting_dir is not None:
        meta_path = meeting_dir / "meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                log.warning("speaker map: could not parse meta.json (%s)", exc)
                meta = {}
            for entry in meta.get("speakers", []) or []:
                label = (entry.get("label") or "").strip()
                name = (entry.get("match") or "").strip()
                score = entry.get("score") or 0.0
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    score = 0.0
                if label and name and score >= threshold:
                    confident_match[label] = name

    seen_order: list[str] = []
    for b in bullets:
        if b.speaker not in seen_order:
            seen_order.append(b.speaker)

    fallback_pool = (
        f"Speaker {chr(ord('A') + i)}" for i in range(26)
    )
    fallback_iter = iter(fallback_pool)
    mapping: dict[str, str] = {}
    for label in seen_order:
        if label in confident_match:
            mapping[label] = confident_match[label]
            continue
        if _VOICE_LABEL_RE.match(label or ""):
            try:
                mapping[label] = next(fallback_iter)
            except StopIteration:
                mapping[label] = "Speaker"
            continue
        mapping[label] = label
    return mapping


def _relabel_bullets(
    bullets: list[Bullet],
    speaker_map: dict[str, str],
) -> list[Bullet]:
    """Return a shallow copy of `bullets` with speakers swapped per the map.
    Bullets whose speaker is not in the map pass through unchanged."""
    if not speaker_map:
        return list(bullets)
    out: list[Bullet] = []
    for b in bullets:
        new_label = speaker_map.get(b.speaker, b.speaker)
        if new_label == b.speaker:
            out.append(b)
        else:
            out.append(
                Bullet(
                    idx=b.idx,
                    speaker=new_label,
                    timestamp=b.timestamp,
                    text=b.text,
                    raw_line=b.raw_line,
                )
            )
    return out


def semantic_atoms(
    bullets: list[Bullet],
    target_chars: int = 260,
) -> list[SemanticAtom]:
    atoms: list[SemanticAtom] = []
    current: list[Bullet] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        text = "\n".join(format_bullet(bullet) for bullet in current)
        atoms.append(
            SemanticAtom(
                bullets=current,
                text=text,
                char_count=len(text),
                terms=anchor_terms(text),
            )
        )
        current = []
        current_chars = 0

    for bullet in bullets:
        formatted = format_bullet(bullet)
        incoming_chars = len(formatted) + 1
        if current and current_chars + incoming_chars > target_chars:
            flush()
        current.append(bullet)
        current_chars += incoming_chars
    flush()
    return atoms


def _hash_embedding(text: str, dims: int = 384) -> np.ndarray:
    vector = np.zeros(dims, dtype=np.float32)
    tokens = [token for token in words(text.lower()) if token not in STOPWORDS]
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[idx] += sign
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def _hash_embeddings(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    return np.vstack([_hash_embedding(text) for text in texts]).astype(np.float32)


def _sentence_transformer_embeddings(texts: list[str], cfg: Config) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        cfg.enrich_embedding_model,
        local_files_only=True,
        device="cpu",
    )
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _ollama_embeddings(texts: list[str], cfg: Config) -> np.ndarray:
    with httpx.Client(timeout=120.0) as client:
        response = client.post(
            f"{cfg.ollama_url.rstrip('/')}/api/embed",
            json={"model": cfg.enrich_embedding_model, "input": texts, "truncate": True},
        )
        response.raise_for_status()
        data = response.json()
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise ValueError("ollama embed response missing embeddings")
    return normalize(np.asarray(embeddings, dtype=np.float32))


def embed_texts(texts: list[str], cfg: Config) -> tuple[np.ndarray, str]:
    backend = cfg.enrich_embedding_backend.strip().lower()
    if backend in {"sentence-transformers", "sentence_transformers", "st"}:
        try:
            return _sentence_transformer_embeddings(texts, cfg), "sentence-transformers"
        except Exception as exc:
            log.warning("enrich embeddings: sentence-transformers failed, using hash fallback: %s", exc)
    elif backend == "ollama":
        try:
            return _ollama_embeddings(texts, cfg), "ollama"
        except Exception as exc:
            log.warning("enrich embeddings: ollama failed, using hash fallback: %s", exc)
    elif backend != "hash":
        log.warning("enrich embeddings: unknown backend %r, using hash fallback", backend)
    return _hash_embeddings(texts), "hash"


def _chunk_from_atoms(ordinal: int, atoms: list[SemanticAtom]) -> EnrichmentChunk:
    bullets = [bullet for atom in atoms for bullet in atom.bullets]
    speakers = list(dict.fromkeys(bullet.speaker for bullet in bullets))
    text = "\n".join(format_bullet(bullet) for bullet in bullets)
    return EnrichmentChunk(
        ordinal=ordinal,
        start_time=bullets[0].timestamp,
        end_time=bullets[-1].timestamp,
        speakers=speakers,
        bullets=bullets,
        text=text,
        word_count=word_count(text),
    )


def semantic_chunks(bullets: list[Bullet], cfg: Config) -> tuple[list[EnrichmentChunk], str]:
    if not bullets:
        return [], cfg.enrich_embedding_backend

    atoms = semantic_atoms(bullets, target_chars=cfg.enrich_atom_chars)
    if not atoms:
        return [], cfg.enrich_embedding_backend

    atom_vectors, backend_used = embed_texts([atom.text for atom in atoms], cfg)
    groups: list[list[int]] = []
    current: list[int] = []
    current_vecs: list[np.ndarray] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_vecs, current_chars
        if current:
            groups.append(current)
        current = []
        current_vecs = []
        current_chars = 0

    for index, atom in enumerate(atoms):
        vec = atom_vectors[index]
        if not current:
            current = [index]
            current_vecs = [vec]
            current_chars = atom.char_count
            continue

        centroid = normalize(np.vstack(current_vecs).mean(axis=0, keepdims=True))[0]
        sim_to_centroid = cosine(vec, centroid)
        prev_sim = cosine(vec, current_vecs[-1])

        should_break = False
        if current_chars >= cfg.enrich_max_chars:
            should_break = True
        elif current_chars >= cfg.enrich_min_chars:
            should_break = (
                sim_to_centroid < cfg.enrich_similarity_threshold
                and prev_sim < cfg.enrich_similarity_threshold
            )

        if should_break:
            flush()

        current.append(index)
        current_vecs.append(vec)
        current_chars += atom.char_count + 1

    flush()

    if len(groups) > 1:
        last_chars = sum(atoms[index].char_count for index in groups[-1])
        if last_chars < cfg.enrich_min_chars:
            groups[-2].extend(groups[-1])
            groups.pop()

    chunks = [
        _chunk_from_atoms(ordinal, [atoms[index] for index in group])
        for ordinal, group in enumerate(groups)
    ]
    for chunk, group in zip(chunks, groups):
        vectors = atom_vectors[group]
        chunk.embedding = normalize(vectors.mean(axis=0, keepdims=True))[0]
    return chunks, backend_used


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^\s*(/think|/no_think)\s*", "", text)
    text = re.sub(r"\s*(/think|/no_think)\s*$", "", text)
    return text.strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    text = _strip_thinking(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no JSON object in LLM response: {text[:240]}")
    return json.loads(text[start : end + 1])


def _call_ollama_json(prompt: str, cfg: Config) -> dict[str, Any]:
    # Output budget is high because thinking mode emits CoT before the JSON.
    # The CoT goes into a separate `thinking` field via /api/chat, but with
    # /api/generate it can leak into the response — _extract_json_object
    # tolerates that by finding the JSON object boundaries.
    output_budget = 6000 if cfg.enrich_think else 5000
    needed = int((_estimate_tokens(prompt) + output_budget) * 1.2)
    num_ctx = min(_round_up_ctx(max(needed, 16384)), _safe_max_ctx(cfg.enrich_model))
    payload: dict[str, Any] = {
        "model": cfg.enrich_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "top_p": 0.8,
            "num_predict": output_budget,
            "num_ctx": num_ctx,
            "num_gpu": 999,
        },
    }
    if cfg.enrich_think:
        payload["think"] = True
    try:
        try:
            body = llm.generate(cfg, "enrich", payload, timeout=600.0)
        except llm.LLMError as exc:
            if exc.status_code != 400 or payload.pop("think", None) is None:
                raise
            log.warning(
                "enrich call rejected think=true for %s; retrying without think (%s)",
                cfg.enrich_model,
                exc.body[:240],
            )
            body = llm.generate(cfg, "enrich", payload, timeout=600.0)
    except llm.LLMError as exc:
        raise RuntimeError(f"enrich generate failed: {exc}") from exc
    raw = body.get("response", "").strip()
    if not raw:
        return {}
    return _extract_json_object(raw)


def _shorten(text: str, width: int = 1400) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= width:
        return text
    return text[: width - 3].rstrip() + "..."


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate. ~3.5 chars per token for mixed English/Slavic."""
    return max(1, len(text) // 3 + 1)


# Per-model SAFE-QUALITY ctx — the largest num_ctx where the model still reasons
# reliably across the whole window. This is intentionally smaller than the
# native max: qwen3:8b advertises 40k native but long-context reasoning collapses
# well before that. When a transcript exceeds this, we map-reduce instead of
# stretching the window.
_MODEL_SAFE_CTX: dict[str, int] = {
    "qwen3:8b": 24576,
    "qwen3:14b": 32768,
    "qwen3:32b": 40960,
    "qwen3:30b-a3b": 65536,
    "qwen3:235b-a22b": 65536,
    "qwen3:4b": 24576,
    "gemma3:1b": 16384,
    "gemma3:4b": 32768,
    "gemma3:12b": 65536,
    # 27b advertises a larger window, but 40k ctx can fail on this 24GB setup.
    # 32k has been reliable for whole-meeting overview/conclusion calls.
    "gemma3:27b": 32768,
    "gpt-oss:20b": 65536,
    "gpt-oss:120b": 131072,
    "eurollm": 4096,
    "phi-4": 12288,
    "mistral-small": 65536,
}


def _safe_max_ctx(model: str) -> int:
    """Return the largest num_ctx where `model` still reasons well across the
    whole window. Below the native max on purpose — long-context reasoning
    degrades before native limits are hit. Unknown models default to 16k."""
    if not model:
        return 16384
    name = model.lower()
    for prefix, ctx in _MODEL_SAFE_CTX.items():
        if name.startswith(prefix):
            return ctx
    return 16384


def _round_up_ctx(needed: int) -> int:
    """Round num_ctx up to the next sensible step. Ollama allocates in chunks
    anyway, and going slightly over makes prompt growth painless."""
    for step in (4096, 8192, 16384, 24576, 32768, 40960, 49152, 65536,
                 81920, 98304, 131072, 196608, 262144):
        if needed <= step:
            return step
    return needed


def _task_heading(task_owner: str) -> str:
    owner = task_owner.strip() or "You"
    return f"Tasks for {owner}"


def _build_overview_prompt(transcript: str, task_owner: str = "You") -> str:
    task_heading = _task_heading(task_owner)
    return textwrap.dedent(
        f"""
        Read this meeting transcript and produce a useful, concrete overview.
        Downstream passes will use it as global context, and a human will read it
        as the meeting recap. Name the actual things that were discussed, not
        generic categories.

        Output exactly these sections, in this order, no preamble:

        ## TL;DR
        - 2-4 bullets. The shortest possible answer to "what was this meeting
          about and what came out of it?". Plain English, no jargon padding.

        ## Decisions
        - Each decision the group made, in their own words where possible.
          A decision is a "we will / we won't / let's do X" statement that
          someone agreed with.
        - Format each item as "- <decision>" by default. Only append " — <rationale or owner>"
          when the transcript actually states a rationale or owner. If neither was
          stated, do NOT append a dash or any placeholder text such as "no rationale
          stated", "n/a", "unassigned", or "no owner". Just stop after the decision.
        - If nothing was decided, write "(none)".

        ## Action items
        - Concrete next steps. Format: "<owner> — <action> [<due if stated>]".
          Owner is a person's name when given, otherwise "unassigned". Omit the
          due-date bracket unless the transcript states that exact deadline.
          Never infer deadlines such as "next week", "end of sprint", or
          "later" from general discussion.
        - Decide {task_heading} first, even though this section appears
          earlier in the output. Before writing Action items, exclude every
          item that belongs inside a {task_owner} feature topic.
        - This section is for owners other than {task_owner}, plus truly
          unassigned concrete work. Do not list {task_owner}-owned work here
          if it belongs under {task_heading}. Skip actions where no one took
          ownership and no concrete artifact is implied. If an apparently
          unassigned item is part of a feature handed to {task_owner}, move it
          into that feature under {task_heading}. Do not create action items
          from screen navigation, clicking, filtering, sorting, showing, or
          immediate resend/clarification requests during the call. If none,
          write "(none)".
        - Final dedupe rule: no same feature, subtask, filter, field, upload,
          settings page, permission, or UI requirement may appear in both
          Action items and {task_heading}. If it overlaps, keep it only under
          {task_heading}.

        ## {task_heading}
        - Tasks that {task_owner} should do after the meeting. Include tasks
          assigned to {task_owner}, accepted by {task_owner}, or directed at
          {task_owner} in second person ("you need to", "what I need from you",
          "take time to work out", equivalent phrasing in any language). If a
          task belongs to someone else, leave it in Action items only.
        - Read owner tasks as a practical handoff: extract the requested
          deliverables, not every detail mentioned while demonstrating the
          product. Mark something as a task only if it implies code, config,
          design, data modeling, or a concrete review that {task_owner} is
          expected to perform.
        - Group tasks by work topic, not by transcript order. One top-level
          bullet should represent one coherent topic or feature area.
          Format top-level bullets as: "- <topic>: <one-line task outcome>".
          Use plain markdown bullets. Never wrap topic labels in bold.
        - Merge implementation details that belong to the same feature into
          one topic with subtasks. Do not split form fields, state/status
          behavior, permissions, data objects, and UI placement into separate
          top-level tasks when the meeting discussed them as one feature flow.
          Likewise, command entry points, generated content, refinement,
          display placement, sharing, and visibility rules for one workflow
          should usually be one top-level task.
        - A top-level task must be an independent deliverable. If a possible
          top-level task has only one narrow detail, fold it into the nearest
          larger feature topic.
        - If the speaker asks {task_owner} to define behavior, model rules,
          or make a judgment, treat that as part of {task_owner}'s task. Do
          not move assigned design choices into Action items or blockers.
        - Add subtasks only when the transcript mentions concrete smaller
          steps. Format subtasks as indented bullets under the topic. Keep
          every task and subtask one line.
        - Prefer the final edited state of the conversation. If a later recap
          narrows, removes, or replaces earlier ideas, keep the final version
          only. Fold repeated wrap-up details into existing topics.
        - Prefer exact topic names from the transcript, but convert vague demo
          words into concrete feature names when the surrounding context makes
          the feature clear.
        - Exclude things described as already done, background context, demos,
          tooling bragging, or general direction unless the speaker also asks
          {task_owner} to change or verify something specific.
        - Avoid standalone generic tasks like "final QA and polish", "improve
          UX", "document this", "follow up", or "test everything". If the
          transcript requests a review, attach the concrete acceptance details
          to the relevant feature topic instead of making a vague task.
        - Exclude live meeting-control commands. Imperatives such as "go to",
          "open", "click", "scroll", "filter", "sort", "show me", "look at",
          "send/share this now", or equivalent phrasing in any language are not
          post-meeting tasks when they are used to navigate a screen, run the
          meeting, inspect an existing UI, or request an immediate explanation.
          Keep only durable post-meeting work.
        - Avoid speculative architecture, extra workflow systems, integrations,
          or logic that were not explicitly requested. If none, write "(none)".

        ## Open questions / blockers
        - Things explicitly unresolved, parked, or stuck. Include who raised
          it. Do not list ordinary implementation choices assigned to
          {task_owner}; keep them as subtasks. Do not list live discussion
          uncertainty unless the meeting ended with it still explicitly
          blocking a next step. If none, write "(none)".

        ## Discussion topics
        - 5-15 specific subjects raised, in chronological order. One short
          bullet each. This is the narrative thread of the meeting, not a tag
          cloud.

        ## Key entities
        - **People**: only humans actually named as speakers or addressed in
          the discussion by an actual personal name. Do NOT list department
          names (HR, Finance, Security), product names, company names, or
          generic role words (Manager, Speaker, Super) here. Do NOT list
          technical speaker IDs that start with `voice_` (such as `voice_2`,
          `voice_11`): those are diarization placeholders, not people. If an
          un-named speaker is important, refer to them by their role (e.g.
          "the PR author", "the reviewer") elsewhere in the document but omit
          them from this list.
        - **Products / projects**: tools, apps, codebases, internal projects.
        - **Companies / clients**: external orgs.
        - **Tools / repos / locations**: SharePoint paths, git branches, etc.
        - **Deadlines**: anything time-bound that was mentioned.
          Group by type. Skip a group if empty.

        Rules:
        - Never output raw speaker IDs like `voice_2`, `voice_11`, or any token
          starting with `voice_` followed by digits. Those are diarization
          placeholders, not human names. If a speaker is not addressed by a
          real personal name anywhere in the transcript, refer to them by a
          short role phrase ("the PR author", "the reviewer", "the colleague
          asking about file types"). Use the role consistently across all
          sections. Never invent a name.
        - Distinguish completed vs. proposed/in-progress work in the TL;DR and
          Decisions. If the team is discussing merging, deploying, or shipping
          something during the meeting, do not describe it as already merged,
          deployed, or shipped. Use "agreed to merge X today" not "the merged
          PR was reviewed" when the merge has not yet happened.
        - Use the exact names and terms used in the transcript. If a name has
          two spellings (e.g. "Sam" and "Sammy"), pick the one used most
          often and use it consistently.
        - Numbers, money amounts, and durations must be quoted verbatim from
          the transcript. Do NOT invent zeros or change orders of magnitude.
        - Preserve negations and contrasts. If the transcript says "not X, Y"
          or "we won't use X, use Y", keep Y and do not turn X into a task,
          decision, or requirement.
        - Treat jokes, name-calling, and renaming gags as filler — exclude
          them from Decisions, Action items, {task_heading}, and Topics.
        - Do not invent productivity tasks like "follow up" or "document
          this" unless the transcript mentions that work or makes
          {task_owner}'s ownership explicit.
        - Drop ephemeral send/resend/show/share/help-now requests made during
          the call unless they clearly ask for durable post-meeting follow-up.
        - Never invent deadlines, owners, due dates, delivery dates, priorities,
          sprint timing, or follow-up dates. If the transcript does not state a
          deadline verbatim, do not include one.
        - Before finalizing, remove semantic duplicates across sections. A
          concrete implementation detail that is already under {task_heading}
          must not also appear under Action items or Open questions.
        - Do not include greetings, smalltalk, or off-topic chatter.
        - If the transcript contains untranslated foreign-language fragments,
          translate them silently into English for the overview; never copy
          raw foreign words into your output.
        - Output markdown only. No JSON, no commentary, no preamble.

        Transcript:
        {transcript}
        """
    ).strip()


def _call_overview(prompt: str, num_ctx: int, model: str, cfg: Config) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.15,
            "top_p": 0.8,
            "num_predict": _OVERVIEW_OUTPUT_BUDGET,
            "num_ctx": num_ctx,
            "num_gpu": 999,
        },
    }
    body = llm.generate(cfg, "summary", payload, timeout=900.0)
    return _strip_thinking(body.get("response", "").strip())


# Output budget bumped from 4000 -> 5000 because the overview now includes a
# dedicated owner task list with optional subtasks. Prompt overhead tracks the
# longer instruction block.
_OVERVIEW_OUTPUT_BUDGET = 5000
_OVERVIEW_PROMPT_OVERHEAD = 1300
_OVERVIEW_SAFETY_MARGIN = 1.15
_OWNER_TASK_OUTPUT_BUDGET = 3500
_OWNER_TASK_PROMPT_OVERHEAD = 1100
_OWNER_TASK_SAFETY_MARGIN = 1.15


def _split_bullets_by_tokens(
    bullets: list[Bullet], target_input_tokens: int,
) -> list[list[Bullet]]:
    """Split bullets into segments where each segment's rendered text stays
    under `target_input_tokens`. Splits between bullets only — never inside one,
    so speaker turns stay intact."""
    segments: list[list[Bullet]] = []
    current: list[Bullet] = []
    current_tokens = 0
    for b in bullets:
        bt = _estimate_tokens(format_bullet(b))
        if current and current_tokens + bt > target_input_tokens:
            segments.append(current)
            current = []
            current_tokens = 0
        current.append(b)
        current_tokens += bt
    if current:
        segments.append(current)
    return segments


def _build_overview_reduce_prompt(
    combined_partials: str,
    task_owner: str = "You",
) -> str:
    task_heading = _task_heading(task_owner)
    return textwrap.dedent(
        f"""
        You are consolidating partial overviews of a SINGLE meeting. Each partial
        below was produced by the same prompt over a contiguous slice of the
        same transcript. Merge them into one coherent overview using the same
        section structure.

        Output exactly these sections, in this order, no preamble:

        ## TL;DR
        - 2-4 bullets. Highest-signal summary of the whole meeting.

        ## Decisions
        - Every distinct decision across all partials. Format:
          "<decision> — <rationale or owner>". Deduplicate. If none, "(none)".

        ## Action items
        - Every distinct concrete next step. Format:
          "<owner> — <action> [<due if stated>]".
        - Keep only owners other than {task_owner}, plus truly unassigned
          concrete work. If a {task_owner}-owned item appears here, move it
          into {task_heading} and remove it from Action items. If an unassigned
          item is a subtask of a {task_owner} feature, fold it into that feature
          instead of keeping it here. Drop live meeting-control commands and
          immediate clarification/resend requests. Deduplicate. If none,
          "(none)".

        ## {task_heading}
        - Every distinct {task_owner}-owned task from the partials, grouped by
          coherent work topic or feature area. Top-level format:
          "- <topic>: <one-line task outcome>".
          Use plain markdown bullets; never bold topic labels.
        - Count direct second-person instructions to {task_owner} as
          {task_owner}-owned tasks, even when a partial did not repeat the
          name.
        - Merge same-feature details into one topic with subtasks. Do not
          split a feature dependency into a separate top-level task just
          because it appeared later in the transcript. Fold vague review work
          into the relevant feature topic when concrete acceptance details are
          present. Merge command entry points, generated content, refinement,
          display placement, sharing, and visibility rules when they are one
          workflow.
        - Drop screen navigation, clicking, filtering, sorting, showing, or
          immediate explanation requests from the task list unless a durable
          post-meeting change or artifact is requested.
        - Keep only independent deliverables as top-level tasks. Fold one-detail
          items into their nearest larger feature topic.
        - Assigned design choices and behavior definitions belong in
          {task_heading}, not in Action items or blockers.
        - Include subtasks as indented bullets only when a partial already
          gave concrete smaller steps. Keep every task and subtask one line.
        - If a later partial removes, rejects, or replaces an earlier task,
          keep the final edited state only. Deduplicate. If none, "(none)".

        ## Open questions / blockers
        - Unresolved, parked, or stuck items raised across partials. Do not
          list ordinary implementation choices assigned to {task_owner}. Do not
          list live discussion uncertainty unless it still blocks a next step at
          the end of the meeting. If none, "(none)".

        ## Discussion topics
        - Specific subjects raised across the meeting in chronological order.
          Deduplicate same-subject bullets.

        ## Key entities
        - **People**: only humans actually named as speakers or addressed.
          NOT department names, products, companies, or role words.
        - **Products / projects**, **Companies / clients**,
          **Tools / repos / locations**, **Deadlines**.
          Deduplicate. Preserve exact names from partials.

        Rules:
        - Treat each partial as evidence. Do NOT introduce content absent from
          every partial.
        - When two partials disagree on a number, owner, or name spelling,
          prefer the one mentioned more often; if tied, prefer the earlier
          partial.
        - Numbers and money amounts: quote verbatim, never invent zeros.
        - Deduplicate aggressively — same decision phrased two ways = one bullet.
        - Drop jokes, smalltalk, renaming gags, already-done work, background
          context, demos, tooling bragging, invented follow-up work, generic
          QA/polish tasks, and speculative extras not supported by a partial.
        - Output markdown only. No JSON. No commentary. No preamble.

        Partial overviews:
        {combined_partials}
        """
    ).strip()


def _overview_single_pass(
    transcript: str, num_ctx: int, model: str, cfg: Config,
) -> str:
    try:
        return _call_overview(
            _build_overview_prompt(transcript, cfg.task_owner),
            num_ctx,
            model,
            cfg,
        )
    except Exception as exc:
        log.warning("overview call failed (%s); proceeding without overview", exc)
        return ""


def _overview_map_reduce(
    bullets: list[Bullet],
    target_input_tokens: int,
    cap: int,
    model: str,
    cfg: Config,
    context: str = "",
) -> str:
    """Map: split bullets into segments that each fit `target_input_tokens`,
    run the overview prompt on each. Reduce: feed all partials to one final
    consolidation call."""
    segments = _split_bullets_by_tokens(bullets, target_input_tokens)
    log.info("overview: map-reduce, %d segments", len(segments))

    partials: list[str] = []
    for i, segment in enumerate(segments, 1):
        seg_text = context + "\n".join(format_bullet(b) for b in segment)
        seg_tokens = _estimate_tokens(seg_text)
        seg_ctx = min(
            _round_up_ctx(int((seg_tokens + _OVERVIEW_PROMPT_OVERHEAD
                              + _OVERVIEW_OUTPUT_BUDGET) * _OVERVIEW_SAFETY_MARGIN)),
            cap,
        )
        log.info(
            "overview map %d/%d: %d bullets, ~%d input tokens, num_ctx=%d",
            i, len(segments), len(segment), seg_tokens, seg_ctx,
        )
        try:
            partial = _call_overview(
                _build_overview_prompt(seg_text, cfg.task_owner),
                seg_ctx,
                model,
                cfg,
            )
        except Exception as exc:
            log.warning("overview map %d failed (%s); skipping segment", i, exc)
            continue
        if partial:
            partials.append(partial)

    if not partials:
        log.warning("overview: all map calls failed; proceeding without overview")
        return ""
    if len(partials) == 1:
        return partials[0]

    combined = "\n\n---\n\n".join(
        f"### Partial {i}\n{p}" for i, p in enumerate(partials, 1)
    )
    reduce_prompt = _build_overview_reduce_prompt(combined, cfg.task_owner)
    reduce_input_tokens = _estimate_tokens(reduce_prompt)
    reduce_ctx = min(
        _round_up_ctx(int((reduce_input_tokens + _OVERVIEW_OUTPUT_BUDGET)
                          * _OVERVIEW_SAFETY_MARGIN)),
        cap,
    )
    log.info(
        "overview reduce: combining %d partials, ~%d input tokens, num_ctx=%d",
        len(partials), reduce_input_tokens, reduce_ctx,
    )
    try:
        reduced = _call_overview(reduce_prompt, reduce_ctx, model, cfg)
        if reduced:
            return reduced
        log.warning("overview reduce returned empty; falling back to concatenated partials")
        return combined
    except Exception as exc:
        log.warning(
            "overview reduce failed (%s); falling back to concatenated partials",
            exc,
        )
        return combined


def _build_owner_tasks_prompt(
    transcript: str,
    task_owner: str = "You",
    overview: str = "",
) -> str:
    task_heading = _task_heading(task_owner)
    overview_block = ""
    if overview.strip():
        overview_block = textwrap.dedent(
            f"""
            Meeting overview for orientation only. The transcript is the source
            of truth for tasks:
            {overview.strip()}

            """
        )
    return textwrap.dedent(
        f"""
        Extract the practical post-meeting task list from this transcript.
        This is not meeting minutes. Output only concrete work that remains to
        be done after the conversation.

        What counts as a task (capture first, then merge):
        - Anything the {task_owner} (or another named owner) is explicitly
          asked to add, change, fix, define, model, design, implement, or
          verify after the meeting. Include small but specific items such as
          "add a field/status/indicator", "expose X in the UI", "make Y
          visible without checking logs", or "add a variable to record Z".
          Capture these even when the speaker frames them as a small
          follow-up — they are not "current behavior" if the request is to
          add or change something that does not yet exist.
        - Walk the transcript once and list every such request before
          applying the merge/exclusion rules below. Only then fold related
          items into the same feature topic.

        Forbidden outputs:
        - Do not output any task or action item about sending, resending,
          showing, sharing, or forwarding the meeting summary, transcript,
          notes, recording, screen, link, or other meeting artifact.
        - Do not output screen-navigation tasks such as clicking, filtering,
          sorting, opening, or showing something during the call.
        - Do not output existing filters/statuses/dashboards as tasks when they
          are described as current behavior or as a walkthrough example.
          However, if the speaker asks to ADD a new status, indicator, field,
          or piece of metadata to make existing behavior visible or
          debuggable, that IS a task. Distinguish "X already works" (drop)
          from "we should add X so the user can see it" (keep).
        - Do not output planning/goal-definition as a separate top-level task
          when it belongs to the same initiative as an implementation task.
        - Never output raw speaker IDs like `voice_2`, `voice_11`, or any token
          starting with `voice_` followed by digits, as owners or in any other
          field. If an owner is not addressed by a real personal name in the
          transcript, drop the owner attribution or use a short descriptive
          role ("the PR reviewer", "the colleague handling deployment").
          Never invent a name.

        Work privately in this order before writing the answer:
        1. Identify all remaining concrete work.
        2. Assign ownership. Direct second-person delegation to {task_owner}
           counts as {task_owner} ownership.
        3. Discard already-done work, demos, status updates, prioritization,
           background context, tooling comments, and vague QA/polish.
        4. Merge items into coherent deliverables.
        5. Write only the final merged list. Do not mention discarded items.

        Output exactly these sections, in this order, no preamble:

        ## {task_heading}
        - Tasks that {task_owner} should do after the meeting.
        - Count direct second-person delegation to {task_owner} as ownership
          even if the name is not repeated ("you need to", "what I need from
          you", "take time to work out", equivalent phrasing in any language).
        - Exclude tasks for the meeting leader unless the leader explicitly says
          "I will", "I need to", or equivalent first-person commitment.
        - Group by coherent feature, workflow, or deliverable. Top-level format:
          "- <topic>: <one-line outcome>".
          A valid top-level line contains no "**" formatting.
        - Prefer a small number of high-signal top-level tasks. Use a new
          top-level task only when it cannot reasonably be a subtask of another
          task in the same feature area.
        - Keep only independent deliverables as top-level tasks. Fold narrow
          details into the closest larger feature topic.
        - If one umbrella initiative contains several supporting mechanics or
          surfaces, use the umbrella as one top-level task and combine the
          supporting parts as subtasks. Do not split by submodule when the
          submodules are implementation details of one requested initiative.
        - Merge details that belong to one workflow: form fields, data objects,
          statuses, permissions, UI placement, generated content, command entry
          points, refinement behavior, sharing, and visibility rules.
          Creation, categorization, movement, and review/checking for the same
          business object are usually one feature task. Commands, generated
          summaries, display placement, refinement, sharing, and access rules
          for the same AI workflow are usually one feature task.
          If the same workflow applies to several object contexts, keep one
          top-level task and list the contexts as subtasks.
          Do not split commands away from the workflow they trigger.
        - Preserve work layers inside a deliverable when the transcript implies
          them. A feature/project can have conceptual rules, internal mechanics,
          data/process changes, user-facing surface, and rollout/verification
          work. Keep those layers as subtasks under the same top-level
          deliverable instead of flattening them into unrelated tasks.
          Use the domain words from the transcript when possible; do not force
          software labels like backend/frontend unless the meeting actually
          uses or implies those layers.
        - If the same owner is asked to plan an idea and then implement that
          same idea, output one top-level deliverable, not separate planning
          and implementation tasks. Put planning/concept work first as a
          subtask, then the internal mechanics/process/data work, then the
          user-facing or operational surface work.
        - If the whole meeting is mostly about one requested project or feature,
          prefer one top-level task with layered subtasks over several
          top-level tasks split by concept/backend/UI/process. Separate
          top-level tasks only when they are genuinely independent outcomes.
        - Layered subtasks may use short prefixes like "Concept:", "Internal
          mechanics:", "User-facing surface:", or domain-specific equivalents
          when those layers are supported by the transcript. For software,
          internal mechanics may mean backend/database/domain rules and
          user-facing surface may mean frontend/UI; for other domains, use the
          equivalent non-software language.
          Use at most one subtask per layer. Put layer details on that same
          line after the prefix; do not create child bullets under a layer.
          Do not output both a layer subtask and separate sibling subtasks that
          merely repeat details already covered by the layer.
          If several details share a layer, combine them into one semicolon- or
          comma-separated subtask for that layer.
        - A concrete review/check item belongs under the feature being reviewed,
          not as a separate task, unless review is the only requested work.
        - Use subtasks only for concrete smaller steps mentioned in the
          transcript. Format subtasks as indented bullets. Keep each line short.
          Do not nest subtasks more than one level; flatten nested details into
          separate subtasks.
          Valid task output has only top-level bullets (`- `) and one-level
          subtasks (`  - `). It must contain no deeper bullet indentation.
        - Include named variants, types, or supported contexts when they are
          part of the requested implementation.
        - Assigned design choices and behavior definitions are tasks for
          {task_owner}; do not list them as unassigned or blocked.
        - Keep object nouns consistent. If the transcript says a field, status,
          permission, or setting belongs to one object, do not move it to a
          different object in the task list.
        - Preserve negations and contrasts. If the transcript says "not X, Y",
          "we won't use X, use Y", or equivalent phrasing in any language,
          record Y and do not turn X into a task or requirement.
        - Do not invent symmetric operations or lifecycle states. If the
          transcript only says start, add, show, assign, open, or create, do
          not add stop, remove, hide, unassign, close, delete, archive, or the
          reverse operation unless it is explicitly mentioned.
          A time phrase such as "at the end of the week/month/project" tells
          when another action happens; it is not itself an "end" lifecycle
          operation unless the transcript asks to implement ending/closing.
        - For allocations, estimates, budgets, limits, or counters, distinguish
          the entered source value from a derived aggregate. If values are
          entered per person/item and rolled up elsewhere, describe both parts
          accurately instead of moving the input field to the aggregate object.
        - In a handoff, "we need to review", "this needs to pass", "check for
          bugs", or equivalent phrasing is owner work when the surrounding
          feature was assigned to {task_owner}. Fold it into that feature.
        - Keep sharing controls separate from external-user access rules. Do
          not imply that external users can see something unless the transcript
          explicitly says the sharing rule allows that.
        - Prioritization statements such as "focus on X" are direction, not
          action items. Do not assign them as tasks unless the transcript names
          concrete work.
        - Ephemeral communication during the call is not a task: "send/resend
          this summary", "send me that again", "share this now", "show me",
          "help me with this now", and similar immediate requests should be
          dropped unless the speaker clearly asks for a durable post-meeting
          artifact or follow-up.
        - Do not mention dropped or excluded items anywhere in the output.
        - Exclude already-done work, demonstrations, background context,
          general direction, side comments about tools used to record or
          summarize the meeting, and generic "review/test/polish" unless the
          transcript gives concrete acceptance details. Fold concrete review
          details into the relevant feature topic.
        - Strongly exclude existing-state descriptions. Phrases like
          "already solved", "I already added", "I put", "I made", "currently
          works", "this is how it works now", or equivalent wording describe
          evidence/context, not future tasks, unless the speaker asks
          {task_owner} to change that existing behavior.
        - Do not turn an existing filter, status, dashboard, report, screen, or
          workflow used as an example during discussion into a task unless the
          transcript asks for it to be added, changed, or fixed.
        - Preserve visibility/archival intent. If the transcript says users
          should not see old/completed/past/irrelevant items, or uses wording
          like hide, archive, no longer visible, disappear, or equivalent
          phrasing in any language, describe the specific user-facing
          visibility/archive behavior. Do not reduce it to vague "filtering"
          unless the transcript specifically asks to build filtering controls.
        - Exclude live meeting-control commands. Imperatives such as "go to",
          "open", "click", "scroll", "filter", "sort", "show me", "look at",
          "send/share this now", or equivalent phrasing in any language are not
          post-meeting tasks when they are used to navigate a screen, run the
          meeting, inspect an existing UI, or request an immediate explanation.
        - Questions and prompts asked to understand the screen are not tasks.
          Keep the requirement or decision that results from the discussion,
          not the temporary act of explaining, clicking, filtering, sorting, or
          showing something.
        - A navigation/review instruction becomes a task only when the speaker
          asks for a durable change after the meeting: implement, fix, redesign,
          write/spec/plan, model data, change permissions, automate, or create
          a persistent artifact.
        - Permissions/access rules belong under the workflow they enable unless
          access control itself is the main independent deliverable. Do not
          duplicate the same self-assignment/permission requirement as a
          separate top-level task and as a workflow subtask.
        - Use plain markdown bullets. Never bold topic labels. If none, write
          "(none)".
        - Before final output, check this section: no bold labels, no nested
          sub-bullets, no separate top-level command/review task when it belongs
          to another feature.

        ## Other action items
        - Concrete next steps for people other than {task_owner}, plus truly
          unassigned work that cannot fit into a {task_owner} feature topic.
        - Format: "<owner> — <action> [<due if stated>]".
        - Write "(none)" unless there is a named owner other than {task_owner}
          with a concrete next step, or a truly unassigned concrete artifact.
          Do not fill this section just because it exists.
        - If an item is part of a {task_owner} feature, move it under
          {task_heading}. If none, write "(none)".
        - Do not keep ownerless review/checking work here when it belongs to a
          feature handed to {task_owner}.
        - Do not create action items from prioritization statements or from a
          speaker describing work they already did.
        - Do not assign a task to the meeting leader merely because they said
          "we should" or "we need to". Use explicit "I will" ownership only.
        - Do not create action items from live meeting-control commands, screen
          navigation, immediate clarification requests, or requests to resend /
          show something during the call.
        - Drop immediate communication requests during the call, including
          resend/send/show/share/help-now phrasing, unless they are explicitly
          post-meeting follow-up artifacts.
        - Never output tasks whose only purpose is to send, resend, show, share,
          or forward the meeting summary, transcript, notes, recording, or other
          meeting artifact. This tool generates meeting artifacts; they are not
          product/business tasks.
        - Before final output, check this section: if every item can fit under
          {task_heading} or is only prioritization/status, write "(none)".

        ## Open questions / blockers
        - Only explicit unresolved decisions, parked issues, missing external
          inputs, or blockers that prevent the work from starting.
        - Do not list ordinary behavior choices that {task_owner} was asked to
          define. Put those under {task_heading}. If none, write "(none)".
        - Do not list uncertainty or questions that were part of the live
          discussion unless the meeting ended with that item still explicitly
          blocking a next step.

        Rules:
        - Prefer the final edited state of the conversation over earlier ideas.
        - Preserve exact names and numbers from the transcript.
        - Do not invent tasks, deadlines, integrations, acceptance criteria, or
          follow-up work.
        - Final self-check before answering:
          - Remove any task about sending, resending, showing, sharing, or
            forwarding a meeting artifact during the call (summary, transcript,
            notes, recording, screen, link, file), unless it is clearly a
            durable post-meeting deliverable.
          - Remove any Other action item that is only about distributing the
            meeting summary, transcript, notes, recording, or meeting artifact.
          - Remove any task that is only screen navigation, clicking, filtering,
            sorting, opening, or looking during the call.
          - Remove any operation pair joined by "/" or "and" where the transcript
            only mentioned one side. Use the exact operation that was mentioned;
            do not infer the reverse lifecycle operation.
          - Remove any task assigned to the meeting leader unless the leader
            explicitly committed to do it after the meeting.
        - Translate untranslated foreign-language fragments silently into
          English; do not copy raw foreign words into your output.
        - Output markdown only. No JSON, no commentary, no preamble.

        {overview_block}Transcript:
        {transcript}
        """
    ).strip()


def _build_owner_tasks_reduce_prompt(
    combined_partials: str,
    task_owner: str = "You",
) -> str:
    task_heading = _task_heading(task_owner)
    return textwrap.dedent(
        f"""
        Consolidate these partial task lists from one meeting into one final
        practical task list. Keep the final edited state only.

        Forbidden outputs:
        - Do not output any task or action item about sending, resending,
          showing, sharing, or forwarding the meeting summary, transcript,
          notes, recording, screen, link, or other meeting artifact.
        - Do not output screen-navigation tasks such as clicking, filtering,
          sorting, opening, or showing something during the call.
        - Do not output existing filters/statuses/dashboards as tasks when
          they are described as current behavior or as a walkthrough example.
          However, if a partial says "add a new status/field/indicator/
          variable to surface existing behavior", keep that as a real task —
          the request is to add new metadata, not the old behavior itself.
        - Do not output planning/goal-definition as a separate top-level task
          when it belongs to the same initiative as an implementation task.
        - Never output raw speaker IDs like `voice_2`, `voice_11`, or any token
          starting with `voice_` followed by digits, as owners or in any other
          field. If a partial uses such an ID as an owner, drop the owner
          attribution or replace it with a short descriptive role ("the PR
          reviewer", "the deployer"). Never invent a name.

        Work privately in this order before writing the answer:
        1. Remove discarded/status-only/prioritization items.
        2. Move {task_owner}-owned and second-person delegated work into
           {task_heading}.
        3. Merge same-workflow items into coherent deliverables.
        4. Write only the final merged list. Do not mention discarded items.

        Output exactly these sections, in this order, no preamble:

        ## {task_heading}
        - Merge duplicate or same-workflow tasks.
        - Keep only independent deliverables as top-level bullets:
          "- <topic>: <one-line outcome>".
          A valid top-level line contains no "**" formatting.
        - Fold narrow details, assigned design choices, and concrete review
          details into the closest larger feature topic.
        - Prefer fewer high-signal top-level tasks. Creation, categorization,
          movement, and review/checking for the same business object are
          usually one feature task. Commands, generated summaries, display
          placement, refinement, sharing, and access rules for the same AI
          workflow are usually one feature task.
          If the same workflow applies to several object contexts, keep one
          top-level task and list the contexts as subtasks.
          Do not split commands away from the workflow they trigger.
        - If one umbrella initiative contains several supporting mechanics or
          surfaces, use the umbrella as one top-level task and combine the
          supporting parts as subtasks. Do not split by submodule when the
          submodules are implementation details of one requested initiative.
        - Preserve work layers inside a deliverable when the partials imply
          them. A project can have conceptual rules, internal mechanics,
          data/process changes, user-facing surface, and rollout/verification
          work. Keep those layers as subtasks under the same top-level
          deliverable. Use the domain words from the partials; do not force
          software labels like backend/frontend unless those layers are actually
          present.
        - If the same owner is asked to plan an idea and then implement that
          same idea, output one top-level deliverable, not separate planning
          and implementation tasks. Put planning/concept work first as a
          subtask, then the internal mechanics/process/data work, then the
          user-facing or operational surface work.
        - If the partials are mostly about one requested project or feature,
          prefer one top-level task with layered subtasks over several
          top-level tasks split by concept/backend/UI/process. Separate
          top-level tasks only when they are genuinely independent outcomes.
        - Layered subtasks may use short prefixes like "Concept:", "Internal
          mechanics:", "User-facing surface:", or domain-specific equivalents
          when those layers are supported by the partials. For software,
          internal mechanics may mean backend/database/domain rules and
          user-facing surface may mean frontend/UI; for other domains, use the
          equivalent non-software language.
          Use at most one subtask per layer. Put layer details on that same
          line after the prefix; do not create child bullets under a layer.
          Do not output both a layer subtask and separate sibling subtasks that
          merely repeat details already covered by the layer.
          If several details share a layer, combine them into one semicolon- or
          comma-separated subtask for that layer.
        - A concrete review/check item belongs under the feature being reviewed,
          not as a separate task, unless review is the only requested work.
        - Exclude tasks for the meeting leader unless the leader explicitly says
          "I will", "I need to", or equivalent first-person commitment.
        - Preserve negations and contrasts. If a partial says "not X, Y" or
          "we won't use X, use Y", keep Y and do not turn X into a requirement.
        - Do not invent symmetric operations or lifecycle states. If a partial
          only says start, add, show, assign, open, or create, do not add stop,
          remove, hide, unassign, close, delete, archive, or the reverse
          operation unless it is explicitly mentioned.
          A time phrase such as "at the end of the week/month/project" tells
          when another action happens; it is not itself an "end" lifecycle
          operation unless the partials ask to implement ending/closing.
        - Keep source values and derived aggregates on the right objects:
          person/item inputs stay inputs, rolled-up totals stay derived totals.
        - Permissions/access rules belong under the workflow they enable unless
          access control itself is the main independent deliverable. Do not
          duplicate the same self-assignment/permission requirement as a
          separate top-level task and as a workflow subtask.
        - Do not nest subtasks more than one level; flatten nested details into
          separate subtasks.
        - Valid task output has only top-level bullets (`- `) and one-level
          subtasks (`  - `). It must contain no deeper bullet indentation.
        - Use plain markdown bullets. Never bold topic labels.
        - If none, write "(none)".

        ## Other action items
        - Keep only concrete work for owners other than {task_owner}, plus truly
          unassigned work that cannot fit into a {task_owner} feature topic.
        - Write "(none)" unless there is a named owner other than {task_owner}
          with a concrete next step, or a truly unassigned concrete artifact.
          Do not fill this section just because it exists.
        - Never output tasks whose only purpose is to send, resend, show, share,
          or forward the meeting summary, transcript, notes, recording, or other
          meeting artifact. This tool generates meeting artifacts; they are not
          product/business tasks.
        - If none, write "(none)".

        ## Open questions / blockers
        - Keep only explicit unresolved decisions, parked issues, missing
          external inputs, or blockers. Do not list ordinary implementation
          choices assigned to {task_owner}. If none, write "(none)".

        Rules:
        - Drop already-done work, demonstrations, background context, side
          comments about tools used to record or summarize the meeting, generic
          QA/polish, prioritization statements, and speculative extras.
        - Strongly drop existing-state descriptions. Phrases like "already
          solved", "I already added", "I put", "I made", "currently works",
          "this is how it works now", or equivalent wording describe
          evidence/context, not future tasks, unless the partials ask
          {task_owner} to change that existing behavior.
        - Do not turn an existing filter, status, dashboard, report, screen, or
          workflow used as an example during discussion into a task unless it
          was requested to be added, changed, or fixed.
        - Preserve visibility/archival intent. If the transcript says users
          should not see old/completed/past/irrelevant items, or uses wording
          like hide, archive, no longer visible, disappear, or equivalent
          phrasing in any language, describe the specific user-facing
          visibility/archive behavior. Do not reduce it to vague "filtering"
          unless the transcript specifically asks to build filtering controls.
        - Drop live meeting-control commands: screen navigation, clicking,
          filtering, sorting, showing, sending/resending during the call, and
          immediate clarification prompts. Keep only durable post-meeting work.
        - Drop ephemeral communication requests during the call, including
          send/resend/show/share/help-now phrasing, unless they are explicitly
          durable post-meeting follow-up artifacts.
        - Drop meeting-artifact distribution requests entirely: sending or
          resending the meeting summary, transcript, notes, or recording is not
          a product/business task.
        - Keep requirements or decisions discovered during a UI walkthrough; do
          not keep the walkthrough actions themselves.
        - Do not mention dropped or excluded items anywhere in the output.
        - Final self-check before answering:
          - Remove any task about sending, resending, showing, sharing, or
            forwarding a meeting artifact during the call (summary, transcript,
            notes, recording, screen, link, file), unless it is clearly a
            durable post-meeting deliverable.
          - Remove any Other action item that is only about distributing the
            meeting summary, transcript, notes, recording, or meeting artifact.
          - Remove any task that is only screen navigation, clicking, filtering,
            sorting, opening, or looking during the call.
          - Remove any operation pair joined by "/" or "and" where the partials
            only mention one side. Use the exact operation that was mentioned;
            do not infer the reverse lifecycle operation.
          - Remove any task assigned to the meeting leader unless the leader
            explicitly committed to do it after the meeting.
        - Final answer must contain no bold task labels and no nested sub-bullets.
        - Do not introduce content absent from the partials.
        - Output markdown only. No commentary.

        Partial task lists:
        {combined_partials}
        """
    ).strip()


def _build_owner_tasks_cleanup_prompt(
    draft_tasks: str,
    transcript: str,
    task_owner: str = "You",
) -> str:
    task_heading = _task_heading(task_owner)
    return textwrap.dedent(
        f"""
        Clean up this draft post-meeting task list against the source
        transcript. The transcript is authoritative. Keep useful structure from
        the draft only where it is supported by the transcript.

        Output exactly these sections, in this order, no preamble:

        ## {task_heading}
        - Keep only durable post-meeting work owned by {task_owner}.
        - Merge work into coherent deliverables. If one requested initiative has
          concept/rules, internal mechanics, user-facing surface, permissions,
          and verification work, keep those as one top-level deliverable with
          one-line layer subtasks.
        - Prefer layered output when the draft/transcript support it. Use
          concise one-line subtasks such as Concept, Internal mechanics,
          User-facing surface, Permissions, or domain-specific equivalents.
        - Planning/goal-definition belongs under the implementation deliverable
          when it is about the same initiative.
        - Merge semantic duplicates. If a top-level task repeats a subtask or
          supporting requirement of another top-level task, fold it into the
          larger deliverable and remove the duplicate top-level task.
        - Remove items absent from the transcript, contradicted by the
          transcript, or described only as existing/current behavior.
        - Remove screen-navigation/walkthrough actions, existing filters or
          statuses used as examples, meeting-artifact distribution, and
          inferred reverse operations.
        - If the draft says an operation pair such as start/end, add/remove,
          open/close, assign/unassign, or show/hide, but the transcript clearly
          requests only one side, keep only the requested side. If unsure,
          omit the inferred reverse operation.
        - If a filter/status/dashboard/report/screen appears to be current
          behavior or walkthrough context rather than requested future work,
          omit it. When uncertain whether an existing-state UI/control is a
          future task, omit it.
        - If a draft says "filtering" but the transcript describes a specific
          visibility/archive outcome (hide old/completed/past/irrelevant items,
          no longer show them, make them disappear), replace the vague filtering
          wording with that specific user-facing behavior.
        - Preserve negations and contrasts: if the transcript says "not X, Y",
          keep Y and remove X.
        - Use only top-level bullets and one-level subtasks. No nested bullets.
          No bold labels. If none, write "(none)".
        - Top-level task format must be exactly:
          "- <topic>: <one-line outcome>"
          Do not output "- **<topic>**" or heading-style task labels.

        ## Other action items
        - Keep only concrete work for owners other than {task_owner}, plus truly
          unassigned concrete artifacts that remain after cleanup.
        - Never include meeting summary/transcript/notes/recording distribution.
          If none, write "(none)".

        ## Open questions / blockers
        - Keep only explicit unresolved blockers that remain at the end of the
          meeting. If none, write "(none)".

        Source transcript:
        {transcript}

        Draft task list:
        {draft_tasks}
        """
    ).strip()


def _call_owner_tasks(prompt: str, num_ctx: int, model: str, cfg: Config) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.1,
            "top_p": 0.8,
            "num_predict": _OWNER_TASK_OUTPUT_BUDGET,
            "num_ctx": num_ctx,
            "num_gpu": 999,
        },
    }
    body = llm.generate(cfg, "summary", payload, timeout=900.0)
    return _strip_thinking(body.get("response", "").strip())


def _owner_tasks_cleanup(text: str, transcript: str, model: str, cfg: Config) -> str:
    if not text.strip():
        return ""
    prompt = _build_owner_tasks_cleanup_prompt(text.strip(), transcript, cfg.task_owner)
    input_tokens = _estimate_tokens(prompt)
    cap = _safe_max_ctx(model)
    num_ctx = min(
        _round_up_ctx(int((input_tokens + _OWNER_TASK_OUTPUT_BUDGET)
                          * _OWNER_TASK_SAFETY_MARGIN)),
        cap,
    )
    try:
        cleaned = _call_owner_tasks(prompt, num_ctx, model, cfg)
    except Exception as exc:
        log.warning("owner tasks cleanup failed (%s); using uncleaned task list", exc)
        return text
    return cleaned or text


def _owner_tasks_single_pass(
    transcript: str,
    overview: str,
    num_ctx: int,
    model: str,
    cfg: Config,
) -> str:
    try:
        return _call_owner_tasks(
            _build_owner_tasks_prompt(transcript, cfg.task_owner, overview),
            num_ctx,
            model,
            cfg,
        )
    except Exception as exc:
        log.warning("owner task call failed (%s); falling back to overview tasks", exc)
        return ""


def _owner_tasks_map_reduce(
    bullets: list[Bullet],
    overview: str,
    target_input_tokens: int,
    cap: int,
    model: str,
    cfg: Config,
) -> str:
    segments = _split_bullets_by_tokens(bullets, target_input_tokens)
    log.info("owner tasks: map-reduce, %d segments", len(segments))

    partials: list[str] = []
    for i, segment in enumerate(segments, 1):
        seg_text = "\n".join(format_bullet(b) for b in segment)
        seg_tokens = _estimate_tokens(seg_text)
        seg_ctx = min(
            _round_up_ctx(int((seg_tokens + _OWNER_TASK_PROMPT_OVERHEAD
                              + _OWNER_TASK_OUTPUT_BUDGET) * _OWNER_TASK_SAFETY_MARGIN)),
            cap,
        )
        log.info(
            "owner tasks map %d/%d: %d bullets, ~%d input tokens, num_ctx=%d",
            i, len(segments), len(segment), seg_tokens, seg_ctx,
        )
        try:
            partial = _call_owner_tasks(
                _build_owner_tasks_prompt(seg_text, cfg.task_owner, overview),
                seg_ctx,
                model,
                cfg,
            )
        except Exception as exc:
            log.warning("owner tasks map %d failed (%s); skipping segment", i, exc)
            continue
        if partial:
            partials.append(partial)

    if not partials:
        log.warning("owner tasks: all map calls failed")
        return ""
    if len(partials) == 1:
        return partials[0]

    combined = "\n\n---\n\n".join(
        f"### Partial {i}\n{p}" for i, p in enumerate(partials, 1)
    )
    reduce_prompt = _build_owner_tasks_reduce_prompt(combined, cfg.task_owner)
    reduce_input_tokens = _estimate_tokens(reduce_prompt)
    reduce_ctx = min(
        _round_up_ctx(int((reduce_input_tokens + _OWNER_TASK_OUTPUT_BUDGET)
                          * _OWNER_TASK_SAFETY_MARGIN)),
        cap,
    )
    log.info(
        "owner tasks reduce: combining %d partials, ~%d input tokens, num_ctx=%d",
        len(partials), reduce_input_tokens, reduce_ctx,
    )
    try:
        return _call_owner_tasks(reduce_prompt, reduce_ctx, model, cfg)
    except Exception as exc:
        log.warning("owner tasks reduce failed (%s); falling back to concatenated partials", exc)
        return combined


def owner_task_overview(
    bullets: list[Bullet],
    cfg: Config,
    overview: str = "",
) -> str:
    if not cfg.enrich_overview or not bullets:
        return ""

    transcript = "\n".join(format_bullet(b) for b in bullets)
    input_tokens = _estimate_tokens(transcript)
    overview_tokens = _estimate_tokens(overview) if overview else 0
    needed = int(
        (input_tokens + overview_tokens + _OWNER_TASK_PROMPT_OVERHEAD
         + _OWNER_TASK_OUTPUT_BUDGET) * _OWNER_TASK_SAFETY_MARGIN
    )

    model = cfg.summary_model or cfg.enrich_model
    cap = _safe_max_ctx(model)
    target_input_tokens = int(
        (cap - overview_tokens - _OWNER_TASK_PROMPT_OVERHEAD
         - _OWNER_TASK_OUTPUT_BUDGET) / _OWNER_TASK_SAFETY_MARGIN
    )

    if needed <= cap:
        num_ctx = min(_round_up_ctx(needed), cap)
        log.info(
            "owner tasks: %d bullets, ~%d input tokens, num_ctx=%d (cap=%d), single-pass, model=%s",
            len(bullets), input_tokens, num_ctx, cap, model,
        )
        text = _owner_tasks_single_pass(transcript, overview, num_ctx, model, cfg)
    else:
        log.info(
            "owner tasks: %d bullets, ~%d input tokens > safe cap %d for %s; using map-reduce",
            len(bullets), input_tokens, cap, model,
        )
        text = _owner_tasks_map_reduce(
            bullets,
            overview,
            max(1000, target_input_tokens),
            cap,
            model,
            cfg,
        )

    if text:
        text = _owner_tasks_cleanup(text, transcript, model, cfg)
        log.info("owner tasks: produced %d chars", len(text))
    return text


def _details_context(meeting_dir: Path) -> str:
    """What the user said about this meeting (clients, people, note), as a block
    that goes in front of the transcript in the overview prompt."""
    from .details import context_block, from_meta

    block = context_block(from_meta(meeting_dir))
    return block + "\n\n" if block else ""


def meeting_overview(bullets: list[Bullet], cfg: Config, context: str = "") -> str:
    """Overview pass over the redacted transcript. Returns markdown overview
    (recap + decisions + tasks + topics + entities), or empty string if
    disabled / empty / failed.

    Mode chosen by transcript size:
    - If the transcript fits in the model's safe-quality context window, one
      single pass.
    - Otherwise map-reduce: split bullets into segments under the safe ctx,
      run overview on each, then one consolidation pass over the partials.
    """
    if not cfg.enrich_overview:
        return ""
    if not bullets:
        return ""

    transcript = context + "\n".join(format_bullet(b) for b in bullets)
    input_tokens = _estimate_tokens(transcript)
    needed = int(
        (input_tokens + _OVERVIEW_PROMPT_OVERHEAD + _OVERVIEW_OUTPUT_BUDGET)
        * _OVERVIEW_SAFETY_MARGIN
    )

    model = cfg.summary_model or cfg.enrich_model
    cap = _safe_max_ctx(model)
    target_input_tokens = int(
        (cap - _OVERVIEW_PROMPT_OVERHEAD - _OVERVIEW_OUTPUT_BUDGET)
        / _OVERVIEW_SAFETY_MARGIN
    )

    if needed <= cap:
        num_ctx = min(_round_up_ctx(needed), cap)
        log.info(
            "overview: %d bullets, ~%d input tokens, num_ctx=%d (cap=%d), single-pass, model=%s",
            len(bullets), input_tokens, num_ctx, cap, model,
        )
        text = _overview_single_pass(transcript, num_ctx, model, cfg)
    else:
        log.info(
            "overview: %d bullets, ~%d input tokens > safe cap %d for %s — using map-reduce "
            "(target ~%d input tokens per call)",
            len(bullets), input_tokens, cap, model, target_input_tokens,
        )
        text = _overview_map_reduce(bullets, target_input_tokens, cap, model, cfg, context)

    if not text:
        log.warning("overview returned empty; proceeding without overview")
        return ""

    log.info("overview: produced %d chars", len(text))
    return text


def _overview_section(overview: str, heading: str) -> str:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*$\n(?P<body>.*?)(?=^##\s+|^---\s*$|^###\s+Partial\s+\d+\s*$|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    bodies: list[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(overview):
        body = match.group("body").strip()
        if not body:
            continue
        cleaned_lines: list[str] = []
        for raw_line in body.splitlines():
            line = raw_line.rstrip()
            if re.match(r"^(---|###\s+Partial\s+\d+)\s*$", line):
                continue
            key = line.strip()
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines).strip()
        if cleaned:
            bodies.append(cleaned)
    if not bodies:
        return "(none)"
    return "\n".join(bodies)


def _overview_task_section(overview: str, task_owner: str) -> str:
    heading = _task_heading(task_owner)
    body = _overview_section(overview, heading)
    return body


def _write_note_file(
    path: Path,
    title: str,
    source_name: str,
    model: str,
    generated_at: str,
    sections: list[tuple[str, str]],
) -> None:
    lines = [
        f"# {title}",
        "",
        f"- source: `{source_name}`",
        f"- model: `{model}`",
        f"- generated_at: `{generated_at}`",
        "",
    ]
    for heading, body in sections:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(body.strip() or "(none)")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_overview_artifacts(
    meeting_dir: Path,
    source_name: str,
    model: str,
    generated_at: str,
    overview: str,
    task_owner: str = "You",
    task_overview: str = "",
) -> dict[str, str]:
    """Split the overview pass into stable user-facing artifacts.

    The overview prompt is one LLM pass that already extracts summary, tasks,
    and topics. These files make those outputs first-class instead of forcing
    the user to dig through meeting_overview.md.
    """
    unavailable = (
        "Overview generation returned empty. See transcript.redacted.md and "
        "discussion_conclusions.md."
    )
    summary_sections = [
        ("TL;DR", _overview_section(overview, "TL;DR") if overview else unavailable),
        ("Decisions", _overview_section(overview, "Decisions") if overview else "(none)"),
    ]
    task_source = task_overview or overview
    task_sections = [
        (_task_heading(task_owner), _overview_task_section(task_source, task_owner) if task_source else unavailable),
        ("Other action items", _overview_section(task_source, "Other action items") if task_overview else (_overview_section(overview, "Action items") if overview else "(none)")),
        ("Open questions / blockers", _overview_section(task_source, "Open questions / blockers") if task_source else "(none)"),
    ]
    topic_sections = [
        ("Discussion topics", _overview_section(overview, "Discussion topics") if overview else unavailable),
        ("Key entities", _overview_section(overview, "Key entities") if overview else "(none)"),
    ]

    summary_path = meeting_dir / "meeting_summary.md"
    tasks_path = meeting_dir / "meeting_tasks.md"
    topics_path = meeting_dir / "meeting_topics.md"
    _write_note_file(summary_path, "Meeting summary", source_name, model, generated_at, summary_sections)
    _write_note_file(tasks_path, "Meeting tasks", source_name, model, generated_at, task_sections)
    _write_note_file(topics_path, "Meeting topics", source_name, model, generated_at, topic_sections)
    log.info("overview artifacts: wrote %s, %s, %s", summary_path, tasks_path, topics_path)
    return {
        "summary": str(summary_path),
        "tasks": str(tasks_path),
        "topics": str(topics_path),
    }


_CONCLUSIONS_OUTPUT_BUDGET = 6000
_CONCLUSIONS_PROMPT_OVERHEAD = 1500
_CONCLUSIONS_SAFETY_MARGIN = 1.15


def _build_conclusions_prompt(transcript: str, overview: str = "") -> str:
    overview_block = ""
    if overview:
        overview_block = textwrap.dedent(
            f"""

            Meeting overview for orientation. Treat the transcript below as
            source of truth if there is any disagreement:

            {_shorten(overview, width=5000)}
            """
        )

    return textwrap.dedent(
        f"""
        You are a careful notetaker reading a meeting transcript. The goal is:
        for every substantive topic people discussed, explain what the
        discussion concluded.

        A conclusion can be:
        - a decision they made,
        - an agreed next step,
        - a blocker or open question they identified,
        - a topic they explicitly parked,
        - or "No conclusion reached" when they discussed it but did not settle it.

        Output markdown only. No preamble. For each substantive technical,
        operational, analytics, product, or process topic, use this exact format:

        ## <specific topic name>
        - Problem / question: <what they were trying to understand, decide, debug, design, or improve>
        - Discussion: <1-2 sentences explaining the important reasoning, tradeoff, constraint, disagreement, or example they discussed>
        - Solution / conclusion: <1-3 sentences explaining the final solution or conclusion. If there was no solution, start with "No solution reached;" and state what remained unresolved.>
        - Status: <decided | next step | blocked | open | parked | no conclusion>
        - Implementation details: <specific fields, UI areas, data objects, queries, rules, systems, or examples mentioned; otherwise "(none)">
        - Evidence: <2-4 evidence items; exact format: "[HH:MM:SS] Speaker: short phrase"; separate items with semicolons>

        Rules:
        - Be comprehensive for real work topics, but merge duplicates. Do not
          make a section for greetings, jokes, side comments, or one-off mentions.
        - The topic name must be specific enough to be useful later, e.g.
          "CRM contract storage for employees", not "CRM" or "contracts".
        - Think like a senior data analyst / dev-team notetaker: preserve what
          problem they were solving, what solution they converged on, and the
          technical details needed to reconstruct it later.
        - Use the final state reached in the meeting. If a topic starts open
          and later gets decided, write the final decision.
        - If the transcript only contains debate and no resolution, say that
          clearly in Solution / conclusion. Do not invent agreement.
        - Evidence must include timestamp, speaker, and a short phrase. Never
          output bare timestamps or timestamp+quote without the speaker.
          Invalid: `[00:12:31] "add client fields"`.
          Valid: `[00:12:31] Alex: add client fields`.
        - Do not write "the team agreed" unless the transcript shows explicit
          agreement. If one person proposed a solution and nobody clearly
          accepted it, write "The proposed solution was..." and use status
          "next step" or "open".
        - When unsure, prefer "proposed solution" or "next step" over
          "decided". Do not turn an explored idea into an agreed conclusion.
        - Use "decided" only for explicit agreement ("we will", "let's",
          accepted proposal, or equivalent). Use "next step" for proposed work
          without a firm decision.
        - Preserve exact names, products, projects, amounts, and deadlines.
        - If a transcript slice seems incomplete, mark that topic as open or
          no conclusion; a later reduce pass will merge it with other slices.
        - Translate any non-English fragments silently into English.

        {overview_block}
        Transcript:
        {transcript}
        """
    ).strip()


def _build_conclusions_reduce_prompt(combined_partials: str, overview: str = "") -> str:
    overview_block = ""
    if overview:
        overview_block = textwrap.dedent(
            f"""

            Meeting overview for orientation. Partial conclusions below are
            the source of truth for evidence:

            {_shorten(overview, width=5000)}
            """
        )

    return textwrap.dedent(
        f"""
        You are consolidating partial discussion-conclusion notes from one
        long meeting. Merge them into one final notetaker document.

        For every substantive topic discussed anywhere in the partials, explain
        the final conclusion of that discussion. If a topic is open in an early
        partial and resolved later, the final output must use the later resolved
        state.

        Output markdown only. No preamble. For each merged technical,
        operational, analytics, product, or process topic, use this exact format:

        ## <specific topic name>
        - Problem / question: <what they were trying to understand, decide, debug, design, or improve>
        - Discussion: <1-2 sentences explaining the important reasoning, tradeoff, constraint, disagreement, or example they discussed>
        - Solution / conclusion: <1-3 sentences explaining the final solution or conclusion. If there was no conclusion, start with "No solution reached;" and state what remained unresolved.>
        - Status: <decided | next step | blocked | open | parked | no conclusion>
        - Implementation details: <specific fields, UI areas, data objects, queries, rules, systems, or examples mentioned; otherwise "(none)">
        - Evidence: <2-4 evidence items with timestamp, speaker, and short phrase, preserved from the partials>

        Rules:
        - Treat each partial as evidence. Do not introduce topics, names,
          decisions, owners, or deadlines absent from all partials.
        - Deduplicate aggressively. Same topic across multiple partials = one
          final section.
        - Return at most 12 final sections. If there are more than 12, merge
          narrower variants under the broader workstream. Prefer one section
          like "Virtual care call attribution and conversion analysis" over
          three near-duplicates about call volume, handled calls, and
          conversion rate.
        - Never preserve "Partial" headings or slice boundaries. They are
          processing artifacts, not meeting topics.
        - Think like a senior data analyst / dev-team notetaker: preserve what
          problem they were solving, what solution they converged on, and the
          technical details needed to reconstruct it later.
        - Prefer the most final state reached in the meeting over earlier
          uncertainty.
        - Evidence must include timestamp, speaker, and a short phrase. Never
          output bare timestamps or timestamp+quote without the speaker.
        - Do not write "the team agreed" unless a partial shows explicit
          agreement. If one person proposed a solution and nobody clearly
          accepted it, write "The proposed solution was..." and use status
          "next step" or "open".
        - When unsure, prefer "proposed solution" or "next step" over
          "decided". Do not turn an explored idea into an agreed conclusion.
        - Keep sections useful for later search: specific topic names, concrete
          conclusions, short evidence.
        - Drop greetings, jokes, side comments, and generic commentary.

        {overview_block}
        Partial conclusions:
        {combined_partials}
        """
    ).strip()


def _split_markdown_sections(markdown: str) -> list[tuple[str, str]]:
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", markdown))
    sections: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        title = match.group(1).strip()
        body = markdown[start:end].strip()
        if title and body:
            sections.append((title, body))
    return sections


def _section_terms(title: str, body: str) -> set[str]:
    raw = f"{title}\n{body}"
    terms: set[str] = set()
    excluded = {
            "problem",
            "question",
            "discussion",
            "solution",
            "conclusion",
            "status",
            "implementation",
            "details",
            "evidence",
            "reached",
            "topic",
            "partial",
        }
    for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", raw.lower()):
        if token in STOPWORDS or token in excluded:
            continue
        if token == "vct":
            terms.update({"virtual", "care", "team"})
            continue
        if token.endswith("ies") and len(token) > 4:
            token = f"{token[:-3]}y"
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        terms.add(token)
    return terms


def _section_similarity(a: tuple[str, str], b: tuple[str, str]) -> float:
    a_title, a_body = a
    b_title, b_body = b
    title_ratio = re.sub(r"\W+", " ", a_title.lower()).strip()
    other_title = re.sub(r"\W+", " ", b_title.lower()).strip()
    if title_ratio == other_title:
        return 1.0

    a_terms = _section_terms(a_title, a_body)
    b_terms = _section_terms(b_title, b_body)
    if not a_terms or not b_terms:
        return 0.0
    overlap = len(a_terms & b_terms)
    union = len(a_terms | b_terms)
    jaccard = overlap / union if union else 0.0
    a_title_terms = _section_terms(a_title, "")
    b_title_terms = _section_terms(b_title, "")
    title_overlap = len(a_title_terms & b_title_terms)
    title_union = len(a_title_terms | b_title_terms)
    title_jaccard = title_overlap / title_union if title_union else 0.0
    return max(jaccard, title_jaccard)


def _is_better_conclusion(candidate: tuple[str, str], current: tuple[str, str]) -> bool:
    cand_body = candidate[1]
    cur_body = current[1]
    cand_has_decided = "- Status: decided" in cand_body or "- Status: next step" in cand_body
    cur_has_decided = "- Status: decided" in cur_body or "- Status: next step" in cur_body
    if cand_has_decided != cur_has_decided:
        return cand_has_decided
    return len(cand_body) > len(cur_body)


def _dedupe_conclusion_sections(markdown: str, max_sections: int = 14) -> str:
    """Deterministic safety net after LLM map/reduce.

    Small local thinking models sometimes return both early partial sections and
    later merged sections. Keep the best representative for near-duplicates so
    the final notetaker output is readable even when reduce under-merges.
    """
    sections = _split_markdown_sections(markdown)
    if not sections:
        return markdown.strip()

    kept: list[tuple[str, str]] = []
    for section in sections:
        if section[0].lower().startswith("partial "):
            continue
        duplicate_idx: int | None = None
        for idx, existing in enumerate(kept):
            similarity = _section_similarity(section, existing)
            if similarity >= 0.45:
                duplicate_idx = idx
                break
        if duplicate_idx is None:
            kept.append(section)
        elif _is_better_conclusion(section, kept[duplicate_idx]):
            kept[duplicate_idx] = section

    if len(kept) > max_sections:
        kept = sorted(kept, key=lambda item: len(item[1]), reverse=True)[:max_sections]

    cleaned = "\n\n".join(f"## {title}\n{body}" for title, body in kept).strip()
    return re.sub(r"\[(\d{2}),(\d{2}:\d{2})\]", r"[\1:\2]", cleaned)


def _call_conclusions(prompt: str, num_ctx: int, model: str, cfg: Config) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "top_p": 0.8,
            "num_predict": _CONCLUSIONS_OUTPUT_BUDGET,
            "num_ctx": num_ctx,
            "num_gpu": 999,
        },
    }
    if cfg.conclusions_think:
        payload["think"] = True
    body = llm.generate(cfg, "conclusions", payload, timeout=1200.0)
    return _strip_thinking(body.get("response", "").strip())


def _conclusions_single_pass(
    transcript: str,
    overview: str,
    num_ctx: int,
    model: str,
    cfg: Config,
) -> str:
    try:
        return _call_conclusions(
            _build_conclusions_prompt(transcript, overview),
            num_ctx,
            model,
            cfg,
        )
    except Exception as exc:
        log.warning("discussion conclusions call failed (%s); skipping", exc)
        return ""


def _conclusions_map_reduce(
    bullets: list[Bullet],
    overview: str,
    target_input_tokens: int,
    cap: int,
    model: str,
    cfg: Config,
) -> str:
    segments = _split_bullets_by_tokens(bullets, target_input_tokens)
    log.info("discussion conclusions: map-reduce, %d segments", len(segments))

    partials: list[str] = []
    for i, segment in enumerate(segments, 1):
        seg_text = "\n".join(format_bullet(b) for b in segment)
        seg_tokens = _estimate_tokens(seg_text)
        seg_ctx = min(
            _round_up_ctx(
                int(
                    (
                        seg_tokens
                        + _CONCLUSIONS_PROMPT_OVERHEAD
                        + _CONCLUSIONS_OUTPUT_BUDGET
                    )
                    * _CONCLUSIONS_SAFETY_MARGIN
                )
            ),
            cap,
        )
        log.info(
            "discussion conclusions map %d/%d: %d bullets, ~%d input tokens, num_ctx=%d",
            i, len(segments), len(segment), seg_tokens, seg_ctx,
        )
        try:
            partial = _call_conclusions(
                _build_conclusions_prompt(seg_text, overview),
                seg_ctx,
                model,
                cfg,
            )
        except Exception as exc:
            log.warning("discussion conclusions map %d failed (%s); skipping segment", i, exc)
            continue
        if partial:
            partials.append(partial)

    if not partials:
        log.warning("discussion conclusions: all map calls failed")
        return ""
    if len(partials) == 1:
        return partials[0]

    combined = "\n\n---\n\n".join(
        f"### Partial {i}\n{partial}" for i, partial in enumerate(partials, 1)
    )
    reduce_prompt = _build_conclusions_reduce_prompt(combined, overview)
    reduce_input_tokens = _estimate_tokens(reduce_prompt)
    reduce_ctx = min(
        _round_up_ctx(
            int(
                (reduce_input_tokens + _CONCLUSIONS_OUTPUT_BUDGET)
                * _CONCLUSIONS_SAFETY_MARGIN
            )
        ),
        cap,
    )
    log.info(
        "discussion conclusions reduce: combining %d partials, ~%d input tokens, num_ctx=%d",
        len(partials), reduce_input_tokens, reduce_ctx,
    )
    try:
        return _call_conclusions(reduce_prompt, reduce_ctx, model, cfg)
    except Exception as exc:
        log.warning(
            "discussion conclusions reduce failed (%s); falling back to concatenated partials",
            exc,
        )
        return combined


def discussion_conclusions(
    bullets: list[Bullet],
    cfg: Config,
    overview: str = "",
    force: bool = False,
) -> str:
    if not force and not cfg.conclusions_enabled:
        return ""
    if not bullets:
        return ""

    transcript = "\n".join(format_bullet(b) for b in bullets)
    input_tokens = _estimate_tokens(transcript)
    needed = int(
        (
            input_tokens
            + _CONCLUSIONS_PROMPT_OVERHEAD
            + _CONCLUSIONS_OUTPUT_BUDGET
        )
        * _CONCLUSIONS_SAFETY_MARGIN
    )

    model = cfg.conclusions_model or cfg.summary_model or cfg.enrich_model
    cap = _safe_max_ctx(model)
    target_input_tokens = int(
        (cap - _CONCLUSIONS_PROMPT_OVERHEAD - _CONCLUSIONS_OUTPUT_BUDGET)
        / _CONCLUSIONS_SAFETY_MARGIN
    )

    if needed <= cap:
        num_ctx = min(_round_up_ctx(needed), cap)
        log.info(
            "discussion conclusions: %d bullets, ~%d input tokens, num_ctx=%d (cap=%d), single-pass, model=%s, think=%s",
            len(bullets), input_tokens, num_ctx, cap, model, cfg.conclusions_think,
        )
        text = _conclusions_single_pass(transcript, overview, num_ctx, model, cfg)
    else:
        log.info(
            "discussion conclusions: %d bullets, ~%d input tokens > safe cap %d for %s; using map-reduce",
            len(bullets), input_tokens, cap, model,
        )
        text = _conclusions_map_reduce(
            bullets,
            overview,
            max(1000, target_input_tokens),
            cap,
            model,
            cfg,
        )

    if not text:
        log.warning("discussion conclusions returned empty")
        return ""

    text = _dedupe_conclusion_sections(text)
    log.info("discussion conclusions: produced %d chars", len(text))
    return text


def write_discussion_conclusions(
    meeting_dir: Path,
    cfg: Config,
    overview: str = "",
    force: bool = False,
) -> Path:
    source_path = meeting_dir / "transcript.redacted.md"
    if not source_path.exists():
        source_path = meeting_dir / "transcript.md"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if not overview:
        overview_path = meeting_dir / "meeting_overview.md"
        if overview_path.exists():
            try:
                overview = overview_path.read_text(encoding="utf-8")
            except OSError:
                overview = ""

    _preamble, bullets = parse_transcript(source_path)
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    output_path = meeting_dir / "discussion_conclusions.md"
    model = cfg.conclusions_model or cfg.summary_model or cfg.enrich_model
    body = discussion_conclusions(bullets, cfg, overview=overview, force=force)
    if not body:
        body = "(none)"

    output_path.write_text(
        f"# Discussion conclusions\n\n"
        f"- source: `{source_path.name}`\n"
        f"- model: `{model}`\n"
        f"- think: `{cfg.conclusions_think}`\n"
        f"- generated_at: `{generated_at}`\n\n"
        f"{body.strip()}\n",
        encoding="utf-8",
    )
    log.info("discussion conclusions: wrote %s", output_path)
    return output_path


def _build_enrichment_prompt(
    chunk: EnrichmentChunk,
    previous_context: str,
    next_context: str,
    overview: str = "",
    preserve_terms: tuple[str, ...] = (),
) -> str:
    overview_block = ""
    if overview:
        overview_block = textwrap.dedent(
            f"""

            Global meeting context (use to disambiguate names, products, decisions):

            {_shorten(overview, width=2400)}
            """
        )

    preserve_block = ""
    if preserve_terms:
        preserve_block = textwrap.dedent(
            f"""

            Proper nouns that MUST be preserved verbatim (people, products, tools,
            companies). Do not substitute, normalize, or replace these with any
            other name even if another name appears in context:
            {", ".join(preserve_terms)}
            """
        )

    context_block = ""
    if previous_context or next_context:
        context_block = textwrap.dedent(
            f"""

            Neighbor chunks (preceding context first, then upcoming chunks):

            Previous chunks:
            {_shorten(previous_context, width=4200)}

            Next chunks:
            {_shorten(next_context, width=4200)}
            """
        )

    return textwrap.dedent(
        f"""
        Rewrite each bullet of this meeting transcript into self-contained
        English for long-term memory search. You have FOUR mandatory jobs.

        JOB 1 (highest priority) — TRANSLATE TO ENGLISH.
        The final transcript must be entirely in English. If any bullet is
        partially or fully in another language (Croatian, Bosnian, Serbian,
        German, Spanish, etc.), translate that bullet to natural English.
        This applies even if every bullet in the entire chunk is in another
        language — translate them all. Preserve proper nouns (people,
        products, companies, tools) exactly as written. Never leave a
        non-English bullet unchanged.

        JOB 2 — RESOLVE REFERENCES.
        The original lines lean heavily on pronouns and vague references
        ("it", "that", "this", "those", "the first ones", "the thing we
        mentioned", "this guy") that only make sense in conversation. Replace
        each one with the concrete subject it refers to — pulled from this
        chunk first, then the global meeting context, then the neighbor
        chunks. Resolve both NOUN references (the first ones → the first
        agreements) and ACTIVITY references (this → the basic Acme-style
        structure of hours times rate).

        JOB 3 — ANCHOR TO DOMAIN.
        The meeting moves between several domains (CRM, time tracker,
        Outlook calendar, invoice tool, contracts/agreements, HR board,
        recruitment, sales pipeline, dashboard). When a bullet, READ ON
        ITS OWN with no context, would leave a future reader guessing
        about WHICH system or feature it concerns, anchor it by adding
        the smallest natural domain phrase. Phrases like: "in the CRM",
        "in the time tracker", "in the Outlook sync", "in the invoice
        tool". The domain you add must be the one the surrounding chunk
        / overview clearly establishes as currently active. Do NOT bolt
        anchors onto bullets that already name their domain or are
        already unambiguous on their own.

        JOB 4 — PRODUCE EMBEDDING CONTEXT FOR THIS CHUNK.
        Also return a compact context object for the chunk. This is what later
        embedders will prepend to each bullet, so it must name the actual
        domain, topic, and entities. Use concrete nouns, not generic labels.
        Good topic: "Acme invoice draft/status workflow".
        Bad topic: "document discussion".
        Good domain: "Acme invoice system".
        Bad domain: "system".
        Entities must be the real names / objects that appear in the input
        (people, companies, products, features, statuses, fields, tools).
        Include only entities useful for search, max 12.

        Be PEDANTIC. If a reader 6 months from now reads ONE bullet alone,
        they should know:
          (a) what every "it", "this", "that", "the X" refers to,
          (b) which domain / system / feature the line is about,
          (c) which language it's in (must be English).

        Failing to translate, resolve, or anchor when the answer IS in your
        inputs is a worse mistake than rewriting too much.

        How to resolve a reference:
        1. Read the current bullet. Find every pronoun, demonstrative
           ("this", "that", "these", "those"), and vague noun phrase
           ("the first ones", "this thing", "the tool", "the project we
           discussed").
        2. For each one, scan in this order until you find a named candidate:
           a) earlier bullets in THIS chunk,
           b) the global meeting overview,
           c) the previous chunks,
           d) the next chunks.
        3. If a clear, single candidate exists in any of those places,
           SUBSTITUTE the vague phrase with that candidate's name.
        4. If no candidate exists anywhere, keep the original wording.

        Worked examples:

        Original:  Sam [00:08:26]: For example, we have an agreement with Acme and the information we save in this agreement is here — 320 hours and 320 hours times the hourly rate, we know the value of this agreement.
                   Sam [00:09:12]: I have already made some agreements.
                   Sam [00:09:14]: E, ok, ok, good. For the first ones, I have only done this.
        Resolution: "the first ones" → "agreements" (prior bullet names them).
                    "this" → "the basic Acme-style structure: hours logged
                    times hourly rate" (the activity that 08:26 just
                    described and 09:12 said had been done). When "this" or
                    "that" point to a recently-described ACTIVITY (not a
                    noun), paraphrase the activity in 3-8 words.
        Rewrite:   Sam [00:09:14]: E, ok, ok, good. For the first agreements, I have only done the basic hours-times-rate structure.

        Original:  Sam [00:14:10]: In essence, I will create a central place for that.
        Context:   prior bullet said "It would be really nice to have one place for CRM contracts."
        Rewrite:   Sam [00:14:10]: In essence, I will create a central place for CRM contracts.

        Original:  Sam [00:06:18]: We have these users, we have Dana, and if we go to her user profile, she has some hours, but they aren't good hours because of bugs with that toggle.
        Context:   the meeting overview names the time-tracking tool as "Toggl".
        Rewrite:   Sam [00:06:18]: We have these users including Dana; if we go to Dana's user profile, Dana has some hours, but they aren't good hours because of bugs with Toggl.

        Original:  Sam [00:11:11]: Similarly, on this time tracker here there is a place for incomplete.
        Resolution: "incomplete" is a vague noun phrase here — earlier in the
                    chunk Sam is configuring time entries; "incomplete" means
                    incomplete time entries.
        Rewrite:   Sam [00:11:11]: Similarly, on this time tracker here there is a place for incomplete time entries.

        Original:  Sam [00:12:29]: Because we allow adding hours,
                   Sam [00:12:31]: because sometimes a user can enter work via this stopwatch,
        Anchoring: Both bullets are ambiguous standalone. Overview + prior
                   chunks establish the active domain as the CRM time tracker
                   integrated with Outlook. Anchor each.
        Rewrite:   Sam [00:12:29]: Because we allow adding hours in the CRM time tracker,
                   Sam [00:12:31]: because sometimes a user enters work via the stopwatch in the CRM time tracker,

        Original:  Sam [00:08:57]: And agreements for people, because we have employees on the HR board, but we don't have a place anywhere where we save them.
        Anchoring + resolution: discussion is about centralizing
                   contract/agreement storage in the CRM. Anchor to the CRM
                   and clarify that "save them" means save the agreements.
        Rewrite:   Sam [00:08:57]: And in the CRM, we have no place yet to save agreements for people, even though we have employees on the HR board.

        Original:  Sam [00:12:47]: So, we just had a meeting,
                   Sam [00:12:52]: just sync,
                   Sam [00:12:54]: and everyone got filled in here,
                   Sam [00:12:56]: but then we have to click what we did,
        Resolution: "everyone got filled in" — "everyone" is not literal
                    people; in the Outlook-sync context above, it means
                    "all the calendar entries / time entries got filled
                    in automatically here in the time tracker".
        Rewrite:   Sam [00:12:54]: and all the calendar entries got filled in here in the time tracker automatically,

        Original:  Asima [00:21:17]: How did Petar respond to that?
        Context:   no prior bullet names what "that" refers to in any input.
        Rewrite:   Asima [00:21:17]: How did Petar respond to that? (kept as-is — no candidate)

        Two cases that demand keeping the original verbatim:

        - Short, self-contained statements like "Okay, I think that's all
          from me." — already standalone English, no resolution needed,
          do not replace with anything.
        - Bullets that end mid-sentence (e.g. "where you create your
          pipeline,"). Even though the thought continues in the next bullet,
          you must NOT pull that next text into this one. Keep the trailing
          comma. The bullet ends where the timestamp's utterance ended.

        Rules:

        REWRITE when:
        - The bullet has a pronoun, demonstrative, or vague phrase whose
          referent IS named in this chunk, the overview, or neighbor chunks.
        - The bullet is partially or fully in another language. Translate to
          English. Preserve proper nouns exactly.

        Each bullet is its OWN utterance with its OWN timestamp. Even if a
        bullet ends mid-sentence (e.g. "where you create your pipeline,"),
        keep it that way. Do not finish the sentence using the next bullet's
        content. Different timestamps = different bullets, always.

        KEEP exactly when:
        - The bullet is already concrete and standalone in English.
        - You honestly cannot find a candidate for a reference in any input.
        - The bullet is short filler ("Yeah.", "Okay.", "Right.").

        NEVER:
        - Substitute one PROPER NOUN for another. If source says "Acme" (a
          company), do NOT change to "Mira" (a person) just because Mira
          is in the speaker list. Different proper nouns = different entities.
          (This rule applies ONLY to proper nouns. Resolving "the thing" or
          "that one" to a common-noun phrase is exactly what you SHOULD do.)
        - Replace a bullet with text from a different bullet. Each bullet has
          ONE timestamp and contains ONE utterance. Do not move sentences
          across timestamps. Do not "improve" a short bullet by replacing it
          with content from later bullets. The boundaries between bullets
          are fixed.
        - Merge content from prior or next bullets INTO a bullet you are
          rewriting. Use neighbor context only to RESOLVE references inside
          the current bullet's existing text. Never copy neighbor text into
          this bullet.
        - Add facts not present in any input.
        - Explain or expand business states beyond the words in the transcript.
          If the source only says "completed", write "completed". Do NOT expand
          it into "all required fields are filled", "finalized", "sent", or any
          other rule unless those words are actually in the current chunk,
          overview, or neighbor chunks.
        - Replace short filler bullets ("Yeah.", "Okay.", "Right.", "I think
          that's all from me.") with anything else. They stay as-is.
        - Summarize or shorten. Keep filler ("um", "yeah, yeah") if it's there.
        - Drop information. Numbers, names, decisions, deadlines, file names,
          all stay.

        Output ONLY JSON:
        {{
          "text": "<rewritten chunk text>",
          "context": {{
            "topic": "<specific chunk topic>",
            "domain": "<specific product/system/project/domain>",
            "entities": ["<real entity/name/object>", "..."],
            "summary": "<one sentence that names the domain, topic, and why these bullets matter>"
          }}
        }}.

        Chunk metadata:
        - ordinal: {chunk.ordinal}
        - time range: {chunk.start_time} - {chunk.end_time}
        - speakers: {", ".join(chunk.speakers)}
        {overview_block}{preserve_block}{context_block}

        Current chunk:
        {chunk.text}
        """
    ).strip()


def _build_anchor_prompt(
    chunk: EnrichmentChunk,
    previous_context: str,
    next_context: str,
    overview: str = "",
    preserve_terms: tuple[str, ...] = (),
) -> str:
    """Pass 2 prompt — single-job: anchor ambiguous bullets to their domain."""
    overview_block = ""
    if overview:
        overview_block = textwrap.dedent(
            f"""

            Global meeting context (the source of truth for which domain is
            being discussed at any point):

            {_shorten(overview, width=2400)}
            """
        )

    preserve_block = ""
    if preserve_terms:
        preserve_block = textwrap.dedent(
            f"""

            Proper nouns to preserve verbatim — never normalize, substitute,
            or replace these:
            {", ".join(preserve_terms)}
            """
        )

    context_block = ""
    if previous_context or next_context:
        context_block = textwrap.dedent(
            f"""

            Neighbor chunks (use to identify the currently-active domain):

            Previous chunks:
            {_shorten(previous_context, width=4200)}

            Next chunks:
            {_shorten(next_context, width=4200)}
            """
        )

    return textwrap.dedent(
        f"""
        Your only job: ANCHOR ambiguous bullets to the domain currently being
        discussed.

        The chunk below has already been translated to English and had its
        pronouns resolved by an earlier pass. Most bullets are already clear.
        Your sole task now is: when a bullet, READ ON ITS OWN with no
        surrounding context, leaves the reader guessing about WHICH system /
        feature / area of the product is being discussed, add the smallest
        natural domain phrase that resolves it.

        Domains in this codebase: CRM, time tracker, Outlook calendar sync,
        invoice tool, contracts / agreements, HR board, recruitment, sales
        pipeline, dashboard. Use the overview and neighbor chunks to identify
        the domain currently active in this chunk.

        Examples:

        Original:  Sam [00:12:29]: Because we allow adding hours,
        Context:   discussion is about CRM time tracking + Outlook integration
        Anchor:    Sam [00:12:29]: Because we allow adding hours in the CRM time tracker,

        Original:  Sam [00:08:57]: And agreements for people, because we have employees on the HR board, but we don't have a place anywhere to save them.
        Context:   discussion is centralizing contract/agreement storage in the CRM
        Anchor:    Sam [00:08:57]: And in the CRM, agreements for people — because we have employees on the HR board — there's no place yet to save them.

        Original:  Sam [00:11:11]: Similarly, on this time tracker here there is a place for incomplete time entries.
        Decision:  bullet already names the system ("time tracker") — KEEP AS-IS.

        Original:  Sam [00:01:30]: What are their triggers, wishful, where they are sought. Very relevant to our use case.
        Decision:  domain is the seminar topic, already named in prior bullet
                   ("seminar that creates GIS with a consulting company") — KEEP AS-IS.

        Original:  Sam [00:21:38]: Okay, I think that's all from me.
        Decision:  short filler / closing remark, no domain to anchor — KEEP AS-IS.

        STRICT rules:
        - The domain phrase you add MUST be one currently named as active in
          the overview or recent neighbor bullets. Do NOT invent a domain.
        - Add the SMALLEST natural phrase ("in the CRM", "in the time
          tracker", "in the Outlook calendar sync"). Not a paragraph.
        - DO NOT change wording, fix grammar, retranslate, paraphrase, or
          shorten anything. The bullet text is already finalized — you only
          inject a domain phrase where genuinely needed.
        - DO NOT touch a bullet if it is already clear which domain it
          concerns, or if it has no domain (filler, jokes, closing remarks).
        - DO NOT merge bullets. Each bullet keeps its own timestamp.
        - DO NOT change proper nouns.

        Output ONLY JSON: {{"text": "<anchored chunk text>"}}.

        Chunk metadata:
        - ordinal: {chunk.ordinal}
        - time range: {chunk.start_time} - {chunk.end_time}
        - speakers: {", ".join(chunk.speakers)}
        {overview_block}{preserve_block}{context_block}

        Current chunk (already translated and reference-resolved):
        {chunk.enriched_text}
        """
    ).strip()


def _validate_enriched_text(text: str, chunk: EnrichmentChunk) -> str:
    text = text.strip()
    if not text:
        raise ValueError("empty enriched text")
    if word_count(text) < max(8, int(chunk.word_count * 0.25)):
        raise ValueError("enriched text too short; likely summary")
    markers_seen = sum(
        1 for bullet in chunk.bullets
        if f"{bullet.speaker} [{bullet.timestamp}]" in text
    )
    min_markers = max(1, int(len(chunk.bullets) * 0.8))
    if markers_seen < min_markers:
        raise ValueError(
            f"enriched text lost timestamp markers ({markers_seen}/{len(chunk.bullets)})"
        )
    return text


def _context_str(value: Any, width: int = 180) -> str:
    if not isinstance(value, str):
        return ""
    return _shorten(value, width=width).strip(" .")


def _supported_by_evidence(value: str, evidence_text: str) -> bool:
    if not value:
        return False
    evidence = evidence_text.lower()
    raw = value.lower()
    if raw in evidence:
        return True
    tokens = [
        token for token in re.findall(r"[\w'-]{3,}", raw, flags=re.UNICODE)
        if token not in STOPWORDS
    ]
    if not tokens:
        return False
    hits = sum(1 for token in tokens if token in evidence)
    return hits == len(tokens) or (len(tokens) >= 3 and hits >= len(tokens) - 1)


def _context_entities(value: Any, evidence_text: str) -> list[str]:
    if not isinstance(value, list):
        return []
    entities: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        entity = _context_str(item, width=80)
        key = entity.lower()
        if not entity or key in seen:
            continue
        if re.search(r"\b(until|because|while|where|which|that|means)\b", key):
            continue
        if not _supported_by_evidence(entity, evidence_text):
            continue
        seen.add(key)
        entities.append(entity)
        if len(entities) >= 12:
            break
    return entities


def _apply_chunk_context(
    chunk: EnrichmentChunk,
    data: dict[str, Any],
    evidence_text: str,
) -> None:
    context = data.get("context") if isinstance(data, dict) else None
    if not isinstance(context, dict):
        return
    topic = _context_str(context.get("topic"), width=140)
    domain = _context_str(context.get("domain"), width=120)
    summary = _context_str(context.get("summary"), width=320)
    chunk.context_topic = topic if _supported_by_evidence(topic, evidence_text) else ""
    chunk.context_domain = domain if _supported_by_evidence(domain, evidence_text) else ""
    chunk.context_entities = _context_entities(context.get("entities"), evidence_text)
    chunk.context_summary = summary if _supported_by_evidence(summary, evidence_text) else ""


def _glossary_preserve_terms(cfg: Config) -> tuple[str, ...]:
    """Glossary right-side canonical names — passed to enrich prompt as
    "preserve verbatim" hints so the model never substitutes one proper noun
    for another (e.g. Acme → Mira). Failure to load is non-fatal."""
    try:
        from .glossary import Glossary
        g = Glossary.load(cfg)
        return tuple(sorted({v for v in g.pairs.values() if v and v.strip()}))
    except Exception as e:
        log.debug("glossary unavailable for enrich preserve hints: %s", e)
        return ()


def enrich_chunks(
    chunks: list[EnrichmentChunk],
    cfg: Config,
    overview: str = "",
) -> list[int]:
    failed: list[int] = []
    past_n = max(1, cfg.enrich_past_chunks)
    next_n = max(1, cfg.enrich_next_chunks)
    preserve_terms = _glossary_preserve_terms(cfg)
    if preserve_terms:
        log.info("enrich: preserving %d glossary terms verbatim: %s",
                 len(preserve_terms), ", ".join(preserve_terms))

    # ─── Pass 1: translate + resolve references ──────────────────────────
    log.info("enrich pass 1/2: translate + resolve references")
    for index, chunk in enumerate(chunks):
        past_slice = chunks[max(0, index - past_n) : index]
        previous_context = "\n\n".join(
            c.enriched_text or c.text for c in past_slice
        )
        next_slice = chunks[index + 1 : index + 1 + next_n]
        next_context = "\n\n".join(c.text for c in next_slice)
        prompt = _build_enrichment_prompt(
            chunk, previous_context, next_context, overview, preserve_terms,
        )
        try:
            data = _call_ollama_json(prompt, cfg)
            raw_text = data.get("text") if isinstance(data, dict) else None
            if not isinstance(raw_text, str):
                raise ValueError("response missing text")
            chunk.enriched_text = _validate_enriched_text(raw_text, chunk)
            _apply_chunk_context(
                chunk,
                data,
                "\n".join((chunk.text, overview, previous_context, next_context, raw_text)),
            )
            log.info("enrich pass 1: chunk %d/%d done", index + 1, len(chunks))
        except Exception as exc:
            chunk.failed = True
            chunk.error = str(exc)[:240]
            chunk.enriched_text = chunk.text
            failed.append(chunk.ordinal)
            log.warning("enrich pass 1: chunk %d failed; kept raw text: %s", index + 1, exc)

    if not cfg.enrich_anchor_pass:
        return failed

    # ─── Pass 2: anchor ambiguous bullets to their domain ────────────────
    # Operates on chunk.enriched_text from pass 1. Failed chunks stay as-is.
    log.info("enrich pass 2/2: domain anchoring")
    for index, chunk in enumerate(chunks):
        if chunk.failed:
            continue
        past_slice = chunks[max(0, index - past_n) : index]
        # For pass 2 context, use enriched_text from pass 1 — same form as
        # the chunk we're anchoring.
        previous_context = "\n\n".join(
            c.enriched_text or c.text for c in past_slice
        )
        next_slice = chunks[index + 1 : index + 1 + next_n]
        next_context = "\n\n".join(c.enriched_text or c.text for c in next_slice)
        prompt = _build_anchor_prompt(
            chunk, previous_context, next_context, overview, preserve_terms,
        )
        try:
            data = _call_ollama_json(prompt, cfg)
            raw_text = data.get("text") if isinstance(data, dict) else None
            if not isinstance(raw_text, str):
                raise ValueError("response missing text")
            anchored = _validate_enriched_text(raw_text, chunk)
            chunk.enriched_text = anchored
            log.info("enrich pass 2: chunk %d/%d done", index + 1, len(chunks))
        except Exception as exc:
            log.warning("enrich pass 2: chunk %d failed; keeping pass-1 text: %s",
                        index + 1, exc)

    return failed


# Trailing artifacts that some models (notably qwen3 with implicit thinking)
# leak into the output even with format=json.
_TRAILING_NOISE_RE = re.compile(r"\s*(/think|/no_think|<think>.*?</think>|<\|.*?\|>)\s*$",
                                flags=re.DOTALL)


def _parse_enriched_bullets(
    enriched_text: str,
    valid_speakers: set[str],
) -> list[tuple[str, str, str]]:
    """Split a chunk's enriched_text into (speaker, timestamp, text) tuples.

    The LLM frequently concatenates consecutive turns onto one line. We split
    them back out by anchoring on the KNOWN speaker names from the chunk —
    not on a generic `\\w+` regex, which gets fooled by ordinary words like
    "it's" or "Sjana is" preceding a timestamp.

    Tolerant of:
    - Missing newlines between turns.
    - Leading prose before the first marker (kept as orphan).
    - Trailing /think and similar leak tokens.
    """
    if not enriched_text:
        return []

    if not valid_speakers:
        cleaned = _TRAILING_NOISE_RE.sub("", enriched_text.strip())
        return [("", "", cleaned)] if cleaned else []

    # Build an alternation pattern of escaped speaker names sorted longest-first
    # so "Sam Bukvic" matches before "Sam".
    names = sorted({s for s in valid_speakers if s}, key=len, reverse=True)
    speaker_alt = "|".join(re.escape(n) for n in names)
    # Marker = speaker name followed by `[HH:MM:SS]:`. Allow optional
    # whitespace/punctuation between speaker and bracket.
    pattern = re.compile(
        rf"(?P<speaker>{speaker_alt})\s*\[(?P<ts>\d{{2}}:\d{{2}}:\d{{2}})\]\s*:\s*"
    )

    matches = list(pattern.finditer(enriched_text))
    if not matches:
        cleaned = _TRAILING_NOISE_RE.sub("", enriched_text.strip())
        return [("", "", cleaned)] if cleaned else []

    bullets: list[tuple[str, str, str]] = []
    leading = enriched_text[: matches[0].start()].strip()
    if leading:
        bullets.append(("", "", _TRAILING_NOISE_RE.sub("", leading)))

    for i, m in enumerate(matches):
        text_start = m.end()
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(enriched_text)
        text = enriched_text[text_start:text_end].strip()
        text = _TRAILING_NOISE_RE.sub("", text).strip()
        if text:
            bullets.append((m.group("speaker").strip(), m.group("ts"), text))
    return bullets


def render_enriched_markdown(
    chunks: list[EnrichmentChunk],
    source_path: Path,
    report: EnrichmentReport,
) -> str:
    """Emit a transcript-shaped markdown — same format as transcript.redacted.md
    (preamble, ---, then `### Speaker` headings + `- [HH:MM:SS] text` bullets).
    Chunks are an internal LLM-batching tool, not a viewing artifact, so we
    flatten them back into one continuous transcript view here.
    """
    lines = [
        "# Transcript",
        "",
        f"- source: `{source_path.name}`",
        f"- model: `{report.model}`",
        f"- generated_at: `{report.generated_at}`",
        f"- chunks_processed: {len(chunks)}",
        "",
        "---",
        "",
    ]

    # Build a global speaker set across the whole transcript so chunks that
    # mention a speaker only briefly still pick them up.
    all_speakers: set[str] = set()
    for chunk in chunks:
        all_speakers.update(chunk.speakers)
        for b in chunk.bullets:
            if b.speaker:
                all_speakers.add(b.speaker)

    last_speaker: str | None = None
    for chunk in chunks:
        for speaker, ts, text in _parse_enriched_bullets(chunk.enriched_text, all_speakers):
            if speaker and speaker != last_speaker:
                if lines and lines[-1] != "":
                    lines.append("")
                lines.append(f"### {speaker}")
                lines.append("")
                last_speaker = speaker
            if ts:
                lines.append(f"- [{ts}] {text}")
            else:
                # Speaker-less orphan prose (rare). Emit raw so it's still findable.
                lines.append(f"- {text}")
    return "\n".join(lines).rstrip() + "\n"


def _chunk_embedding_context(chunk: EnrichmentChunk) -> str:
    parts: list[str] = []
    if chunk.context_topic and chunk.context_domain:
        parts.append(f"This transcript chunk is about {chunk.context_topic} in {chunk.context_domain}.")
    elif chunk.context_topic:
        parts.append(f"This transcript chunk is about {chunk.context_topic}.")
    elif chunk.context_domain:
        parts.append(f"This transcript chunk concerns {chunk.context_domain}.")

    if chunk.context_domain:
        parts.append(f"Domain: {chunk.context_domain}.")
    if chunk.context_topic:
        parts.append(f"Topic: {chunk.context_topic}.")
    if chunk.context_entities:
        parts.append(f"Entities: {', '.join(chunk.context_entities)}.")
    return " ".join(parts).strip()


def render_memory_sentences_jsonl(
    chunks: list[EnrichmentChunk],
    source_path: Path,
    report: EnrichmentReport,
) -> str:
    """Emit embedding-ready records.

    `transcript.enriched.md` stays human-readable. This JSONL is for later
    embedders/retrievers: every utterance gets the resolved text plus chunk
    context so generic nouns like "it", "document", or "status" carry the
    actual domain/entity names in the embedded string.
    """
    all_speakers: set[str] = set()
    for chunk in chunks:
        all_speakers.update(chunk.speakers)
        for b in chunk.bullets:
            if b.speaker:
                all_speakers.add(b.speaker)

    lines: list[str] = []
    for chunk in chunks:
        originals: dict[tuple[str, str], list[Bullet]] = {}
        for b in chunk.bullets:
            originals.setdefault((b.speaker, b.timestamp), []).append(b)

        context_text = _chunk_embedding_context(chunk)
        for speaker, ts, text in _parse_enriched_bullets(chunk.enriched_text, all_speakers):
            source_bullet: Bullet | None = None
            if speaker and ts:
                candidates = originals.get((speaker, ts))
                if candidates:
                    source_bullet = candidates.pop(0)

            speaker_part = speaker or (source_bullet.speaker if source_bullet else "")
            ts_part = ts or (source_bullet.timestamp if source_bullet else "")
            utterance = f"{speaker_part} [{ts_part}]: {text}" if speaker_part and ts_part else text
            embedding_parts = [context_text, utterance] if context_text else [utterance]
            record = {
                "source_transcript": source_path.name,
                "model": report.model,
                "chunk": chunk.ordinal,
                "bullet_idx": source_bullet.idx if source_bullet else None,
                "speaker": speaker_part,
                "timestamp": ts_part,
                "text": text,
                "context": {
                    "topic": chunk.context_topic,
                    "domain": chunk.context_domain,
                    "entities": chunk.context_entities,
                    "summary": chunk.context_summary,
                },
                "embedding_text": " ".join(part for part in embedding_parts if part).strip(),
            }
            lines.append(json.dumps(record, ensure_ascii=False))
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def write_meeting_notes(meeting_dir: Path, cfg: Config) -> MeetingNotesReport:
    """Write meeting_overview/summary/tasks/topics from one overview LLM call.

    This is the cheap default notetaker path. It deliberately does not call the
    separate owner-task extractor, discussion-conclusions pass, or chunk
    enrichment.
    """
    source_path = meeting_dir / "transcript.redacted.md"
    if not source_path.exists():
        source_path = meeting_dir / "transcript.md"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    _preamble, bullets = parse_transcript(source_path)
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    report_path = meeting_dir / "notes_report.json"
    overview_model = cfg.summary_model or cfg.enrich_model

    speaker_map = _build_speaker_friendly_map(
        bullets, meeting_dir, cfg.voice_match_threshold,
    )
    friendly_bullets = _relabel_bullets(bullets, speaker_map)
    if any(orig != new for orig, new in speaker_map.items()):
        log.info("speaker map for notes: %s", speaker_map)

    overview = meeting_overview(friendly_bullets, cfg, _details_context(meeting_dir))
    overview_path = ""
    if overview:
        path = meeting_dir / "meeting_overview.md"
        path.write_text(
            f"# Meeting overview\n\n"
            f"- source: `{source_path.name}`\n"
            f"- model: `{overview_model}`\n"
            f"- generated_at: `{generated_at}`\n\n"
            f"{overview.strip()}\n",
            encoding="utf-8",
        )
        overview_path = str(path)
        log.info("notes: wrote %s", path)

    overview_artifacts = write_overview_artifacts(
        meeting_dir,
        source_path.name,
        overview_model,
        generated_at,
        overview,
        cfg.task_owner,
        task_overview="",
    )
    report = MeetingNotesReport(
        bullets_total=len(bullets),
        source_transcript=str(source_path),
        report_path=str(report_path),
        overview_path=overview_path,
        summary_path=overview_artifacts["summary"],
        tasks_path=overview_artifacts["tasks"],
        topics_path=overview_artifacts["topics"],
        model=overview_model,
        generated_at=generated_at,
    )
    report_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("notes: wrote %s", report_path)
    return report


def enrich_redacted_transcript(meeting_dir: Path, cfg: Config) -> EnrichmentReport:
    source_path = meeting_dir / "transcript.redacted.md"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    _preamble, bullets = parse_transcript(source_path)
    generated_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    output_path = meeting_dir / cfg.enrich_output_name
    report_path = meeting_dir / "enrichment_report.json"
    memory_sentences_path = meeting_dir / "memory_sentences.jsonl"

    if not bullets:
        report = EnrichmentReport(
            chunks=0,
            bullets_total=0,
            source_transcript=str(source_path),
            output_path=str(output_path),
            report_path=str(report_path),
            memory_sentences_path=str(memory_sentences_path),
            model=cfg.enrich_model,
            embedding_backend=cfg.enrich_embedding_backend,
            embedding_model=cfg.enrich_embedding_model,
            generated_at=generated_at,
        )
        output_path.write_text("# Enriched transcript chunks\n\n(no transcript bullets parsed)\n", encoding="utf-8")
        memory_sentences_path.write_text("", encoding="utf-8")
        report_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    chunks, backend_used = semantic_chunks(bullets, cfg)
    log.info("enrich: %d bullets in %d semantic chunks", len(bullets), len(chunks))

    overview_model = cfg.summary_model or cfg.enrich_model
    speaker_map = _build_speaker_friendly_map(
        bullets, meeting_dir, cfg.voice_match_threshold,
    )
    friendly_bullets = _relabel_bullets(bullets, speaker_map)
    if any(orig != new for orig, new in speaker_map.items()):
        log.info("speaker map for overview/tasks: %s", speaker_map)

    overview = meeting_overview(friendly_bullets, cfg, _details_context(meeting_dir))
    if overview:
        overview_path = meeting_dir / "meeting_overview.md"
        overview_path.write_text(
            f"# Meeting overview\n\n"
            f"- source: `{source_path.name}`\n"
            f"- model: `{overview_model}`\n"
            f"- generated_at: `{generated_at}`\n\n"
            f"{overview.strip()}\n",
            encoding="utf-8",
        )
        log.info("overview: wrote %s", overview_path)

    task_overview = owner_task_overview(friendly_bullets, cfg, overview=overview)
    overview_artifacts = write_overview_artifacts(
        meeting_dir,
        source_path.name,
        overview_model,
        generated_at,
        overview,
        cfg.task_owner,
        task_overview,
    )

    conclusions_path = ""
    if cfg.conclusions_enabled:
        try:
            conclusions_path = str(
                write_discussion_conclusions(meeting_dir, cfg, overview=overview)
            )
        except Exception as exc:
            log.warning("discussion conclusions failed; continuing enrich: %s", exc)

    failed = enrich_chunks(chunks, cfg, overview=overview)

    report = EnrichmentReport(
        chunks=len(chunks),
        bullets_total=len(bullets),
        failed_chunks=failed,
        source_transcript=str(source_path),
        output_path=str(output_path),
        report_path=str(report_path),
        summary_path=overview_artifacts["summary"],
        tasks_path=overview_artifacts["tasks"],
        topics_path=overview_artifacts["topics"],
        conclusions_path=conclusions_path,
        memory_sentences_path=str(memory_sentences_path),
        model=cfg.enrich_model,
        embedding_backend=backend_used,
        embedding_model=cfg.enrich_embedding_model,
        generated_at=generated_at,
    )
    output_path.write_text(render_enriched_markdown(chunks, source_path, report), encoding="utf-8")
    memory_sentences_path.write_text(
        render_memory_sentences_jsonl(chunks, source_path, report),
        encoding="utf-8",
    )
    report_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("enrich: wrote %s + %s + %s", output_path, memory_sentences_path, report_path)
    return report
