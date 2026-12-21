"""Hallucination + junk filters for whisper output.

Whisper reliably hallucinates a small set of canned strings during silence/music/speech
it can't decode, often with high confidence. These slip past `no_speech_threshold` and
`condition_on_previous_text`. Filter them out post-hoc.
"""
from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher

log = logging.getLogger(__name__)


# Common Whisper hallucinations across YT/podcast training data leakage.
# Match case-insensitively. These are matched as the WHOLE segment text after
# stripping; a partial match doesn't trigger.
_HALLUCINATIONS = {
    "thanks for watching",
    "thanks for watching!",
    "thank you for watching",
    "thank you for watching.",
    "thanks for watching.",
    "subscribe to my channel",
    "subscribe to the channel",
    "please subscribe",
    "like and subscribe",
    "don't forget to subscribe",
    "click the like button",
    "see you in the next video",
    "see you next time",
    "see you in the next one",
    "see you next video",
    "thanks for listening",
    "thank you.",
    "thank you",
    "thanks.",
    "you",
    "yeah.",
    "okay.",
    "music",
    "[music]",
    "(music)",
    "♪",
    "♪♪",
    "♪ ♪",
    ".",
    "..",
    "...",
    " ",
}


_HALLUCINATION_PHRASES = [
    re.compile(r"\bsubtitles? by\b", re.IGNORECASE),
    re.compile(r"\btransla(tion|ted) by\b", re.IGNORECASE),
    re.compile(r"\bamara\.org\b", re.IGNORECASE),
    re.compile(r"\bhttps?://", re.IGNORECASE),
]


def _is_hallucination(text: str) -> bool:
    s = text.strip().lower().rstrip("!.?")
    if not s:
        return True
    if s in _HALLUCINATIONS or text.strip().lower() in _HALLUCINATIONS:
        return True
    for pat in _HALLUCINATION_PHRASES:
        if pat.search(text):
            return True
    return False


def strip_hallucinations(result) -> int:
    """Drop segments that are pure hallucinations or empty. Returns the count dropped."""
    keep = []
    dropped = 0
    for seg in result.segments:
        if _is_hallucination(seg.text):
            dropped += 1
            continue
        # Also drop segment if all its words are stripped to nothing.
        if not seg.text.strip():
            dropped += 1
            continue
        keep.append(seg)
    result.segments = keep
    return dropped


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[\w']+", text.lower(), flags=re.UNICODE)


def _norm_join(text: str) -> str:
    return " ".join(_norm_tokens(text))


def _token_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _norm_join(a), _norm_join(b)).ratio()


def _prompt_prefix_len(text: str, prompt_text: str) -> int:
    seg_tokens = _norm_tokens(text)
    prompt_tokens = _norm_tokens(prompt_text)
    if len(seg_tokens) < 2 or len(prompt_tokens) < 2:
        return 0

    max_len = min(len(seg_tokens), len(prompt_tokens))
    for n_words in range(max_len, 1, -1):
        prefix = seg_tokens[:n_words]
        for i in range(0, len(prompt_tokens) - n_words + 1):
            if prompt_tokens[i : i + n_words] == prefix:
                return n_words
    return 0


def _strip_prefix_words(seg, n_words: int) -> None:
    if n_words <= 0:
        return
    tokens = re.findall(r"\S+", seg.text)
    seg.text = " ".join(tokens[n_words:]).strip()
    if getattr(seg, "words", None):
        seg.words = seg.words[min(n_words, len(seg.words)) :]


def strip_initial_prompt_echo(result, prompts: list[str], window_seconds: float = 60.0) -> int:
    """Remove faster-whisper initial_prompt text echoed as fake opening speech.

    The bilingual/domain prompt is useful for code-switching, but large-v3 can
    occasionally transcribe the prompt itself during initial silence. Limit this
    to the first minute and require the segment to match prompt fragments, so
    normal meeting text later in the file is left alone.
    """
    prompt_text = " ".join(p.strip() for p in prompts if p and p.strip())
    if not prompt_text or not getattr(result, "segments", None):
        return 0

    prompt_norm = _norm_join(prompt_text)
    prompt_phrases = [
        "Sastanak je dvojezičan, bosanski i engleski.",
        "Sastanak je dvojezičan, bosanski and engleski.",
        "je dvojezičan, bosanski i engleski.",
        "je dvojezičan, bosanski and engleski.",
        "bosanski i engleski.",
        "bosanski and engleski.",
        "and engleski.",
        "Govornici prirodno mijenjaju jezike.",
        "Uobičajeni engleski izrazi:",
        "Uobičajeni engleski izrazi.",
    ]

    keep = []
    changed = 0
    for seg in result.segments:
        text = seg.text.strip()
        if seg.start > window_seconds or not text:
            keep.append(seg)
            continue

        seg_norm = _norm_join(text)
        if len(_norm_tokens(text)) >= 2 and seg_norm and seg_norm in prompt_norm:
            changed += 1
            continue

        stripped_prefix = False
        while seg.text.strip():
            n_prompt_words = _prompt_prefix_len(seg.text, prompt_text)
            if n_prompt_words >= 2:
                _strip_prefix_words(seg, n_prompt_words)
                stripped_prefix = True
                changed += 1
                continue

            stripped_phrase = False
            for phrase in prompt_phrases:
                phrase_words = _norm_tokens(phrase)
                if not phrase_words:
                    continue
                prefix_words = _norm_tokens(seg.text)[: len(phrase_words)]
                if len(prefix_words) < 2:
                    continue
                prefix_text = " ".join(prefix_words)
                phrase_text = " ".join(phrase_words)
                if prefix_text == phrase_text or _token_similarity(prefix_text, phrase_text) >= 0.86:
                    _strip_prefix_words(seg, len(prefix_words))
                    stripped_prefix = True
                    stripped_phrase = True
                    changed += 1
                    break
            if not stripped_phrase:
                break

        if stripped_prefix and not seg.text.strip():
            continue
        keep.append(seg)

    result.segments = keep
    return changed
