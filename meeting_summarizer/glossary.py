"""Post-transcription glossary substitution.

Whisper mistranscribes proper nouns and technical jargon ("Katarzyna" → "Catherine", "Kubernetes" → "Cooper Netties").
This module loads a user-maintained map of {wrong: right} pairs and applies word-boundary-aware
case-preserving replacements to transcript segments and words.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)


_DEFAULT_GLOSSARY: dict[str, str] = {
    # Empty by default. Add your own with `meeting-summarizer glossary add WRONG RIGHT`.
}


@dataclass
class Glossary:
    pairs: dict[str, str]
    path: Path

    @classmethod
    def load(cls, cfg: Config) -> "Glossary":
        path = cfg.glossary_path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_DEFAULT_GLOSSARY, indent=2), encoding="utf-8")
            log.info("seeded glossary at %s", path)
            return cls(pairs=dict(_DEFAULT_GLOSSARY), path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                log.warning("glossary at %s is not a JSON object; ignoring", path)
                return cls(pairs={}, path=path)
            pairs = {str(k): str(v) for k, v in data.items() if k and v}
            return cls(pairs=pairs, path=path)
        except json.JSONDecodeError as e:
            log.warning("glossary corrupt (%s); ignoring", e)
            return cls(pairs={}, path=path)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.pairs, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, wrong: str, right: str) -> None:
        self.pairs[wrong] = right
        self.save()

    def remove(self, wrong: str) -> bool:
        if wrong in self.pairs:
            del self.pairs[wrong]
            self.save()
            return True
        return False

    def biased_terms(self) -> list[str]:
        """Right-hand sides — what we want whisper to *prefer* via initial_prompt."""
        return sorted(set(self.pairs.values()))


def _match_case(template: str, replacement: str) -> str:
    """Try to mirror the original token's case in the replacement. Best effort."""
    if template.isupper():
        return replacement.upper()
    if template[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def apply_substitutions(text: str, pairs: dict[str, str]) -> str:
    if not text or not pairs:
        return text
    # Sort longer keys first to handle "Hi Bucky" before "Bucky"; word-boundary regex.
    for wrong in sorted(pairs.keys(), key=len, reverse=True):
        right = pairs[wrong]
        pattern = re.compile(rf"\b{re.escape(wrong)}\b", re.IGNORECASE)

        def _sub(m: re.Match) -> str:
            return _match_case(m.group(0), right)

        text = pattern.sub(_sub, text)
    return text


def apply_to_transcript(result, glossary: Glossary) -> int:
    """Apply glossary substitutions to TranscriptResult.segments and words. Returns count of changes."""
    if not glossary.pairs:
        return 0
    pairs = glossary.pairs
    changed = 0
    for seg in result.segments:
        old = seg.text
        new = apply_substitutions(old, pairs)
        if new != old:
            seg.text = new
            changed += 1
        for w in seg.words:
            old_w = w.text
            new_w = apply_substitutions(old_w, pairs)
            if new_w != old_w:
                w.text = new_w
                changed += 1
    return changed


def build_initial_prompt(glossary: Glossary, voice_names: list[str], extra: str = "") -> str:
    """Compose a whisper initial_prompt biasing toward known names + terms.

    Whisper uses this as a context window so the LM is more likely to emit these spellings.
    Keep < 224 tokens (whisper's prompt limit).
    """
    biased = glossary.biased_terms() + [n for n in voice_names if n]
    biased_clean: list[str] = []
    seen = set()
    for term in biased:
        t = term.strip()
        if not t or t.lower() in seen:
            continue
        seen.add(t.lower())
        biased_clean.append(t)
    bits: list[str] = []
    if biased_clean:
        bits.append("Speakers and terms: " + ", ".join(biased_clean) + ".")
    if extra:
        bits.append(extra.strip())
    return " ".join(bits)
