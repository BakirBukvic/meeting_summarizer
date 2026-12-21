"""Names of the LLM tasks. Kept import-free so config.py can validate against it."""

# A `[llm.tasks.<name>]` table for anything else is a typo; config loading rejects it.
TASKS = (
    "naming",       # meeting title
    "clients",      # which client a meeting belongs to, and learning new clues
    "ocr",          # reading screenshots (needs a vision model)
    "translate",    # source language -> English
    "correct",      # fixing transcription errors
    "redact",       # small-talk / sensitive-line classifier
    "sweep",        # second opinion on redactions
    "review",       # review of the redacted transcript
    "summary",      # summary, tasks, topics
    "enrich",       # chunk rewrite for memory search
    "conclusions",  # detailed conclusions
)
