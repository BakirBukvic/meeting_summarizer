#!/usr/bin/env bash
# Install meeting-summarizer with uv.
#   ./scripts/install.sh          local mode: models run on this machine (several GB)
#   ./scripts/install.sh cloud    cloud mode: small install, hosted speech-to-text and LLM
set -euo pipefail

cd "$(dirname "$0")/.."
MODE="${1:-local}"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. See https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found. Install it with your package manager (apt, brew, winget)." >&2
  exit 1
fi

case "$MODE" in
  local) uv sync --extra local ;;
  cloud) uv sync ;;
  *) echo "usage: $0 [local|cloud]" >&2; exit 1 ;;
esac

echo
echo "Installed. Next:"
echo "  uv run meeting-summarizer init --mode $MODE"
echo "  uv run meeting-summarizer doctor"
echo "  uv run meeting-summarizer daemon"
echo "Local models are downloaded the first time a meeting is processed."
