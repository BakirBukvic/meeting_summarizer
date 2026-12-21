#!/usr/bin/env bash
# One-step setup for Linux and macOS.  Usage:  ./scripts/install.sh [local|cloud]
# Without an argument it recommends a mode for this machine and asks.
#
# What it does, in order:
#   1. checks that uv and ffmpeg are present (it never installs system packages
#      and never uses sudo; it prints the command for you to run instead)
#   2. installs the small base environment into ./.venv
#   3. runs `meeting-summarizer init`: looks at your GPU memory, RAM and disk,
#      recommends local or cloud, and writes your settings file
#   4. local mode only: after asking, downloads the local model packages
#   5. runs `meeting-summarizer doctor`
# Everything lands in this folder's .venv and your user config folder.
set -euo pipefail

cd "$(dirname "$0")/.."

MODE_ARG=()
case "${1:-}" in
  "") ;;
  local|cloud) MODE_ARG=(--mode "$1") ;;
  *) echo "usage: $0 [local|cloud]" >&2; exit 1 ;;
esac

missing=0
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/" >&2
  missing=1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  case "$(uname -s)" in
    Darwin) hint="brew install ffmpeg" ;;
    *)      hint="sudo apt install ffmpeg   (or your distribution's package manager)" ;;
  esac
  echo "ffmpeg is not installed. Install it with: $hint" >&2
  missing=1
fi
if [ "$(uname -s)" = "Linux" ] && ! command -v pactl >/dev/null 2>&1; then
  echo "pactl is not installed (needed to find your microphone and speakers). Install it with: sudo apt install pulseaudio-utils" >&2
  missing=1
fi
if [ "$(uname -s)" = "Linux" ] && ! command -v cc >/dev/null 2>&1; then
  echo "No C compiler found (one dependency, evdev, is compiled during install). Install it with: sudo apt install build-essential" >&2
  missing=1
fi
[ "$missing" = 0 ] || exit 1

ms() { uv run --no-sync meeting-summarizer "$@"; }
mode_of() { uv run --no-sync python -c "from meeting_summarizer.config import CONFIG; print(CONFIG.mode)"; }

# An environment that already has the local packages must not be shrunk to the
# base set by a plain `uv sync`.
if [ -d .venv ] && uv run --no-sync python -c "import faster_whisper" >/dev/null 2>&1; then
  have_local=1
else
  have_local=0
  echo "Installing the base environment (small)..."
  uv sync
fi

if ms config >/dev/null 2>&1 && [ -f "$(uv run --no-sync python -c "from meeting_summarizer.config import config_file; print(config_file())")" ]; then
  echo "Settings file already exists; keeping it."
else
  ms init "${MODE_ARG[@]}"
fi

if [ "$(mode_of)" = "local" ]; then
  if [ "$have_local" = 1 ]; then
    uv sync --extra local
  else
    free_gb=$(df -Pk . | awk 'NR==2 {printf "%d", $4/1024/1024}')
    echo
    echo "Local mode downloads about 8.5 GB of Python packages into ./.venv now,"
    echo "and the speech and LLM models on first use. Free disk here: ${free_gb} GB."
    if [ "$free_gb" -lt 15 ]; then
      echo "That is less than 15 GB free, so nothing was downloaded. Free up space and run this script again," >&2
      echo "or switch to cloud mode: meeting-summarizer init --mode cloud --force" >&2
      exit 1
    fi
    read -r -p "Download now? [y/N] " answer
    case "$answer" in
      y|Y|yes) uv sync --extra local ;;
      *) echo "Nothing downloaded. Run this script again when ready."; exit 0 ;;
    esac
  fi
fi

echo
ms doctor || true
echo
echo "Start it:           uv run --no-sync meeting-summarizer daemon"
echo "Start at login:     uv run --no-sync meeting-summarizer autostart install"
