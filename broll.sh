#!/usr/bin/env bash
# Brolly: local semantic search over B-roll footage. One-time setup, indexing, and launching the web UI.
# Usage:
#   ./broll.sh setup            Install deps (uv, Python 3.12, ffmpeg, PyTorch) once
#   ./broll.sh index [FOLDER]   Index footage (uses broll.conf if FOLDER is omitted)
#   ./broll.sh start            Launch the web UI and open the browser
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# Load config if present (defines BROLL_FOOTAGE, BROLL_MODEL, BROLL_PORT).
if [ -f "$HERE/broll.conf" ]; then . "$HERE/broll.conf"; fi

MODEL="${BROLL_MODEL:-qwen2b}"
PORT="${BROLL_PORT:-8756}"
UV="$HOME/.local/bin/uv"
if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"; fi

ensure_uv() {
  if [ ! -x "$UV" ]; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV="$HOME/.local/bin/uv"
  fi
}

case "${1:-help}" in
  setup)
    ensure_uv
    echo "Pinning Python 3.12 (PyTorch does not support 3.13+ yet)..."
    "$UV" python install 3.12
    if ! command -v ffmpeg >/dev/null 2>&1; then
      if command -v brew >/dev/null 2>&1; then
        echo "Installing ffmpeg via Homebrew..."
        brew install ffmpeg
      else
        echo "WARNING: ffmpeg is missing and Homebrew is not installed."
        echo "Install Homebrew from https://brew.sh then run: brew install ffmpeg"
      fi
    fi
    echo "Installing dependencies (pulls PyTorch, a few minutes the first time)..."
    "$UV" sync --extra local --extra webui
    echo ""
    echo "Setup complete. Next:"
    echo "  1. Copy broll.conf.example to broll.conf and set BROLL_FOOTAGE to your footage folder."
    echo "  2. ./broll.sh index      (first run downloads the ~4GB model, then indexes)"
    echo "  3. ./broll.sh start"
    ;;
  index)
    ensure_uv
    FOOTAGE="${2:-${BROLL_FOOTAGE:-}}"
    if [ -z "$FOOTAGE" ]; then
      echo "No footage folder set. Either edit broll.conf (BROLL_FOOTAGE) or run:"
      echo "  ./broll.sh index /path/to/your/footage"
      exit 1
    fi
    if [ ! -d "$FOOTAGE" ]; then
      echo "Footage folder not found: $FOOTAGE"
      echo "If it is on an external drive or NAS, make sure it is connected and mounted."
      exit 1
    fi
    echo "Indexing $FOOTAGE with model $MODEL (first run downloads the model)..."
    "$UV" run --extra local --extra webui sentrysearch index "$FOOTAGE" --model "$MODEL"
    echo "Recording clip metadata, on-screen text, and spoken-word transcripts..."
    "$UV" run --extra local --extra webui python -m webui.indexer_extra "$FOOTAGE"
    ;;
  start)
    ensure_uv
    export BROLL_MODEL="$MODEL"
    if [ -n "${BROLL_FOOTAGE:-}" ]; then export BROLL_FOOTAGE; fi
    echo "Starting Brolly at http://localhost:$PORT (Ctrl+C to stop)..."
    ( until curl -sf "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1; do sleep 1; done; open "http://localhost:$PORT" ) &
    exec "$UV" run --extra local --extra webui uvicorn webui.app:app --host 127.0.0.1 --port "$PORT"
    ;;
  *)
    echo "Brolly: semantic search over B-roll footage"
    echo ""
    echo "Usage:"
    echo "  ./broll.sh setup            One-time: install uv, Python 3.12, ffmpeg, and dependencies"
    echo "  ./broll.sh index [FOLDER]   Index footage (uses broll.conf if FOLDER is omitted)"
    echo "  ./broll.sh start            Launch the web UI and open the browser"
    ;;
esac
