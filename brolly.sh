#!/usr/bin/env bash
# Brolly: local semantic search over B-roll footage. One-time setup, indexing, and launching the web UI.
# Usage:
#   ./brolly.sh setup            Install deps (uv, Python 3.12, ffmpeg, PyTorch) once
#   ./brolly.sh index [FOLDER]   Index footage (uses brolly.conf if FOLDER is omitted)
#   ./brolly.sh start            Launch the web UI and open the browser
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# Load config if present (defines BROLL_FOOTAGE, BROLL_MODEL, BROLL_PORT).
CONF="${BROLL_CONF:-$HERE/brolly.conf}"
if [ -f "$CONF" ]; then . "$CONF"; fi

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

# Point the model caches at wherever brolly.conf put them (e.g. an external
# drive), so the large scene models (HF_HOME) and the face pack
# (INSIGHTFACE_HOME) stay off the internal disk. Exported so the `sentrysearch`
# indexer and the web app's subprocesses inherit them. No-op when brolly.conf
# leaves them unset, in which case models default to ~/.cache and ~/.insightface.
export_model_cache() {
  if [ -n "${HF_HOME:-}" ]; then
    export HF_HOME
    if [ ! -d "$HF_HOME" ]; then
      echo "WARNING: HF_HOME is set to $HF_HOME but that folder is not there."
      echo "If your models live on an external drive, connect it before indexing."
    fi
  fi
  if [ -n "${INSIGHTFACE_HOME:-}" ]; then export INSIGHTFACE_HOME; fi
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
    echo "  1. Copy brolly.conf.example to brolly.conf and set BROLL_FOOTAGE to your footage folder."
    echo "  2. ./brolly.sh index      (first run downloads the models: ~4GB scene, ~330MB face)"
    echo "  3. ./brolly.sh start"
    ;;
  index)
    ensure_uv
    export_model_cache
    FOOTAGE="${2:-${BROLL_FOOTAGE:-}}"
    if [ -z "$FOOTAGE" ]; then
      echo "No footage folder set. Either edit brolly.conf (BROLL_FOOTAGE) or run:"
      echo "  ./brolly.sh index /path/to/your/footage"
      exit 1
    fi
    if [ ! -d "$FOOTAGE" ]; then
      echo "Footage folder not found: $FOOTAGE"
      echo "If it is on an external drive or NAS, make sure it is connected and mounted."
      exit 1
    fi
    echo "Indexing $FOOTAGE with model $MODEL (first run downloads the model)..."
    # --identity sidecar: chunks are keyed by the asset id the web UI's SQLite
    # sidecar issues for each clip's bytes (not by path), so a clip that is
    # later renamed or moved keeps its vectors and never re-embeds.
    "$UV" run --extra local --extra webui sentrysearch index "$FOOTAGE" --model "$MODEL" --identity sidecar
    echo "Recording clip metadata, on-screen text, transcripts, and faces..."
    "$UV" run --extra local --extra webui python -m webui.indexer_extra "$FOOTAGE"
    ;;
  start|serve)
    ensure_uv
    export_model_cache
    export BROLL_MODEL="$MODEL"
    if [ -n "${BROLL_FOOTAGE:-}" ]; then export BROLL_FOOTAGE; fi
    echo "Starting Brolly at http://localhost:$PORT (Ctrl+C to stop)..."
    if [ "$1" = "start" ]; then
      ( until curl -sf "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1; do sleep 1; done; open "http://localhost:$PORT" ) &
    fi
    # `python -m uvicorn` (not the bare `uvicorn` script): uv guarantees
    # `python` is this project's venv interpreter, so a venv that is missing
    # uvicorn fails loudly instead of silently falling back to a system
    # uvicorn on PATH running the wrong Python (which then has no fastapi).
    exec "$UV" run --extra local --extra webui python -m uvicorn webui.app:app --host 127.0.0.1 --port "$PORT"
    ;;
  *)
    echo "Brolly: semantic search over B-roll footage"
    echo ""
    echo "Usage:"
    echo "  ./brolly.sh setup            One-time: install uv, Python 3.12, ffmpeg, and dependencies"
    echo "  ./brolly.sh index [FOLDER]   Index footage (uses brolly.conf if FOLDER is omitted)"
    echo "  ./brolly.sh start            Launch the web UI and open the browser"
    echo "  ./brolly.sh serve            Run the local engine without opening a browser"
    ;;
esac
