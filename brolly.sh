#!/usr/bin/env bash
# Brolly: local semantic search over B-roll footage. One-time setup, indexing, and launching the web UI.
# Usage:
#   ./brolly.sh setup            Install deps (uv, Python 3.12, ffmpeg, PyTorch) once
#   ./brolly.sh index [FOLDER]   Index footage (uses brolly.conf if FOLDER is omitted)
#                                Add --ocr / --speech to also run those optional
#                                passes for this run (both default to off)
#                                Add --photos or --video to index only stills
#                                or only clips; default auto-detects
#   ./brolly.sh start            Launch the web UI and open the browser
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# Load config if present (defines BROLL_FOOTAGE, BROLL_MODEL, BROLL_PORT).
if [ -f "$HERE/brolly.conf" ]; then . "$HERE/brolly.conf"; fi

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

# Durable index root (SQLite sidecar + Chroma under db/). When BROLL_DATA is
# set in brolly.conf (e.g. on the footage SSD so a friend can reuse the index),
# export it for both `index` and `start`. Optional BROLL_DB overrides only the
# chroma path; normally leave it unset so vectors live at $BROLL_DATA/db.
export_index_location() {
  if [ -n "${BROLL_DATA:-}" ]; then
    export BROLL_DATA
    if [ ! -d "$BROLL_DATA" ]; then
      mkdir -p "$BROLL_DATA" 2>/dev/null || {
        echo "WARNING: BROLL_DATA is set to $BROLL_DATA but that folder is not there."
        echo "Create it, or pick an Index location in Settings, before indexing."
      }
    fi
  fi
  if [ -n "${BROLL_DB:-}" ]; then export BROLL_DB; fi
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
    export_index_location
    # The folder and the optional-pass flags can come in any order, so scan
    # rather than assuming $2 is the folder. Flags are passed straight through
    # to indexer_extra, which owns the stored-preference fallback.
    shift
    FOOTAGE=""
    PASS_FLAGS=()
    MEDIA_KIND="auto"
    for arg in "$@"; do
      case "$arg" in
        --ocr|--no-ocr|--speech|--no-speech)
          PASS_FLAGS+=("$arg")
          ;;
        --photos)
          MEDIA_KIND="photos"
          ;;
        --video|--videos)
          MEDIA_KIND="videos"
          ;;
        -*)
          echo "Unknown option: $arg"
          echo "Usage: ./brolly.sh index [FOLDER] [--photos|--video] [--ocr|--no-ocr] [--speech|--no-speech]"
          exit 1
          ;;
        *)
          if [ -n "$FOOTAGE" ]; then
            echo "Unexpected extra argument: $arg"
            exit 1
          fi
          FOOTAGE="$arg"
          ;;
      esac
    done
    FOOTAGE="${FOOTAGE:-${BROLL_FOOTAGE:-}}"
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
    if [ "$MEDIA_KIND" = "auto" ]; then
      MEDIA_KIND="$("$UV" run --extra local --extra webui python -c "import sys; from webui.media import describe_folder; print(describe_folder(sys.argv[1]))" "$FOOTAGE")"
    fi
    echo "Indexing $FOOTAGE with model $MODEL (kind=$MEDIA_KIND; first run downloads the model)..."
    # Video indexer loads Qwen before noticing an empty folder, so skip it
    # entirely for a photo-only tree.
    if [ "$MEDIA_KIND" = "videos" ] || [ "$MEDIA_KIND" = "both" ]; then
      "$UV" run --extra local --extra webui sentrysearch index "$FOOTAGE" --model "$MODEL"
      echo "Recording clip details and faces..."
      # ${ARR[@]+"${ARR[@]}"} so an empty array is not an unbound-variable error
      # under `set -u` on the bash 3.2 that ships with macOS.
      "$UV" run --extra local --extra webui python -m webui.indexer_extra "$FOOTAGE" ${PASS_FLAGS[@]+"${PASS_FLAGS[@]}"}
    fi
    if [ "$MEDIA_KIND" = "photos" ] || [ "$MEDIA_KIND" = "both" ]; then
      echo "Indexing stills (jpg/jpeg/png) into the photo collection..."
      PYTHONUNBUFFERED=1 "$UV" run --extra local --extra webui python -m webui.indexer_photos "$FOOTAGE" --vectors --model "$MODEL"
      echo "Recording photo details and faces..."
      PYTHONUNBUFFERED=1 "$UV" run --extra local --extra webui python -m webui.indexer_photos "$FOOTAGE" ${PASS_FLAGS[@]+"${PASS_FLAGS[@]}"}
    fi
    if [ "$MEDIA_KIND" = "none" ]; then
      echo "No supported video (.mp4/.mov) or photo (.jpg/.jpeg/.png) files found in $FOOTAGE"
      exit 1
    fi
    ;;
  start)
    ensure_uv
    export_model_cache
    export_index_location
    export BROLL_MODEL="$MODEL"
    if [ -n "${BROLL_FOOTAGE:-}" ]; then export BROLL_FOOTAGE; fi
    echo "Starting Brolly at http://localhost:$PORT (Ctrl+C to stop)..."
    ( until curl -sf "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1; do sleep 1; done; open "http://localhost:$PORT" ) &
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
    echo "                               --photos / --video limit the walk to stills or clips"
    echo "                               --ocr / --speech also run those optional passes"
    echo "                               for this run; both are off by default (speech is a"
    echo "                               no-op for photos)"
    echo "  ./brolly.sh start            Launch the web UI and open the browser"
    ;;
esac
