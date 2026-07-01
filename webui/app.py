"""FastAPI backend for the B-roll semantic search UI.

Wraps the sentrysearch local (Qwen3-VL) embedder and ChromaDB store behind a
small HTTP API and keeps the model resident, so every search is fast instead of
paying a cold model load each time. Single-user localhost tool, so there is no
authentication by design.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from shutil import which
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from sentrysearch.local_embedder import LocalEmbedder
from sentrysearch.store import SentryStore

from webui import indexer_extra, sidecar


# --- Configuration -------------------------------------------------------

MODEL = os.environ.get("BROLL_MODEL", "qwen2b")
FOOTAGE_ROOT = Path(
    os.environ.get(
        "BROLL_FOOTAGE",
        "/Users/dewa/Documents/github-experiments/broll-search/BRolls",
    )
).resolve()
CACHE_DIR = Path(
    os.environ.get("BROLL_CACHE", str(Path.home() / ".sentrysearch" / "webui_cache"))
)
THUMB_DIR = CACHE_DIR / "thumbs"
PREVIEW_DIR = CACHE_DIR / "previews"
WEB_DIR = Path(__file__).parent / "static"


def _ffmpeg_bin() -> str:
    """Prefer a system ffmpeg, fall back to the bundled imageio-ffmpeg."""
    exe = which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = _ffmpeg_bin()


# --- Application state ----------------------------------------------------


class _State:
    embedder: LocalEmbedder | None = None
    store: SentryStore | None = None
    reindex_lock = threading.Lock()
    # stage cycles through "vectors" (sentrysearch index) then "metadata"
    # (webui.indexer_extra, ffprobe/phash only, no Qwen model).
    reindex_status: dict = {
        "running": False,
        "stage": "idle",
        "done": 0,
        "total": 0,
        "message": "idle",
    }


state = _State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # Durable data dir for the sidecar DB, kept separate from the disposable
    # thumb/preview cache above so clearing the cache never loses it.
    sidecar.data_dir().mkdir(parents=True, exist_ok=True)
    sidecar.init_db()
    state.embedder = LocalEmbedder(MODEL)
    state.store = SentryStore(backend="local", model=MODEL)
    # Warm the model so the first user search is instant, not a cold start.
    try:
        state.embedder.embed_query("warmup")
        print(f"[webui] model {MODEL} loaded and ready")
    except Exception as exc:  # noqa: BLE001
        print(f"[webui] model warmup failed: {exc}")
    yield


app = FastAPI(title="B-roll Search", lifespan=lifespan)


# --- Helpers --------------------------------------------------------------


def _safe_media_path(file: str) -> Path:
    """Resolve *file* and confirm it lives under FOOTAGE_ROOT (path-traversal guard)."""
    p = Path(file).resolve()
    try:
        p.relative_to(FOOTAGE_ROOT)
    except ValueError:
        raise HTTPException(status_code=403, detail="File is outside the footage folder")
    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return p


def _cache_key(*parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# --- Routes ---------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB_DIR / "index.html").read_text()


@app.get("/api/search")
def search(q: str, n: int = 24) -> dict:
    q = (q or "").strip()
    if not q:
        return {"query": q, "results": []}
    embedding = state.embedder.embed_query(q)
    hits = state.store.search(embedding, n_results=n)
    results = []
    for h in hits:
        f = h["source_file"]
        start = float(h["start_time"])
        end = float(h["end_time"])
        mid = start + max(0.0, end - start) / 2
        results.append(
            {
                "file": f,
                "filename": os.path.basename(f),
                "start": start,
                "end": end,
                "duration": round(max(0.0, end - start), 2),
                "score": round(float(h["score"]), 3),
                "thumb": f"/api/thumb?file={quote(f)}&t={mid:.2f}",
                "preview": f"/api/preview?file={quote(f)}",
            }
        )
    return {"query": q, "results": results}


@app.get("/api/thumb")
def thumb(file: str, t: float = 1.0):
    p = _safe_media_path(file)
    out = THUMB_DIR / f"{_cache_key(p, round(t, 2))}.jpg"
    if not out.exists():
        subprocess.run(
            [FFMPEG, "-y", "-ss", str(max(0.0, t)), "-i", str(p),
             "-frames:v", "1", "-vf", "scale=480:-1", str(out)],
            capture_output=True,
        )
    if not out.exists():
        raise HTTPException(status_code=500, detail="Thumbnail generation failed")
    return FileResponse(out, media_type="image/jpeg")


@app.get("/api/preview")
def preview(file: str):
    """Return a cached 480p transcode so 4K clips preview smoothly in-browser."""
    p = _safe_media_path(file)
    out = PREVIEW_DIR / f"{_cache_key(p, 'preview480')}.mp4"
    if not out.exists():
        subprocess.run(
            [FFMPEG, "-y", "-i", str(p),
             "-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "26", "-c:a", "aac", "-movflags", "+faststart", str(out)],
            capture_output=True,
        )
    if not out.exists():
        raise HTTPException(status_code=500, detail="Preview generation failed")
    return FileResponse(out, media_type="video/mp4")


class RevealBody(BaseModel):
    file: str


@app.post("/api/reveal")
def reveal(body: RevealBody) -> dict:
    p = _safe_media_path(body.file)
    subprocess.run(["open", "-R", str(p)])
    return {"ok": True}


@app.get("/api/status")
def status() -> dict:
    stats = state.store.get_stats()
    return {
        "model": MODEL,
        "footage_root": str(FOOTAGE_ROOT),
        "indexed_clips": stats["unique_source_files"],
        "indexed_chunks": stats["total_chunks"],
        "sidecar": sidecar.counts(),
        "reindex": state.reindex_status,
    }


def _run_metadata_stage() -> None:
    """Run the incremental metadata/phash pass and report it in reindex_status.

    A separate stage from the vector index above: it shells out to ffprobe
    and ffmpeg only and never loads the Qwen model, so it is safe to run
    right after the vector index without stacking a second model on the
    resident one.
    """
    state.reindex_status.update(stage="metadata", done=0, total=0, message="metadata")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    indexer_extra.run(FOOTAGE_ROOT, progress_cb=_on_progress)


def _run_reindex() -> None:
    with state.reindex_lock:
        state.reindex_status.update(
            running=True, stage="vectors", done=0, total=0, message="starting"
        )
        try:
            cmd = ["sentrysearch", "index", str(FOOTAGE_ROOT), "--model", MODEL]
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            for line in proc.stdout:
                m = re.search(r"Indexing file (\d+)/(\d+)", line)
                if m:
                    state.reindex_status.update(
                        stage="vectors",
                        done=int(m.group(1)),
                        total=int(m.group(2)),
                        message="indexing",
                    )
            proc.wait()
            if proc.returncode == 0:
                # Metadata/phash pass runs only after the vector index
                # succeeds; there is little point recording metadata for a
                # footage set whose scene index did not finish.
                _run_metadata_stage()
                state.reindex_status.update(message="done")
            else:
                state.reindex_status.update(message="error")
        except Exception as exc:  # noqa: BLE001
            state.reindex_status.update(message=f"error: {exc}")
        finally:
            state.reindex_status["running"] = False


@app.post("/api/reindex")
def reindex() -> dict:
    if state.reindex_status["running"]:
        return {"ok": False, "message": "Re-index already running"}
    threading.Thread(target=_run_reindex, daemon=True).start()
    return {"ok": True}
