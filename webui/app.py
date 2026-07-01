"""FastAPI backend for Brolly, a local semantic search UI for B-roll footage.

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
import tempfile
import threading
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from pathlib import Path
from shutil import which
from typing import Literal
from urllib.parse import quote
from xml.dom import minidom

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from sentrysearch.highlights import SCORING_METHODS, rank_highlights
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
FONTS_DIR = WEB_DIR / "fonts"

# Where /api/export writes: a destination subfolder per export (symlinked
# clips or an FCPXML file), never anywhere else on disk. Read live via
# os.environ.get like FOOTAGE_ROOT rather than cached, so tests can point it
# at a tmp dir at module-reload time the same way they do for FOOTAGE_ROOT.
EXPORT_ROOT = Path(
    os.environ.get("BROLL_EXPORT_DIR", str(Path.home() / "broll-exports"))
).resolve()
DEFAULT_EXPORT_NAME = "export"

# /api/search always over-fetches from the store, since post-processing
# (per-file grouping, and any active folder scope or filter) can only drop
# or collapse candidates, never add them. Without over-fetching, grouping
# several chunk hits from the same clip, or a narrow filter, could return
# fewer than n results even though enough matching clips exist further down
# the candidate list.
OVERFETCH = 5
MAX_CANDIDATES = 200

# Two files cluster as duplicate takes when their dHash Hamming distance is
# at or below this many differing bits (out of 64 for a 16-hex-char dHash).
# Tunable: raise it to group looser near-duplicates, lower it to only merge
# near-identical frames.
DUP_HAMMING_THRESHOLD = 10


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
    # stage cycles through "vectors" (sentrysearch index), then "metadata"
    # (webui.indexer_extra.run, ffprobe/phash only, no Qwen model), then
    # "ocr" (webui.indexer_extra.run_ocr, ffmpeg + on-device Apple Vision,
    # also no Qwen model), then "speech" (webui.indexer_extra.run_speech,
    # ffmpeg + a resident, on-device Whisper model, also no Qwen model).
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


app = FastAPI(title="Brolly", lifespan=lifespan)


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


def _safe_export_name(name: str | None) -> str:
    """Turn a client-supplied export *name* into a single, safe path segment
    directly under EXPORT_ROOT.

    The browser only sends a free-text label; it must never be able to steer
    the server's write target outside EXPORT_ROOT. Path.name (the last
    component of a normalized path) strips any leading directories, so both
    an absolute path ("/etc/passwd") and a traversal attempt ("../etc", or
    a deeper "../../../../etc") collapse to just their final segment ("etc"
    or "passwd"), never escaping upward. But Path.name does NOT normalize a
    bare ".." to "": Path("..").name is exactly "..", the string traversal
    token itself, which would climb one directory above EXPORT_ROOT if used
    as-is. So ".." is checked for explicitly, on top of the empty-or-"."
    fallback below. Any of these unsafe-leftover cases (empty, ".", "..")
    falls back to DEFAULT_EXPORT_NAME, matching "if absent, use a stable
    default" for the same reason: there is nothing safe left to use as a
    folder name.
    """
    candidate = (name or "").strip()
    if not candidate:
        return DEFAULT_EXPORT_NAME
    segment = Path(candidate).name
    if not segment or segment in (".", ".."):
        return DEFAULT_EXPORT_NAME
    return segment


def _unique_export_path(dest_dir: Path, filename: str) -> Path:
    """Return a path for *filename* inside *dest_dir* that does not already
    exist, disambiguating with " (1)", " (2)", ... on collision rather than
    overwriting a previously placed entry (e.g. two selected clips from
    different source folders sharing a basename)."""
    candidate = dest_dir / filename
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    n = 1
    while True:
        candidate = dest_dir / f"{stem} ({n}){suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        n += 1


def _cache_key(*parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _folder_in_scope(clip_folder: str | None, folder: str) -> bool:
    """Return whether *clip_folder* (a sidecar folder value) is under *folder*.

    A clip is in scope when its folder equals *folder* exactly, or is nested
    beneath it. Nesting is checked with a "folder + /" prefix, not a bare
    startswith, so a scope of "shoot-a" does not also match a sibling folder
    named "shoot-ab".
    """
    if clip_folder is None:
        return False
    return clip_folder == folder or clip_folder.startswith(folder + "/")


def _date_in_range(captured_at: str | None, after: str | None, before: str | None) -> bool:
    """Return whether the date portion of *captured_at* falls within
    [*after*, *before*] (both bounds inclusive, either may be None).

    captured_at may be a bare date ("2026-01-05") or a full ISO datetime
    ("2026-01-15T10:00:00"); only the date portion is compared. A missing
    captured_at fails the check, since the caller only reaches here when a
    date filter is active and there is no date to compare against.
    """
    if not captured_at:
        return False
    captured_date = captured_at[:10]
    if after and captured_date < after[:10]:
        return False
    if before and captured_date > before[:10]:
        return False
    return True


def _hit_passes_filters(
    source_file: str,
    *,
    folder: str | None,
    min_dur: float | None,
    max_dur: float | None,
    after: str | None,
    before: str | None,
    min_res: int | None,
) -> bool:
    """Return whether the clip at *source_file* satisfies every active
    folder/duration/date/resolution constraint.

    Looks up sidecar metadata once per hit and reuses it for every active
    filter. A clip with no sidecar row is dropped only when a filter that
    needs metadata is active; with no filters active this function is never
    called (callers skip straight to keeping the hit), so a plain query
    still returns clips the M1 metadata pass has not reached yet.
    """
    meta = sidecar.get_file(source_file)
    if meta is None:
        return False

    if folder and not _folder_in_scope(meta.get("folder"), folder):
        return False

    duration = meta.get("duration")
    if min_dur is not None and (duration is None or duration < min_dur):
        return False
    if max_dur is not None and (duration is None or duration > max_dur):
        return False

    if (after or before) and not _date_in_range(meta.get("captured_at"), after, before):
        return False

    if min_res is not None:
        height = meta.get("height")
        if height is None or height < min_res:
            return False

    return True


def _range_dict(start: float, end: float, score: float) -> dict:
    """Build one {start, end, score} entry for a result's `ranges` list,
    rounded consistently with the top-level start/end/score fields."""
    return {
        "start": start,
        "end": end,
        "score": round(float(score), 3),
    }


def _build_result(file: str, ranges: list[dict]) -> dict:
    """Build one per-file search result from *file* and its already
    best-first-sorted `ranges` list.

    The primary start/end/score/duration/thumb come from ranges[0], the
    best-scoring matched chunk in that file; `ranges` carries every matched
    chunk so the caller can surface secondary matches.
    """
    best = ranges[0]
    start = best["start"]
    end = best["end"]
    mid = start + max(0.0, end - start) / 2
    return {
        "file": file,
        "filename": os.path.basename(file),
        "start": start,
        "end": end,
        "duration": round(max(0.0, end - start), 2),
        "score": best["score"],
        "thumb": f"/api/thumb?file={quote(file)}&t={mid:.2f}",
        "preview": f"/api/preview?file={quote(file)}",
        "ranges": ranges,
    }


def _group_hits_by_file(hits: list[dict]) -> list[dict]:
    """Group already-filtered chunk hits by source_file into one result per
    file, then rank the files by their best score, descending.

    Each file's ranges are sorted best score first; the first range's
    start/end/score become the result's primary start/end/score, matching
    the single-chunk behavior this replaces. Insertion order (first hit seen
    per file) seeds the per-file order before the final sort, so the sort is
    the only thing that determines the returned order.
    """
    by_file: dict[str, list[dict]] = {}
    for h in hits:
        f = h["source_file"]
        by_file.setdefault(f, []).append(
            _range_dict(float(h["start_time"]), float(h["end_time"]), h["score"])
        )

    results = []
    for f, ranges in by_file.items():
        ranges.sort(key=lambda r: r["score"], reverse=True)
        results.append(_build_result(f, ranges))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def _hamming(a_hex: str | None, b_hex: str | None) -> int | None:
    """Return the bit distance between two dHash hex strings, or None if
    either is missing or empty.

    A missing/empty phash means "not groupable": it never returns 0 (which
    would wrongly imply an exact match), so callers must treat None as
    "cannot cluster this pair" rather than "identical".
    """
    if not a_hex or not b_hex:
        return None
    return bin(int(a_hex, 16) ^ int(b_hex, 16)).count("1")


def _take_dict(result: dict) -> dict:
    """Compact form of a per-file result for a duplicate cluster's `takes`
    list: just enough to render and open the clip, without repeating its
    full `ranges` list."""
    return {
        "file": result["file"],
        "filename": result["filename"],
        "score": result["score"],
        "thumb": result["thumb"],
        "preview": result["preview"],
    }


def _cluster_duplicate_takes(results: list[dict]) -> list[dict]:
    """Greedily cluster *results* (already ranked best score first) into
    duplicate-take groups using each file's sidecar phash.

    Two results cluster together when their Hamming distance is at or below
    DUP_HAMMING_THRESHOLD. A missing/empty phash is never groupable, so that
    file always stays its own singleton cluster. Since results are already
    sorted best score first, the first result added to a cluster is its
    highest-scoring member and becomes the representative; the rest go in
    `takes`. This is a simple greedy pass (each result joins the first
    cluster it is close enough to), not exhaustive clustering: good enough
    for the small candidate sets /api/search returns, so it is not worth
    over-engineering into a full clustering algorithm.
    """
    phashes = [sidecar.get_file(r["file"]) for r in results]
    phashes = [m.get("phash") if m else None for m in phashes]

    clusters: list[dict] = []  # each: {"representative": result, "takes": [result, ...]}
    for result, phash in zip(results, phashes):
        placed = False
        if phash:
            for cluster in clusters:
                if cluster["phash"] is None:
                    continue
                distance = _hamming(phash, cluster["phash"])
                if distance is not None and distance <= DUP_HAMMING_THRESHOLD:
                    cluster["takes"].append(result)
                    placed = True
                    break
        if not placed:
            clusters.append({"phash": phash, "representative": result, "takes": []})

    grouped = []
    for cluster in clusters:
        rep = dict(cluster["representative"])
        take_count = 1 + len(cluster["takes"])
        rep["take_count"] = take_count
        if cluster["takes"]:
            rep["takes"] = [_take_dict(t) for t in cluster["takes"]]
        grouped.append(rep)
    return grouped


# --- Routes ---------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (WEB_DIR / "index.html").read_text()


@app.get("/static/fonts/{filename}")
def font_file(filename: str) -> FileResponse:
    """Serve a self-hosted webfont from webui/static/fonts/, so the page's
    @font-face rules work fully offline instead of hitting fonts.gstatic.com.

    Path-guarded the same way _safe_media_path guards footage files:
    *filename* is joined onto FONTS_DIR and the result must resolve to a path
    still under FONTS_DIR, so a traversal attempt ("../app.py") or an
    absolute path can never escape the fonts directory to read an arbitrary
    file elsewhere on disk.
    """
    p = (FONTS_DIR / filename).resolve()
    try:
        p.relative_to(FONTS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="File is outside the fonts folder")
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Font not found")
    return FileResponse(p, media_type="font/woff2")


@app.get("/api/folders")
def folders() -> dict:
    return {"folders": sidecar.list_folders()}


def _grouped_search(
    embedding: list[float],
    *,
    n: int,
    folder: str | None,
    min_dur: float | None,
    max_dur: float | None,
    after: str | None,
    before: str | None,
    min_res: int | None,
    group: bool,
    exclude_file: str | None = None,
) -> list[dict]:
    """Run the shared search-and-grouping pipeline for any query embedding
    (text, reference image, or an existing chunk's own embedding), so text
    search, image search, and find-similar all render identically.

    *exclude_file*, when given, drops every hit from that source file before
    grouping. Find-similar uses this to keep the query clip's own file out
    of its own results, since embedding a chunk and searching for it would
    otherwise always return that same clip as the trivial top hit.
    """
    folder = (folder or "").strip() or None
    filters_active = bool(
        folder or min_dur is not None or max_dur is not None
        or after or before or min_res is not None
    )

    # Always over-fetch: per-file grouping collapses multiple chunk hits from
    # the same clip into one result, and an active filter (or exclude_file)
    # can additionally drop candidates outright. Either way, post-processing
    # can only shrink the n chunk hits down to fewer than n file results,
    # never grow them, so asking the store for just n would under-fill the
    # result set whenever some of the top n chunks share a file or fail a
    # filter.
    n_results = min(n * OVERFETCH, MAX_CANDIDATES)
    hits = state.store.search(embedding, n_results=n_results)

    if exclude_file is not None:
        hits = [h for h in hits if h["source_file"] != exclude_file]

    passing_hits = [
        h for h in hits
        if not filters_active or _hit_passes_filters(
            h["source_file"], folder=folder, min_dur=min_dur, max_dur=max_dur,
            after=after, before=before, min_res=min_res,
        )
    ]
    # Group by file (one result per clip, ranked by that clip's best chunk),
    # then trim to n FILES, not n chunks, so a clip that matched several
    # times still only takes one of the n result slots.
    results = _group_hits_by_file(passing_hits)[:n]
    if group:
        results = _cluster_duplicate_takes(results)
    return results


@app.get("/api/search")
def search(
    q: str,
    n: int = 24,
    folder: str | None = None,
    min_dur: float | None = None,
    max_dur: float | None = None,
    after: str | None = None,
    before: str | None = None,
    min_res: int | None = None,
    group: bool = False,
) -> dict:
    q = (q or "").strip()
    if not q:
        return {"query": q, "results": []}

    embedding = state.embedder.embed_query(q)
    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, group=group,
    )
    return {"query": q, "results": results}


_SUPPORTED_IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".heic", ".tif", ".tiff",
}


def _is_supported_image_upload(content_type: str | None, filename: str | None) -> bool:
    """Return whether an uploaded file looks like a supported image: either
    its content type starts with "image/", or its filename suffix is one of
    the supported extensions. Either signal alone is enough, since browsers
    and API clients are not always consistent about sending a content type."""
    if content_type and content_type.startswith("image/"):
        return True
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in _SUPPORTED_IMAGE_SUFFIXES:
            return True
    return False


@app.post("/api/search_image")
async def search_image(
    file: UploadFile,
    n: int = Form(24),
    folder: str | None = Form(None),
    min_dur: float | None = Form(None),
    max_dur: float | None = Form(None),
    after: str | None = Form(None),
    before: str | None = Form(None),
    min_res: int | None = Form(None),
    group: bool = Form(False),
) -> dict:
    """Search by a reference image: embed the upload locally into the same
    vector space as text search, then run the shared grouped-search pipeline.

    The upload is written to a temp file only so embed_image (which needs a
    filesystem path) can read it; the temp file is always removed afterward
    and the image bytes are never sent anywhere off-device.
    """
    if not _is_supported_image_upload(file.content_type, file.filename):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Use jpg, jpeg, png, webp, gif, bmp, heic, tif, or tiff.",
        )

    suffix = Path(file.filename).suffix if file.filename else ""
    fd, temp_path_str = tempfile.mkstemp(suffix=suffix)
    temp_path = Path(temp_path_str)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(await file.read())
        embedding = state.embedder.embed_image(str(temp_path))
    finally:
        temp_path.unlink(missing_ok=True)

    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, group=group,
    )
    return {"query": file.filename or "image", "results": results}


@app.get("/api/similar")
def similar(
    file: str,
    start: float,
    n: int = 24,
    folder: str | None = None,
    min_dur: float | None = None,
    max_dur: float | None = None,
    after: str | None = None,
    before: str | None = None,
    min_res: int | None = None,
    group: bool = False,
) -> dict:
    """Find clips visually similar to an existing result's matched chunk.

    The query clip's own file is excluded from the results (see
    _grouped_search's exclude_file), since it would otherwise always be the
    trivial top hit.
    """
    p = _safe_media_path(file)
    embedding = state.store.get_chunk_embedding(str(p), start)
    if embedding is None:
        raise HTTPException(status_code=404, detail="No indexed chunk at that file and start time")

    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, group=group,
        exclude_file=str(p),
    )
    return {"query": f"similar to {os.path.basename(file)}", "results": results}


def _highlight_result(h: dict) -> dict:
    """Map one rank_highlights() dict (source_file/start_time/end_time/
    similarity_score) onto the same per-file card shape /api/search
    returns, via _build_result, so highlights render in the existing grid
    with no special-casing on the frontend."""
    ranges = [_range_dict(float(h["start_time"]), float(h["end_time"]), h["similarity_score"])]
    return _build_result(h["source_file"], ranges)


def _in_scope_source_files(folder: str) -> set[str]:
    """Return the subset of state.store's indexed source files whose
    sidecar folder is in scope for *folder*.

    A source file the store knows about but with no sidecar row (not yet
    reached by the M1 metadata pass) is skipped, since there is no folder to
    check it against.
    """
    all_files = state.store.get_stats()["source_files"]
    in_scope = set()
    for sf in all_files:
        meta = sidecar.get_file(sf)
        if meta is not None and _folder_in_scope(meta.get("folder"), folder):
            in_scope.add(sf)
    return in_scope


@app.get("/api/highlights")
def highlights(n: int = 24, folder: str | None = None, method: str = "knn") -> dict:
    """Surface the most visually distinctive clips without a text query,
    optionally scoped to a folder. Query-less counterpart to /api/search:
    same result-card shape, but no `query` field in the response.
    """
    if method not in SCORING_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"method must be one of {SCORING_METHODS}",
        )

    folder = (folder or "").strip() or None
    source_files = _in_scope_source_files(folder) if folder else None

    raw_results = rank_highlights(state.store, count=n, method=method, source_files=source_files)
    results = [_highlight_result(h) for h in raw_results]
    return {"results": results}


_TEXT_SEARCH_SOURCES = ("ocr", "speech")

# search_segments() returns FTS/LIKE rows, not vector-search hits, so there is
# no similarity score to carry over. Every matched segment gets this fixed
# stand-in score instead, just to keep the `score` field present for card-
# shape compatibility with /api/search's results; it plays no role in
# ordering ranges (see _group_segments_by_file, which sorts by start time).
_TEXT_MATCH_SCORE = 1.0


def _matched_dict(segment: dict) -> dict:
    """Build one {start, source, text} entry for a text result's `matched`
    list from a sidecar segment row."""
    return {
        "start": float(segment["start"]),
        "source": segment["source"],
        "text": segment["text"],
    }


def _group_segments_by_file(segments: list[dict]) -> list[dict]:
    """Group already-filtered segment rows by file into one text-search
    result per clip.

    search_segments() returns rows in FTS5/LIKE match order, not chronological
    order, so each file's segments are explicitly re-sorted by start time
    ascending here. That makes the earliest match in the clip the primary
    start/end _build_result seeks the preview to (ranges[0]) and the first
    entry in `matched`, so "open this result" always jumps to the moment
    closest to the clip's head rather than an indexing-order artifact.
    Results are then ranked by match count descending, then filename,
    matching /api/search_text's documented ranking; trimming to n is the
    caller's job, same division of responsibility as
    _group_hits_by_file/_grouped_search.
    """
    by_file: dict[str, list[dict]] = {}
    for seg in segments:
        by_file.setdefault(seg["file"], []).append(seg)

    results = []
    for file, file_segments in by_file.items():
        file_segments = sorted(file_segments, key=lambda s: float(s["start"]))
        ranges = [
            _range_dict(float(s["start"]), float(s["end"]), _TEXT_MATCH_SCORE)
            for s in file_segments
        ]
        result = _build_result(file, ranges)
        result["matched"] = [_matched_dict(s) for s in file_segments]
        result["source"] = file_segments[0]["source"]
        results.append(result)

    results.sort(key=lambda r: (-len(r["matched"]), r["filename"]))
    return results


@app.get("/api/search_text")
def search_text(
    q: str,
    source: str | None = None,
    n: int = 24,
    folder: str | None = None,
    min_dur: float | None = None,
    max_dur: float | None = None,
    after: str | None = None,
    before: str | None = None,
    min_res: int | None = None,
) -> dict:
    """Lexical search over indexed OCR and transcript segments.

    Separate pipeline from /api/search: segments come from the sidecar's FTS
    table, not the vector store, so grouping is per-file over segment rows
    (_group_segments_by_file) rather than _group_hits_by_file. Card shape and
    folder/duration/date/resolution filtering are still shared with the rest
    of search via _build_result and _hit_passes_filters.
    """
    if source is not None and source not in _TEXT_SEARCH_SOURCES:
        raise HTTPException(
            status_code=422,
            detail=f"source must be one of {_TEXT_SEARCH_SOURCES}",
        )

    q = (q or "").strip()
    if not q:
        return {"query": q, "results": []}

    folder = (folder or "").strip() or None
    filters_active = bool(
        folder or min_dur is not None or max_dur is not None
        or after or before or min_res is not None
    )

    segments = sidecar.search_segments(q, source=source)
    passing_segments = [
        s for s in segments
        if not filters_active or _hit_passes_filters(
            s["file"], folder=folder, min_dur=min_dur, max_dur=max_dur,
            after=after, before=before, min_res=min_res,
        )
    ]

    results = _group_segments_by_file(passing_segments)[:n]
    return {"query": q, "source": source, "results": results}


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


def _safe_reveal_path(file: str) -> Path:
    """Resolve *file* and confirm it lives under FOOTAGE_ROOT or EXPORT_ROOT.

    Reveal-in-Finder is meaningful for two distinct trees: a source clip
    under FOOTAGE_ROOT (the original behavior, still handled the same way as
    _safe_media_path) and an export destination under EXPORT_ROOT (the
    folder or FCPXML file /api/export just wrote, so the export tray's
    reveal action has somewhere valid to point). Neither guard is loosened:
    a path outside both roots is still rejected exactly like before.
    """
    p = Path(file).resolve()
    for root in (FOOTAGE_ROOT, EXPORT_ROOT):
        try:
            p.relative_to(root)
            break
        except ValueError:
            continue
    else:
        raise HTTPException(status_code=403, detail="File is outside the footage or export folder")
    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return p


@app.post("/api/reveal")
def reveal(body: RevealBody) -> dict:
    p = _safe_reveal_path(body.file)
    subprocess.run(["open", "-R", str(p)])
    return {"ok": True}


# --- Collections and favorites ---------------------------------------------
#
# Local, durable user data (saved collections and one-click favorites), all
# backed by webui.sidecar's CRUD helpers. Every client-supplied `file` goes
# through _safe_media_path before it reaches the sidecar, same guard as every
# other endpoint that touches a client path. Member/favorite cards reuse
# _build_result so they render in the existing grid with the same preview,
# reveal, and copy actions as search results; no separate frontend rendering
# path is needed.


def _member_result(member: dict) -> dict:
    """Map one sidecar collection_members row ({file, timecode, added_at})
    onto the standard search-result card shape via _build_result, so a
    collection's members render exactly like search hits.

    A member's stored timecode becomes the card's primary start (so the
    preview seeks there on open); a missing timecode defaults to 0.0, the
    start of the clip. Collection members have no matched-chunk end or
    score (they are not a search hit), so a zero-width range and a fixed
    score of 1.0 stand in, matching /api/search_text's _TEXT_MATCH_SCORE
    convention for the same "not a similarity score" situation.
    """
    start = member["timecode"] if member["timecode"] is not None else 0.0
    ranges = [_range_dict(start, start, 1.0)]
    return _build_result(member["file"], ranges)


class CollectionCreateBody(BaseModel):
    name: str


class CollectionMemberBody(BaseModel):
    file: str
    timecode: float | None = None


class CollectionMemberRemoveBody(BaseModel):
    file: str


class FavoriteBody(BaseModel):
    file: str


@app.get("/api/collections")
def list_collections() -> dict:
    return {"collections": sidecar.list_collections()}


@app.post("/api/collections")
def create_collection(body: CollectionCreateBody) -> dict:
    collection_id = sidecar.create_collection(body.name)
    collection = next(
        (c for c in sidecar.list_collections() if c["id"] == collection_id), None
    )
    return {"collection": collection}


@app.delete("/api/collections/{collection_id}")
def delete_collection(collection_id: int) -> dict:
    sidecar.delete_collection(collection_id)
    return {"ok": True}


@app.get("/api/collections/{collection_id}")
def get_collection(collection_id: int) -> dict:
    collections = {c["id"]: c for c in sidecar.list_collections()}
    collection = collections.get(collection_id)
    if collection is None:
        raise HTTPException(status_code=404, detail="Collection not found")
    members = sidecar.get_collection_members(collection_id)
    results = [_member_result(m) for m in members]
    return {"collection": collection, "results": results}


@app.post("/api/collections/{collection_id}/members")
def add_collection_member(collection_id: int, body: CollectionMemberBody) -> dict:
    _safe_media_path(body.file)
    sidecar.add_to_collection(collection_id, body.file, timecode=body.timecode)
    return {"ok": True}


@app.delete("/api/collections/{collection_id}/members")
def remove_collection_member(collection_id: int, body: CollectionMemberRemoveBody) -> dict:
    _safe_media_path(body.file)
    sidecar.remove_from_collection(collection_id, body.file)
    return {"ok": True}


@app.get("/api/favorites")
def list_favorites() -> dict:
    favorites = sidecar.list_favorites()
    # Favorites have no stored timecode (unlike a collection member), so
    # reuse _member_result with timecode always None: it already defaults a
    # missing timecode to the clip's start, exactly what a favorited-but-
    # unseeked card should show.
    results = [_member_result({"file": f["file"], "timecode": None}) for f in favorites]
    return {"results": results}


@app.post("/api/favorites")
def add_favorite(body: FavoriteBody) -> dict:
    _safe_media_path(body.file)
    sidecar.add_favorite(body.file)
    return {"ok": True}


@app.delete("/api/favorites")
def remove_favorite(body: FavoriteBody) -> dict:
    _safe_media_path(body.file)
    sidecar.remove_favorite(body.file)
    return {"ok": True}


# --- Export to editor -------------------------------------------------------
#
# Hands a selection of clips to a video editor: as a folder of symlinks (the
# reliable path, gathering the real source files without copying gigabytes of
# 4K video) or as a best-effort FCPXML import list carrying each clip's
# in-point. Both write only under EXPORT_ROOT, guarded the same way every
# other write/read boundary in this file is: a client-supplied name is
# sanitized (_safe_export_name) before it becomes part of a filesystem path,
# and every client-supplied `file` still goes through _safe_media_path, same
# as any other endpoint that touches a client path.


class ExportItem(BaseModel):
    file: str
    start: float | None = None


class ExportBody(BaseModel):
    items: list[ExportItem]
    mode: Literal["folder", "fcpxml"]
    name: str | None = None


def _fcpxml_time(seconds: float, fps: int = 30) -> str:
    """Format *seconds* as an FCPXML rational time value ("N/Ds"), the time
    representation both DaVinci Resolve and Premiere expect on import.

    A whole-frame count at *fps* keeps the fraction simple and avoids
    accumulating rounding error across many clips; 30fps is a reasonable
    fixed assumption here since the actual per-clip frame rate is not
    plumbed through from ffprobe into the export payload (see design.md's
    open question on frame-accurate timecode).
    """
    frames = round(max(0.0, seconds) * fps)
    return f"{frames}/{fps}s"


def _build_fcpxml(items: list[ExportItem]) -> str:
    """Build a minimal, valid FCPXML 1.10 document referencing each item's
    file (as a file:// asset) and its start as the clip's in-point on the
    timeline.

    Kept deliberately minimal: one asset plus one asset-clip per item, laid
    out back-to-back on a single sequence. This is the best-effort import
    list (see design.md Decision 8); FCPXML fidelity varies across NLE
    versions and this has not been validated against a real DaVinci Resolve
    or Premiere import, only confirmed to be well-formed, parseable XML.
    """
    fcpxml = ET.Element("fcpxml", version="1.10")
    resources = ET.SubElement(fcpxml, "resources")

    fmt_id = "r0"
    ET.SubElement(
        resources, "format", id=fmt_id, name="FFVideoFormat1080p30",
        frameDuration="1/30s", width="1920", height="1080",
    )

    project = ET.SubElement(fcpxml, "project", name=DEFAULT_EXPORT_NAME)
    sequence = ET.SubElement(project, "sequence", format=fmt_id)
    spine = ET.SubElement(sequence, "spine")

    offset_seconds = 0.0
    for i, item in enumerate(items):
        p = Path(item.file)
        asset_id = f"asset{i}"
        asset = ET.SubElement(
            resources, "asset", id=asset_id, name=p.name, src=p.resolve().as_uri(),
        )
        ET.SubElement(asset, "media-rep", kind="original-media", src=p.resolve().as_uri())

        # A duration is required by the format even though export does not
        # know the clip's true out-point; a fixed 10s placeholder keeps every
        # clip visible and non-zero-length on the timeline without needing
        # ffprobe here, matching the "keep the structure minimal" guidance in
        # the brief. The editor's own media probe corrects this once the
        # asset is relinked, since export only hands off references, not
        # trims (see design.md's "Non-Goals").
        clip_duration = 10.0
        start = item.start if item.start is not None else 0.0
        ET.SubElement(
            spine, "asset-clip",
            ref=asset_id, name=p.name,
            offset=_fcpxml_time(offset_seconds),
            start=_fcpxml_time(start),
            duration=_fcpxml_time(clip_duration),
        )
        offset_seconds += clip_duration

    rough = ET.tostring(fcpxml, encoding="unicode")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ")
    doctype = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n'
    # minidom's toprettyxml already emits its own XML declaration; drop it
    # and use the FCPXML-conventional declaration plus DOCTYPE instead.
    body = pretty.split("?>\n", 1)[1] if pretty.startswith("<?xml") else pretty
    return doctype + body


@app.post("/api/export")
def export(body: ExportBody) -> dict:
    if not body.items:
        raise HTTPException(
            status_code=400, detail="Select clips first, then export."
        )

    # Validate every item before writing anything: a mixed selection (one
    # valid clip, one outside FOOTAGE_ROOT or missing) must fail the whole
    # request rather than leave a partially populated export folder behind.
    safe_paths = [_safe_media_path(item.file) for item in body.items]

    dest_name = _safe_export_name(body.name)
    dest_dir = (EXPORT_ROOT / dest_name).resolve()
    try:
        dest_dir.relative_to(EXPORT_ROOT)  # defense in depth alongside _safe_export_name
    except ValueError:
        # resolve() follows symlinks, so an export name that is (or contains)
        # a symlink out of the export root would land dest_dir outside it.
        # Reject it as a bad request rather than let the ValueError surface
        # as an unhandled 500, matching how _safe_media_path handles the same
        # relative_to guard for footage paths.
        raise HTTPException(status_code=400, detail="Invalid export name")
    dest_dir.mkdir(parents=True, exist_ok=True)

    if body.mode == "folder":
        for p in safe_paths:
            link_path = _unique_export_path(dest_dir, p.name)
            # A symlink, not a copy: avoids duplicating gigabytes of 4K
            # source video on every export. macOS Finder, DaVinci, and
            # Premiere all follow symlinks transparently when importing.
            link_path.symlink_to(p)
        return {"ok": True, "mode": "folder", "path": str(dest_dir), "count": len(safe_paths)}

    # mode == "fcpxml"
    fcpxml_text = _build_fcpxml(body.items)
    out_path = _unique_export_path(dest_dir, f"{dest_name}.fcpxml")
    out_path.write_text(fcpxml_text)
    return {"ok": True, "mode": "fcpxml", "path": str(out_path), "count": len(body.items)}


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


def _run_ocr_stage() -> None:
    """Run the incremental OCR pass and report it in reindex_status.

    Runs after the metadata stage: on-screen text search wants a clip's
    duration/folder recorded first, though the OCR pass itself only needs
    ffmpeg (frame sampling) and the on-device Apple Vision recognizer, so
    like the metadata stage it never loads the Qwen model either.
    """
    state.reindex_status.update(stage="ocr", done=0, total=0, message="ocr")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    indexer_extra.run_ocr(FOOTAGE_ROOT, progress_cb=_on_progress)


def _run_speech_stage() -> None:
    """Run the incremental transcript pass and report it in reindex_status.

    Runs after the OCR stage (final stage in the reindex sequence): spoken-
    word search wants a clip's duration/folder recorded first, though the
    transcript pass itself only needs ffmpeg (audio extraction) and a
    resident, on-device Whisper model, so like the metadata and OCR stages
    it never loads the Qwen model either.
    """
    state.reindex_status.update(stage="speech", done=0, total=0, message="speech")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    indexer_extra.run_speech(FOOTAGE_ROOT, progress_cb=_on_progress)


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
                # Metadata/phash, OCR, and transcript passes run only after
                # the vector index succeeds; there is little point recording
                # metadata, on-screen text, or speech for a footage set
                # whose scene index did not finish. Order matters: metadata
                # before ocr before speech, so each later pass's clip
                # already has its files row instead of needing to insert one
                # of its own.
                _run_metadata_stage()
                _run_ocr_stage()
                _run_speech_stage()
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
