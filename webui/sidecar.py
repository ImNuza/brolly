"""SQLite sidecar: structured and lexical storage next to the ChromaDB vector store.

ChromaDB holds scene-chunk vectors. Everything else structured or literal
(clip metadata, OCR and transcript text, face detections, the enrolled
person library, collections, favorites) lives here in one small SQLite
database, kept in a durable data dir separate from the disposable thumb
and preview cache (see app.py's CACHE_DIR). Wiping the media
cache to reclaim disk must never touch this database.

Single-user localhost tool, so connections are simple: open one per call
rather than share a connection across threads. That keeps FastAPI's
threadpool and the indexer (a separate process or thread) both safe without
needing check_same_thread=False plus a lock.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_FILENAME = "broll.sqlite3"


def data_dir() -> Path:
    """Return the durable index root, honoring BROLL_DATA if set.

    This folder holds the SQLite sidecar (metadata, faces, OCR/speech marks,
    collections) and, for portable installs, the Chroma scene vectors under
    ``db/``. Read live (not cached at import time) so tests can point this at
    a tmp dir via monkeypatch without needing to reload the module, and so a
    long-running process picks up an env change made before init_db().
    """
    return Path(
        os.environ.get("BROLL_DATA", str(Path.home() / ".sentrysearch" / "broll_data"))
    )


def vector_db_dir() -> Path:
    """Return the Chroma persist directory for the active index root.

    Delegates to ``sentrysearch.store.default_db_path`` so CLI indexing and
    the web UI always agree (including legacy ``~/.sentrysearch/db``).
    """
    from sentrysearch.store import default_db_path

    return default_db_path()


def _db_path() -> Path:
    return data_dir() / DB_FILENAME


def connect() -> sqlite3.Connection:
    """Open a new connection to the sidecar database.

    Callers are responsible for closing (or use as a context manager). Row
    access is by column name via sqlite3.Row so callers do not depend on
    column order.
    """
    con = sqlite3.connect(str(_db_path()))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


# --- Schema ---------------------------------------------------------------

_SCHEMA_FILES = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    folder TEXT,
    duration REAL,
    captured_at TEXT,
    captured_approx INTEGER,
    width INTEGER,
    height INTEGER,
    phash TEXT,
    indexed_at TEXT,
    fingerprint TEXT,
    media_type TEXT DEFAULT 'video'
)
"""

# The content fingerprint (webui.fingerprint) is a nullable sibling of phash:
# a move-stable identity for a clip's bytes, used by the heal flow to tell a
# renamed/moved clip apart from a brand new one. Indexed because heal groups
# rows by fingerprint (fingerprint_map) to find a moved file's old row; the
# index keeps that grouping cheap as the library grows.
_SCHEMA_FILES_FINGERPRINT_INDEX = """
CREATE INDEX IF NOT EXISTS idx_files_fingerprint ON files(fingerprint)
"""

# FTS5 covers OCR and transcript text, since both are literal lookups
# ("a booth name", "a phrase someone said") that benefit from full-text
# search more than from semantic vector matching. Falls back to a plain
# table plus a LIKE query if the sqlite3 build lacks the FTS5 extension.
_SCHEMA_SEGMENTS_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS segments USING fts5(
    file, start, "end", source, text
)
"""

_SCHEMA_SEGMENTS_FALLBACK = """
CREATE TABLE IF NOT EXISTS segments (
    file TEXT,
    start REAL,
    "end" REAL,
    source TEXT,
    text TEXT
)
"""

_SCHEMA_COLLECTIONS = """
CREATE TABLE IF NOT EXISTS collections (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    created_at TEXT
)
"""

_SCHEMA_COLLECTION_MEMBERS = """
CREATE TABLE IF NOT EXISTS collection_members (
    collection_id INTEGER,
    file TEXT,
    timecode REAL,
    added_at TEXT
)
"""

_SCHEMA_FAVORITES = """
CREATE TABLE IF NOT EXISTS favorites (
    file TEXT PRIMARY KEY,
    added_at TEXT
)
"""

# One row per face detection made by the faces pass: where (file, t, bbox) and
# who-shaped (a 512-float32 ArcFace embedding as an opaque BLOB, L2-normalized
# by the writer so search can treat cosine similarity as a dot product). The
# bbox is stored as fractions of the frame (resolution-independent). A plain
# table, not FTS5: nothing here is lexical, and at this library's scale search
# loads every row and brute-forces cosine in numpy.
_SCHEMA_FACES = """
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    file TEXT,
    t REAL,
    x REAL,
    y REAL,
    w REAL,
    h REAL,
    det_score REAL,
    embedding BLOB
)
"""

_SCHEMA_FACES_FILE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_faces_file ON faces(file)
"""

# The enrolled person library. persons.embedding is the L2-normalized mean of
# the per-photo embeddings in person_photos (kept so the mean can be recomputed
# exactly when photos are added later); persons.crop is one small JPEG face
# crop for the UI. persons.folder is the visibility scope: NULL means global,
# a folder value means the person is listed only while that folder is active
# (scope never affects matching, only listing). Only embeddings and that crop
# persist; original enrollment photo bytes are never stored.
_SCHEMA_PERSONS = """
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    created_at TEXT,
    embedding BLOB,
    crop BLOB,
    folder TEXT
)
"""

_SCHEMA_PERSON_PHOTOS = """
CREATE TABLE IF NOT EXISTS person_photos (
    id INTEGER PRIMARY KEY,
    person_id INTEGER,
    embedding BLOB,
    added_at TEXT
)
"""

# Videos discovered during indexing but skipped because they exceed the
# user's configured length limit. Kept separate from files (which is only
# ever populated for clips that were actually indexed) so the UI can tell
# the user what was left out and offer to index it anyway.
_SCHEMA_SKIPPED_FILES = """
CREATE TABLE IF NOT EXISTS skipped_files (
    path TEXT PRIMARY KEY,
    folder TEXT,
    duration REAL,
    updated_at TEXT
)
"""

# Paths the user explicitly opted to index despite exceeding the length
# limit ("index anyway"). Checked by the indexer alongside the length limit
# so a force-indexed file is no longer skipped on future runs.
_SCHEMA_FORCE_INDEX = """
CREATE TABLE IF NOT EXISTS force_index (
    path TEXT PRIMARY KEY,
    added_at TEXT
)
"""


_PER_PASS_TRACKING_COLUMNS = ("ocr_done", "speech_done", "faces_done")


def _migrate_per_pass_tracking_columns(con: sqlite3.Connection) -> None:
    """Add any missing per-pass tracking columns (_PER_PASS_TRACKING_COLUMNS:
    ocr_done, speech_done, faces_done) to an older files table, without
    touching existing rows.

    SQLite has no ADD COLUMN IF NOT EXISTS, so this checks PRAGMA
    table_info(files) first and only runs ALTER TABLE for a column that is
    actually missing. Every flag defaults to 0 (not done), so backfilled
    rows from before a migration are picked up by that column's pass on its
    next run rather than being silently skipped.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
    for column in _PER_PASS_TRACKING_COLUMNS:
        if column not in existing:
            con.execute(f"ALTER TABLE files ADD COLUMN {column} INTEGER DEFAULT 0")


def _migrate_files_media_type_column(con: sqlite3.Connection) -> None:
    """Add files.media_type to an older files table (from before Photos
    mode), without touching existing rows beyond the default.

    Same PRAGMA-checked pattern as the other files-column migrations.
    Existing rows become ``video`` so a video library opened after upgrade
    keeps ranking and exporting only clips. New photo rows set the column
    explicitly on upsert.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
    if "media_type" not in existing:
        con.execute("ALTER TABLE files ADD COLUMN media_type TEXT DEFAULT 'video'")
        con.execute("UPDATE files SET media_type = 'video' WHERE media_type IS NULL")


def _migrate_files_fingerprint_column(con: sqlite3.Connection) -> None:
    """Add the files.fingerprint column to an older files table (from before
    content fingerprints existed), without touching existing rows.

    Same PRAGMA-checked pattern as _migrate_per_pass_tracking_columns: SQLite
    has no ADD COLUMN IF NOT EXISTS. The column defaults to NULL, which the
    metadata pass reads as "not fingerprinted yet" and backfills on its next
    run, so every already-indexed clip picks up a fingerprint without a full
    reindex and none are silently treated as already done.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
    if "fingerprint" not in existing:
        con.execute("ALTER TABLE files ADD COLUMN fingerprint TEXT")


def _migrate_persons_folder_column(con: sqlite3.Connection) -> None:
    """Add the persons.folder scope column to an older persons table (from
    add-face-recognition), without touching existing rows.

    Same PRAGMA-checked pattern as _migrate_per_pass_tracking_columns:
    SQLite has no ADD COLUMN IF NOT EXISTS. The column defaults to NULL,
    which means global, so every already-enrolled person keeps exactly the
    visibility they had before scope existed.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(persons)").fetchall()}
    if "folder" not in existing:
        con.execute("ALTER TABLE persons ADD COLUMN folder TEXT")


def _segments_uses_fts5(con: sqlite3.Connection) -> bool:
    """Return whether the segments table in *con* is the FTS5 virtual table."""
    row = con.execute(
        "SELECT sql FROM sqlite_master WHERE type IN ('table', 'virtual table') "
        "AND name = 'segments'"
    ).fetchone()
    if row is None:
        return False
    sql = row["sql"] or row[0]
    return "using fts5" in (sql or "").lower()


def init_db() -> None:
    """Create the data dir and schema if missing. Safe to call repeatedly.

    Every statement uses CREATE TABLE/VIRTUAL TABLE IF NOT EXISTS, so calling
    this on an already-initialized database is a no-op that never touches
    existing rows.
    """
    data_dir().mkdir(parents=True, exist_ok=True)
    con = connect()
    try:
        con.execute(_SCHEMA_FILES)
        _migrate_per_pass_tracking_columns(con)
        _migrate_files_fingerprint_column(con)
        _migrate_files_media_type_column(con)
        con.execute(_SCHEMA_FILES_FINGERPRINT_INDEX)
        try:
            con.execute(_SCHEMA_SEGMENTS_FTS5)
        except sqlite3.OperationalError:
            # FTS5 extension unavailable in this Python's sqlite3 build.
            # search_segments() falls back to a LIKE query in that case.
            con.execute(_SCHEMA_SEGMENTS_FALLBACK)
        con.execute(_SCHEMA_COLLECTIONS)
        con.execute(_SCHEMA_COLLECTION_MEMBERS)
        con.execute(_SCHEMA_FAVORITES)
        con.execute(_SCHEMA_FACES)
        con.execute(_SCHEMA_FACES_FILE_INDEX)
        con.execute(_SCHEMA_PERSONS)
        _migrate_persons_folder_column(con)
        con.execute(_SCHEMA_PERSON_PHOTOS)
        con.execute(_SCHEMA_SKIPPED_FILES)
        con.execute(_SCHEMA_FORCE_INDEX)
        con.commit()
    finally:
        con.close()


# --- Files ------------------------------------------------------------------

_FILE_COLUMNS = (
    "folder",
    "duration",
    "captured_at",
    "captured_approx",
    "width",
    "height",
    "phash",
    "indexed_at",
)


def upsert_file(
    path: str,
    *,
    folder: str | None = None,
    duration: float | None = None,
    captured_at: str | None = None,
    captured_approx: int | None = None,
    width: int | None = None,
    height: int | None = None,
    phash: str | None = None,
    indexed_at: str | None = None,
    media_type: str | None = None,
) -> None:
    """Insert or update the row for *path*. Idempotent: re-running with the
    same path updates the existing row instead of creating a duplicate.

    *media_type* is ``video`` or ``photo``. Omitted on insert defaults to
    ``video`` so existing video callers stay unchanged. Omitted on update
    leaves the stored kind alone, so a later metadata-less upsert (the
    faces/OCR bare-row path) cannot recast a photo as video.
    """
    if media_type is not None and media_type not in ("video", "photo"):
        raise ValueError(f"media_type must be 'video' or 'photo', got {media_type!r}")
    values = {
        "path": path,
        "folder": folder,
        "duration": duration,
        "captured_at": captured_at,
        "captured_approx": captured_approx,
        "width": width,
        "height": height,
        "phash": phash,
        "indexed_at": indexed_at,
        "media_type": media_type if media_type is not None else "video",
    }
    columns = ", ".join(values.keys())
    placeholders = ", ".join(f":{k}" for k in values.keys())
    update_cols = list(_FILE_COLUMNS)
    if media_type is not None:
        update_cols.append("media_type")
    update_clause = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
    con = connect()
    try:
        con.execute(
            f"INSERT INTO files ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(path) DO UPDATE SET {update_clause}",
            values,
        )
        con.commit()
    finally:
        con.close()


def get_file(path: str) -> dict | None:
    """Return the files row for *path* as a dict, or None if not indexed."""
    con = connect()
    try:
        row = con.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()
        return dict(row) if row is not None else None
    finally:
        con.close()


def has_file(path: str) -> bool:
    """Return whether *path* already has a files row (skip-existing check)."""
    con = connect()
    try:
        row = con.execute("SELECT 1 FROM files WHERE path = ?", (path,)).fetchone()
        return row is not None
    finally:
        con.close()


def set_fingerprint(path: str, fingerprint: str) -> None:
    """Record *path*'s content fingerprint (see webui.fingerprint).

    An UPDATE, so it is a no-op when *path* has no files row yet (the same
    row-must-exist contract as _mark_pass_done): the metadata pass upserts the
    row first, then sets the fingerprint, and the backfill path only ever
    fingerprints a row that already exists.
    """
    con = connect()
    try:
        con.execute("UPDATE files SET fingerprint = ? WHERE path = ?", (fingerprint, path))
        con.commit()
    finally:
        con.close()


def get_fingerprint(path: str) -> str | None:
    """Return *path*'s stored content fingerprint, or None if the row is
    absent or has not been fingerprinted yet (a NULL fingerprint column).

    The metadata pass treats None as "needs fingerprinting" for both a brand
    new file and an older row indexed before fingerprints existed, so the two
    cases (no row, NULL column) collapse to the same "compute it" outcome here.
    """
    con = connect()
    try:
        row = con.execute("SELECT fingerprint FROM files WHERE path = ?", (path,)).fetchone()
        return row["fingerprint"] if row is not None else None
    finally:
        con.close()


def files_missing_fingerprint() -> list[str]:
    """Return the paths of files rows whose fingerprint is still NULL, sorted.

    The one-time backfill set: rows the metadata pass recorded before content
    fingerprints existed. Ordered by path so a caller processing the backlog
    has deterministic progress.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT path FROM files WHERE fingerprint IS NULL ORDER BY path"
        ).fetchall()
        return [row["path"] for row in rows]
    finally:
        con.close()


def fingerprint_map() -> dict[str, list[str]]:
    """Return non-NULL fingerprint -> list of paths that carry it, each path
    list sorted.

    Heal groups rows by fingerprint to spot a moved clip: a fingerprint that
    maps to a path no longer on disk plus a new path not yet indexed is the
    signature of a rename. Rows still missing a fingerprint (NULL) are omitted,
    since they cannot participate in that match yet.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT fingerprint, path FROM files "
            "WHERE fingerprint IS NOT NULL ORDER BY fingerprint, path"
        ).fetchall()
    finally:
        con.close()
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(row["fingerprint"], []).append(row["path"])
    return grouped


def _mark_pass_done(path: str, column: str) -> None:
    """Set *column* (one of _PER_PASS_TRACKING_COLUMNS) to 1 for *path*.

    A no-op (UPDATE matches zero rows) if *path* has no files row yet: there
    is nothing to mark done. Callers that need this to stick regardless of
    whether the metadata pass has already recorded the file are responsible
    for ensuring a row exists first (see indexer_extra.run_ocr, which
    inserts a bare row rather than depending on run() having run first).
    """
    con = connect()
    try:
        con.execute(f"UPDATE files SET {column} = 1 WHERE path = ?", (path,))
        con.commit()
    finally:
        con.close()


def _is_pass_done(path: str, column: str) -> bool:
    """Return whether *column* is set for *path*; False if the row is absent."""
    con = connect()
    try:
        row = con.execute(f"SELECT {column} FROM files WHERE path = ?", (path,)).fetchone()
        return bool(row[column]) if row is not None else False
    finally:
        con.close()


def mark_ocr_done(path: str) -> None:
    """Record that the OCR pass has processed *path* (with or without text
    found), so it is not re-OCR'd on a later incremental run."""
    _mark_pass_done(path, "ocr_done")


def is_ocr_done(path: str) -> bool:
    """Return whether the OCR pass has already processed *path*."""
    return _is_pass_done(path, "ocr_done")


def mark_speech_done(path: str) -> None:
    """Record that the transcript pass has processed *path* (with or
    without speech found), so it is not re-transcribed on a later
    incremental run."""
    _mark_pass_done(path, "speech_done")


def is_speech_done(path: str) -> bool:
    """Return whether the transcript pass has already processed *path*."""
    return _is_pass_done(path, "speech_done")


def mark_faces_done(path: str) -> None:
    """Record that the faces pass has processed *path* (with or without any
    face found), so it is not re-scanned on a later incremental run."""
    _mark_pass_done(path, "faces_done")


def is_faces_done(path: str) -> bool:
    """Return whether the faces pass has already processed *path*."""
    return _is_pass_done(path, "faces_done")


def list_folders(media_type: str | None = None) -> list[str]:
    """Return the distinct non-null folder values in files, sorted.

    Used by GET /api/folders and the folder-scope control, so it only lists
    folders that actually have at least one indexed clip. *media_type*, when
    given (``video`` or ``photo``), keeps only folders that have a file of
    that kind so Photos mode does not list empty video-only folders.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT DISTINCT folder, media_type FROM files "
            "WHERE folder IS NOT NULL ORDER BY folder"
        ).fetchall()
    finally:
        con.close()
    seen: list[str] = []
    for row in rows:
        kind = row["media_type"] or "video"
        if media_type is not None and kind != media_type:
            continue
        folder = row["folder"]
        if folder not in seen:
            seen.append(folder)
    return seen


def _folder_in_scope(folder: str | None, scope: str) -> bool:
    """Return whether *folder* is *scope* itself or nested beneath it.

    Same rule as app.py's _folder_in_scope for clips (duplicated here
    because app imports this module, so importing back would be circular):
    nesting is checked with a "scope + /" prefix, not a bare startswith, so
    "shoot-a" never matches a sibling folder named "shoot-ab".
    """
    if folder is None:
        return False
    return folder == scope or folder.startswith(scope + "/")


def files_in_folder(folder: str | None, media_type: str | None = None) -> list[str]:
    """Return the indexed file paths whose folder is in scope for *folder*
    (the folder itself or nested beneath it), or every indexed path when
    *folder* is None.

    *media_type*, when given, keeps only ``video`` or ``photo`` rows. A
    missing media_type on an older row is treated as video.

    Filtered in Python over one small read rather than with SQL LIKE, so the
    scope rule stays byte-identical to _folder_in_scope (no LIKE-wildcard
    escaping subtleties for folder names containing % or _).
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT path, folder, media_type FROM files ORDER BY path"
        ).fetchall()
    finally:
        con.close()
    out = []
    for row in rows:
        kind = row["media_type"] or "video"
        if media_type is not None and kind != media_type:
            continue
        if folder is None or _folder_in_scope(row["folder"], folder):
            out.append(row["path"])
    return out


# --- Segments (OCR and transcript text) --------------------------------------


def add_segment(file: str, *, start: float, end: float, source: str, text: str) -> None:
    """Record one OCR or transcript segment. *source* is 'ocr' or 'speech'."""
    con = connect()
    try:
        con.execute(
            'INSERT INTO segments (file, start, "end", source, text) VALUES (?, ?, ?, ?, ?)',
            (file, start, end, source, text),
        )
        con.commit()
    finally:
        con.close()


def _fts5_match_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH string.

    Splits on whitespace and wraps each token as its own FTS5 string
    literal (doubling internal `"` per FTS5's escaping rule), with a
    trailing `*` for prefix matching (so "puzz" matches "puzzle"). Quoting
    makes everything inside a token literal text, not FTS5 operator syntax,
    so punctuation like `C++`, `100%`, `(booth`, a lone `"`, or a bare `OR`
    can never be parsed as query syntax. Tokens are joined with spaces,
    which FTS5 treats as implicit AND: every token must appear.

    Returns "" if *query* has no non-whitespace tokens; callers should treat
    that as "nothing to search for" rather than executing a MATCH.
    """
    tokens = query.split()
    return " ".join('"' + t.replace('"', '""') + '"*' for t in tokens)


def search_segments(query: str, *, source: str | None = None) -> list[dict]:
    """Return segments whose text matches *query*, optionally filtered by source.

    Uses FTS5 MATCH when available, otherwise a case-insensitive LIKE scan
    over the fallback plain table. The FTS5 path never raises on malformed
    query syntax: *query* is converted to a safe, fully-quoted MATCH string
    (see _fts5_match_query) and, as a final safety net, a MATCH that FTS5
    still cannot parse is treated as no match rather than propagating.
    """
    con = connect()
    try:
        uses_fts5 = _segments_uses_fts5(con)
        if uses_fts5:
            match_query = _fts5_match_query(query)
            if not match_query:
                return []
            sql = 'SELECT file, start, "end", source, text FROM segments WHERE segments MATCH ?'
            params: list = [match_query]
            if source is not None:
                sql += " AND source = ?"
                params.append(source)
            try:
                rows = con.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                # A query FTS5 still cannot parse is, from the user's view,
                # simply no match rather than a crash.
                return []
            return [dict(r) for r in rows]
        else:
            sql = (
                'SELECT file, start, "end", source, text FROM segments '
                "WHERE text LIKE ? ESCAPE '\\'"
            )
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params = [f"%{escaped}%"]
            if source is not None:
                sql += " AND source = ?"
                params.append(source)
            rows = con.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
    finally:
        con.close()


# --- Faces and persons (face recognition) ------------------------------------
#
# Embeddings are opaque BLOBs at this layer: the faces pass and the search
# endpoints agree on the encoding (512 float32, L2-normalized), and this
# module only guarantees exact byte round-trips. The faces table (unlabeled
# footage detections) is deliberately independent of the persons library:
# deleting a person never touches footage detections, and re-running the
# faces pass never touches enrolled persons.


def add_face(
    file: str,
    *,
    t: float,
    x: float,
    y: float,
    w: float,
    h: float,
    det_score: float,
    embedding: bytes,
) -> None:
    """Record one face detection for *file* at *t* seconds. The bbox is in
    frame fractions (resolution-independent), *det_score* is the detector's
    confidence, and *embedding* is the opaque identity vector."""
    con = connect()
    try:
        con.execute(
            "INSERT INTO faces (file, t, x, y, w, h, det_score, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (file, t, x, y, w, h, det_score, embedding),
        )
        con.commit()
    finally:
        con.close()


def all_faces() -> list[dict]:
    """Return every stored face detection, embedding bytes included.

    Search brute-forces cosine over the whole table (tens of MB at this
    library's scale), so one full read per query is the deliberate design;
    ordered by id so repeat reads are deterministic.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT id, file, t, x, y, w, h, det_score, embedding FROM faces ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


# SQLite's default variable limit is 999; IN-clause reads chunk their
# parameter lists well under it so a large library (or a large cluster's
# face_ids) never trips "too many SQL variables".
_IN_CLAUSE_CHUNK = 500


def _faces_in_chunks(column: str, values: list) -> list[dict]:
    """Read faces rows whose *column* is IN *values*, chunking the IN list
    (see _IN_CLAUSE_CHUNK) and returning the union ordered by id, so ids and
    ordering are stable across reads regardless of chunk boundaries.

    Values are de-duplicated first (order-preserving): SQL IN already
    collapses duplicates within one chunk, but the same value landing in two
    different chunks would return its rows twice.
    """
    values = list(dict.fromkeys(values))
    rows: list[dict] = []
    con = connect()
    try:
        for i in range(0, len(values), _IN_CLAUSE_CHUNK):
            chunk = values[i : i + _IN_CLAUSE_CHUNK]
            placeholders = ", ".join("?" for _ in chunk)
            rows.extend(
                dict(r)
                for r in con.execute(
                    "SELECT id, file, t, x, y, w, h, det_score, embedding "
                    f"FROM faces WHERE {column} IN ({placeholders})",
                    chunk,
                ).fetchall()
            )
    finally:
        con.close()
    rows.sort(key=lambda r: r["id"])
    return rows


def faces_for_files(files) -> list[dict]:
    """Return every stored detection for the given file paths, embedding
    bytes included, ordered by id (the stable handle enrollment and crops
    reference). Files with no detections simply contribute nothing."""
    files = list(files)
    if not files:
        return []
    return _faces_in_chunks("file", files)


def faces_by_ids(ids) -> list[dict]:
    """Return the detections with the given ids, ordered by id; unknown ids
    are simply absent (callers that must reject them compare the returned
    ids against what they asked for)."""
    ids = list(ids)
    if not ids:
        return []
    return _faces_in_chunks("id", ids)


def face_counts() -> dict:
    """Return {"faces": n, "persons": n}. Kept separate from counts() so the
    existing status payload (files/segments/ocr/speech) stays unchanged."""
    con = connect()
    try:
        faces_n = con.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        persons_n = con.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
        return {"faces": faces_n, "persons": persons_n}
    finally:
        con.close()


def create_person(name: str, *, folder: str | None = None) -> int:
    """Create a person named *name* scoped to *folder* (None means global)
    and return its id.

    If a person with that name already exists, returns the existing id
    instead of raising (name is UNIQUE): enrolling a name again means "add
    to that person", the same use-that-one behavior as create_collection.
    The existing person's scope is kept as-is in that case; scope changes
    are an explicit act via set_person_folder, never a side effect of
    re-enrollment.
    """
    con = connect()
    try:
        row = con.execute("SELECT id FROM persons WHERE name = ?", (name,)).fetchone()
        if row is not None:
            return row["id"]
        cur = con.execute(
            "INSERT INTO persons(name, created_at, folder) VALUES (?, ?, ?)",
            (name, _now_iso(), folder),
        )
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def get_person(person_id: int) -> dict | None:
    """Return the persons row for *person_id* as a dict (embedding and crop
    blobs included, plus folder scope and a computed photo_count), or None
    if unknown."""
    con = connect()
    try:
        row = con.execute(
            "SELECT id, name, created_at, embedding, crop, folder FROM persons WHERE id = ?",
            (person_id,),
        ).fetchone()
        if row is None:
            return None
        person = dict(row)
        person["photo_count"] = con.execute(
            "SELECT COUNT(*) FROM person_photos WHERE person_id = ?", (person_id,)
        ).fetchone()[0]
        return person
    finally:
        con.close()


def list_persons(folder: str | None = None) -> list[dict]:
    """Return persons visible under *folder* as {id, name, created_at,
    folder, photo_count}, ordered by created_at: every global person, plus
    those whose scope folder is *folder* or nested beneath it (the same
    in-scope rule clips use, so a scoped person behaves like a virtual
    member of their folder). With no folder active (None), only global
    persons are listed; a folder-scoped person is visible when their folder
    is active and not elsewhere.

    Deliberately excludes the embedding and crop blobs: this feeds the UI's
    person rail, and blobs are fetched by dedicated routes.
    """
    con = connect()
    try:
        rows = con.execute(
            """
            SELECT
                p.id,
                p.name,
                p.created_at,
                p.folder,
                (SELECT COUNT(*) FROM person_photos ph WHERE ph.person_id = p.id)
                    AS photo_count
            FROM persons p
            ORDER BY p.created_at
            """
        ).fetchall()
    finally:
        con.close()
    persons = [dict(r) for r in rows]
    return [
        p for p in persons
        if p["folder"] is None
        or (folder is not None and _folder_in_scope(p["folder"], folder))
    ]


def get_person_by_name(name: str) -> dict | None:
    """Return the person named *name* (same dict shape as get_person), or
    None. Scope-blind by design: names are globally UNIQUE, so enrollment
    endpoints probing "does this name exist" must see folder-scoped persons
    that a scope-filtered listing hides, or same-name enrollment would
    misclassify an existing scoped person as brand new."""
    con = connect()
    try:
        row = con.execute("SELECT id FROM persons WHERE name = ?", (name,)).fetchone()
    finally:
        con.close()
    return get_person(row["id"]) if row is not None else None


def all_person_references() -> list[dict]:
    """Return one {person_id, name, embedding} row per enrolled reference
    embedding, across every person regardless of scope (matching is
    scope-blind, design D6). A person with no photo rows contributes their
    stored mean embedding instead, the same fallback person search uses; a
    person with neither is omitted (nothing to match against)."""
    con = connect()
    try:
        rows = con.execute(
            """
            SELECT p.id AS person_id, p.name, ph.embedding
            FROM persons p JOIN person_photos ph ON ph.person_id = p.id
            UNION ALL
            SELECT p.id, p.name, p.embedding
            FROM persons p
            WHERE p.embedding IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM person_photos ph WHERE ph.person_id = p.id)
            ORDER BY person_id
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


class PersonNameConflictError(ValueError):
    """Raised by rename_person when the requested name already belongs to a
    DIFFERENT person. Carries the existing holder's id so the API layer can
    respond 409 with both ids and offer merging as the follow-up, instead of
    ever silently fusing two people."""

    def __init__(self, name: str, existing_id: int):
        super().__init__(f"Another person is already named {name!r}")
        self.name = name
        self.existing_id = existing_id


def rename_person(person_id: int, name: str) -> None:
    """Rename *person_id* to *name*, leaving references, crop, and scope
    untouched.

    Raises PersonNameConflictError when a different person already holds
    *name*. Renaming a person to its own current name is a no-op success,
    and renaming an unknown id updates zero rows (the API layer 404s
    unknown persons before calling).
    """
    con = connect()
    try:
        holder = con.execute("SELECT id FROM persons WHERE name = ?", (name,)).fetchone()
        if holder is not None:
            if holder["id"] == person_id:
                return
            raise PersonNameConflictError(name, holder["id"])
        con.execute("UPDATE persons SET name = ? WHERE id = ?", (name, person_id))
        con.commit()
    finally:
        con.close()


def set_person_folder(person_id: int, folder: str | None) -> None:
    """Set *person_id*'s scope folder; None promotes to global. Scope only
    controls where the person is listed, never how matching scores."""
    con = connect()
    try:
        con.execute("UPDATE persons SET folder = ? WHERE id = ?", (folder, person_id))
        con.commit()
    finally:
        con.close()


def merge_persons(source_id: int, *, into_id: int) -> None:
    """Merge person *source_id* into *into_id*: the source's reference-photo
    rows move to the target, the target keeps its name and crop (backfilling
    the crop from the source only when the target has none), and the source
    is deleted. One transaction, so a failure can never leave a half-merged
    library.

    The caller is responsible for recomputing the target's mean embedding
    afterward (embeddings are opaque bytes at this layer). Never touches the
    faces table: footage detections belong to the index, not the library.

    Raises ValueError on a self-merge or when either id is unknown (moving
    photo rows onto a nonexistent person would strand them).
    """
    if source_id == into_id:
        raise ValueError("Cannot merge a person into themselves")
    con = connect()
    try:
        source = con.execute(
            "SELECT id, crop FROM persons WHERE id = ?", (source_id,)
        ).fetchone()
        target = con.execute(
            "SELECT id, crop FROM persons WHERE id = ?", (into_id,)
        ).fetchone()
        if source is None or target is None:
            raise ValueError("Both persons must exist to merge")
        con.execute(
            "UPDATE person_photos SET person_id = ? WHERE person_id = ?",
            (into_id, source_id),
        )
        if target["crop"] is None and source["crop"] is not None:
            con.execute(
                "UPDATE persons SET crop = ? WHERE id = ?", (source["crop"], into_id)
            )
        con.execute("DELETE FROM persons WHERE id = ?", (source_id,))
        con.commit()
    finally:
        con.close()


def add_person_photo(person_id: int, embedding: bytes) -> None:
    """Record one reference-photo embedding for *person_id*. The caller is
    responsible for recomputing and storing the person's mean reference via
    set_person_reference afterward."""
    con = connect()
    try:
        con.execute(
            "INSERT INTO person_photos(person_id, embedding, added_at) VALUES (?, ?, ?)",
            (person_id, embedding, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def person_photo_embeddings(person_id: int) -> list[bytes]:
    """Return *person_id*'s per-photo embeddings in insertion order, so the
    mean reference can be recomputed exactly when photos are added."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT embedding FROM person_photos WHERE person_id = ? ORDER BY id",
            (person_id,),
        ).fetchall()
        return [row["embedding"] for row in rows]
    finally:
        con.close()


def set_person_reference(person_id: int, *, embedding: bytes, crop: bytes | None = None) -> None:
    """Store *person_id*'s reference embedding, and the display crop when
    given. A crop of None leaves any existing crop untouched (adding photos
    later recomputes the mean without wiping the crop chosen at first
    enrollment)."""
    con = connect()
    try:
        if crop is None:
            con.execute(
                "UPDATE persons SET embedding = ? WHERE id = ?", (embedding, person_id)
            )
        else:
            con.execute(
                "UPDATE persons SET embedding = ?, crop = ? WHERE id = ?",
                (embedding, crop, person_id),
            )
        con.commit()
    finally:
        con.close()


def clear_footage_data() -> None:
    """Wipe everything derived from the current footage folder.

    Used when the user switches Brolly to a different folder (the "replace"
    behavior): clip metadata, OCR/speech segments, and detected faces all
    describe the old files, and the saved selections (favorites, collection
    members) point at paths that are no longer in scope, so all of those are
    cleared. Deliberately keeps the person library (persons + person_photos):
    an enrolled face is a reusable identity, not footage, and re-indexing the
    new folder re-detects faces to match against it. Collection *names* are
    kept too (emptied of members) so a user's bins survive a folder switch.
    """
    con = connect()
    try:
        for table in ("files", "segments", "faces", "favorites", "collection_members"):
            try:
                con.execute(f"DELETE FROM {table}")
            except sqlite3.OperationalError:
                # A table an older DB has not migrated to yet; nothing to clear.
                pass
        con.commit()
    finally:
        con.close()


def _path_under(path: str, root: str) -> bool:
    """True when *path* is *root* itself or nested beneath it.

    Uses os.sep-boundary matching (not a bare prefix) so a root of
    "/a/shoot" never also swallows a sibling "/a/shoot-2".
    """
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def remove_folder(root: str) -> list[str]:
    """Delete every indexed clip under *root* (the folder itself or nested
    beneath it) from all footage-derived tables, returning the removed file
    paths so the caller can drop them from the vector store too.

    Mirrors clear_footage_data's table set but scoped to one folder, so
    removing a folder from the library leaves the other folders' clips, the
    person library, and collection names intact.
    """
    root = str(Path(root).resolve())
    con = connect()
    try:
        rows = con.execute("SELECT path FROM files").fetchall()
        removed = [row["path"] for row in rows if _path_under(row["path"], root)]
        if removed:
            params = [(p,) for p in removed]
            con.executemany("DELETE FROM files WHERE path = ?", params)
            for table, column in (
                ("segments", "file"),
                ("faces", "file"),
                ("favorites", "file"),
                ("collection_members", "file"),
            ):
                try:
                    con.executemany(f"DELETE FROM {table} WHERE {column} = ?", params)
                except sqlite3.OperationalError:
                    # A table an older DB has not migrated to yet; nothing to clear.
                    pass
            con.commit()
    finally:
        con.close()
    return removed


def remove_file(path: str) -> None:
    """Delete *path*'s indexed clip from all footage-derived tables.

    Mirrors remove_folder but for a single exact path rather than everything
    under a root, so removing one clip leaves every other clip (in the same
    or a different folder), the person library, and collection names intact.
    Deliberately leaves skipped_files and force_index untouched: those track
    a path's length-limit status independent of whether it is (or ever was)
    indexed.
    """
    con = connect()
    try:
        con.execute("DELETE FROM files WHERE path = ?", (path,))
        for table, column in (
            ("segments", "file"),
            ("faces", "file"),
            ("favorites", "file"),
            ("collection_members", "file"),
        ):
            try:
                con.execute(f"DELETE FROM {table} WHERE {column} = ?", (path,))
            except sqlite3.OperationalError:
                # A table an older DB has not migrated to yet; nothing to clear.
                pass
        con.commit()
    finally:
        con.close()


def list_paths() -> list[str]:
    """Every indexed clip's path (the files table's path column), so a caller
    can check which ones still exist on disk and prune the ones that don't."""
    con = connect()
    try:
        rows = con.execute("SELECT path FROM files").fetchall()
    finally:
        con.close()
    return [row["path"] for row in rows]


def _apply_rename(
    con: sqlite3.Connection, path: str, new_path: str, new_folder: str | None
) -> bool:
    """Move one clip's rows from *path* to *new_path* on an open connection.

    When *new_path* has no files row (the normal rename), every table's rows
    simply re-point and nothing is re-derived. When it already has one (the
    target got indexed on its own before the rename was noticed), the
    existing rows win: the old files/segments/faces rows are dropped rather
    than re-pointed -- transferring them would double the target's OCR text
    and face detections -- while favorites and collection memberships merge
    in without duplicating a (collection, clip) pair. Returns whether a
    files row moved.
    """
    target_indexed = con.execute(
        "SELECT 1 FROM files WHERE path = ?", (new_path,)
    ).fetchone() is not None
    changed = False
    if target_indexed:
        con.execute("DELETE FROM files WHERE path = ?", (path,))
        for table in ("segments", "faces"):
            try:
                con.execute(f"DELETE FROM {table} WHERE file = ?", (path,))
            except sqlite3.OperationalError:
                pass
    else:
        if new_folder is not None:
            cur = con.execute(
                "UPDATE files SET path = ?, folder = ? WHERE path = ?",
                (new_path, new_folder, path),
            )
        else:
            cur = con.execute(
                "UPDATE files SET path = ? WHERE path = ?", (new_path, path)
            )
        changed = cur.rowcount > 0
        for table in ("segments", "faces"):
            try:
                con.execute(
                    f"UPDATE {table} SET file = ? WHERE file = ?", (new_path, path)
                )
            except sqlite3.OperationalError:
                pass
    # Favorites: PK on file, so OR IGNORE keeps an existing target favorite;
    # the stale old row (left behind only on that collision) then goes.
    try:
        con.execute(
            "UPDATE OR IGNORE favorites SET file = ? WHERE file = ?",
            (new_path, path),
        )
        con.execute("DELETE FROM favorites WHERE file = ?", (path,))
    except sqlite3.OperationalError:
        pass
    # Collection memberships: no PK, so dedupe by hand -- drop the old rows
    # whose collection already lists the target, re-point the rest.
    try:
        con.execute(
            "DELETE FROM collection_members WHERE file = ? AND EXISTS ("
            " SELECT 1 FROM collection_members cm2"
            " WHERE cm2.collection_id = collection_members.collection_id"
            " AND cm2.file = ?)",
            (path, new_path),
        )
        con.execute(
            "UPDATE collection_members SET file = ? WHERE file = ?",
            (new_path, path),
        )
    except sqlite3.OperationalError:
        pass
    # Skipped/force-index status is a property of the path; it follows too.
    try:
        if new_folder is not None:
            con.execute(
                "UPDATE OR IGNORE skipped_files SET path = ?, folder = ? "
                "WHERE path = ?",
                (new_path, new_folder, path),
            )
        else:
            con.execute(
                "UPDATE OR IGNORE skipped_files SET path = ? WHERE path = ?",
                (new_path, path),
            )
        con.execute("DELETE FROM skipped_files WHERE path = ?", (path,))
    except sqlite3.OperationalError:
        pass
    try:
        con.execute(
            "UPDATE OR IGNORE force_index SET path = ? WHERE path = ?",
            (new_path, path),
        )
        con.execute("DELETE FROM force_index WHERE path = ?", (path,))
    except sqlite3.OperationalError:
        pass
    return changed


def rename_file(old_path: str, new_path: str, new_folder: str | None = None) -> bool:
    """Re-point one clip from *old_path* to *new_path* across every
    path-bearing table, preserving everything else about it: metadata,
    fingerprint, per-pass done flags, favorites, collection memberships,
    OCR/speech segments, face detections, and skipped/force-index status.

    Used when the file was renamed or moved on disk -- the clip is the same,
    only its address changed, so nothing has to be re-derived. *new_folder*,
    when given, replaces the folder label on files/skipped rows (a move can
    land the clip in a different subfolder); when None the label is left
    alone. Returns whether a files row moved; skipped/force rows follow the
    rename even when no files row exists.

    Raises ValueError when *new_path* already has a files row, BEFORE any
    write: folding a move onto an occupied path would merge two distinct
    clips' rows with no way to separate them again, and heal's rollback
    contract depends on the refusal (the same guard the vector store's
    rename_file makes). Deliberate folder-level merges still exist, via
    rename_under_root, which calls _apply_rename directly.
    """
    con = connect()
    try:
        if con.execute(
            "SELECT 1 FROM files WHERE path = ?", (new_path,)
        ).fetchone() is not None:
            raise ValueError(
                f"cannot rename onto {new_path!r}: it already has a files row"
            )
        changed = _apply_rename(con, old_path, new_path, new_folder)
        con.commit()
        return changed
    finally:
        con.close()


def rename_under_root(old_root: str, new_root: str) -> list[tuple[str, str]]:
    """Rewrite every stored path under *old_root* to live under *new_root*,
    across all path-bearing tables. Folder labels are untouched: they are
    relative to the root, and a renamed/relocated root preserves the files'
    relative layout exactly.

    Returns the (old, new) pairs from the files table so the caller can move
    the vector store's entries the same way. skipped/force rows under the
    root are rewritten too even when they have no files row, and a pair
    whose target is already indexed merges instead of duplicating (the user
    re-added the renamed folder by hand and re-indexed before this ran).
    """
    prefix = old_root.rstrip(os.sep) + os.sep
    new_prefix = new_root.rstrip(os.sep) + os.sep

    def _new_for(p: str) -> str:
        return new_prefix + p[len(prefix):] if p != old_root else new_root

    pairs: list[tuple[str, str]] = []
    con = connect()
    try:
        rows = con.execute("SELECT path FROM files").fetchall()
        olds = sorted({r["path"] for r in rows if _path_under(r["path"], old_root)})
        for old in olds:
            new = _new_for(old)
            _apply_rename(con, old, new, None)
            pairs.append((old, new))
        # skipped/force rows with no files row (never-indexed long clips)
        # still live under the old root; sweep whatever the pair loop above
        # didn't already move.
        for table in ("skipped_files", "force_index"):
            try:
                left = con.execute(f"SELECT path FROM {table}").fetchall()
            except sqlite3.OperationalError:
                continue
            stragglers = sorted(
                {r["path"] for r in left if _path_under(r["path"], old_root)}
            )
            for old in stragglers:
                con.execute(
                    f"UPDATE OR IGNORE {table} SET path = ? WHERE path = ?",
                    (_new_for(old), old),
                )
                con.execute(f"DELETE FROM {table} WHERE path = ?", (old,))
        con.commit()
    finally:
        con.close()
    return pairs


def remap_person_folders(mapping: dict[str, str]) -> int:
    """Re-label person visibility scopes after a folder rename: a person
    scoped to an old folder label follows the clips to the new label instead
    of silently pointing at a scope that no longer exists. Exact-label
    matches only, applied against a snapshot so a shift-rename ({a: b, b: c})
    can never cascade one person through two hops. Returns how many persons
    changed."""
    if not mapping:
        return 0
    con = connect()
    try:
        rows = con.execute("SELECT id, folder FROM persons").fetchall()
        updates = [
            (mapping[r["folder"]], r["id"]) for r in rows if r["folder"] in mapping
        ]
        if updates:
            con.executemany("UPDATE persons SET folder = ? WHERE id = ?", updates)
            con.commit()
        return len(updates)
    finally:
        con.close()


# --- Skipped files and force-index (length-limit handling) ------------------
#
# skipped_files tracks videos the indexer discovered but did not index
# because they exceed the user's configured length limit, so the UI can show
# what was left out. force_index tracks paths the user explicitly chose to
# "index anyway" despite that limit, so a re-run indexes them instead of
# skipping them again. The two tables are independent of files/segments/etc:
# neither remove_folder nor remove_file touches them, since a path's
# length-limit status is a property of the path, not of whatever clip data
# happens to be indexed for it right now.


def record_skipped(path: str, folder: str | None, duration: float) -> None:
    """Record that *path* was discovered but skipped for exceeding the
    length limit. Upserts: re-recording an already-skipped path refreshes
    its folder, duration, and updated_at rather than creating a duplicate
    row, since skipped_files has path as its PRIMARY KEY.
    """
    con = connect()
    try:
        con.execute(
            "INSERT INTO skipped_files (path, folder, duration, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET "
            "folder = excluded.folder, duration = excluded.duration, "
            "updated_at = excluded.updated_at",
            (path, folder, duration, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def unrecord_skipped(path: str) -> None:
    """Remove *path* from skipped_files. A no-op if it was never recorded
    (e.g. it has since been indexed or force-indexed)."""
    con = connect()
    try:
        con.execute("DELETE FROM skipped_files WHERE path = ?", (path,))
        con.commit()
    finally:
        con.close()


def is_skipped(path: str) -> bool:
    """Return whether *path* is currently recorded as skipped."""
    con = connect()
    try:
        row = con.execute("SELECT 1 FROM skipped_files WHERE path = ?", (path,)).fetchone()
        return row is not None
    finally:
        con.close()


def list_skipped() -> list[dict]:
    """Return every skipped file as {path, folder, duration}, ordered by
    path. duration is coerced to float (0.0 when NULL) so callers never have
    to guard against None arithmetic."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT path, folder, duration FROM skipped_files ORDER BY path"
        ).fetchall()
        return [
            {
                "path": row["path"],
                "folder": row["folder"],
                "duration": float(row["duration"]) if row["duration"] is not None else 0.0,
            }
            for row in rows
        ]
    finally:
        con.close()


def files_over_duration(max_seconds: float) -> list[dict]:
    """Return already-indexed files longer than *max_seconds* as
    {path, folder, duration}, ordered by path.

    Used by the re-index retroactive cleanup: when the length limit is turned
    on (or lowered), clips already in the library that now exceed it must be
    dropped from search. Only rows with a recorded duration greater than the
    limit are returned; a NULL/0 duration (never probed) is never swept, the
    same "only skip clips we can prove are over the limit" rule the indexer's
    _length_blocked uses.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT path, folder, duration FROM files "
            "WHERE duration IS NOT NULL AND duration > ? ORDER BY path",
            (max_seconds,),
        ).fetchall()
        return [
            {
                "path": row["path"],
                "folder": row["folder"],
                "duration": float(row["duration"]),
            }
            for row in rows
        ]
    finally:
        con.close()


def add_force_index(path: str) -> None:
    """Record that the user chose to index *path* anyway, despite exceeding
    the length limit. Upserts: re-adding an already-force-indexed path
    refreshes added_at rather than creating a duplicate row, since
    force_index has path as its PRIMARY KEY.
    """
    con = connect()
    try:
        con.execute(
            "INSERT INTO force_index (path, added_at) VALUES (?, ?) "
            "ON CONFLICT(path) DO UPDATE SET added_at = excluded.added_at",
            (path, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def remove_force_index(path: str) -> None:
    """Remove *path* from force_index. A no-op if it was never added."""
    con = connect()
    try:
        con.execute("DELETE FROM force_index WHERE path = ?", (path,))
        con.commit()
    finally:
        con.close()


def is_force_index(path: str) -> bool:
    """Return whether *path* is currently marked to be indexed anyway."""
    con = connect()
    try:
        row = con.execute("SELECT 1 FROM force_index WHERE path = ?", (path,)).fetchone()
        return row is not None
    finally:
        con.close()


def list_force_index() -> list[str]:
    """Return every force-indexed path, ordered by path."""
    con = connect()
    try:
        rows = con.execute("SELECT path FROM force_index ORDER BY path").fetchall()
        return [row["path"] for row in rows]
    finally:
        con.close()


def reroot_folders(root: str) -> int:
    """Re-label the folder value of every clip under *root* to be relative to
    *root*, returning how many rows changed.

    Used when a newly added parent folder swallows a folder that was tracked
    (and indexed) on its own: those clips carry a folder value relative to the
    old, narrower root ("." or a shallow name), which is stale once the parent
    is the tracked root. A file directly under root gets ".", matching how the
    indexer labels a file with no sub-folder.
    """
    root_path = Path(root).resolve()
    root = str(root_path)
    con = connect()
    changed = 0
    try:
        rows = con.execute("SELECT path, folder FROM files").fetchall()
        updates = []
        for row in rows:
            if not _path_under(row["path"], root):
                continue
            try:
                rel_parent = str(Path(row["path"]).parent.relative_to(root_path))
            except ValueError:
                continue
            if rel_parent != (row["folder"] or ""):
                updates.append((rel_parent, row["path"]))
        if updates:
            con.executemany("UPDATE files SET folder = ? WHERE path = ?", updates)
            con.commit()
            changed = len(updates)
    finally:
        con.close()
    return changed


def delete_person(person_id: int) -> None:
    """Delete *person_id* and every reference-photo embedding stored for it.

    A no-op if the id does not exist. Never touches the faces table: footage
    detections are unlabeled and independent of the person library.
    """
    con = connect()
    try:
        con.execute("DELETE FROM person_photos WHERE person_id = ?", (person_id,))
        con.execute("DELETE FROM persons WHERE id = ?", (person_id,))
        con.commit()
    finally:
        con.close()


# --- Aggregate counts ---------------------------------------------------


def counts() -> dict:
    """Return {"files": n, "segments": n, "ocr": n, "speech": n}."""
    con = connect()
    try:
        files_n = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        segments_n = con.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        ocr_n = con.execute(
            "SELECT COUNT(*) FROM segments WHERE source = ?", ("ocr",)
        ).fetchone()[0]
        speech_n = con.execute(
            "SELECT COUNT(*) FROM segments WHERE source = ?", ("speech",)
        ).fetchone()[0]
        return {"files": files_n, "segments": segments_n, "ocr": ocr_n, "speech": speech_n}
    finally:
        con.close()


def has_segments(source: str) -> bool:
    """Whether any segment from *source* has ever been stored.

    The question behind an empty text-search result: is this library simply
    missing a match, or has that pass never run at all? OCR and speech are
    optional passes, so "no results" alone cannot tell the user which it is.

    Deliberately an EXISTS rather than a count: it stops at the first row
    instead of walking the table, so the answer stays cheap on a large
    library where counts() would not be.
    """
    con = connect()
    try:
        row = con.execute(
            "SELECT EXISTS(SELECT 1 FROM segments WHERE source = ?)", (source,)
        ).fetchone()
        return bool(row[0])
    finally:
        con.close()


# --- Collections and favorites ----------------------------------------------
#
# Local, durable user data: named collections the user gathers clips into,
# plus a built-in favorites set for one-click saving. Both persist in this
# sidecar (not the disposable thumb/preview cache), so they survive an app
# restart the same way indexed file metadata does. Every created_at/added_at
# timestamp is generated server-side with _now_iso(), never trusted from a
# caller, matching the rest of this module's convention.


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string, the timestamp
    convention used for every created_at/added_at column in this module."""
    return datetime.now(timezone.utc).isoformat()


def create_collection(name: str) -> int:
    """Create a collection named *name* and return its id.

    If a collection with that name already exists, returns the existing id
    instead of raising (name is UNIQUE): re-adding a collection the user
    already has by typing its name again is treated as "use that one", not
    an error the caller has to handle.
    """
    con = connect()
    try:
        row = con.execute(
            "SELECT id FROM collections WHERE name = ?", (name,)
        ).fetchone()
        if row is not None:
            return row["id"]
        cur = con.execute(
            "INSERT INTO collections(name, created_at) VALUES (?, ?)",
            (name, _now_iso()),
        )
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def list_collections() -> list[dict]:
    """Return every collection as {id, name, created_at, member_count},
    ordered by created_at so the most recently created collection is not
    buried, matching a normal "newest first-ish" listing feel.

    member_count is computed with a correlated subquery rather than a JOIN +
    GROUP BY, since the small number of collections a single-user tool holds
    makes either approach equally fast, and the subquery keeps zero-member
    collections trivially included without an outer-join edge case.
    """
    con = connect()
    try:
        rows = con.execute(
            """
            SELECT
                c.id,
                c.name,
                c.created_at,
                (SELECT COUNT(*) FROM collection_members m WHERE m.collection_id = c.id)
                    AS member_count
            FROM collections c
            ORDER BY c.created_at
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def delete_collection(collection_id: int) -> None:
    """Delete the collection *collection_id* and all of its members.

    A no-op (deletes zero rows) if the id does not exist, so callers never
    need to check existence first.
    """
    con = connect()
    try:
        con.execute("DELETE FROM collection_members WHERE collection_id = ?", (collection_id,))
        con.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
        con.commit()
    finally:
        con.close()


def add_to_collection(collection_id: int, file: str, timecode: float | None = None) -> None:
    """Add *file* to *collection_id* at *timecode* (or None, if unspecified).

    Idempotent: adding the same file to the same collection twice updates
    nothing and creates no duplicate row (collection_members has no unique
    constraint of its own, so this checks first rather than relying on
    INSERT OR IGNORE against a constraint that does not exist).
    """
    con = connect()
    try:
        existing = con.execute(
            "SELECT 1 FROM collection_members WHERE collection_id = ? AND file = ?",
            (collection_id, file),
        ).fetchone()
        if existing is not None:
            return
        con.execute(
            "INSERT INTO collection_members(collection_id, file, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, file, timecode, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def remove_from_collection(collection_id: int, file: str) -> None:
    """Remove *file* from *collection_id*. A no-op if it was never a member."""
    con = connect()
    try:
        con.execute(
            "DELETE FROM collection_members WHERE collection_id = ? AND file = ?",
            (collection_id, file),
        )
        con.commit()
    finally:
        con.close()


def get_collection_members(collection_id: int) -> list[dict]:
    """Return *collection_id*'s members as {file, timecode, added_at},
    ordered by added_at ascending (earliest-added first), same ordering
    convention as a collection built up over time would expect to browse."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT file, timecode, added_at FROM collection_members "
            "WHERE collection_id = ? ORDER BY added_at",
            (collection_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def add_favorite(file: str) -> None:
    """Mark *file* as a favorite. Idempotent: favoriting an already-favorited
    file leaves its existing added_at untouched rather than bumping it, since
    favorites has file as its PRIMARY KEY and this is a plain INSERT OR
    IGNORE, not an upsert.
    """
    con = connect()
    try:
        con.execute(
            "INSERT OR IGNORE INTO favorites(file, added_at) VALUES (?, ?)",
            (file, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def remove_favorite(file: str) -> None:
    """Unmark *file* as a favorite. A no-op if it was never favorited."""
    con = connect()
    try:
        con.execute("DELETE FROM favorites WHERE file = ?", (file,))
        con.commit()
    finally:
        con.close()


def is_favorite(file: str) -> bool:
    """Return whether *file* is currently favorited."""
    con = connect()
    try:
        row = con.execute("SELECT 1 FROM favorites WHERE file = ?", (file,)).fetchone()
        return row is not None
    finally:
        con.close()


def list_favorites() -> list[dict]:
    """Return every favorited file as {file, added_at}, most recently
    favorited first, matching how a user browsing favorites wants to see
    their latest picks up top."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT file, added_at FROM favorites ORDER BY added_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()
