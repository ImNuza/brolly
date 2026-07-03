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
    """Return the durable data dir, honoring BROLL_DATA if set.

    Read live (not cached at import time) so tests can point this at a tmp
    dir via monkeypatch without needing to reload the module, and so a
    long-running process picks up an env change made before init_db().
    """
    return Path(
        os.environ.get("BROLL_DATA", str(Path.home() / ".sentrysearch" / "broll_data"))
    )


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
    indexed_at TEXT
)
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
# crop for the UI. Only embeddings and that crop persist; original enrollment
# photo bytes are never stored.
_SCHEMA_PERSONS = """
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    created_at TEXT,
    embedding BLOB,
    crop BLOB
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
        con.execute(_SCHEMA_PERSON_PHOTOS)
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
) -> None:
    """Insert or update the row for *path*. Idempotent: re-running with the
    same path updates the existing row instead of creating a duplicate."""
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
    }
    columns = ", ".join(values.keys())
    placeholders = ", ".join(f":{k}" for k in values.keys())
    update_clause = ", ".join(f"{c} = excluded.{c}" for c in _FILE_COLUMNS)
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


def list_folders() -> list[str]:
    """Return the distinct non-null folder values in files, sorted.

    Used by GET /api/folders and the folder-scope control, so it only lists
    folders that actually have at least one indexed clip.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT DISTINCT folder FROM files WHERE folder IS NOT NULL ORDER BY folder"
        ).fetchall()
        return [row["folder"] for row in rows]
    finally:
        con.close()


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


def create_person(name: str) -> int:
    """Create a person named *name* and return its id.

    If a person with that name already exists, returns the existing id
    instead of raising (name is UNIQUE): enrolling a name again means "add
    to that person", the same use-that-one behavior as create_collection.
    """
    con = connect()
    try:
        row = con.execute("SELECT id FROM persons WHERE name = ?", (name,)).fetchone()
        if row is not None:
            return row["id"]
        cur = con.execute(
            "INSERT INTO persons(name, created_at) VALUES (?, ?)",
            (name, _now_iso()),
        )
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def get_person(person_id: int) -> dict | None:
    """Return the persons row for *person_id* as a dict (embedding and crop
    blobs included, plus a computed photo_count), or None if unknown."""
    con = connect()
    try:
        row = con.execute(
            "SELECT id, name, created_at, embedding, crop FROM persons WHERE id = ?",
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


def list_persons() -> list[dict]:
    """Return every person as {id, name, created_at, photo_count}, ordered by
    created_at. Deliberately excludes the embedding and crop blobs: this
    feeds the UI's person rail, and blobs are fetched by dedicated routes."""
    con = connect()
    try:
        rows = con.execute(
            """
            SELECT
                p.id,
                p.name,
                p.created_at,
                (SELECT COUNT(*) FROM person_photos ph WHERE ph.person_id = p.id)
                    AS photo_count
            FROM persons p
            ORDER BY p.created_at
            """
        ).fetchall()
        return [dict(r) for r in rows]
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
