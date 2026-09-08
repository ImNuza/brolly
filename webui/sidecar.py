"""SQLite sidecar: structured and lexical storage next to the ChromaDB vector store.

ChromaDB holds scene-chunk vectors. Everything else structured or literal
(clip metadata, OCR and transcript text, face detections, the enrolled
person library, collections, favorites) lives here in one small SQLite
database, kept in a durable data dir separate from the disposable thumb
and preview cache (see app.py's CACHE_DIR). Wiping the media
cache to reclaim disk must never touch this database.

Identity model: a clip's identity is its bytes, not its path. `assets`
holds one row per distinct set of bytes (a permanent uuid4 id plus, when
known, the content fingerprint from webui.fingerprint); `locations` holds
one row per path on disk that carries those bytes. Two identical copies are
ONE asset with TWO locations, so favorites, collection memberships, OCR and
speech segments and face detections (all keyed by asset_id) apply to both,
and a rename or move is an UPDATE of one locations row that never touches
derived data or the vector store. Re-encodes are different bytes, so they
are different assets (phash duplicate grouping keeps handling those).

The path-in functions (get_file, has_file, upsert_file, add_segment,
add_favorite, ...) keep their old signatures and resolve path -> asset
through locations, so app.py and the index passes change as little as
possible. Rows they return carry both `asset_id` and `file` (the asset's
primary path, None for an asset with no location left). Writers that attach
derived data to a path (add_segment, add_face, add_favorite,
add_to_collection) refuse (ValueError) a path with no location row rather
than auto-registering it: registration is upsert_file/ensure_asset's job,
and a user-facing route must never conjure an asset from an arbitrary path.

Single-user localhost tool, so connections are simple: open one per call
rather than share a connection across threads. WAL journaling plus a busy
timeout (see connect) let the index subprocess and the server interleave
writes; every conflict-prone insert is ON CONFLICT DO NOTHING followed by a
re-select, so two writers racing on the same fingerprint or path never
raise.
"""

from __future__ import annotations

import os
import sqlite3
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

from webui import fingerprint as _fingerprint

DB_FILENAME = "broll.sqlite3"

# schema_meta('assets_version') value written by the assets migration and by
# fresh init. init_db keys the migration on this row, not on table existence.
SCHEMA_VERSION = "1"

# Files below this size are never fingerprinted (D6): 0-byte exports,
# placeholders, and a Finder copy in its first instant all look like this, and
# a fingerprint over them would identify the wrong bytes. They register as an
# asset with NULL fingerprint (the same "unreadable" branch as an offline
# file) so the metadata pass still has a row to hang its result on.
MIN_FINGERPRINT_SIZE = 65536

_BUSY_TIMEOUT_MS = 10000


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

    Sets WAL journaling (readers never block the one writer, so the index
    subprocess and the FastAPI server can interleave) and a 10 s busy
    timeout so a writer waiting on another writer's transaction retries
    instead of raising "database is locked". The WAL switch is tolerated
    when it fails (a read-only filesystem): the database still works, just
    without concurrent readers.
    """
    con = sqlite3.connect(str(_db_path()), timeout=_BUSY_TIMEOUT_MS / 1000)
    con.row_factory = sqlite3.Row
    con.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    try:
        con.execute("PRAGMA journal_mode = WAL").fetchone()
    except sqlite3.OperationalError:
        pass
    con.execute("PRAGMA foreign_keys = ON")
    return con


# --- Schema ---------------------------------------------------------------

# One row per distinct set of bytes. id is a uuid4 hex string that never
# changes for the life of the asset (Chroma chunk ids derive from it), and
# fingerprint is the move-stable content identity (NULL when the file was
# never readable: offline drive, legacy row, tiny placeholder). The metadata
# and per-pass flags that used to live on files rows live here, since they
# describe the bytes, not the path.
_SCHEMA_ASSETS = """
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    fingerprint TEXT UNIQUE,
    duration REAL,
    captured_at TEXT,
    captured_approx INTEGER,
    width INTEGER,
    height INTEGER,
    phash TEXT,
    indexed_at TEXT,
    ocr_done INTEGER DEFAULT 0,
    speech_done INTEGER DEFAULT 0,
    faces_done INTEGER DEFAULT 0,
    created_at TEXT
)
"""

# One row per path that holds an asset's bytes. folder is the label relative
# to the footage root (as the indexer computes it). size/mtime_ns/inode/dev
# are the last stat seen, so a later check can tell "unchanged" from "needs
# re-fingerprinting" without reading the file; mtime is kept as integer
# nanoseconds (D9) because a REAL mtime loses precision and misfires that
# comparison. missing_since is a hint (NULL = present last time we looked),
# never the authority for deletion.
_SCHEMA_LOCATIONS = """
CREATE TABLE IF NOT EXISTS locations (
    path TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    folder TEXT,
    size INTEGER,
    mtime_ns INTEGER,
    inode INTEGER,
    dev INTEGER,
    first_seen_at TEXT,
    last_seen_at TEXT,
    missing_since TEXT
)
"""

_SCHEMA_LOCATIONS_ASSET_INDEX = """
CREATE INDEX IF NOT EXISTS idx_locations_asset ON locations(asset_id)
"""

_SCHEMA_SCHEMA_META = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT
)
"""

# FTS5 covers OCR and transcript text, since both are literal lookups
# ("a booth name", "a phrase someone said") that benefit from full-text
# search more than from semantic vector matching. Every non-text column is
# UNINDEXED so a query never matches tokens in an id or a number. Falls back
# to a plain table plus a LIKE query if the sqlite3 build lacks FTS5.
_SCHEMA_SEGMENTS_FTS5 = """
CREATE VIRTUAL TABLE IF NOT EXISTS segments USING fts5(
    asset_id UNINDEXED, start UNINDEXED, "end" UNINDEXED, source UNINDEXED, text
)
"""

_SCHEMA_SEGMENTS_FALLBACK = """
CREATE TABLE IF NOT EXISTS segments (
    asset_id TEXT,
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

# UNIQUE (collection_id, asset_id) lets every union/merge path dedupe with a
# plain INSERT OR IGNORE instead of a check-then-insert.
_SCHEMA_COLLECTION_MEMBERS = """
CREATE TABLE IF NOT EXISTS collection_members (
    collection_id INTEGER,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    timecode REAL,
    added_at TEXT,
    UNIQUE (collection_id, asset_id)
)
"""

_SCHEMA_FAVORITES = """
CREATE TABLE IF NOT EXISTS favorites (
    asset_id TEXT PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
    added_at TEXT
)
"""

# One row per face detection made by the faces pass: where (asset, t, bbox)
# and who-shaped (a 512-float32 ArcFace embedding as an opaque BLOB,
# L2-normalized by the writer so search can treat cosine similarity as a dot
# product). The bbox is stored as fractions of the frame
# (resolution-independent). A plain table, not FTS5: nothing here is lexical,
# and at this library's scale search loads every row and brute-forces cosine
# in numpy.
_SCHEMA_FACES = """
CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    t REAL,
    x REAL,
    y REAL,
    w REAL,
    h REAL,
    det_score REAL,
    embedding BLOB
)
"""

_SCHEMA_FACES_ASSET_INDEX = """
CREATE INDEX IF NOT EXISTS idx_faces_asset ON faces(asset_id)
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
# user's configured length limit. Path-keyed on purpose: the length-limit
# status belongs to the path the indexer walked, whether or not any asset
# was ever registered for it.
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

# Metadata columns upsert_file writes onto the asset (folder is the one
# metadata value that lives on the location instead).
_ASSET_METADATA_COLUMNS = (
    "duration",
    "captured_at",
    "captured_approx",
    "width",
    "height",
    "phash",
    "indexed_at",
)

_LOCATION_COLUMNS = (
    "path",
    "asset_id",
    "folder",
    "size",
    "mtime_ns",
    "inode",
    "dev",
    "first_seen_at",
    "last_seen_at",
    "missing_since",
)
_LOCATION_SELECT = ", ".join(_LOCATION_COLUMNS)

# The path-keyed tables of the pre-assets schema, in the order the migration
# renames them to legacy_<name>.
_LEGACY_TABLES = ("files", "segments", "faces", "favorites", "collection_members")


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    """Return whether a table or virtual table called *name* exists."""
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'virtual table') AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _migrate_per_pass_tracking_columns(con: sqlite3.Connection) -> None:
    """Add any missing per-pass tracking columns (_PER_PASS_TRACKING_COLUMNS:
    ocr_done, speech_done, faces_done) to a LEGACY files table, without
    touching existing rows.

    Only runs as the first step of _migrate_to_assets, so the copy that
    follows can read every flag uniformly from a files table of any age.
    SQLite has no ADD COLUMN IF NOT EXISTS, so this checks PRAGMA
    table_info(files) first and only runs ALTER TABLE for a column that is
    actually missing.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
    for column in _PER_PASS_TRACKING_COLUMNS:
        if column not in existing:
            con.execute(f"ALTER TABLE files ADD COLUMN {column} INTEGER DEFAULT 0")


def _migrate_files_fingerprint_column(con: sqlite3.Connection) -> None:
    """Add the fingerprint column to a LEGACY files table from before content
    fingerprints existed (same PRAGMA-checked pattern as
    _migrate_per_pass_tracking_columns), so the assets migration can group
    by it whatever the table's age. A NULL fingerprint means the row becomes
    its own asset with fingerprint NULL, to be backfilled on the next pass.
    """
    existing = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
    if "fingerprint" not in existing:
        con.execute("ALTER TABLE files ADD COLUMN fingerprint TEXT")


def _migrate_persons_folder_column(con: sqlite3.Connection) -> None:
    """Add the persons.folder scope column to an older persons table (from
    add-face-recognition), without touching existing rows.

    SQLite has no ADD COLUMN IF NOT EXISTS, so this checks PRAGMA
    table_info(persons) first. The column defaults to NULL, which means
    global, so every already-enrolled person keeps exactly the visibility
    they had before scope existed.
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


def _create_tables(con: sqlite3.Connection) -> None:
    """Create every table of the current schema that is missing. Every
    statement is CREATE ... IF NOT EXISTS, so on an initialized database this
    is a no-op that never touches rows. Does NOT write schema_meta: the
    migration writes that last, after its copies, and fresh init writes it
    right after this."""
    con.execute(_SCHEMA_ASSETS)
    con.execute(_SCHEMA_LOCATIONS)
    con.execute(_SCHEMA_LOCATIONS_ASSET_INDEX)
    con.execute(_SCHEMA_SCHEMA_META)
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
    con.execute(_SCHEMA_FACES_ASSET_INDEX)
    con.execute(_SCHEMA_PERSONS)
    _migrate_persons_folder_column(con)
    con.execute(_SCHEMA_PERSON_PHOTOS)
    con.execute(_SCHEMA_SKIPPED_FILES)
    con.execute(_SCHEMA_FORCE_INDEX)


def _schema_version(con: sqlite3.Connection) -> str | None:
    """Return the stored assets_version, or None on a database that has not
    been initialized with the assets schema (fresh, or legacy path-keyed)."""
    if not _table_exists(con, "schema_meta"):
        return None
    row = con.execute(
        "SELECT value FROM schema_meta WHERE key = 'assets_version'"
    ).fetchone()
    return row["value"] if row is not None else None


def _write_schema_version(con: sqlite3.Connection) -> None:
    """Record that the assets schema is in place. The LAST statement of the
    migration transaction, so a crash anywhere before it leaves the version
    unwritten and the next init_db re-runs the (rolled back) migration.
    Kept as its own function so tests can inject a failure right before it."""
    con.execute(
        "INSERT INTO schema_meta (key, value) VALUES ('assets_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (SCHEMA_VERSION,),
    )


def _guard_stale_legacy_writes(con: sqlite3.Connection) -> None:
    """Refuse to run against a database where an OLD checkout wrote rows after
    the assets migration (D1).

    After migration the legacy table is legacy_files. An older Brolly pointed
    at the same data dir would CREATE TABLE IF NOT EXISTS files afresh and
    index into it; silently ignoring those rows (or migrating over them)
    would lose that work, so a non-empty files table next to legacy_files is
    a hard stop with instructions. An empty one is harmless and ignored.
    """
    if not (_table_exists(con, "legacy_files") and _table_exists(con, "files")):
        return
    count = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    if count:
        raise RuntimeError(
            f"{_db_path()} holds {count} row(s) in a legacy 'files' table written after "
            "the assets migration (an older Brolly checkout ran against this data dir). "
            "Refusing to continue rather than lose them: re-index those clips from the "
            "current checkout after dropping the stale 'files' table, or restore the "
            "data dir from before the older run."
        )


def init_db() -> None:
    """Create the data dir and schema if missing. Safe to call repeatedly.

    On a database from before assets existed (a path-keyed files table and
    no schema_meta row) this runs _migrate_to_assets once; on a fresh or
    already-migrated database every statement is CREATE IF NOT EXISTS, so
    repeat calls never touch existing rows.
    """
    data_dir().mkdir(parents=True, exist_ok=True)
    con = connect()
    try:
        _guard_stale_legacy_writes(con)
        if _schema_version(con) is None and _table_exists(con, "files"):
            _migrate_to_assets(con)
        else:
            _create_tables(con)
            _write_schema_version(con)
            con.commit()
    finally:
        con.close()


# --- Migration from the path-keyed schema -----------------------------------


def _durations_disagree(a, b) -> bool:
    """D4's guard against a fingerprint collision: two rows claiming the same
    bytes but with recorded durations more than 0.05 s apart cannot be the
    same clip, so they are kept as separate assets. Either NULL means "no
    evidence of disagreement"."""
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) > 0.05


def _legacy_asset_groups(rows: list[sqlite3.Row]) -> list[tuple[str | None, list[sqlite3.Row]]]:
    """Group legacy files rows (already sorted by path) into the assets they
    become: rows sharing a non-NULL fingerprint collapse into one group whose
    first row (by path) is the anchor; a NULL fingerprint is always its own
    group; a row whose duration disagrees with its group's anchor (D4) is
    split off into its own group with fingerprint None."""
    groups: list[tuple[str | None, list[sqlite3.Row]]] = []
    by_fp: dict[str, tuple[str | None, list[sqlite3.Row]]] = {}
    for row in rows:
        fp = row["fingerprint"]
        if fp is None:
            groups.append((None, [row]))
            continue
        anchor = by_fp.get(fp)
        if anchor is None:
            entry: tuple[str | None, list[sqlite3.Row]] = (fp, [row])
            by_fp[fp] = entry
            groups.append(entry)
        elif _durations_disagree(anchor[1][0]["duration"], row["duration"]):
            groups.append((None, [row]))
        else:
            anchor[1].append(row)
    return groups


def _legacy_donor(
    con: sqlite3.Connection,
    members: list[sqlite3.Row],
    flag: str,
    table: str,
    source: str | None,
) -> str | None:
    """Pick which path of a duplicate group donates its *table* rows (D4):
    the first row by path whose *flag* is set (that pass finished on it), else
    the first row that has any rows in *table* (for *source* when given), else
    None. Only one copy's derived rows are kept so text and detections are
    never doubled for the same footage."""
    for row in members:
        if row[flag]:
            return row["path"]
    for row in members:
        if source is None:
            hit = con.execute(
                f"SELECT 1 FROM legacy_{table} WHERE file = ? LIMIT 1", (row["path"],)
            ).fetchone()
        else:
            hit = con.execute(
                f"SELECT 1 FROM legacy_{table} WHERE file = ? AND source = ? LIMIT 1",
                (row["path"], source),
            ).fetchone()
        if hit is not None:
            return row["path"]
    return None


def _insert_legacy_location(
    con: sqlite3.Connection, path: str, asset_id: str, folder: str | None, now: str
) -> None:
    """Create the locations row for a migrated legacy path. The file is
    stat'd if it is reachable right now so the stat columns are meaningful;
    missing_since stays NULL either way, because an absent file at migration
    time may simply be an offline drive (the reconcile pass decides later)."""
    st = stat_location(path) or {}
    con.execute(
        f"INSERT INTO locations ({_LOCATION_SELECT}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (
            path,
            asset_id,
            folder,
            st.get("size"),
            st.get("mtime_ns"),
            st.get("inode"),
            st.get("dev"),
            now,
            now if st else None,
        ),
    )


def _legacy_orphan_asset(
    con: sqlite3.Connection, path_to_asset: dict[str, str], path: str, now: str
) -> str:
    """Return the asset for a legacy path that had no files row (D5): a
    favorite, collection member, segment or face whose clip was never
    recorded, or was pruned around it. It gets an asset with NULL
    fingerprint and a location row, so nothing the user saved is dropped;
    cached in *path_to_asset* so every table's rows for it share one asset."""
    asset_id = path_to_asset.get(path)
    if asset_id is not None:
        return asset_id
    asset_id = new_asset_id()
    con.execute(
        "INSERT INTO assets (id, fingerprint, created_at) VALUES (?, NULL, ?)",
        (asset_id, now),
    )
    _insert_legacy_location(con, path, asset_id, None, now)
    path_to_asset[path] = asset_id
    return asset_id


def _migrate_to_assets(con: sqlite3.Connection) -> None:
    """Convert a path-keyed database (files/segments/faces/favorites/
    collection_members keyed by path) to the assets/locations model.

    ONE transaction opened with BEGIN IMMEDIATE (D1), so a crash or error
    anywhere leaves the legacy tables exactly as they were and the next
    init_db simply runs the migration again; the schema_meta row that marks
    the migration done is the last write inside it. Legacy tables are
    renamed to legacy_<name> (never dropped here; a later release drops
    them) so the new tables can take the original names. The rename happens
    at the start of the transaction rather than the end because the new
    tables need the names, which is equivalent under atomicity.

    Rows sharing a non-NULL fingerprint collapse into one asset with one
    location per path: the first path by sort order donates metadata,
    per-pass flags are OR'ed, segments and faces are copied from one donor
    per D4, favorites and collection memberships are unioned and deduped.
    Legacy rows for a path with no files row get an asset of their own (D5).
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        _migrate_per_pass_tracking_columns(con)
        _migrate_files_fingerprint_column(con)
        present = {t for t in _LEGACY_TABLES if _table_exists(con, t)}
        for table in _LEGACY_TABLES:
            if table in present:
                con.execute(f"ALTER TABLE {table} RENAME TO legacy_{table}")
        _create_tables(con)
        now = _now_iso()
        path_to_asset: dict[str, str] = {}

        rows = con.execute("SELECT * FROM legacy_files ORDER BY path").fetchall()
        for fp, members in _legacy_asset_groups(rows):
            asset_id = new_asset_id()
            first = members[0]
            flags = {
                flag: int(any(bool(m[flag]) for m in members))
                for flag in _PER_PASS_TRACKING_COLUMNS
            }
            con.execute(
                "INSERT INTO assets (id, fingerprint, duration, captured_at, captured_approx, "
                "width, height, phash, indexed_at, ocr_done, speech_done, faces_done, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    asset_id,
                    fp,
                    first["duration"],
                    first["captured_at"],
                    first["captured_approx"],
                    first["width"],
                    first["height"],
                    first["phash"],
                    first["indexed_at"],
                    flags["ocr_done"],
                    flags["speech_done"],
                    flags["faces_done"],
                    now,
                ),
            )
            for member in members:
                _insert_legacy_location(con, member["path"], asset_id, member["folder"], now)
                path_to_asset[member["path"]] = asset_id
            if "segments" in present:
                for source, flag in (("ocr", "ocr_done"), ("speech", "speech_done")):
                    donor = _legacy_donor(con, members, flag, "segments", source)
                    if donor is not None:
                        con.execute(
                            'INSERT INTO segments (asset_id, start, "end", source, text) '
                            'SELECT ?, start, "end", source, text FROM legacy_segments '
                            "WHERE file = ? AND source = ?",
                            (asset_id, donor, source),
                        )
            if "faces" in present:
                donor = _legacy_donor(con, members, "faces_done", "faces", None)
                if donor is not None:
                    con.execute(
                        "INSERT INTO faces (asset_id, t, x, y, w, h, det_score, embedding) "
                        "SELECT ?, t, x, y, w, h, det_score, embedding FROM legacy_faces "
                        "WHERE file = ? ORDER BY id",
                        (asset_id, donor),
                    )

        # Orphan derived rows (D5): anything keyed to a path with no files
        # row gets its own NULL-fingerprint asset rather than being dropped.
        if "segments" in present:
            for row in con.execute(
                "SELECT DISTINCT file FROM legacy_segments ORDER BY file"
            ).fetchall():
                if row["file"] not in path_to_asset:
                    asset_id = _legacy_orphan_asset(con, path_to_asset, row["file"], now)
                    con.execute(
                        'INSERT INTO segments (asset_id, start, "end", source, text) '
                        'SELECT ?, start, "end", source, text FROM legacy_segments WHERE file = ?',
                        (asset_id, row["file"]),
                    )
        if "faces" in present:
            for row in con.execute(
                "SELECT DISTINCT file FROM legacy_faces ORDER BY file"
            ).fetchall():
                if row["file"] not in path_to_asset:
                    asset_id = _legacy_orphan_asset(con, path_to_asset, row["file"], now)
                    con.execute(
                        "INSERT INTO faces (asset_id, t, x, y, w, h, det_score, embedding) "
                        "SELECT ?, t, x, y, w, h, det_score, embedding FROM legacy_faces "
                        "WHERE file = ? ORDER BY id",
                        (asset_id, row["file"]),
                    )
        # Ordered by added_at so the union keeps each asset's EARLIEST
        # timestamp (the first insert wins, later duplicates are ignored).
        if "favorites" in present:
            for row in con.execute(
                "SELECT file, added_at FROM legacy_favorites ORDER BY added_at, file"
            ).fetchall():
                asset_id = path_to_asset.get(row["file"]) or _legacy_orphan_asset(
                    con, path_to_asset, row["file"], now
                )
                con.execute(
                    "INSERT OR IGNORE INTO favorites (asset_id, added_at) VALUES (?, ?)",
                    (asset_id, row["added_at"]),
                )
        if "collection_members" in present:
            for row in con.execute(
                "SELECT collection_id, file, timecode, added_at FROM legacy_collection_members "
                "ORDER BY added_at, file"
            ).fetchall():
                asset_id = path_to_asset.get(row["file"]) or _legacy_orphan_asset(
                    con, path_to_asset, row["file"], now
                )
                con.execute(
                    "INSERT OR IGNORE INTO collection_members "
                    "(collection_id, asset_id, timecode, added_at) VALUES (?, ?, ?, ?)",
                    (row["collection_id"], asset_id, row["timecode"], row["added_at"]),
                )
        _write_schema_version(con)
        con.commit()
    except BaseException:
        con.rollback()
        raise


# --- Identity: assets and locations ----------------------------------------


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string, the timestamp
    convention used for every created_at/added_at/seen_at column here."""
    return datetime.now(timezone.utc).isoformat()


def new_asset_id() -> str:
    """Return a fresh asset id: uuid4 as 32 lowercase hex chars. Permanent
    for the life of the asset (Chroma chunk ids hash it), never reused."""
    return uuid.uuid4().hex


def stat_location(path: str | os.PathLike) -> dict | None:
    """Return {size, mtime_ns, inode, dev} for *path* from one os.stat, or
    None when the file cannot be stat'd (absent, offline drive, permission).

    The shared stat shape for locations rows: ensure_asset and the reconcile
    pass both compare (size, mtime_ns) against the stored row to decide
    whether a file needs re-fingerprinting, so they must read it the same
    way. mtime is integer nanoseconds (D9), never a float.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return {
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "inode": st.st_ino,
        "dev": st.st_dev,
    }


def folder_for(path: str, root: str | Path | None) -> str | None:
    """Return the folder label for *path* under *root*: its parent directory
    relative to the root, "." for a file directly under root (the same label
    the indexer's _folder_for writes). None when no root is given or *path*
    is not beneath it (a label relative to nothing would be misleading)."""
    if root is None:
        return None
    try:
        return str(Path(path).parent.relative_to(Path(root).resolve()))
    except ValueError:
        return None


def _same_spelling(a: str, b: str) -> bool:
    """Whether two paths differ only in case or Unicode normalization form
    (D10): the shapes a case-insensitive or NFD-normalizing filesystem
    presents the same file under."""
    if a.casefold() == b.casefold():
        return True
    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)


def _asset_for_path(con: sqlite3.Connection, path: str) -> str | None:
    row = con.execute("SELECT asset_id FROM locations WHERE path = ?", (path,)).fetchone()
    return row["asset_id"] if row is not None else None


def _require_asset(con: sqlite3.Connection, path: str) -> str:
    """Resolve *path* to its asset or raise ValueError. Used by the writers
    that attach derived data to a clip (segments, faces, favorites,
    collection members): they must never auto-register an unknown path, so
    a user-facing route cannot conjure an asset out of arbitrary input."""
    asset_id = _asset_for_path(con, path)
    if asset_id is None:
        raise ValueError(f"{path!r} has no location row; register it with upsert_file first")
    return asset_id


def _asset_for_fingerprint_or_create(con: sqlite3.Connection, fp: str, now: str) -> str:
    """Return the id of the asset carrying *fp*, creating it if absent. INSERT
    ... ON CONFLICT DO NOTHING then re-select (D2), so two writers racing on
    the same bytes both end up with the one asset instead of one raising."""
    con.execute(
        "INSERT INTO assets (id, fingerprint, created_at) VALUES (?, ?, ?) "
        "ON CONFLICT(fingerprint) DO NOTHING",
        (new_asset_id(), fp, now),
    )
    return con.execute("SELECT id FROM assets WHERE fingerprint = ?", (fp,)).fetchone()["id"]


def _fold_spelling_variant(
    con: sqlite3.Connection,
    asset_id: str,
    path: str,
    folder: str | None,
    st: dict | None,
    now: str,
) -> bool:
    """D10: before inserting *path* as a new location of *asset_id*, look for
    an existing location of the same asset that is the same file under a
    different spelling (case-only or Unicode-normalization rename, confirmed
    by os.path.samefile) and re-spell that row instead. Returns whether a
    row was updated. Never dedupes on inode alone: hard links are two
    legitimate entries and exFAT inodes are synthetic."""
    rows = con.execute(
        "SELECT path FROM locations WHERE asset_id = ?", (asset_id,)
    ).fetchall()
    for row in rows:
        existing = row["path"]
        if existing == path or not _same_spelling(existing, path):
            continue
        try:
            same = os.path.samefile(existing, path)
        except OSError:
            same = False
        if not same:
            continue
        st = st or {}
        con.execute(
            "UPDATE locations SET path = ?, folder = COALESCE(?, folder), "
            "size = COALESCE(?, size), mtime_ns = COALESCE(?, mtime_ns), "
            "inode = COALESCE(?, inode), dev = COALESCE(?, dev), "
            "last_seen_at = ?, missing_since = NULL WHERE path = ?",
            (
                path,
                folder,
                st.get("size"),
                st.get("mtime_ns"),
                st.get("inode"),
                st.get("dev"),
                now,
                existing,
            ),
        )
        return True
    return False


def _insert_location(
    con: sqlite3.Connection,
    asset_id: str,
    path: str,
    folder: str | None,
    st: dict | None,
    now: str,
) -> str:
    """Insert the locations row for *path* -> *asset_id* and return the asset
    the row actually belongs to: ON CONFLICT(path) DO NOTHING plus re-select
    (D2), so if another writer registered the same path first its answer
    wins and nothing raises."""
    st = st or {}
    con.execute(
        f"INSERT INTO locations ({_LOCATION_SELECT}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL) "
        "ON CONFLICT(path) DO NOTHING",
        (
            path,
            asset_id,
            folder,
            st.get("size"),
            st.get("mtime_ns"),
            st.get("inode"),
            st.get("dev"),
            now,
            now if st else None,
        ),
    )
    return con.execute(
        "SELECT asset_id FROM locations WHERE path = ?", (path,)
    ).fetchone()["asset_id"]


def _update_location_stat(con: sqlite3.Connection, path: str, st: dict, now: str) -> None:
    con.execute(
        "UPDATE locations SET size = ?, mtime_ns = ?, inode = ?, dev = ?, "
        "last_seen_at = ?, missing_since = NULL WHERE path = ?",
        (st["size"], st["mtime_ns"], st["inode"], st["dev"], now, path),
    )


def _drop_stale_missing_rows(con: sqlite3.Connection, asset_id: str, keep_path: str) -> None:
    """The bytes of *asset_id* just turned up at *keep_path*: any other
    location of the asset flagged missing was where they used to be (it
    moved), so drop those rows rather than leave a ghost."""
    con.execute(
        "DELETE FROM locations WHERE asset_id = ? AND missing_since IS NOT NULL AND path != ?",
        (asset_id, keep_path),
    )


def _fingerprint_readable(path: str, st: dict | None) -> str | None:
    """Fingerprint *path* when it is readable and at least MIN_FINGERPRINT_SIZE
    bytes (D6); None otherwise, which callers treat as "unreadable"."""
    if st is None or st["size"] < MIN_FINGERPRINT_SIZE:
        return None
    try:
        return _fingerprint.compute_fingerprint(path)
    except OSError:
        return None


def _register_location(con: sqlite3.Connection, path: str, root) -> str:
    """ensure_asset's branch for a path with no locations row yet.

    Stat and fingerprint happen BEFORE the transaction (D2: never hold a
    write lock across a multi-MB read). Readable: find or create the asset
    for the fingerprint, then either re-spell an existing location that is
    the same file (D10) or insert a new location, dropping the asset's
    missing locations because it evidently moved here. Unreadable (absent,
    offline, or under the D6 size floor): an asset with NULL fingerprint and
    a location with NULL stat columns, so the caller still gets an id and
    the next readable sighting backfills the fingerprint.
    """
    st = stat_location(path)
    fp = _fingerprint_readable(path, st)
    if fp is None:
        st = None
    folder = folder_for(path, root) if root is not None else None
    now = _now_iso()
    con.execute("BEGIN IMMEDIATE")
    try:
        existing = _asset_for_path(con, path)
        if existing is not None:
            # Registered by another writer while we were hashing.
            con.commit()
            return existing
        if fp is None:
            asset_id = new_asset_id()
            con.execute(
                "INSERT INTO assets (id, fingerprint, created_at) VALUES (?, NULL, ?)",
                (asset_id, now),
            )
            _insert_location(con, asset_id, path, folder, None, now)
            con.commit()
            return asset_id
        asset_id = _asset_for_fingerprint_or_create(con, fp, now)
        if not _fold_spelling_variant(con, asset_id, path, folder, st, now):
            _insert_location(con, asset_id, path, folder, st, now)
            _drop_stale_missing_rows(con, asset_id, path)
        con.commit()
        return asset_id
    except BaseException:
        con.rollback()
        raise


def _carry_selections(con: sqlite3.Connection, src: str, dst: str) -> None:
    """Union *src*'s favorites and collection memberships into *dst*
    (INSERT OR IGNORE against the PK / UNIQUE constraints dedupes) without
    deleting *src*'s rows; callers delete or cascade those."""
    con.execute(
        "INSERT OR IGNORE INTO favorites (asset_id, added_at) "
        "SELECT ?, added_at FROM favorites WHERE asset_id = ?",
        (dst, src),
    )
    con.execute(
        "INSERT OR IGNORE INTO collection_members (collection_id, asset_id, timecode, added_at) "
        "SELECT collection_id, ?, timecode, added_at FROM collection_members WHERE asset_id = ?",
        (dst, src),
    )


def _delete_asset(con: sqlite3.Connection, asset_id: str) -> None:
    """Delete *asset_id* and everything keyed to it. Explicit per table
    rather than relying on the FK cascade alone, because segments (FTS5)
    cannot carry a foreign key."""
    con.execute("DELETE FROM segments WHERE asset_id = ?", (asset_id,))
    con.execute("DELETE FROM faces WHERE asset_id = ?", (asset_id,))
    con.execute("DELETE FROM favorites WHERE asset_id = ?", (asset_id,))
    con.execute("DELETE FROM collection_members WHERE asset_id = ?", (asset_id,))
    con.execute("DELETE FROM locations WHERE asset_id = ?", (asset_id,))
    con.execute("DELETE FROM assets WHERE id = ?", (asset_id,))


def _location_count(con: sqlite3.Connection, asset_id: str) -> int:
    return con.execute(
        "SELECT COUNT(*) FROM locations WHERE asset_id = ?", (asset_id,)
    ).fetchone()[0]


def _refresh_existing_location(
    con: sqlite3.Connection, path: str, row: sqlite3.Row
) -> tuple[str, str | None]:
    """ensure_asset's branch for a path that already has a locations row (D8).

    Compares the live (size, mtime_ns) to the stored ones. Match, or a stat
    failure, or a file under the D6 floor: return the asset untouched with
    no further IO. Mismatch: re-fingerprint. Same fingerprint: only the stat
    columns were stale, refresh them. The asset never had a fingerprint
    (legacy row, or registered while offline/tiny): claim this one for it,
    or, if another asset already owns these bytes, this was a duplicate
    registration and it merges into that asset (the D11 backfill rule).
    Different fingerprint: the path now holds different bytes, so THIS
    location re-points to the asset for the new bytes (found or created); if
    the old asset is left with no locations it was replaced in place, its
    favorites and memberships carry over, it is deleted, and its id is
    returned as the second element so the caller can remove its chunks.
    """
    asset_id = row["asset_id"]
    st = stat_location(path)
    if st is None or st["size"] < MIN_FINGERPRINT_SIZE:
        return asset_id, None
    if st["size"] == row["size"] and st["mtime_ns"] == row["mtime_ns"]:
        return asset_id, None
    fp = _fingerprint_readable(path, st)
    if fp is None:
        return asset_id, None
    now = _now_iso()
    con.execute("BEGIN IMMEDIATE")
    try:
        asset = con.execute(
            "SELECT id, fingerprint FROM assets WHERE id = ?", (asset_id,)
        ).fetchone()
        current = _asset_for_path(con, path)
        if asset is None or current != asset_id:
            # Another writer re-keyed this path while we were hashing; its
            # answer stands.
            con.commit()
            return (current or asset_id), None
        if asset["fingerprint"] == fp:
            _update_location_stat(con, path, st, now)
            con.commit()
            return asset_id, None
        if asset["fingerprint"] is None:
            holder = con.execute(
                "SELECT id FROM assets WHERE fingerprint = ?", (fp,)
            ).fetchone()
            if holder is None:
                con.execute(
                    "UPDATE assets SET fingerprint = ? WHERE id = ?", (fp, asset_id)
                )
                _update_location_stat(con, path, st, now)
                con.commit()
                return asset_id, None
            _merge_assets(con, asset_id, holder["id"])
            _update_location_stat(con, path, st, now)
            con.commit()
            return holder["id"], asset_id
        new_id = _asset_for_fingerprint_or_create(con, fp, now)
        con.execute(
            "UPDATE locations SET asset_id = ?, size = ?, mtime_ns = ?, inode = ?, dev = ?, "
            "last_seen_at = ?, missing_since = NULL WHERE path = ?",
            (new_id, st["size"], st["mtime_ns"], st["inode"], st["dev"], now, path),
        )
        _drop_stale_missing_rows(con, new_id, path)
        replaced = None
        if _location_count(con, asset_id) == 0:
            _carry_selections(con, asset_id, new_id)
            _delete_asset(con, asset_id)
            replaced = asset_id
        con.commit()
        return new_id, replaced
    except BaseException:
        con.rollback()
        raise


def ensure_asset_ex(path: str, *, root: str | Path | None = None) -> tuple[str, str | None]:
    """Register or refresh *path* and return (asset_id, replaced_asset_id).

    *path* must already be in resolved absolute string form. With no
    locations row yet: stat, fingerprint (when readable and at least
    MIN_FINGERPRINT_SIZE), then find-or-create the asset for those bytes and
    attach the path (see _register_location). With an existing row: the D8
    stat comparison, re-fingerprinting only when size or mtime changed (see
    _refresh_existing_location). *root*, when given, sets the new location's
    folder label via folder_for.

    replaced_asset_id is non-None only when the old asset at this path no
    longer exists: it was replaced in place by different bytes (its
    favorites and memberships carried to the new asset), or it was a
    never-fingerprinted duplicate that merged into the asset owning the
    bytes. Either way the caller must remove or re-key that id's Chroma
    chunks. Plain ensure_asset drops this second value.
    """
    con = connect()
    try:
        row = con.execute(
            "SELECT asset_id, size, mtime_ns FROM locations WHERE path = ?", (path,)
        ).fetchone()
        if row is not None:
            return _refresh_existing_location(con, path, row)
        return _register_location(con, path, root), None
    finally:
        con.close()


def ensure_asset(path: str, *, root: str | Path | None = None) -> str:
    """Return the asset id for *path*, registering it if needed. See
    ensure_asset_ex for the full rules; this drops the replaced-asset
    signal, so use ensure_asset_ex where Chroma chunks must follow."""
    return ensure_asset_ex(path, root=root)[0]


def asset_for_path(path: str) -> str | None:
    """Return the asset id whose location is *path*, or None if the path is
    not registered. Pure lookup, no disk IO."""
    con = connect()
    try:
        return _asset_for_path(con, path)
    finally:
        con.close()


def _locations_for(con: sqlite3.Connection, asset_id: str) -> list[dict]:
    rows = con.execute(
        f"SELECT {_LOCATION_SELECT} FROM locations WHERE asset_id = ? ORDER BY path",
        (asset_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def locations_for(asset_id: str) -> list[dict]:
    """Return *asset_id*'s locations rows as dicts, sorted by path (empty
    for an unknown or unlocated asset)."""
    con = connect()
    try:
        return _locations_for(con, asset_id)
    finally:
        con.close()


def get_asset(asset_id: str) -> dict | None:
    """Return every assets column for *asset_id* (plus `asset_id` as an
    alias of `id`) and `locations`, its location dicts sorted by path; None
    for an unknown id."""
    con = connect()
    try:
        row = con.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        if row is None:
            return None
        asset = dict(row)
        asset["asset_id"] = asset["id"]
        asset["locations"] = _locations_for(con, asset_id)
        return asset
    finally:
        con.close()


def _pick_primary(locations: list[dict], prefer) -> str | None:
    """Choose the path the UI shows for an asset: lowest *prefer* rank
    (app.py ranks connected-and-present before offline before missing) or,
    with no ranker, a location not flagged missing before a flagged one;
    ties broken by path sort so the answer is stable across calls."""
    if not locations:
        return None

    def key(loc: dict):
        if prefer is not None:
            rank = prefer(loc["path"])
        else:
            rank = 0 if loc["missing_since"] is None else 1
        return (rank, loc["path"])

    return min(locations, key=key)["path"]


def _paths_for_assets(
    con: sqlite3.Connection, asset_ids: list[str], prefer=None
) -> dict[str, str | None]:
    ids = list(dict.fromkeys(asset_ids))
    grouped: dict[str, list[dict]] = {i: [] for i in ids}
    for i in range(0, len(ids), _IN_CLAUSE_CHUNK):
        chunk = ids[i : i + _IN_CLAUSE_CHUNK]
        placeholders = ", ".join("?" for _ in chunk)
        for row in con.execute(
            f"SELECT path, asset_id, missing_since FROM locations "
            f"WHERE asset_id IN ({placeholders})",
            chunk,
        ).fetchall():
            grouped[row["asset_id"]].append(dict(row))
    return {i: _pick_primary(locs, prefer) for i, locs in grouped.items()}


def primary_path(asset_id: str, *, prefer=None) -> str | None:
    """Return the path the UI should show for *asset_id*, or None when it
    has no location. *prefer*, when given, maps a path to an int rank
    (lower wins); without it a location not flagged missing wins. Ties
    break by path sort. See _pick_primary."""
    con = connect()
    try:
        return _paths_for_assets(con, [asset_id], prefer)[asset_id]
    finally:
        con.close()


def paths_for_assets(asset_ids, *, prefer=None) -> dict[str, str | None]:
    """Batched primary_path: {asset_id: path or None} for every id given
    (unknown ids map to None), one chunked query instead of one per hit."""
    ids = list(asset_ids)
    if not ids:
        return {}
    con = connect()
    try:
        return _paths_for_assets(con, ids, prefer)
    finally:
        con.close()


def _attach_files(con: sqlite3.Connection, rows: list[dict]) -> list[dict]:
    """Give each asset-keyed row a `file` = the asset's primary path (None
    when the asset has no location), the compatibility shape every reader
    of segments/faces/favorites/members returns."""
    if not rows:
        return rows
    paths = _paths_for_assets(con, [r["asset_id"] for r in rows])
    for r in rows:
        r["file"] = paths.get(r["asset_id"])
    return rows


def attach_location(
    asset_id: str,
    path: str,
    *,
    folder: str | None = None,
    size: int | None = None,
    mtime_ns: int | None = None,
    inode: int | None = None,
    dev: int | None = None,
) -> None:
    """Add *path* as a location of *asset_id* with the given stat columns
    (the caller already stat'd it; this does no disk IO beyond the D10
    samefile check). Re-spells an existing same-file location of the asset
    instead of inserting (D10). If *path* already belongs to this asset its
    columns are refreshed; if to a DIFFERENT asset, ValueError (use relocate
    or merge_assets to decide which identity wins). Unknown asset: ValueError.
    """
    st = {"size": size, "mtime_ns": mtime_ns, "inode": inode, "dev": dev}
    now = _now_iso()
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            if con.execute("SELECT 1 FROM assets WHERE id = ?", (asset_id,)).fetchone() is None:
                raise ValueError(f"unknown asset {asset_id!r}")
            current = _asset_for_path(con, path)
            if current is not None and current != asset_id:
                raise ValueError(
                    f"{path!r} is already a location of a different asset ({current})"
                )
            if current == asset_id:
                con.execute(
                    "UPDATE locations SET folder = COALESCE(?, folder), size = COALESCE(?, size), "
                    "mtime_ns = COALESCE(?, mtime_ns), inode = COALESCE(?, inode), "
                    "dev = COALESCE(?, dev), last_seen_at = ?, missing_since = NULL WHERE path = ?",
                    (folder, size, mtime_ns, inode, dev, now, path),
                )
            elif not _fold_spelling_variant(con, asset_id, path, folder, st, now):
                _insert_location(con, asset_id, path, folder, st, now)
            con.commit()
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def detach_location(path: str) -> None:
    """Delete the locations row for *path*. The asset stays, even with zero
    locations left (an unlocated asset keeps its derived data until
    delete_asset or the prune flow decides otherwise). No-op for an unknown
    path."""
    con = connect()
    try:
        con.execute("DELETE FROM locations WHERE path = ?", (path,))
        con.commit()
    finally:
        con.close()


def _relocate(
    con: sqlite3.Connection, old_path: str, new_path: str, new_folder: str | None
) -> bool:
    """relocate's body on an open connection. Raises ValueError, before any
    write, when *new_path* is a location of a different asset than
    *old_path* (or of any asset when *old_path* is unregistered): folding a
    move onto another clip's path would silently fuse two identities.
    Returns whether a row moved."""
    src = _asset_for_path(con, old_path)
    tgt = _asset_for_path(con, new_path)
    if tgt is not None and (src is None or tgt != src):
        raise ValueError(
            f"cannot relocate onto {new_path!r}: it is already a location of another asset"
        )
    if src is None:
        return False
    if tgt is not None:
        # Same asset already lives at the target (a copy was registered
        # there first): the old row is the redundant one.
        if new_path != old_path:
            con.execute("DELETE FROM locations WHERE path = ?", (old_path,))
        if new_folder is not None:
            con.execute(
                "UPDATE locations SET folder = ? WHERE path = ?", (new_folder, new_path)
            )
        return True
    con.execute(
        "UPDATE locations SET path = ?, folder = COALESCE(?, folder) WHERE path = ?",
        (new_path, new_folder, old_path),
    )
    return True


def relocate(old_path: str, new_path: str, new_folder: str | None = None) -> bool:
    """Move one location from *old_path* to *new_path*: an UPDATE of the
    path (and of the folder label when *new_folder* is given). Nothing keyed
    by asset changes, which is the whole point of the model. Same asset
    already at *new_path*: the old row is dropped. A different asset at
    *new_path*: ValueError before any write. Returns whether a row moved
    (False for an unregistered *old_path*)."""
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            changed = _relocate(con, old_path, new_path, new_folder)
            con.commit()
            return changed
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def mark_missing(paths, at: str) -> None:
    """Flag each of *paths* as not found at *at* (ISO time). Keeps an
    earlier missing_since if one is already set, so the hint records when
    the file was FIRST missed. Never deletes: missing is a hint for counts
    and the prune flow, not a verdict."""
    paths = list(paths)
    if not paths:
        return
    con = connect()
    try:
        con.executemany(
            "UPDATE locations SET missing_since = COALESCE(missing_since, ?) WHERE path = ?",
            [(at, p) for p in paths],
        )
        con.commit()
    finally:
        con.close()


def mark_present(
    paths,
    *,
    size: int | None = None,
    mtime_ns: int | None = None,
    inode: int | None = None,
    dev: int | None = None,
    at: str | None = None,
) -> None:
    """Record that a location was seen on disk: clears missing_since, sets
    last_seen_at to *at* (now when omitted) and refreshes whichever stat
    columns are given (None keeps the stored value). *paths* is one path or
    an iterable of paths sharing the same values; the reconcile pass calls
    it per path with that path's fresh stat."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [os.fspath(paths)]
    paths = list(paths)
    if not paths:
        return
    at = at or _now_iso()
    con = connect()
    try:
        con.executemany(
            "UPDATE locations SET size = COALESCE(?, size), mtime_ns = COALESCE(?, mtime_ns), "
            "inode = COALESCE(?, inode), dev = COALESCE(?, dev), last_seen_at = ?, "
            "missing_since = NULL WHERE path = ?",
            [(size, mtime_ns, inode, dev, at, p) for p in paths],
        )
        con.commit()
    finally:
        con.close()


def missing_locations() -> list[dict]:
    """Return every location flagged missing (missing_since not NULL) as a
    dict, sorted by path."""
    con = connect()
    try:
        rows = con.execute(
            f"SELECT {_LOCATION_SELECT} FROM locations WHERE missing_since IS NOT NULL "
            "ORDER BY path"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def locations_under(root: str) -> list[dict]:
    """Return the location dicts whose path is *root* or nested beneath it
    (os.sep-boundary match, so "/a/shoot" never swallows "/a/shoot-2"),
    sorted by path."""
    con = connect()
    try:
        rows = con.execute(f"SELECT {_LOCATION_SELECT} FROM locations ORDER BY path").fetchall()
        return [dict(r) for r in rows if _path_under(r["path"], root)]
    finally:
        con.close()


def unlocated_assets() -> list[str]:
    """Return the ids of assets with no locations row at all, sorted."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT id FROM assets WHERE NOT EXISTS "
            "(SELECT 1 FROM locations WHERE locations.asset_id = assets.id) ORDER BY id"
        ).fetchall()
        return [r["id"] for r in rows]
    finally:
        con.close()


def orphan_assets(is_gone) -> list[str]:
    """Return the ids of assets whose EVERY location satisfies *is_gone*
    (a predicate on the path), plus assets with no location at all.

    app.py passes a predicate that is True only for a path missing under a
    connected, readable root, so a single offline location (drive not
    mounted) keeps its asset out of this list: offline is never orphaned.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT a.id AS id, l.path AS path FROM assets a "
            "LEFT JOIN locations l ON l.asset_id = a.id ORDER BY a.id, l.path"
        ).fetchall()
    finally:
        con.close()
    by_asset: dict[str, list[str]] = {}
    for row in rows:
        by_asset.setdefault(row["id"], [])
        if row["path"] is not None:
            by_asset[row["id"]].append(row["path"])
    return [aid for aid, paths in by_asset.items() if all(is_gone(p) for p in paths)]


def delete_asset(asset_id: str) -> None:
    """Delete *asset_id* with its locations, segments, faces, favorites and
    collection memberships. No-op for an unknown id. The caller removes the
    asset's Chroma chunks."""
    con = connect()
    try:
        _delete_asset(con, asset_id)
        con.commit()
    finally:
        con.close()


def assets_in_folder(folder: str | None) -> set[str]:
    """Return the ids of assets with at least one location whose folder
    label is *folder* or nested beneath it (D16: any location puts the asset
    in scope), or every located asset when *folder* is None."""
    con = connect()
    try:
        rows = con.execute("SELECT asset_id, folder FROM locations").fetchall()
    finally:
        con.close()
    if folder is None:
        return {r["asset_id"] for r in rows}
    return {r["asset_id"] for r in rows if _folder_in_scope(r["folder"], folder)}


def _merge_assets(con: sqlite3.Connection, src_id: str, dst_id: str) -> None:
    """merge_assets' body on an open connection (D3). Locations move to dst;
    per-pass flags OR; dst's NULL metadata (and fingerprint) backfill from
    src; favorites and memberships union and dedupe; dst keeps its own
    segments per source and its faces, taking src's only where it has none
    (so text and detections are never doubled); src is deleted."""
    if src_id == dst_id:
        raise ValueError("Cannot merge an asset into itself")
    src = con.execute("SELECT * FROM assets WHERE id = ?", (src_id,)).fetchone()
    dst = con.execute("SELECT * FROM assets WHERE id = ?", (dst_id,)).fetchone()
    if src is None or dst is None:
        raise ValueError("Both assets must exist to merge")
    con.execute("UPDATE locations SET asset_id = ? WHERE asset_id = ?", (dst_id, src_id))
    adopt_fp = None
    if dst["fingerprint"] is None and src["fingerprint"] is not None:
        adopt_fp = src["fingerprint"]
        con.execute("UPDATE assets SET fingerprint = NULL WHERE id = ?", (src_id,))
    con.execute(
        "UPDATE assets SET "
        "fingerprint = COALESCE(fingerprint, ?), "
        "ocr_done = MAX(COALESCE(ocr_done, 0), ?), "
        "speech_done = MAX(COALESCE(speech_done, 0), ?), "
        "faces_done = MAX(COALESCE(faces_done, 0), ?), "
        "duration = COALESCE(duration, ?), captured_at = COALESCE(captured_at, ?), "
        "captured_approx = COALESCE(captured_approx, ?), width = COALESCE(width, ?), "
        "height = COALESCE(height, ?), phash = COALESCE(phash, ?), "
        "indexed_at = COALESCE(indexed_at, ?) WHERE id = ?",
        (
            adopt_fp,
            int(bool(src["ocr_done"])),
            int(bool(src["speech_done"])),
            int(bool(src["faces_done"])),
            src["duration"],
            src["captured_at"],
            src["captured_approx"],
            src["width"],
            src["height"],
            src["phash"],
            src["indexed_at"],
            dst_id,
        ),
    )
    _carry_selections(con, src_id, dst_id)
    sources = [
        r["source"]
        for r in con.execute(
            "SELECT DISTINCT source FROM segments WHERE asset_id = ?", (src_id,)
        ).fetchall()
    ]
    for source in sources:
        dst_has = con.execute(
            "SELECT 1 FROM segments WHERE asset_id = ? AND source = ? LIMIT 1",
            (dst_id, source),
        ).fetchone()
        if dst_has is None:
            con.execute(
                "UPDATE segments SET asset_id = ? WHERE asset_id = ? AND source = ?",
                (dst_id, src_id, source),
            )
    dst_faces = con.execute(
        "SELECT 1 FROM faces WHERE asset_id = ? LIMIT 1", (dst_id,)
    ).fetchone()
    if dst_faces is None:
        con.execute("UPDATE faces SET asset_id = ? WHERE asset_id = ?", (dst_id, src_id))
    _delete_asset(con, src_id)


def merge_assets(src_id: str, dst_id: str) -> None:
    """Fold asset *src_id* into *dst_id* (D3) in one transaction: src's
    locations move to dst, per-pass flags are OR'ed, dst's NULL metadata and
    fingerprint backfill from src, favorites and collection memberships are
    unioned and deduped, dst keeps its own segments (per source) and faces
    and takes src's only where it has none, and src is deleted.

    Returns nothing. The CALLER must re-key or remove src's Chroma chunks
    (store.rekey_asset when dst has none, store.remove_asset otherwise):
    this module never touches the vector store. Raises ValueError on a
    self-merge or an unknown id.
    """
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            _merge_assets(con, src_id, dst_id)
            con.commit()
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


# --- Files (path-in compatibility layer) -----------------------------------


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
    root: str | Path | None = None,
) -> None:
    """Record the metadata pass's result for *path*: the registration point
    for a clip. Calls ensure_asset(path, root=root) first (so a brand new
    path gets its asset and location, and a changed file is re-keyed per
    D8), then writes the metadata columns onto the asset and the folder
    label onto the location. *folder* defaults to folder_for(path, root)
    when a root is given. Idempotent: re-running for the same path updates
    in place, never duplicates. Never touches the fingerprint (that is
    ensure_asset's and set_fingerprint's job)."""
    asset_id = ensure_asset(path, root=root)
    if folder is None and root is not None:
        folder = folder_for(path, root)
    con = connect()
    try:
        con.execute(
            "UPDATE assets SET duration = ?, captured_at = ?, captured_approx = ?, width = ?, "
            "height = ?, phash = ?, indexed_at = ? WHERE id = ?",
            (duration, captured_at, captured_approx, width, height, phash, indexed_at, asset_id),
        )
        con.execute("UPDATE locations SET folder = ? WHERE path = ?", (folder, path))
        con.commit()
    finally:
        con.close()


def get_file(path: str) -> dict | None:
    """Return the clip at *path* as a dict: every assets column (with
    `asset_id` in place of `id`) merged with the location's `path` and
    `folder`. None if the path has no location row."""
    con = connect()
    try:
        row = con.execute(
            "SELECT a.*, l.path AS path, l.folder AS folder FROM locations l "
            "JOIN assets a ON a.id = l.asset_id WHERE l.path = ?",
            (path,),
        ).fetchone()
        if row is None:
            return None
        clip = dict(row)
        clip["asset_id"] = clip.pop("id")
        return clip
    finally:
        con.close()


def has_file(path: str) -> bool:
    """Return whether *path* has a locations row (skip-existing check)."""
    con = connect()
    try:
        return _asset_for_path(con, path) is not None
    finally:
        con.close()


def set_fingerprint(path: str, fingerprint: str) -> str | None:
    """Record *fingerprint* for the asset at *path* and return the id of the
    asset that ends up carrying it.

    A no-op returning None when *path* has no location row (the same
    row-must-exist contract as _mark_pass_done: the backfill only ever
    fingerprints a registered clip). If ANOTHER asset already carries this
    fingerprint the two are the same bytes registered twice, so this asset
    merges into that one (D11; see merge_assets) and the survivor's id is
    returned; the caller re-keys or removes the merged asset's chunks.
    """
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            asset_id = _asset_for_path(con, path)
            if asset_id is None:
                con.commit()
                return None
            holder = con.execute(
                "SELECT id FROM assets WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
            if holder is not None and holder["id"] != asset_id:
                _merge_assets(con, asset_id, holder["id"])
                con.commit()
                return holder["id"]
            con.execute(
                "UPDATE assets SET fingerprint = ? WHERE id = ?", (fingerprint, asset_id)
            )
            con.commit()
            return asset_id
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def get_fingerprint(path: str) -> str | None:
    """Return the fingerprint of the asset at *path*, or None if the path is
    unregistered or its asset has not been fingerprinted yet. Both cases
    mean "compute it" to the metadata pass, so they collapse here."""
    con = connect()
    try:
        row = con.execute(
            "SELECT a.fingerprint FROM locations l JOIN assets a ON a.id = l.asset_id "
            "WHERE l.path = ?",
            (path,),
        ).fetchone()
        return row["fingerprint"] if row is not None else None
    finally:
        con.close()


def files_missing_fingerprint() -> list[str]:
    """Return the location paths whose asset has a NULL fingerprint, sorted:
    the backfill set (legacy rows, and files registered while unreadable).
    Ordered by path so a caller processing the backlog has deterministic
    progress."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT l.path FROM locations l JOIN assets a ON a.id = l.asset_id "
            "WHERE a.fingerprint IS NULL ORDER BY l.path"
        ).fetchall()
        return [r["path"] for r in rows]
    finally:
        con.close()


def fingerprint_map() -> dict[str, list[str]]:
    """Return non-NULL fingerprint -> sorted list of the location paths
    carrying it. Assets without a location, and NULL fingerprints, are
    omitted (they cannot participate in a path match)."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT a.fingerprint AS fingerprint, l.path AS path FROM assets a "
            "JOIN locations l ON l.asset_id = a.id WHERE a.fingerprint IS NOT NULL "
            "ORDER BY a.fingerprint, l.path"
        ).fetchall()
    finally:
        con.close()
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(row["fingerprint"], []).append(row["path"])
    return grouped


def _mark_pass_done(path: str, column: str) -> None:
    """Set *column* (one of _PER_PASS_TRACKING_COLUMNS) to 1 on the asset at
    *path*. A no-op if *path* has no location row: there is nothing to mark
    done, and this never registers a path (see upsert_file for that)."""
    if column not in _PER_PASS_TRACKING_COLUMNS:
        raise ValueError(f"unknown pass column {column!r}")
    con = connect()
    try:
        con.execute(
            f"UPDATE assets SET {column} = 1 WHERE id = "
            "(SELECT asset_id FROM locations WHERE path = ?)",
            (path,),
        )
        con.commit()
    finally:
        con.close()


def _is_pass_done(path: str, column: str) -> bool:
    """Return whether *column* is set on the asset at *path*; False if the
    path is unregistered."""
    if column not in _PER_PASS_TRACKING_COLUMNS:
        raise ValueError(f"unknown pass column {column!r}")
    con = connect()
    try:
        row = con.execute(
            f"SELECT a.{column} AS flag FROM locations l JOIN assets a ON a.id = l.asset_id "
            "WHERE l.path = ?",
            (path,),
        ).fetchone()
        return bool(row["flag"]) if row is not None else False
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
    """Return the distinct non-null folder labels across locations, sorted.

    Used by GET /api/folders and the folder-scope control, so it only lists
    folders that actually have at least one registered clip.
    """
    con = connect()
    try:
        rows = con.execute(
            "SELECT DISTINCT folder FROM locations WHERE folder IS NOT NULL ORDER BY folder"
        ).fetchall()
        return [row["folder"] for row in rows]
    finally:
        con.close()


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


def files_in_folder(folder: str | None) -> list[str]:
    """Return the location paths whose folder label is in scope for
    *folder* (the folder itself or nested beneath it), or every location
    path when *folder* is None.

    Filtered in Python over one small read rather than with SQL LIKE, so the
    scope rule stays byte-identical to _folder_in_scope (no LIKE-wildcard
    escaping subtleties for folder names containing % or _).
    """
    con = connect()
    try:
        rows = con.execute("SELECT path, folder FROM locations ORDER BY path").fetchall()
    finally:
        con.close()
    if folder is None:
        return [row["path"] for row in rows]
    return [row["path"] for row in rows if _folder_in_scope(row["folder"], folder)]


# --- Segments (OCR and transcript text) --------------------------------------


def add_segment(file: str, *, start: float, end: float, source: str, text: str) -> None:
    """Record one OCR or transcript segment for the asset at *file*.
    *source* is 'ocr' or 'speech'. Raises ValueError if *file* has no
    location row (never auto-registers)."""
    con = connect()
    try:
        asset_id = _require_asset(con, file)
        con.execute(
            'INSERT INTO segments (asset_id, start, "end", source, text) VALUES (?, ?, ?, ?, ?)',
            (asset_id, start, end, source, text),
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
    """Return segments whose text matches *query*, optionally filtered by
    source. Each row carries `asset_id` and `file` (the asset's primary
    path, None if it has no location) plus start, end, source, text.

    Uses FTS5 MATCH when available, otherwise a case-insensitive LIKE scan
    over the fallback plain table. The FTS5 path never raises on malformed
    query syntax: *query* is converted to a safe, fully-quoted MATCH string
    (see _fts5_match_query) and, as a final safety net, a MATCH that FTS5
    still cannot parse is treated as no match rather than propagating.
    """
    con = connect()
    try:
        if _segments_uses_fts5(con):
            match_query = _fts5_match_query(query)
            if not match_query:
                return []
            sql = (
                'SELECT asset_id, start, "end", source, text FROM segments '
                "WHERE segments MATCH ?"
            )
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
        else:
            sql = (
                'SELECT asset_id, start, "end", source, text FROM segments '
                "WHERE text LIKE ? ESCAPE '\\'"
            )
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params = [f"%{escaped}%"]
            if source is not None:
                sql += " AND source = ?"
                params.append(source)
            rows = con.execute(sql, params).fetchall()
        return _attach_files(con, [dict(r) for r in rows])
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

_FACE_SELECT = "id, asset_id, t, x, y, w, h, det_score, embedding"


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
    """Record one face detection for the asset at *file* at *t* seconds. The
    bbox is in frame fractions (resolution-independent), *det_score* is the
    detector's confidence, and *embedding* is the opaque identity vector.
    Raises ValueError if *file* has no location row."""
    con = connect()
    try:
        asset_id = _require_asset(con, file)
        con.execute(
            "INSERT INTO faces (asset_id, t, x, y, w, h, det_score, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (asset_id, t, x, y, w, h, det_score, embedding),
        )
        con.commit()
    finally:
        con.close()


def all_faces() -> list[dict]:
    """Return every stored face detection (embedding bytes included), each
    with `asset_id` and `file` = primary path.

    Search brute-forces cosine over the whole table (tens of MB at this
    library's scale), so one full read per query is the deliberate design;
    ordered by id so repeat reads are deterministic.
    """
    con = connect()
    try:
        rows = con.execute(f"SELECT {_FACE_SELECT} FROM faces ORDER BY id").fetchall()
        return _attach_files(con, [dict(r) for r in rows])
    finally:
        con.close()


# SQLite's default variable limit is 999; IN-clause reads chunk their
# parameter lists well under it so a large library (or a large cluster's
# face_ids) never trips "too many SQL variables".
_IN_CLAUSE_CHUNK = 500


def _faces_in_chunks(con: sqlite3.Connection, column: str, values: list) -> list[dict]:
    """Read faces rows whose *column* ("asset_id" or "id") is IN *values*,
    chunking the IN list (see _IN_CLAUSE_CHUNK) and returning the union
    ordered by id, so ids and ordering are stable across reads regardless
    of chunk boundaries.

    Values are de-duplicated first (order-preserving): SQL IN already
    collapses duplicates within one chunk, but the same value landing in two
    different chunks would return its rows twice.
    """
    if column not in ("asset_id", "id"):
        raise ValueError(f"unsupported faces column {column!r}")
    values = list(dict.fromkeys(values))
    rows: list[dict] = []
    for i in range(0, len(values), _IN_CLAUSE_CHUNK):
        chunk = values[i : i + _IN_CLAUSE_CHUNK]
        placeholders = ", ".join("?" for _ in chunk)
        rows.extend(
            dict(r)
            for r in con.execute(
                f"SELECT {_FACE_SELECT} FROM faces WHERE {column} IN ({placeholders})",
                chunk,
            ).fetchall()
        )
    rows.sort(key=lambda r: r["id"])
    return rows


def _asset_ids_for_paths(con: sqlite3.Connection, paths: list[str]) -> list[str]:
    """Resolve location paths to their distinct asset ids (chunked IN)."""
    paths = list(dict.fromkeys(paths))
    ids: list[str] = []
    for i in range(0, len(paths), _IN_CLAUSE_CHUNK):
        chunk = paths[i : i + _IN_CLAUSE_CHUNK]
        placeholders = ", ".join("?" for _ in chunk)
        ids.extend(
            r["asset_id"]
            for r in con.execute(
                f"SELECT asset_id FROM locations WHERE path IN ({placeholders})", chunk
            ).fetchall()
        )
    return list(dict.fromkeys(ids))


def faces_for_files(files) -> list[dict]:
    """Return every stored detection for the assets at the given paths,
    embedding bytes included, ordered by id (the stable handle enrollment
    and crops reference), each with `asset_id` and `file` = primary path.
    Paths with no location, or assets with no detections, contribute
    nothing."""
    files = list(files)
    if not files:
        return []
    con = connect()
    try:
        ids = _asset_ids_for_paths(con, files)
        if not ids:
            return []
        return _attach_files(con, _faces_in_chunks(con, "asset_id", ids))
    finally:
        con.close()


def faces_by_ids(ids) -> list[dict]:
    """Return the detections with the given ids, ordered by id, each with
    `asset_id` and `file`; unknown ids are simply absent (callers that must
    reject them compare the returned ids against what they asked for)."""
    ids = list(ids)
    if not ids:
        return []
    con = connect()
    try:
        return _attach_files(con, _faces_in_chunks(con, "id", ids))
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
    scope-blind). A person with no photo rows contributes their stored mean
    embedding instead, the same fallback person search uses; a person with
    neither is omitted (nothing to match against)."""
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


# --- Removal, renames, folder relabeling -----------------------------------


def clear_footage_data() -> None:
    """Wipe everything derived from footage (D14): assets, locations,
    segments, faces, favorites and collection members.

    Used when the user switches Brolly to a different folder (the "replace"
    behavior). Deliberately keeps the person library (persons +
    person_photos): an enrolled face is a reusable identity, not footage,
    and re-indexing the new folder re-detects faces to match against it.
    Collection *names* are kept too (emptied of members) so a user's bins
    survive a folder switch. skipped_files/force_index stay: they describe
    paths, not derived data. The caller wipes the vector store.
    """
    con = connect()
    try:
        for table in ("collection_members", "favorites", "faces", "segments", "locations", "assets"):
            con.execute(f"DELETE FROM {table}")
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
    """Delete every location under *root* (the folder itself or nested
    beneath it), then delete the assets that were left with no location,
    returning THOSE asset ids so the caller drops their vectors (D14). An
    asset with another location elsewhere survives with all its data: the
    same bytes still exist in the library.
    """
    root = str(Path(root).resolve())
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            rows = con.execute("SELECT path, asset_id FROM locations").fetchall()
            hit = [(r["path"], r["asset_id"]) for r in rows if _path_under(r["path"], root)]
            if not hit:
                con.commit()
                return []
            con.executemany("DELETE FROM locations WHERE path = ?", [(p,) for p, _ in hit])
            deleted: list[str] = []
            for asset_id in sorted({a for _, a in hit}):
                if _location_count(con, asset_id) == 0:
                    _delete_asset(con, asset_id)
                    deleted.append(asset_id)
            con.commit()
            return deleted
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def remove_file(path: str) -> str | None:
    """Detach *path* from its asset; if that leaves the asset with no
    location, delete the asset and everything keyed to it and return its id
    (so the caller removes its vectors). Returns None when the asset
    survives through another location, or when *path* was unregistered.
    Deliberately leaves skipped_files and force_index untouched: those track
    a path's length-limit status independent of whether it is indexed.
    """
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            asset_id = _asset_for_path(con, path)
            if asset_id is None:
                con.commit()
                return None
            con.execute("DELETE FROM locations WHERE path = ?", (path,))
            deleted = None
            if _location_count(con, asset_id) == 0:
                _delete_asset(con, asset_id)
                deleted = asset_id
            con.commit()
            return deleted
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def list_paths() -> list[str]:
    """Every registered location path, so a caller can check which ones
    still exist on disk."""
    con = connect()
    try:
        rows = con.execute("SELECT path FROM locations ORDER BY path").fetchall()
    finally:
        con.close()
    return [row["path"] for row in rows]


def _repoint_path_tables(
    con: sqlite3.Connection, path: str, new_path: str, new_folder: str | None
) -> None:
    """Move *path*'s skipped_files/force_index rows to *new_path*: the
    length-limit status is a property of the path, so it follows a rename.
    UPDATE OR IGNORE keeps an existing target row; the stale source row (left
    behind only on that collision) then goes."""
    if new_folder is not None:
        con.execute(
            "UPDATE OR IGNORE skipped_files SET path = ?, folder = ? WHERE path = ?",
            (new_path, new_folder, path),
        )
    else:
        con.execute(
            "UPDATE OR IGNORE skipped_files SET path = ? WHERE path = ?", (new_path, path)
        )
    con.execute("DELETE FROM skipped_files WHERE path = ?", (path,))
    con.execute(
        "UPDATE OR IGNORE force_index SET path = ? WHERE path = ?", (new_path, path)
    )
    con.execute("DELETE FROM force_index WHERE path = ?", (path,))


def rename_file(old_path: str, new_path: str, new_folder: str | None = None) -> bool:
    """Re-point one clip from *old_path* to *new_path*: relocate its
    location row (metadata, fingerprint, per-pass flags, favorites,
    memberships, segments and faces are all keyed by asset and never move)
    and re-point its skipped_files/force_index rows too. *new_folder*, when
    given, replaces the folder label; when None the label is left alone.
    Returns whether a location moved; skipped/force rows follow the rename
    even when no location exists.

    Raises ValueError, BEFORE any write, when *new_path* is already a
    location of a different asset: folding a move onto an occupied path
    would fuse two distinct clips. Deliberate folder-level merges still
    exist, via rename_under_root.
    """
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            changed = _relocate(con, old_path, new_path, new_folder)
            _repoint_path_tables(con, old_path, new_path, new_folder)
            con.commit()
            return changed
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()


def rename_under_root_ex(old_root: str, new_root: str) -> dict:
    """rename_under_root with the merge detail: returns {"pairs": [(old,
    new)], "merged": [(src_asset_id, dst_asset_id)]}. A pair whose target
    is already a location of the SAME asset drops the old row; of a
    DIFFERENT asset, merge_assets(old asset, target asset) folds the two
    (D12) and the pair is listed in "merged" so the caller can re-key or
    remove the merged asset's Chroma chunks. Never raises on the path PK."""
    prefix = old_root.rstrip(os.sep) + os.sep
    new_prefix = new_root.rstrip(os.sep) + os.sep

    def _new_for(p: str) -> str:
        return new_prefix + p[len(prefix):] if p != old_root else new_root

    pairs: list[tuple[str, str]] = []
    merged: list[tuple[str, str]] = []
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            rows = con.execute("SELECT path FROM locations").fetchall()
            olds = sorted({r["path"] for r in rows if _path_under(r["path"], old_root)})
            for old in olds:
                new = _new_for(old)
                # Re-read per iteration: an earlier merge in this loop may
                # have re-homed this row onto another asset.
                src = _asset_for_path(con, old)
                if src is None:
                    continue
                tgt = _asset_for_path(con, new)
                if tgt is None:
                    con.execute("UPDATE locations SET path = ? WHERE path = ?", (new, old))
                elif tgt == src:
                    con.execute("DELETE FROM locations WHERE path = ?", (old,))
                else:
                    _merge_assets(con, src, tgt)
                    merged.append((src, tgt))
                    con.execute("DELETE FROM locations WHERE path = ?", (old,))
                pairs.append((old, new))
            # skipped/force rows (never-indexed long clips) still live under
            # the old root; sweep them too.
            for table in ("skipped_files", "force_index"):
                left = con.execute(f"SELECT path FROM {table}").fetchall()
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
        except BaseException:
            con.rollback()
            raise
    finally:
        con.close()
    return {"pairs": pairs, "merged": merged}


def rename_under_root(old_root: str, new_root: str) -> list[tuple[str, str]]:
    """Rewrite every location path under *old_root* to live under
    *new_root* (plus skipped/force rows). Folder labels are untouched: they
    are relative to the root, and a renamed root preserves the files'
    relative layout exactly. Returns the (old, new) pairs. A target already
    registered merges instead of duplicating (D12); use rename_under_root_ex
    to learn which assets merged so their chunks can follow.
    """
    return rename_under_root_ex(old_root, new_root)["pairs"]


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


def reroot_folders(root: str) -> int:
    """Re-label the folder value of every location under *root* to be
    relative to *root*, returning how many rows changed.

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
        rows = con.execute("SELECT path, folder FROM locations").fetchall()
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
            con.executemany("UPDATE locations SET folder = ? WHERE path = ?", updates)
            con.commit()
            changed = len(updates)
    finally:
        con.close()
    return changed


# --- Skipped files and force-index (length-limit handling) ------------------
#
# skipped_files tracks videos the indexer discovered but did not index
# because they exceed the user's configured length limit, so the UI can show
# what was left out. force_index tracks paths the user explicitly chose to
# "index anyway" despite that limit, so a re-run indexes them instead of
# skipping them again. Both stay path-keyed (D15): a path's length-limit
# status is a property of the path the indexer walked, not of whatever asset
# is registered for it, and neither remove_folder nor remove_file touches them.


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
    """Return located assets longer than *max_seconds* as {asset_id, path,
    folder, duration}, ordered by path, where path is the asset's primary
    location and folder that location's label.

    Used by the re-index retroactive cleanup: when the length limit is turned
    on (or lowered), clips already in the library that now exceed it must be
    dropped from search. Only assets with a recorded duration greater than
    the limit are returned; a NULL/0 duration (never probed) is never swept,
    the same "only skip clips we can prove are over the limit" rule the
    indexer's _length_blocked uses. Assets with no location are omitted
    (nothing to tidy from disk, and D15's force_index exemption is per path).
    """
    con = connect()
    try:
        assets = con.execute(
            "SELECT id, duration FROM assets WHERE duration IS NOT NULL AND duration > ?",
            (max_seconds,),
        ).fetchall()
        if not assets:
            return []
        primaries = _paths_for_assets(con, [a["id"] for a in assets])
        out = []
        for a in assets:
            path = primaries.get(a["id"])
            if path is None:
                continue
            folder = con.execute(
                "SELECT folder FROM locations WHERE path = ?", (path,)
            ).fetchone()["folder"]
            out.append(
                {
                    "asset_id": a["id"],
                    "path": path,
                    "folder": folder,
                    "duration": float(a["duration"]),
                }
            )
        out.sort(key=lambda r: r["path"])
        return out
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


# --- Aggregate counts ---------------------------------------------------


def counts() -> dict:
    """Return {"files": n, "segments": n, "ocr": n, "speech": n}, where
    files is the number of assets with at least one location (an unlocated
    asset is not a clip the user can see)."""
    con = connect()
    try:
        files_n = con.execute("SELECT COUNT(DISTINCT asset_id) FROM locations").fetchone()[0]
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
# restart the same way indexed metadata does. Members are keyed by asset, so
# a favorite follows the clip through a move and applies to every copy of the
# same bytes. Every created_at/added_at timestamp is generated server-side
# with _now_iso(), never trusted from a caller.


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


def _require_asset_id(con: sqlite3.Connection, asset_id: str) -> str:
    """Raise ValueError unless *asset_id* exists (asset-keyed writers must
    never create an asset as a side effect, D23)."""
    if con.execute("SELECT 1 FROM assets WHERE id = ?", (asset_id,)).fetchone() is None:
        raise ValueError(f"unknown asset {asset_id!r}")
    return asset_id


def add_asset_to_collection(
    collection_id: int, asset_id: str, timecode: float | None = None
) -> None:
    """Add *asset_id* to *collection_id* at *timecode*. Idempotent (the
    UNIQUE (collection_id, asset_id) constraint makes a repeat a no-op that
    keeps the first row). Raises ValueError for an unknown asset."""
    con = connect()
    try:
        _require_asset_id(con, asset_id)
        con.execute(
            "INSERT OR IGNORE INTO collection_members(collection_id, asset_id, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, asset_id, timecode, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def add_to_collection(collection_id: int, file: str, timecode: float | None = None) -> None:
    """Add the asset at *file* to *collection_id* at *timecode* (or None).
    Idempotent: adding the same clip twice creates no duplicate. Raises
    ValueError if *file* has no location row (never auto-registers)."""
    con = connect()
    try:
        asset_id = _require_asset(con, file)
    finally:
        con.close()
    add_asset_to_collection(collection_id, asset_id, timecode)


def remove_asset_from_collection(collection_id: int, asset_id: str) -> None:
    """Remove *asset_id* from *collection_id*. A no-op if not a member."""
    con = connect()
    try:
        con.execute(
            "DELETE FROM collection_members WHERE collection_id = ? AND asset_id = ?",
            (collection_id, asset_id),
        )
        con.commit()
    finally:
        con.close()


def remove_from_collection(collection_id: int, file: str) -> None:
    """Remove the asset at *file* from *collection_id*. A no-op if it was
    never a member or *file* is unregistered."""
    con = connect()
    try:
        asset_id = _asset_for_path(con, file)
        if asset_id is None:
            return
        con.execute(
            "DELETE FROM collection_members WHERE collection_id = ? AND asset_id = ?",
            (collection_id, asset_id),
        )
        con.commit()
    finally:
        con.close()


def get_collection_members(collection_id: int) -> list[dict]:
    """Return *collection_id*'s members as {asset_id, file, timecode,
    added_at} (file = the asset's primary path, None if unlocated), ordered
    by added_at ascending (earliest-added first), same ordering convention
    as a collection built up over time would expect to browse."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT asset_id, timecode, added_at FROM collection_members "
            "WHERE collection_id = ? ORDER BY added_at",
            (collection_id,),
        ).fetchall()
        return _attach_files(con, [dict(r) for r in rows])
    finally:
        con.close()


def add_favorite_asset(asset_id: str) -> None:
    """Mark *asset_id* as a favorite. Idempotent: re-favoriting keeps the
    original added_at (INSERT OR IGNORE against the PK, not an upsert).
    Raises ValueError for an unknown asset."""
    con = connect()
    try:
        _require_asset_id(con, asset_id)
        con.execute(
            "INSERT OR IGNORE INTO favorites(asset_id, added_at) VALUES (?, ?)",
            (asset_id, _now_iso()),
        )
        con.commit()
    finally:
        con.close()


def add_favorite(file: str) -> None:
    """Mark the asset at *file* as a favorite. Idempotent: favoriting an
    already-favorited clip leaves its existing added_at untouched. Raises
    ValueError if *file* has no location row (never auto-registers)."""
    con = connect()
    try:
        asset_id = _require_asset(con, file)
    finally:
        con.close()
    add_favorite_asset(asset_id)


def remove_favorite_asset(asset_id: str) -> None:
    """Unmark *asset_id* as a favorite. A no-op if it was never favorited."""
    con = connect()
    try:
        con.execute("DELETE FROM favorites WHERE asset_id = ?", (asset_id,))
        con.commit()
    finally:
        con.close()


def remove_favorite(file: str) -> None:
    """Unmark the asset at *file* as a favorite. A no-op if it was never
    favorited or *file* is unregistered."""
    con = connect()
    try:
        asset_id = _asset_for_path(con, file)
        if asset_id is None:
            return
        con.execute("DELETE FROM favorites WHERE asset_id = ?", (asset_id,))
        con.commit()
    finally:
        con.close()


def is_favorite_asset(asset_id: str) -> bool:
    """Return whether *asset_id* is currently favorited."""
    con = connect()
    try:
        row = con.execute("SELECT 1 FROM favorites WHERE asset_id = ?", (asset_id,)).fetchone()
        return row is not None
    finally:
        con.close()


def is_favorite(file: str) -> bool:
    """Return whether the asset at *file* is currently favorited (False for
    an unregistered path)."""
    con = connect()
    try:
        row = con.execute(
            "SELECT 1 FROM favorites f JOIN locations l ON l.asset_id = f.asset_id "
            "WHERE l.path = ?",
            (file,),
        ).fetchone()
        return row is not None
    finally:
        con.close()


def list_favorites() -> list[dict]:
    """Return every favorite as {asset_id, file, added_at} (file = the
    asset's primary path, None if unlocated), most recently favorited
    first, matching how a user browsing favorites wants to see their latest
    picks up top."""
    con = connect()
    try:
        rows = con.execute(
            "SELECT asset_id, added_at FROM favorites ORDER BY added_at DESC"
        ).fetchall()
        return _attach_files(con, [dict(r) for r in rows])
    finally:
        con.close()
