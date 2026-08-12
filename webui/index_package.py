"""Export and import a portable Brolly index (vectors + sidecar).

An export is a folder you can copy with the footage SSD. It holds the SQLite
sidecar, Chroma scene vectors, and a small manifest (model name, clip counts,
footage roots). It does NOT include model weights or video files.

Import copies that folder into an index location (or uses it in place when the
source already is the destination) so another machine can search without
re-indexing, as long as the same scene model is installed and footage paths
still resolve (or relink runs).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from sentrysearch.store import default_db_path, detect_index
from webui import sidecar

MANIFEST_NAME = "brolly-index-manifest.json"
SCHEMA_VERSION = 1

# Files at the index root that travel with an export when present.
_ROOT_FILES = (
    sidecar.DB_FILENAME,
    "footage_roots.json",
    "index_settings.json",
    "settings.json",
)

# Optional dirs under the index root (chroma lives here for portable roots).
_VECTOR_DIRNAME = "db"


class IndexPackageError(ValueError):
    """User-facing validation or I/O failure for export/import."""


def index_root() -> Path:
    """Live durable index root (same as sidecar.data_dir)."""
    return sidecar.data_dir()


def vector_dir_for(root: Path | None = None) -> Path:
    """Chroma path for *root*, or the process-wide default when root is None."""
    if root is None:
        return default_db_path()
    # Portable layout: vectors always sit at <root>/db.
    return Path(root) / _VECTOR_DIRNAME


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sqlite_file_count(db_path: Path) -> int:
    if not db_path.is_file():
        return 0
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT COUNT(*) FROM files").fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()
    except sqlite3.Error:
        return 0


def _read_roots(root: Path) -> list[str]:
    path = root / "footage_roots.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text())
        if isinstance(raw, list):
            return [str(p) for p in raw if isinstance(p, str) and p.strip()]
    except (OSError, ValueError, TypeError):
        pass
    return []


def build_manifest(
    root: Path,
    *,
    model: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Describe the index at *root* for export or status."""
    root = Path(root)
    sqlite_path = root / sidecar.DB_FILENAME
    vec = vector_dir_for(root)
    # When root is the live default home layout, vectors may still be in the
    # legacy ~/.sentrysearch/db sibling; include that path in the manifest so
    # export knows where to copy from.
    if root.resolve() == index_root().resolve():
        vec = default_db_path()

    backend, detected_model = detect_index(vec)
    file_count = _sqlite_file_count(sqlite_path)
    roots = _read_roots(root)
    missing = [p for p in roots if not Path(p).is_dir()]

    payload = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": _utc_now_iso(),
        "model": model or detected_model or os.environ.get("BROLL_MODEL") or "qwen2b",
        "backend": backend or "local",
        "file_count": file_count,
        "footage_roots": roots,
        "missing_footage_roots": missing,
        "has_sqlite": sqlite_path.is_file(),
        "has_vectors": vec.is_dir() and any(vec.iterdir()) if vec.is_dir() else False,
        "vector_dirname": _VECTOR_DIRNAME,
    }
    if extra:
        payload.update(extra)
    return payload


def _copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def _copy_tree(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def export_index(
    destination: str | Path,
    *,
    model: str | None = None,
    source_root: Path | None = None,
) -> dict:
    """Copy the active (or given) index into *destination* with a manifest.

    *destination* is created if missing. Existing files there with the same
    names are replaced. Returns the written manifest plus paths.
    """
    dest = Path(destination).expanduser()
    src_root = Path(source_root) if source_root is not None else index_root()
    if not src_root.is_dir():
        raise IndexPackageError(f"Index folder is not there: {src_root}")

    sqlite_src = src_root / sidecar.DB_FILENAME
    if not sqlite_src.is_file():
        raise IndexPackageError(
            "Nothing to export yet: no index database in this location. "
            "Index some footage first."
        )

    # Live process may still use legacy chroma path when BROLL_DATA is default.
    if source_root is None and src_root.resolve() == index_root().resolve():
        vec_src = default_db_path()
    else:
        vec_src = vector_dir_for(src_root)

    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise IndexPackageError(f"Could not create export folder: {exc}") from exc

    try:
        _copy_file(sqlite_src, dest / sidecar.DB_FILENAME)
        for name in _ROOT_FILES:
            if name == sidecar.DB_FILENAME:
                continue
            f = src_root / name
            if f.is_file():
                _copy_file(f, dest / name)

        if vec_src.is_dir() and any(vec_src.iterdir()):
            _copy_tree(vec_src, dest / _VECTOR_DIRNAME)
        else:
            # Empty vector dir still marks a valid portable layout.
            (dest / _VECTOR_DIRNAME).mkdir(parents=True, exist_ok=True)

        manifest = build_manifest(dest, model=model)
        (dest / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    except OSError as exc:
        raise IndexPackageError(f"Export failed: {exc}") from exc

    return {
        "ok": True,
        "path": str(dest.resolve()),
        "manifest": manifest,
    }


def _looks_like_index(folder: Path) -> bool:
    if (folder / sidecar.DB_FILENAME).is_file():
        return True
    if (folder / MANIFEST_NAME).is_file():
        return True
    return False


def read_manifest(folder: Path) -> dict | None:
    path = folder / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text())
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def import_index(
    source: str | Path,
    *,
    destination: str | Path | None = None,
    model: str | None = None,
    in_place: bool = False,
) -> dict:
    """Import an exported index into *destination* (default: current index root).

    When *in_place* is True and *source* is already the destination, only
    validates and returns. When destination equals source after resolve, same.

    Returns manifest, destination path, and warnings (model mismatch, missing
    footage roots).
    """
    src = Path(source).expanduser()
    try:
        src = src.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise IndexPackageError(
            "That export folder is not there (is the drive connected?)"
        ) from exc
    if not src.is_dir():
        raise IndexPackageError("Import source must be a folder")
    if not _looks_like_index(src):
        raise IndexPackageError(
            "That folder does not look like a Brolly index export "
            f"(need {sidecar.DB_FILENAME} or {MANIFEST_NAME})"
        )

    dest = Path(destination).expanduser() if destination is not None else index_root()
    try:
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest.resolve()
    except OSError as exc:
        raise IndexPackageError(f"Could not open index location: {exc}") from exc

    same = src.resolve() == dest
    if same or in_place:
        manifest = read_manifest(src) or build_manifest(src, model=model)
        warnings = _import_warnings(manifest, model)
        return {
            "ok": True,
            "path": str(dest),
            "in_place": True,
            "manifest": manifest,
            "warnings": warnings,
        }

    sqlite_src = src / sidecar.DB_FILENAME
    if not sqlite_src.is_file():
        raise IndexPackageError(f"Export is missing {sidecar.DB_FILENAME}")

    try:
        _copy_file(sqlite_src, dest / sidecar.DB_FILENAME)
        for name in _ROOT_FILES:
            if name == sidecar.DB_FILENAME:
                continue
            f = src / name
            if f.is_file():
                _copy_file(f, dest / name)

        vec_src = src / _VECTOR_DIRNAME
        if vec_src.is_dir():
            _copy_tree(vec_src, dest / _VECTOR_DIRNAME)

        # Prefer shipped manifest; refresh counts after copy.
        shipped = read_manifest(src)
        manifest = build_manifest(dest, model=model or (shipped or {}).get("model"))
        if shipped:
            # Keep original export timestamp and declared model when present.
            if shipped.get("exported_at"):
                manifest["exported_at"] = shipped["exported_at"]
            if shipped.get("model") and not model:
                manifest["model"] = shipped["model"]
        (dest / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    except OSError as exc:
        raise IndexPackageError(f"Import failed: {exc}") from exc

    warnings = _import_warnings(manifest, model)
    return {
        "ok": True,
        "path": str(dest),
        "in_place": False,
        "manifest": manifest,
        "warnings": warnings,
    }


def _import_warnings(manifest: dict, current_model: str | None) -> list[str]:
    warnings: list[str] = []
    exported_model = manifest.get("model")
    active = current_model or os.environ.get("BROLL_MODEL")
    if exported_model and active and exported_model != active:
        warnings.append(
            f"This export was built with model {exported_model}; "
            f"this app is set to {active}. Scene search needs the same model."
        )
    missing = manifest.get("missing_footage_roots") or []
    if missing:
        warnings.append(
            "Some footage folders from the export are not mounted right now: "
            + ", ".join(missing[:5])
            + ("…" if len(missing) > 5 else "")
            + ". Plug the drive in, or use Re-index / relink after paths change."
        )
    roots = manifest.get("footage_roots") or []
    if roots:
        still_missing = [p for p in roots if not Path(p).is_dir()]
        if still_missing and not missing:
            warnings.append(
                "Footage paths in this index are not on disk yet. "
                "Mount the drive at the same path, or relink after it mounts elsewhere."
            )
    if not manifest.get("has_vectors", True):
        warnings.append(
            "No scene vectors found in this export. Scene search will be empty "
            "until you re-index."
        )
    return warnings


def summarize_location(root: Path | None = None, *, model: str | None = None) -> dict:
    """Status payload for the Settings panel."""
    root = Path(root) if root is not None else index_root()
    root = root.expanduser()
    default = Path.home() / ".sentrysearch" / "broll_data"
    try:
        root_resolved = str(root.resolve()) if root.exists() else str(root)
    except OSError:
        root_resolved = str(root)
    try:
        is_default = root.resolve() == default.resolve() if root.exists() else (
            str(root) == str(default) or str(root.resolve()) == str(default.resolve())
        )
    except OSError:
        is_default = str(root) == str(default)

    if root.is_dir():
        manifest = build_manifest(root, model=model)
        try:
            live = root.resolve() == index_root().resolve()
        except OSError:
            live = False
        vec = default_db_path() if live else vector_dir_for(root)
    else:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "file_count": 0,
            "footage_roots": [],
            "missing_footage_roots": [],
            "has_sqlite": False,
            "has_vectors": False,
            "model": model or os.environ.get("BROLL_MODEL") or "qwen2b",
        }
        vec = vector_dir_for(root)

    return {
        "path": root_resolved,
        "exists": root.is_dir(),
        "vector_path": str(vec),
        "default_path": str(default),
        "is_default": is_default,
        "manifest": manifest,
    }
