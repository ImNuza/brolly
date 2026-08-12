"""Batch-export every clip that matches an enrolled person (or a face id).

Listing reuses the same face-match threshold as People search. Placement modes:

- copy (default): shutil.copy2 into the destination folder
- hardlink: os.link when same volume, else copy with a note
- zip: one zip archive of the source files (stored, not recompressed video)
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

# Placement modes the API accepts.
MODES = ("copy", "hardlink", "zip")


def human_bytes(n: int | float) -> str:
    """Format a byte count for the UI (e.g. 1.4 GB)."""
    n = float(n)
    for unit, label in (
        (1024**4, "TB"),
        (1024**3, "GB"),
        (1024**2, "MB"),
        (1024, "KB"),
    ):
        if n >= unit:
            return f"{n / unit:.1f} {label}"
    return f"{int(n)} B"


def file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def place_file(src: Path, dest_dir: Path, *, mode: str) -> tuple[Path, str]:
    """Place *src* into *dest_dir* according to *mode* (copy or hardlink).

    Returns (dest_path, method) where method is "copy" or "hardlink".
    """
    if mode not in ("copy", "hardlink"):
        raise ValueError(f"place_file mode must be copy or hardlink, got {mode!r}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = _unique_path(dest_dir, src.name)
    if mode == "hardlink":
        try:
            os.link(src, dest)
            return dest, "hardlink"
        except OSError:
            # Cross-device or unsupported FS: fall back to a real copy.
            shutil.copy2(src, dest)
            return dest, "copy"
    shutil.copy2(src, dest)
    return dest, "copy"


def write_zip(sources: list[Path], zip_path: Path) -> Path:
    """Write *sources* into *zip_path* (ZIP_STORED; video is already compressed)."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid clobbering an existing archive with the same name.
    zip_path = _unique_path(zip_path.parent, zip_path.name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        used_names: set[str] = set()
        for src in sources:
            name = src.name
            if name in used_names:
                stem, suf = src.stem, src.suffix
                n = 1
                while f"{stem} ({n}){suf}" in used_names:
                    n += 1
                name = f"{stem} ({n}){suf}"
            used_names.add(name)
            zf.write(src, arcname=name)
    return zip_path


def _unique_path(dest_dir: Path, filename: str) -> Path:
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


def export_files(
    sources: list[Path],
    destination: Path,
    *,
    mode: str = "copy",
    zip_name: str | None = None,
) -> dict:
    """Export *sources* into *destination* using *mode*.

    For copy/hardlink, *destination* is the folder that receives files.
    For zip, *destination* is the folder that receives the zip file named
    *zip_name* (default ``export.zip``).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not sources:
        raise ValueError("No files to export")

    destination = destination.expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        raise ValueError("Destination must be a folder")

    if mode == "zip":
        zname = zip_name or "export.zip"
        if not zname.lower().endswith(".zip"):
            zname = zname + ".zip"
        # Sanitize to a single path segment.
        zname = Path(zname).name or "export.zip"
        out = write_zip(sources, destination / zname)
        total = sum(file_size(p) or 0 for p in sources)
        return {
            "ok": True,
            "mode": "zip",
            "path": str(out.resolve()),
            "count": len(sources),
            "total_bytes": total,
            "total_human": human_bytes(total),
            "methods": {"zip": 1},
        }

    methods: dict[str, int] = {"copy": 0, "hardlink": 0}
    placed: list[str] = []
    errors: list[dict] = []
    total = 0
    for src in sources:
        try:
            dest, method = place_file(src, destination, mode=mode)
            methods[method] = methods.get(method, 0) + 1
            placed.append(str(dest))
            total += file_size(src) or 0
        except OSError as exc:
            errors.append({"file": str(src), "error": str(exc)})

    return {
        "ok": True,
        "mode": mode,
        "path": str(destination.resolve()),
        "count": len(placed),
        "total_bytes": total,
        "total_human": human_bytes(total),
        "methods": methods,
        "errors": errors,
        "files": placed,
    }
