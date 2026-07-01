"""Incremental metadata and perceptual-hash indexing pass.

Runs after the existing sentrysearch vector index, as its own stage, and
never loads the Qwen model: it only shells out to ffprobe and ffmpeg. This
keeps peak memory bounded (the 24GB ceiling is why qwen2b was chosen over
the 8B model), since this pass can run either standalone or right after the
resident search server's vector index without stacking a second model on
top of it.

For each video not yet recorded in the sidecar, this module probes duration,
resolution, and capture date with ffprobe, then computes a perceptual hash
(a dHash) from one representative mid-point frame. Results are written to
webui.sidecar so they can back folder scope, filters, duplicate grouping,
and highlights without re-reading source files at search time.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from shutil import which

from webui import sidecar

VIDEO_EXTENSIONS = (".mp4", ".mov")

# dHash parameters: downscale to (HASH_SIZE + 1) x HASH_SIZE grayscale, then
# compare each pixel to its right neighbor. 8x8 (64 bits, 16 hex chars) is a
# common, cheap default that tolerates minor recompression differences.
_HASH_SIZE = 8


def _ffprobe_bin() -> str:
    """Prefer a system ffprobe, fall back to the literal name.

    Mirrors app.py's _ffmpeg_bin(). Unlike ffmpeg, imageio-ffmpeg does not
    bundle ffprobe, so there is no bundled fallback to reach for; if ffprobe
    is not on PATH, callers will get a clear FileNotFoundError from
    subprocess when they try to run it.
    """
    exe = which("ffprobe")
    if exe:
        return exe
    return "ffprobe"


def _ffmpeg_bin() -> str:
    """Prefer a system ffmpeg, fall back to the bundled imageio-ffmpeg.

    Duplicated from app.py rather than imported, so this module has no
    dependency on the webui.app module (which loads FastAPI and, on import,
    would pull in more than this offline pass needs).
    """
    exe = which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def is_supported_video_file(name: str) -> bool:
    """Return whether *name* has a supported extension, case-insensitive."""
    return name.lower().endswith(VIDEO_EXTENSIONS)


def _ffprobe_json(path: Path) -> dict:
    """Run ffprobe on *path* and return its parsed JSON format/streams output."""
    proc = subprocess.run(
        [
            _ffprobe_bin(),
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _extract_duration(probe: dict) -> float:
    """Return the container duration in seconds, or 0.0 if not reported."""
    raw = (probe.get("format") or {}).get("duration")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _extract_resolution(probe: dict) -> tuple[int, int]:
    """Return (width, height) from the first video stream, or (0, 0)."""
    for stream in probe.get("streams") or []:
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            return width, height
    return 0, 0


def _extract_capture_date(probe: dict, path: Path) -> tuple[str, int]:
    """Return (captured_at ISO string, captured_approx flag).

    Prefers the container's creation_time tag (QuickTime/EXIF style,
    typically UTC). Falls back to the file's mtime and marks the result
    approximate, since mtime drifts whenever a file is copied.
    """
    tags = (probe.get("format") or {}).get("tags") or {}
    creation_time = tags.get("creation_time")
    if creation_time:
        return creation_time, 0
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return mtime.isoformat(), 1


def _extract_mid_frame(path: Path, out_path: Path, duration: float) -> bool:
    """Extract one representative frame at the clip's midpoint to *out_path*.

    Returns whether the extraction produced a file. A duration of 0 (probe
    failed to report one) still attempts a frame at t=0 rather than giving up,
    so a corrupt-metadata clip can still get a hash.
    """
    midpoint = max(0.0, duration / 2)
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-ss",
            str(midpoint),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={_HASH_SIZE + 1}:{_HASH_SIZE}",
            str(out_path),
        ],
        capture_output=True,
    )
    return out_path.exists()


def _dhash_from_image(image_path: Path) -> str:
    """Compute a difference hash (dHash) from an already-downscaled frame.

    Converts to grayscale, compares each pixel to its right neighbor, and
    packs the resulting bits into a hex string. Perceptually similar frames
    (e.g. near-duplicate takes) produce hashes with a small Hamming distance,
    which later grouping features compare cheaply without touching vectors.
    """
    from PIL import Image

    img = Image.open(image_path).convert("L")
    if img.size != (_HASH_SIZE + 1, _HASH_SIZE):
        img = img.resize((_HASH_SIZE + 1, _HASH_SIZE))
    # tobytes() (one byte per grayscale pixel) is stable across Pillow
    # versions, unlike getdata(), which Pillow has deprecated.
    pixels = img.tobytes()
    width = _HASH_SIZE + 1
    bits = []
    for row in range(_HASH_SIZE):
        offset = row * width
        for col in range(_HASH_SIZE):
            bits.append(pixels[offset + col] > pixels[offset + col + 1])
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{_HASH_SIZE * _HASH_SIZE // 4}x}"


def _compute_phash(path: Path, duration: float) -> str:
    """Return a dHash string for *path*, or "" if frame extraction fails."""
    with tempfile.TemporaryDirectory() as tmp:
        frame_path = Path(tmp) / "frame.png"
        if not _extract_mid_frame(path, frame_path, duration):
            return ""
        try:
            return _dhash_from_image(frame_path)
        except Exception:
            # A frame that fails to decode (e.g. an all-black or corrupt
            # extract) should not abort the whole indexing pass; the file
            # just gets an empty hash and can be retried on a later run.
            return ""


def probe_metadata(path: Path | str) -> dict:
    """Return {duration, width, height, captured_at, captured_approx, phash} for *path*."""
    path = Path(path)
    probe = _ffprobe_json(path)
    duration = _extract_duration(probe)
    width, height = _extract_resolution(probe)
    captured_at, captured_approx = _extract_capture_date(probe, path)
    phash = _compute_phash(path, duration)
    return {
        "duration": duration,
        "width": width,
        "height": height,
        "captured_at": captured_at,
        "captured_approx": captured_approx,
        "phash": phash,
    }


def _iter_video_files(root: Path):
    """Yield video files under *root*, sorted for deterministic progress."""
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and is_supported_video_file(p.name)
    ]
    files.sort()
    return files


def _folder_for(path: Path, root: Path) -> str:
    """Return the file's immediate parent, relative to *root*.

    Used later for folder scope and highlights. A file directly under root
    (no subfolder) gets "." to distinguish it from an unset value.
    """
    try:
        rel_parent = path.parent.relative_to(root)
    except ValueError:
        rel_parent = path.parent
    return str(rel_parent)


def run(root: str | Path, progress_cb=None) -> dict:
    """Walk *root* and record metadata and a perceptual hash for new files.

    Skips any file already present in the sidecar (incremental), so this is
    safe to re-run after every reindex, resuming where a prior run stopped.
    *progress_cb*, if given, is called with stage="metadata", done, total on
    every file processed (including skips and failures), so a caller can
    report progress without polling.

    A file that fails to probe (e.g. a truncated download, a renamed
    non-video file, or a 0-byte file with a video extension) is skipped
    rather than aborting the batch: the same resilience philosophy as
    _compute_phash, one level down, which returns an empty hash instead of
    raising on a bad frame. Returns {"done", "total", "failed"}; the failed
    count reflects files that raised and were skipped.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = _iter_video_files(root)
    total = len(all_files)
    done = 0
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        if not sidecar.has_file(resolved):
            try:
                meta = probe_metadata(path)
                sidecar.upsert_file(
                    resolved,
                    folder=_folder_for(path, root),
                    duration=meta["duration"],
                    captured_at=meta["captured_at"],
                    captured_approx=meta["captured_approx"],
                    width=meta["width"],
                    height=meta["height"],
                    phash=meta["phash"],
                    indexed_at=datetime.now(timezone.utc).isoformat(),
                )
            except Exception as exc:  # noqa: BLE001
                # A single unreadable file (bad extension on a non-video,
                # truncated download, 0-byte file, ...) must not abort the
                # rest of the batch or take down an already-succeeded vector
                # index alongside it; skip it and keep going.
                failed += 1
                print(f"[indexer_extra] skipping {path}: {exc}", file=sys.stderr)
        done += 1
        if progress_cb is not None:
            progress_cb(stage="metadata", done=done, total=total)
    return {"done": done, "total": total, "failed": failed}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m webui.indexer_extra <footage_root>")
        raise SystemExit(1)

    def _print_progress(stage: str, done: int, total: int) -> None:
        print(f"[{stage}] {done}/{total}")

    result = run(sys.argv[1], progress_cb=_print_progress)
    if result["failed"]:
        print(f"[indexer_extra] {result['failed']} file(s) failed and were skipped", file=sys.stderr)
