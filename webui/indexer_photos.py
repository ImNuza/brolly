"""Photo library index: scene vectors, metadata, faces, optional OCR.

Staged like the video pipeline so the on-device RAM budget stays familiar:

1. ``run_vectors`` loads Qwen, writes one ``embed_image`` vector per still
   into the photo Chroma collection, then the process exits.
2. ``run_metadata`` / ``run_faces`` / ``run_ocr`` never load Qwen.

Speech is a no-op: stills have no soundtrack. OCR defaults to off and only
marks ``ocr_done`` after a real process, same rule as video.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ExifTags

from webui import fingerprint, index_settings, media, sidecar
from webui.indexer_extra import (
    FACE_MIN_DET_SCORE,
    FACE_MIN_SIZE_FRAC,
    _detect_faces,
    _recognize_frame_text,
    load_face_analyzer,
)

# EXIF tags: DateTimeOriginal first, then the generic DateTime fallback.
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_DATETIME = 306
_HASH_SIZE = 8


def _folder_for(path: Path, root: Path) -> str:
    """Return the file's parent relative to *root*, or ``.`` at the root."""
    try:
        rel_parent = path.parent.relative_to(root)
    except ValueError:
        rel_parent = path.parent
    return str(rel_parent)


def _parse_exif_datetime(raw) -> str | None:
    """Turn a typical EXIF date string into an ISO timestamp, or None."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    candidates = [text]
    if len(text) >= 19:
        candidates.append(text[:19])
    for value in candidates:
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(value, fmt)
                return dt.replace(tzinfo=timezone.utc).isoformat()
            except ValueError:
                continue
    return None


def probe_photo_metadata(path: Path | str) -> dict:
    """Return dimensions, EXIF (or mtime) date, and a dHash for *path*."""
    path = Path(path)
    captured_at = None
    captured_approx = 1
    width = 0
    height = 0
    phash = ""
    with Image.open(path) as img:
        width, height = img.size
        exif = img.getexif()
        if exif:
            raw = exif.get(_EXIF_DATETIME_ORIGINAL)
            if raw is None:
                # Named lookup in case a Pillow build remaps the numeric tags.
                name_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                raw = name_map.get("DateTimeOriginal") or exif.get(_EXIF_DATETIME) or name_map.get("DateTime")
            parsed = _parse_exif_datetime(raw)
            if parsed:
                captured_at = parsed
                captured_approx = 0
        work = img.convert("L")
        work = work.resize((_HASH_SIZE + 1, _HASH_SIZE))
        pixels = work.tobytes()
        bits = []
        row_w = _HASH_SIZE + 1
        for row in range(_HASH_SIZE):
            offset = row * row_w
            for col in range(_HASH_SIZE):
                bits.append(pixels[offset + col] > pixels[offset + col + 1])
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        phash = f"{value:0{_HASH_SIZE * _HASH_SIZE // 4}x}"

    if not captured_at:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        captured_at = mtime.isoformat()
        captured_approx = 1
    return {
        "duration": 0.0,
        "width": width,
        "height": height,
        "captured_at": captured_at,
        "captured_approx": captured_approx,
        "phash": phash,
    }


def run_vectors(
    root: str | Path,
    *,
    model: str,
    progress_cb=None,
) -> dict:
    """Embed each still that is not already in the photo collection.

    Loads Qwen for this process only. One bad still is skipped; the batch
    continues. Returns ``{done, total, failed}``.
    """
    from sentrysearch.local_embedder import LocalEmbedder, normalize_model_key
    from sentrysearch.store import SentryStore

    root = Path(root).resolve()
    model = normalize_model_key(model)
    store = SentryStore(backend="local", model=model, media_kind="photo")
    embedder = LocalEmbedder(model)
    all_files = media.iter_photo_files(root)
    total = len(all_files)
    done = 0
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        try:
            if not store.is_indexed(resolved):
                embedding = embedder.embed_image(resolved)
                store.add_chunk(
                    store.make_chunk_id(resolved, 0.0),
                    embedding,
                    {
                        "source_file": resolved,
                        "start_time": 0.0,
                        "end_time": 0.0,
                    },
                )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[indexer_photos] vectors skipping {path}: {exc}", file=sys.stderr, flush=True)
        done += 1
        if progress_cb is not None:
            progress_cb(stage="vectors", done=done, total=total)
        else:
            print(f"Indexing file {done}/{total}", flush=True)
    return {"done": done, "total": total, "failed": failed}


def run_metadata(root: str | Path, progress_cb=None) -> dict:
    """Record photo sidecar rows (dimensions, EXIF date, phash, media_type).

    Incremental: a path that already has a files row is left alone except
    for a missing fingerprint backfill. Decode failures skip that file.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = media.iter_photo_files(root)
    total = len(all_files)
    done = 0
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        try:
            if not sidecar.has_file(resolved):
                meta = probe_photo_metadata(path)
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
                    media_type="photo",
                )
                sidecar.set_fingerprint(resolved, fingerprint.compute_fingerprint(path))
            elif sidecar.get_fingerprint(resolved) is None:
                sidecar.set_fingerprint(resolved, fingerprint.compute_fingerprint(path))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[indexer_photos] metadata skipping {path}: {exc}", file=sys.stderr)
        done += 1
        if progress_cb is not None:
            progress_cb(stage="metadata", done=done, total=total)
    return {"done": done, "total": total, "failed": failed}


def run_faces(root: str | Path, progress_cb=None) -> dict:
    """Run InsightFace on each still that is not yet faces_done.

    One image, not video frame sampling. A still with no faces is still
    marked done. Never loads Qwen.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = media.iter_photo_files(root)
    total = len(all_files)
    done = 0
    failed = 0
    analyzer = None
    for path in all_files:
        resolved = str(path.resolve())
        if not sidecar.is_faces_done(resolved):
            try:
                if analyzer is None:
                    analyzer = load_face_analyzer()
                for det in _detect_faces(analyzer, path):
                    if det["det_score"] < FACE_MIN_DET_SCORE:
                        continue
                    if det["h"] < FACE_MIN_SIZE_FRAC:
                        continue
                    sidecar.add_face(
                        resolved,
                        t=0.0,
                        x=det["x"],
                        y=det["y"],
                        w=det["w"],
                        h=det["h"],
                        det_score=det["det_score"],
                        embedding=np.asarray(det["embedding"], dtype=np.float32).tobytes(),
                    )
                if not sidecar.has_file(resolved):
                    sidecar.upsert_file(resolved, media_type="photo")
                sidecar.mark_faces_done(resolved)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[indexer_photos] faces skipping {path}: {exc}", file=sys.stderr)
        done += 1
        if progress_cb is not None:
            progress_cb(stage="faces", done=done, total=total)
    return {"done": done, "total": total, "failed": failed}


def run_ocr(root: str | Path, progress_cb=None) -> dict:
    """Optional whole-image OCR. Marks ocr_done only after a real process.

    Must not be called when the pass is off: skipped photos stay unmarked
    so a later enable can backfill the library.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = media.iter_photo_files(root)
    total = len(all_files)
    done = 0
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        if not sidecar.is_ocr_done(resolved):
            try:
                text = _recognize_frame_text(path).strip()
                if text:
                    sidecar.add_segment(
                        resolved, start=0.0, end=0.0, source="ocr", text=text
                    )
                if not sidecar.has_file(resolved):
                    sidecar.upsert_file(resolved, media_type="photo")
                sidecar.mark_ocr_done(resolved)
            except ImportError:
                raise
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[indexer_photos] ocr skipping {path}: {exc}", file=sys.stderr)
        done += 1
        if progress_cb is not None:
            progress_cb(stage="ocr", done=done, total=total)
    return {"done": done, "total": total, "failed": failed}


def _parse_args(argv: list[str]) -> tuple[str, dict]:
    """Split *argv* into the footage root and flags.

    ``--vectors`` runs only the scene-embed stage. ``--ocr`` / ``--no-ocr``
    follow the same stored-preference rule as video. ``--speech`` is
    accepted and ignored. ``--model`` selects the local scene model.
    """
    root = None
    vectors_only = False
    model = os.environ.get("BROLL_MODEL", "qwen2b")
    overrides: dict = {}
    args = list(argv)
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--vectors":
            vectors_only = True
        elif arg == "--model":
            i += 1
            if i >= len(args):
                print("Usage: --model requires a model key", file=sys.stderr)
                raise SystemExit(1)
            model = args[i]
        elif arg.startswith("--"):
            name = arg[2:]
            enabled = True
            if name.startswith("no-"):
                name, enabled = name[3:], False
            if name == "speech":
                # Accepted so brolly.sh can pass the same flags; stills have
                # no soundtrack so the pass is a documented no-op.
                pass
            elif name not in index_settings.OPTIONAL_PASSES:
                print(f"Unknown option: {arg}", file=sys.stderr)
                raise SystemExit(1)
            else:
                overrides[name] = enabled
        elif root is None:
            root = arg
        else:
            print(f"Unexpected extra argument: {arg}", file=sys.stderr)
            raise SystemExit(1)
        i += 1

    if root is None:
        print(
            "Usage: python -m webui.indexer_photos <footage_root> "
            "[--vectors] [--model qwen2b] [--ocr|--no-ocr] [--speech|--no-speech]",
            file=sys.stderr,
        )
        raise SystemExit(1)

    passes = index_settings.enabled_passes(index_settings.load())
    passes.update(overrides)
    return root, {
        "vectors_only": vectors_only,
        "model": model,
        "passes": passes,
    }


def main(argv: list[str]) -> None:
    """CLI entry: vectors-only, or metadata + optional OCR + faces."""
    root, opts = _parse_args(argv)

    def _print_progress(stage: str, done: int, total: int) -> None:
        print(f"[{stage}] {done}/{total}", flush=True)
        if stage == "vectors":
            print(f"Indexing file {done}/{total}", flush=True)

    def _print_summary(stage: str, result: dict) -> None:
        print(
            f"[{stage}] done={result['done']} total={result['total']} "
            f"failed={result['failed']}",
            flush=True,
        )
        if result["failed"]:
            print(
                f"[indexer_photos] {stage}: {result['failed']} file(s) failed "
                "and were skipped",
                file=sys.stderr,
            )

    if opts["vectors_only"]:
        print(f"[indexer_photos] passes: vectors (model={opts['model']})")
        _print_summary("vectors", run_vectors(root, model=opts["model"], progress_cb=_print_progress))
        return

    passes = opts["passes"]
    planned = ["metadata"]
    if passes.get("ocr"):
        planned.append("ocr")
    planned.append("faces")
    print(f"[indexer_photos] passes: {', '.join(planned)}")
    if passes.get("speech"):
        print("[indexer_photos] skipping: speech (stills have no soundtrack)")
    if not passes.get("ocr"):
        print(
            "[indexer_photos] skipping: ocr "
            "(enable in Settings, or pass --ocr)"
        )

    _print_summary("metadata", run_metadata(root, progress_cb=_print_progress))
    if passes.get("ocr"):
        try:
            _print_summary("ocr", run_ocr(root, progress_cb=_print_progress))
        except ImportError as exc:
            print(f"[indexer_photos] ocr unavailable, skipping: {exc}", file=sys.stderr)
    _print_summary("faces", run_faces(root, progress_cb=_print_progress))


if __name__ == "__main__":
    main(sys.argv[1:])
