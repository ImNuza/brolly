"""Incremental metadata, perceptual-hash, OCR, transcript, and face indexing passes.

Runs after the existing sentrysearch vector index, as its own stage(s), and
never loads the Qwen model: it only shells out to ffprobe and ffmpeg, plus
(for OCR) the on-device Apple Vision recognizer via ocrmac, plus (for the
transcript pass) the on-device whisper.cpp binding via pywhispercpp. This
keeps peak memory bounded (the 24GB ceiling is why qwen2b was chosen over
the 8B model), since these passes can run either standalone or right after
the resident search server's vector index without stacking a second model
on top of it.

For each video whose asset has no metadata yet, run() probes duration,
resolution, and capture date with ffprobe, then computes a perceptual hash
(a dHash) from one representative mid-point frame. Results are written to
webui.sidecar so they can back folder scope, filters, duplicate grouping,
and highlights without re-reading source files at search time. The sidecar
models a clip as an asset (one set of bytes, identified by fingerprint) with
one or more locations (paths); metadata and the per-pass done flags live on
the asset, so a byte-identical copy of an indexed clip is attached to the
known asset and never re-probed, and a clip the vector indexer registered
first (an asset with a location but no metadata) is probed here.

Two files are never touched by any pass here: one whose resolved path is
not under the footage root (a symlink escaping the tree, D25) and one under
sidecar.MIN_FINGERPRINT_SIZE bytes (D6; a 0-byte export or a copy still in
flight), since neither may be registered as an asset.

run_ocr() is a separate, later stage: it samples frames at a fixed interval,
recognizes any on-screen text with Apple Vision (fully on-device, no
network), and stores non-empty recognized text with its timestamp in the
sidecar's segments table for on-screen-text search.

run_speech() is a later stage: it extracts each clip's audio to a 16 kHz
mono WAV and transcribes it with a local, resident Whisper model (fully
on-device, no network), storing each non-empty transcript segment with its
start/end time in the same sidecar segments table, for spoken-word search.

run_faces() is the final stage: it samples frames at a fixed interval,
detects faces with InsightFace buffalo_l (SCRFD-10GF detection + ArcFace
embeddings) via onnxruntime on CPU, fully on-device, and stores each
detection's identity embedding with its timestamp and bounding box in the
sidecar's faces table, for person search. The models download once
(~326MB) on first use; afterwards the pass is fully offline.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from shutil import which

import numpy as np
from ocrmac import ocrmac
from pywhispercpp.model import Model

from webui import fingerprint, sidecar

VIDEO_EXTENSIONS = (".mp4", ".mov")

# How often (in seconds) to sample a frame for OCR, from 0 up to the clip's
# duration. 2.0s balances catching on-screen text (lower-thirds, captions,
# signage) against runtime: a 30s clip samples ~15 frames, each running a
# local Vision recognition call.
OCR_FRAME_INTERVAL_SEC = 2.0

# OCR frames are downscaled to this width (height scales to preserve aspect
# ratio) before recognition. Text recognition does not need full resolution,
# and a smaller frame extracts and processes faster than the phash pass's
# tiny 9x8 thumbnail would be legible at (OCR needs enough pixels to read
# text, unlike the dHash comparison, which only needs relative brightness).
_OCR_FRAME_WIDTH = 640

# Default local Whisper model for the transcript pass, overridable via
# BROLL_WHISPER_MODEL. "base" is multilingual (not "base.en"), since footage
# language is not guaranteed to be English; pywhispercpp downloads it once
# on first use and caches it locally afterward.
_DEFAULT_WHISPER_MODEL = "base"

# Whisper.cpp reports segment timing in centiseconds (hundredths of a
# second), not seconds; every t0/t1 read from a Segment must be divided by
# this before being stored in the sidecar (which stores start/end in
# seconds, matching the OCR pass's timestamps).
_CENTISECONDS_PER_SECOND = 100.0

# How often (in seconds) to sample a frame for face detection. The same 2.0s
# cadence as OCR: b-roll subjects stay on screen for sustained stretches, so
# halving the interval mostly re-detects the same appearances while doubling
# a minutes-long pass. A person on screen for under ~2s can be missed; that
# trade-off is documented in the add-face-recognition design.
FACE_FRAME_INTERVAL_SEC = 2.0

# Face frames are downscaled to this width (height preserves aspect ratio)
# before detection. Wider than the OCR pass's 640: the detector internally
# works at 640x640, but small background faces in 4K footage survive the
# downscale to 1280 with more pixels than they would at 640, and extraction
# stays cheap.
_FACE_FRAME_WIDTH = 1280

# Detections below this detector confidence are dropped: blurry, occluded,
# or barely-there faces embed poorly and pollute person matching with noise.
# Calibrated on the real library (milestone 5): no junk observed across the
# 2,920 detections it kept.
FACE_MIN_DET_SCORE = 0.5

# Detections whose height is below this fraction of the frame are dropped:
# a face that small carries too few pixels for a reliable identity
# embedding. Calibrated alongside FACE_MIN_DET_SCORE and kept.
FACE_MIN_SIZE_FRAC = 0.03

# dHash parameters: downscale to (HASH_SIZE + 1) x HASH_SIZE grayscale, then
# compare each pixel to its right neighbor. 8x8 (64 bits, 16 hex chars) is a
# common, cheap default that tolerates minor recompression differences.
_HASH_SIZE = 8

# Matches a string that, once stripped, is entirely wrapped in a single pair
# of brackets, parentheses, or asterisks: Whisper's non-lexical sound
# annotations such as "[Music]", "[BLANK_AUDIO]", "[inaudible]",
# "(car engine starts)", and "*laughs*" all take this shape. Anchored at
# both ends (^...$) so a sentence that merely contains a bracket mid-string,
# e.g. "see [the] sign", is not matched: the string as a whole must start
# and end with the wrapping character, not just contain one somewhere.
_NON_SPEECH_MARKER_RE = re.compile(r"^[\[(\*].*[\])\*]$")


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
    """Return whether *name* is a supported video, case-insensitive.

    Hidden dotfiles are rejected, including the AppleDouble "._" sidecars macOS
    writes on exFAT/FAT/SMB/NAS volumes: they share the real clip's extension
    but are non-video stubs that ffprobe cannot read.
    """
    if name.startswith("."):
        return False
    return name.lower().endswith(VIDEO_EXTENSIONS)


# A healthy probe or single-frame extract finishes in well under a second;
# only a stalling drive (slow spin-up, a TCC-blocked mount that hangs reads
# at 0% CPU) keeps one alive for minutes. The timeout turns that hang into an
# ordinary per-file failure -- crucial now that rename recovery probes files
# during startup, which must never block indefinitely.
_PROBE_TIMEOUT_SECONDS = 30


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
        timeout=_PROBE_TIMEOUT_SECONDS,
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
    try:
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
            timeout=_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False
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


def _extract_frame_at(
    path: Path, out_path: Path, timestamp: float, width: int = _OCR_FRAME_WIDTH
) -> bool:
    """Extract one frame from *path* at *timestamp* seconds to *out_path*.

    Same ffmpeg-seek approach as _extract_mid_frame, generalized to an
    arbitrary timestamp instead of always the clip's midpoint, and
    downscaled to *width* (preserving aspect ratio) rather than the phash
    pass's tiny comparison thumbnail: OCR needs enough pixels to read text
    (the default _OCR_FRAME_WIDTH), and the faces pass passes its own wider
    _FACE_FRAME_WIDTH so small faces survive the downscale. Returns whether
    the extraction produced a file.
    """
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-ss",
            str(max(0.0, timestamp)),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-1",
            str(out_path),
        ],
        capture_output=True,
    )
    return out_path.exists()


def _recognize_frame_text(frame_path: Path) -> str:
    """Run Apple Vision on *frame_path* and return the joined recognized text.

    Fully on-device: ocrmac.OCR wraps the macOS Vision framework, so no
    frame or footage data ever leaves the machine. Joins every recognized
    text piece (ocrmac returns a list of (text, confidence, bbox) tuples)
    with a space, in the order Vision returns them, into one string per
    frame; run_ocr strips and empty-checks the result. This thin wrapper is
    also the seam tests monkeypatch to avoid depending on real Vision output.
    """
    results = ocrmac.OCR(str(frame_path)).recognize()
    pieces = [text for text, _confidence, _bbox in results]
    return " ".join(pieces)


def _sample_timestamps(
    duration: float, interval: float = OCR_FRAME_INTERVAL_SEC
) -> list[float]:
    """Return the frame timestamps to sample: 0, *interval*, 2 * *interval*,
    ... up to *duration*. Defaults to the OCR cadence; the faces pass passes
    FACE_FRAME_INTERVAL_SEC (currently the same value, tuned independently).

    A duration of 0 or less (probe failed to report one, or a 0-length
    clip) still samples a single frame at t=0 rather than sampling nothing,
    mirroring _extract_mid_frame's same tolerance for an unreported
    duration.
    """
    if duration <= 0:
        return [0.0]
    timestamps = []
    t = 0.0
    while t < duration:
        timestamps.append(t)
        t += interval
    return timestamps


def _ocr_file(path: Path, duration: float) -> None:
    """Sample frames across *path* and store any recognized on-screen text.

    Consecutive sampled frames with identical recognized text are stored
    only once (on-screen text, such as a lower-third or caption, typically
    persists across several sampled frames); a change in text, or text
    reappearing after a blank/different frame, is stored again. A frame
    with no legible text is simply skipped, not stored as an empty segment.
    Does not itself mark the file ocr_done; the caller (run_ocr) does that
    once this returns without raising, whether or not any text was found.
    """
    resolved = str(path.resolve())
    last_kept_text: str | None = None
    with tempfile.TemporaryDirectory() as tmp:
        frame_path = Path(tmp) / "frame.png"
        for t in _sample_timestamps(duration):
            if not _extract_frame_at(path, frame_path, t):
                continue
            text = _recognize_frame_text(frame_path).strip()
            if not text:
                continue
            if text == last_kept_text:
                continue
            sidecar.add_segment(resolved, start=t, end=t, source="ocr", text=text)
            last_kept_text = text


def _iter_video_files(root: Path):
    """Yield video files under *root*, sorted for deterministic progress.

    Dotfiles (including AppleDouble "._" stubs) are rejected by
    is_supported_video_file. Symlinks are followed by is_file(), so a link
    escaping the root is still yielded here; the passes drop it via
    _ineligible, which is where the resolved-path check belongs (it needs
    the resolved form the sidecar keys locations by).
    """
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and is_supported_video_file(p.name)
    ]
    files.sort()
    return files


def _ineligible(path: Path, resolved: str, root: Path) -> bool:
    """Return whether every pass must leave *path* alone (D25, then D6).

    D25: *resolved* not under *root* means a file symlink, or a symlinked
    directory, escapes the footage tree. Indexing it would read bytes from
    outside the folder the user chose and store a location no tracked root
    covers, so it is dropped before any probe. D6: a file smaller than
    sidecar.MIN_FINGERPRINT_SIZE (a 0-byte export, a placeholder, a Finder
    copy in its first instant) is never fingerprinted or registered by the
    sidecar, so no pass may give it a row either; the metadata pass would
    otherwise fail probing it every run, and the OCR/speech/faces passes
    would register a bare, fingerprint-less asset for it.

    Both are silent skips, not failures: the file still ticks progress
    (done reaches total), nothing is printed, and the failed count is left
    alone, because neither is an error in the file. A stat that raises (the
    file vanished between the walk and now) is deliberately NOT a skip: the
    pass's own probe then fails it and counts it, as before.
    """
    if not Path(resolved).is_relative_to(root):
        return True
    try:
        size = path.stat().st_size
    except OSError:
        return False
    return size < sidecar.MIN_FINGERPRINT_SIZE


def _register_if_new(resolved: str, root: Path) -> bool:
    """Give *resolved* a location row if it has none; return whether it did.

    The OCR, speech and faces passes can reach a clip before the metadata
    pass has (they run independently), and sidecar.add_segment/add_face
    refuse a path with no asset, so each pass registers the clip first. This
    goes through ensure_asset, never upsert_file: ensure_asset creates a
    bare asset (no metadata; run() fills that in later) or, when the bytes
    are already known, attaches the path to the existing asset, whereas
    upsert_file with no metadata would null that known asset's columns. The
    return value lets the caller re-check its done flag: a path attached to
    an asset another copy already covered is done, and must not be
    processed a second time (its segments/faces would duplicate).
    """
    if sidecar.has_file(resolved):
        return False
    sidecar.ensure_asset(resolved, root=root)
    return True


class _Progress:
    """Per-pass done/total bookkeeping behind the progress_cb contract.

    Every file the walk yields ticks exactly once, whether it was indexed,
    skipped (already done, over the length limit, ineligible) or failed, so
    a caller's progress reaches total and the returned done count equals
    the files walked. *progress_cb*, if given, is called with stage, done,
    total on every tick.
    """

    def __init__(self, stage: str, total: int, progress_cb) -> None:
        self.stage = stage
        self.total = total
        self.done = 0
        self._cb = progress_cb

    def tick(self) -> None:
        self.done += 1
        if self._cb is not None:
            self._cb(stage=self.stage, done=self.done, total=self.total)

    def result(self, failed: int) -> dict:
        return {"done": self.done, "total": self.total, "failed": failed}


def _length_blocked(
    duration: float, resolved: str, max_seconds: float, force_paths
) -> bool:
    """Return whether a clip should be skipped for being too long.

    A clip is blocked when a length limit is set (*max_seconds* > 0), the
    clip's *duration* exceeds it, and the user has NOT force-added this exact
    path. *force_paths* is the set of paths the user chose to "add anyway"
    despite the limit (or None when there are none). A duration of 0 (probe
    could not report one) is never blocked: we only skip clips we can prove
    are over the limit, never ones we simply failed to measure.
    """
    if not max_seconds or duration <= 0:
        return False
    if duration <= max_seconds:
        return False
    return resolved not in (force_paths or ())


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


def run(
    root: str | Path,
    progress_cb=None,
    *,
    max_seconds: float = 0.0,
    force_paths: set[str] | None = None,
) -> dict:
    """Walk *root* and record metadata and a perceptual hash for every clip
    whose asset lacks them.

    A file is probed when it has no location row yet, or when its asset's
    duration is NULL (the vector indexer or the reconcile pass registered it
    first, without metadata), or when its location has no folder label (a
    bare row another pass inserted). A file whose asset already carries
    metadata and a folder is never re-probed: that covers every clip a prior
    run finished, and a byte-identical copy of one (registration attaches
    the copy to the known asset, so it inherits the metadata), which keeps
    re-runs incremental and safe after every reindex. Such a clip only gets
    its fingerprint backfilled if that is still NULL (a row from before
    fingerprints existed). *progress_cb*, if given, is called with
    stage="metadata", done, total on every file walked (including skips and
    failures), so a caller can report progress without polling.

    New files are registered (sidecar.ensure_asset, which fingerprints the
    bytes and finds or creates their asset) BEFORE the full probe, so a copy
    of a known clip costs one fingerprint read instead of a frame
    extraction. Files that resolve outside *root* or are under the size
    floor are skipped silently first (see _ineligible).

    *max_seconds* (0 = no limit) is the "skip long videos" length limit: a new
    clip longer than it, unless its path is in *force_paths* (the user's "add
    anyway" set), is recorded in the sidecar's skipped_files list and not
    registered. As the authoritative walk, this stage is the one that
    maintains that list: a clip it decides to index is cleared from
    skipped_files, so a file that drops back under the limit (limit raised,
    or force-added) stops being reported as skipped. The vectors stage and
    the other extra stages honor the same limit but do not touch the list. A
    clip that already has a location row is not re-checked against the
    limit (as before); the reindex's long-clip tidy owns that case.

    A file that fails to probe (a truncated download, a renamed non-video
    file) is skipped rather than aborting the batch: the same resilience
    philosophy as _compute_phash, one level down, which returns an empty
    hash instead of raising on a bad frame. Returns {"done", "total",
    "failed"}; the failed count reflects files that raised and were skipped,
    never the silent ineligible skips.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = _iter_video_files(root)
    progress = _Progress("metadata", len(all_files), progress_cb)
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        if _ineligible(path, resolved, root):
            progress.tick()
            continue
        try:
            clip = sidecar.get_file(resolved)
            if clip is None:
                # A cheap duration probe first, so an over-limit clip is
                # recorded as skipped without being registered and without
                # paying for the phash frame extraction that the full
                # probe_metadata() also does.
                duration = _extract_duration(_ffprobe_json(path))
                if _length_blocked(duration, resolved, max_seconds, force_paths):
                    sidecar.record_skipped(
                        resolved, _folder_for(path, root), duration
                    )
                    progress.tick()
                    continue
                sidecar.unrecord_skipped(resolved)
                # Register (fingerprint + find-or-create the asset) before
                # the full probe: a copy of an already-indexed clip attaches
                # to that asset and inherits its metadata, so the re-read
                # below sees a complete clip and skips the probe.
                sidecar.ensure_asset(resolved, root=root)
                clip = sidecar.get_file(resolved)
            if clip["duration"] is None or clip["folder"] is None:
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
                    root=root,
                )
                if sidecar.get_fingerprint(resolved) is None:
                    # Registration normally fingerprints the file itself;
                    # this only fires for a row registered while the file
                    # was unreadable and readable now, so a later move of
                    # this clip is still recognised rather than re-indexed.
                    sidecar.set_fingerprint(resolved, fingerprint.compute_fingerprint(path))
            elif clip["fingerprint"] is None:
                # One-time backfill: a row indexed before fingerprints existed.
                # Its metadata is already recorded, so only the fingerprint is
                # computed (no re-probe). Guarded by the NULL check so a row
                # that already has one is never re-fingerprinted, keeping
                # repeat runs as cheap as the plain skip they were before.
                sidecar.set_fingerprint(resolved, fingerprint.compute_fingerprint(path))
        except Exception as exc:  # noqa: BLE001
            # A single unreadable file (bad extension on a non-video,
            # truncated download, ...) must not abort the rest of the batch
            # or take down an already-succeeded vector index alongside it;
            # skip it and keep going.
            failed += 1
            print(f"[indexer_extra] skipping {path}: {exc}", file=sys.stderr)
        progress.tick()
    return progress.result(failed)


def run_ocr(
    root: str | Path,
    progress_cb=None,
    *,
    max_seconds: float = 0.0,
    force_paths: set[str] | None = None,
) -> dict:
    """Walk *root* and record on-screen text (with timestamps) for files not
    yet marked ocr_done in the sidecar.

    Mirrors run()'s shape and resilience, as its own later stage: skips any
    file already ocr_done (incremental, so a full library can be re-run
    after every reindex without re-OCRing footage that has not changed),
    samples frames every OCR_FRAME_INTERVAL_SEC seconds, and stores each
    non-empty, non-duplicate recognized text via sidecar.add_segment. A file
    with no legible text anywhere is still marked ocr_done, so it is not
    retried every run; only a file that raises during probing, frame
    extraction, or recognition is left unmarked; per-file failure isolation
    guarantees. *progress_cb*, if given, is called with stage="ocr", done,
    total on every file processed (including skips and failures).

    This pass never loads the Qwen model: probing here is a lightweight
    ffprobe duration lookup (not the full probe_metadata(), which also
    computes a phash), and recognition is Apple Vision via ocrmac, entirely
    on-device. Runs independently of the metadata pass (it does not require
    run() to have already recorded a clip; it probes its own duration), but
    add_segment and mark_ocr_done only act on a registered path, so a file
    with no location row yet is registered first (see _register_if_new; a
    bare asset that run() later fills in, or an attachment to a known asset
    when the bytes match one). The done flag lives on the asset: a path
    that turns out to be a copy of an already-OCR'd clip is skipped once
    registered, not OCR'd again. Files outside *root* or under the size
    floor are skipped silently (see _ineligible). Returns {"done", "total",
    "failed"}.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = _iter_video_files(root)
    progress = _Progress("ocr", len(all_files), progress_cb)
    failed = 0
    for path in all_files:
        resolved = str(path.resolve())
        if _ineligible(path, resolved, root) or sidecar.is_ocr_done(resolved):
            progress.tick()
            continue
        try:
            duration = _extract_duration(_ffprobe_json(path))
            if _length_blocked(duration, resolved, max_seconds, force_paths):
                # Too long for the current limit (and not force-added):
                # leave it unmarked so raising the limit later still lets
                # this stage pick it up. The metadata stage owns the
                # user-visible skipped list.
                progress.tick()
                continue
            if _register_if_new(resolved, root) and sidecar.is_ocr_done(resolved):
                # Registration attached this path to an asset another copy
                # already covered; its text is already indexed.
                progress.tick()
                continue
            _ocr_file(path, duration)
            sidecar.mark_ocr_done(resolved)
        except Exception as exc:  # noqa: BLE001
            # Same resilience philosophy as run(): one unreadable or
            # unrecognizable file must not abort the rest of the OCR
            # batch. Leaving it unmarked (not calling mark_ocr_done)
            # means a later run retries it instead of silently losing
            # its on-screen text forever.
            failed += 1
            print(f"[indexer_extra] OCR skipping {path}: {exc}", file=sys.stderr)
        progress.tick()
    return progress.result(failed)


def _whisper_model_name() -> str:
    """Return the configured Whisper model name, honoring BROLL_WHISPER_MODEL.

    Read live (not cached at import time), matching sidecar.data_dir()'s
    pattern, so tests can set the env var via monkeypatch without needing to
    reload this module. Defaults to "base" (multilingual), since footage
    language is not guaranteed to be English.
    """
    return os.environ.get("BROLL_WHISPER_MODEL", _DEFAULT_WHISPER_MODEL)


def _extract_audio_wav(path: Path, out_path: Path) -> bool:
    """Extract *path*'s audio to a 16 kHz mono WAV at *out_path*.

    Returns whether the extraction produced a non-empty file. A clip with no
    audio stream at all makes ffmpeg either error out or emit a 0-byte file
    depending on the container; both are treated as "no usable audio" here
    rather than distinguished, since run_speech's caller treats them
    identically (no segments, but still mark_speech_done, and continue).
    """
    subprocess.run(
        [
            _ffmpeg_bin(),
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(out_path),
        ],
        capture_output=True,
    )
    return out_path.exists() and out_path.stat().st_size > 0


def _is_non_speech_marker(text: str) -> bool:
    """Return whether *text* is a non-lexical sound annotation rather than
    real speech, e.g. "[Music]", "[BLANK_AUDIO]", "[inaudible]",
    "(car engine starts)", or "*laughs*".

    Whisper emits these bracketed/parenthesized/asterisked annotations for
    non-speech audio (music, silence, background noise) instead of leaving
    the segment text empty, so an empty-text check alone does not catch
    them; storing them as searchable transcript segments would pollute
    lexical search with noise that was never spoken. An empty or
    whitespace-only string also counts as a marker, matching the existing
    "no real text" treatment elsewhere in this module. Deliberately
    conservative: only text that is entirely wrapped in one of these
    delimiters is flagged, so a real sentence that merely contains a
    bracket mid-string (e.g. "see [the] sign") is never treated as a
    marker. A plain module-level function (not nested, no side effects), so
    it stays importable and reusable by the controller's separate cleanup
    of already-stored noise segments.
    """
    stripped = text.strip()
    if not stripped:
        return True
    return bool(_NON_SPEECH_MARKER_RE.match(stripped))


def _transcribe_file(model, path: Path, resolved: str) -> None:
    """Extract *path*'s audio and store any transcribed segments via
    sidecar.add_segment, converting Whisper's centisecond t0/t1 to seconds.

    A clip with no usable audio (see _extract_audio_wav) simply stores no
    segments rather than raising, the same "no speech" outcome as a clip
    whose audio contains no intelligible words; this function returning
    normally either way is what lets run_speech's caller mark_speech_done
    unconditionally afterward. A segment whose text is empty or is a
    non-speech marker (see _is_non_speech_marker; e.g. Whisper's "[Music]"
    or "[BLANK_AUDIO]" annotations) is skipped the same way, since neither
    is intelligible speech worth indexing; a clip whose every segment is
    skipped for either reason still reaches the end of this function
    normally, so it is still marked speech_done, not retried every run. The
    temp WAV is always removed (try/finally), even if transcription raises,
    so a failed clip does not leak disk usage across a long batch run.
    """
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        try:
            if not _extract_audio_wav(path, wav_path):
                return
            segments = model.transcribe(str(wav_path))
            for seg in segments:
                text = seg.text.strip()
                if not text or _is_non_speech_marker(text):
                    continue
                start = seg.t0 / _CENTISECONDS_PER_SECOND
                end = seg.t1 / _CENTISECONDS_PER_SECOND
                sidecar.add_segment(resolved, start=start, end=end, source="speech", text=text)
        finally:
            wav_path.unlink(missing_ok=True)


def run_speech(
    root: str | Path,
    progress_cb=None,
    *,
    max_seconds: float = 0.0,
    force_paths: set[str] | None = None,
) -> dict:
    """Walk *root* and record transcript segments (with timestamps) for
    files not yet marked speech_done in the sidecar.

    Mirrors run_ocr()'s shape and resilience, as a later stage: skips any
    file already speech_done (incremental, so a full library can be re-run
    after every reindex without re-transcribing footage that has not
    changed), transcribes each remaining clip's audio with a local, resident
    Whisper model, and stores each non-empty segment via
    sidecar.add_segment. A file with no intelligible speech (silence, music,
    or no audio stream at all) is still marked speech_done, so it is not
    retried every run; only a file that raises during audio extraction or
    transcription is left unmarked; per-file failure isolation guarantees.
    *progress_cb*, if given, is called with stage="speech", done, total on
    every file processed (including skips and failures).

    The Whisper model is loaded at most ONCE per call, lazily on the first
    file that actually needs transcribing (not eagerly, so a run with
    nothing new to do never pays the model's load cost), and reused for
    every remaining clip in the batch; loading it per file would be far too
    slow. This pass never loads the Qwen model: audio extraction here is
    ffmpeg only, and transcription is whisper.cpp via pywhispercpp, entirely
    on-device, no network upload of audio or footage. Runs independently of
    the metadata and OCR passes (it does not require either to have already
    recorded a clip): add_segment and mark_speech_done only act on a
    registered path, so a file with no location row yet is registered first
    (see _register_if_new), before the model is loaded, and a path that
    turns out to be a copy of an already-transcribed clip is skipped rather
    than transcribed twice. Files outside *root* or under the size floor are
    skipped silently (see _ineligible). Returns {"done", "total", "failed"}.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = _iter_video_files(root)
    progress = _Progress("speech", len(all_files), progress_cb)
    failed = 0
    model = None
    for path in all_files:
        resolved = str(path.resolve())
        if _ineligible(path, resolved, root) or sidecar.is_speech_done(resolved):
            progress.tick()
            continue
        try:
            if max_seconds and _length_blocked(
                _extract_duration(_ffprobe_json(path)),
                resolved, max_seconds, force_paths,
            ):
                # Over the length limit: skip without loading Whisper or
                # marking done, so a later limit change can revisit it.
                progress.tick()
                continue
            if _register_if_new(resolved, root) and sidecar.is_speech_done(resolved):
                # Registration attached this path to an asset another copy
                # already covered; its transcript is already indexed.
                progress.tick()
                continue
            if model is None:
                model = Model(_whisper_model_name())
            _transcribe_file(model, path, resolved)
            sidecar.mark_speech_done(resolved)
        except Exception as exc:  # noqa: BLE001
            # Same resilience philosophy as run()/run_ocr(): one
            # unreadable or untranscribable file must not abort the rest
            # of the batch. Leaving it unmarked (not calling
            # mark_speech_done) means a later run retries it instead of
            # silently losing its transcript forever.
            failed += 1
            print(f"[indexer_extra] speech skipping {path}: {exc}", file=sys.stderr)
        progress.tick()
    return progress.result(failed)


def load_face_analyzer():
    """Load the buffalo_l face detector + embedder, CPU-only, once per pass.

    Public (unlike the other helpers here) because app.py's person-library
    endpoints share the same analyzer for enrollment photos, resident in
    app state, rather than duplicating the load configuration.

    Imported lazily so the metadata/OCR/speech passes never pay the
    insightface import, and so tests can monkeypatch this loader without the
    package's models being present. The first call ever downloads the model
    pack (~326MB) to ~/.insightface/models/; every later call is fully
    offline. Only the detection and recognition sub-models are loaded (no
    genderage/landmarks). The pretrained weights are licensed for
    non-commercial research use only; see HOWTO.md and the
    add-face-recognition design before any commercial use.
    """
    from insightface.app import FaceAnalysis

    # INSIGHTFACE_HOME lets the ~330MB buffalo_l pack live next to the footage
    # on an external drive instead of the internal disk; unlike HuggingFace
    # (HF_HOME) insightface has no env var of its own, so we read one here and
    # pass it as the model root. Defaults to insightface's own ~/.insightface.
    root = os.path.expanduser(os.environ.get("INSIGHTFACE_HOME", "~/.insightface"))
    analyzer = FaceAnalysis(
        name="buffalo_l",
        root=root,
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    analyzer.prepare(ctx_id=0, det_size=(640, 640))
    return analyzer


def _detect_faces(analyzer, frame_path: Path) -> list[dict]:
    """Run *analyzer* on one extracted frame and return one dict per face:
    bbox as frame fractions (x, y, w, h), the detector confidence, and the
    L2-normalized float32 identity embedding.

    Fully on-device: detection and embedding run in local onnxruntime
    sessions, no frame or footage data leaves the machine. This thin wrapper
    is the seam tests monkeypatch (mirroring _recognize_frame_text), so the
    suite never needs real models. A frame that fails to decode simply has
    no faces rather than raising.
    """
    import cv2

    img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if img is None:
        return []
    height, width = img.shape[:2]
    detections = []
    for face in analyzer.get(img):
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        # Clamp both corners onto the frame BEFORE dividing: the detector
        # can return a box extending past an edge for a partially visible
        # face, and unclamped corners would store fractions outside [0, 1]
        # or inflate w/h past the face's true on-frame span (which would
        # also bias the FACE_MIN_SIZE_FRAC floor).
        x1 = min(max(x1, 0.0), float(width))
        x2 = min(max(x2, 0.0), float(width))
        y1 = min(max(y1, 0.0), float(height))
        y2 = min(max(y2, 0.0), float(height))
        detections.append(
            {
                "x": x1 / width,
                "y": y1 / height,
                "w": (x2 - x1) / width,
                "h": (y2 - y1) / height,
                "det_score": float(face.det_score),
                "embedding": np.asarray(face.normed_embedding, dtype=np.float32),
            }
        )
    return detections


def _faces_file(analyzer, path: Path, duration: float, resolved: str) -> None:
    """Sample frames across *path* and store every kept face detection.

    Detections below FACE_MIN_DET_SCORE or smaller than FACE_MIN_SIZE_FRAC
    of the frame height are dropped here (not inside _detect_faces), so the
    floors apply to whatever the detection seam returns, monkeypatched fakes
    included. Embeddings are stored as raw float32 bytes; the writer side of
    the encoding contract documented in sidecar.add_face. Does not itself
    mark the file faces_done; the caller (run_faces) does that once this
    returns without raising, whether or not any face was found.
    """
    with tempfile.TemporaryDirectory() as tmp:
        frame_path = Path(tmp) / "frame.png"
        for t in _sample_timestamps(duration, interval=FACE_FRAME_INTERVAL_SEC):
            if not _extract_frame_at(path, frame_path, t, width=_FACE_FRAME_WIDTH):
                continue
            for det in _detect_faces(analyzer, frame_path):
                if det["det_score"] < FACE_MIN_DET_SCORE:
                    continue
                if det["h"] < FACE_MIN_SIZE_FRAC:
                    continue
                sidecar.add_face(
                    resolved,
                    t=t,
                    x=det["x"],
                    y=det["y"],
                    w=det["w"],
                    h=det["h"],
                    det_score=det["det_score"],
                    embedding=np.asarray(det["embedding"], dtype=np.float32).tobytes(),
                )


def run_faces(
    root: str | Path,
    progress_cb=None,
    *,
    max_seconds: float = 0.0,
    force_paths: set[str] | None = None,
) -> dict:
    """Walk *root* and record face detections (with timestamps and boxes)
    for files not yet marked faces_done in the sidecar.

    Mirrors run_speech()'s shape and resilience, as the final stage: skips
    any file already faces_done (incremental, so a full library can be
    re-run after every reindex without re-scanning footage that has not
    changed), samples frames every FACE_FRAME_INTERVAL_SEC seconds, and
    stores each kept detection via sidecar.add_face. A file with no faces
    anywhere is still marked faces_done, so it is not retried every run;
    only a file that raises during probing, frame extraction, or detection
    is left unmarked; per-file failure isolation guarantees.
    *progress_cb*, if given, is called with stage="faces", done, total on
    every file processed (including skips and failures).

    The face analyzer is loaded at most ONCE per call, lazily on the first
    file that actually needs scanning (a run with nothing new to do never
    pays the model load or, on the very first run, the one-time model
    download), and reused for every remaining clip in the batch. This pass
    never loads the Qwen model: extraction here is ffmpeg only, and
    detection/embedding is InsightFace via onnxruntime on CPU, entirely
    on-device, no network upload of frames or footage. Runs independently
    of the other passes: add_face and mark_faces_done only act on a
    registered path, so a file with no location row yet is registered first
    (see _register_if_new), before the analyzer is loaded, and a path that
    turns out to be a copy of an already-scanned clip is skipped rather
    than scanned twice. Files outside *root* or under the size floor are
    skipped silently (see _ineligible). Returns {"done", "total", "failed"}.
    """
    root = Path(root).resolve()
    sidecar.init_db()
    all_files = _iter_video_files(root)
    progress = _Progress("faces", len(all_files), progress_cb)
    failed = 0
    analyzer = None
    for path in all_files:
        resolved = str(path.resolve())
        if _ineligible(path, resolved, root) or sidecar.is_faces_done(resolved):
            progress.tick()
            continue
        try:
            duration = _extract_duration(_ffprobe_json(path))
            if _length_blocked(duration, resolved, max_seconds, force_paths):
                # Over the length limit: skip without loading the face
                # analyzer or marking done, so a later limit change can
                # revisit it.
                progress.tick()
                continue
            if _register_if_new(resolved, root) and sidecar.is_faces_done(resolved):
                # Registration attached this path to an asset another copy
                # already covered; its faces are already indexed.
                progress.tick()
                continue
            if analyzer is None:
                analyzer = load_face_analyzer()
            _faces_file(analyzer, path, duration, resolved)
            sidecar.mark_faces_done(resolved)
        except Exception as exc:  # noqa: BLE001
            # Same resilience philosophy as the other passes: one
            # unreadable or undetectable file must not abort the rest of
            # the batch. Leaving it unmarked (not calling
            # mark_faces_done) means a later run retries it instead of
            # silently losing its face index forever.
            failed += 1
            print(f"[indexer_extra] faces skipping {path}: {exc}", file=sys.stderr)
        progress.tick()
    return progress.result(failed)


def main(argv: list[str]) -> None:
    """Run every pass this module owns against *argv[0]* (the footage root):
    metadata, then on-screen text (OCR), then transcripts, then faces, in
    that order.

    This is the entry point for `python -m webui.indexer_extra <root>`, so a
    command-line index is complete without a caller having to invoke each
    pass separately (vectors are a separate stage, sentrysearch index,
    driven by brolly.sh before this module runs). Each pass reports its own
    staged per-file progress via the same progress_cb shape run()/run_ocr()/
    run_speech() already accept, then, once that pass returns, this prints
    one summary line for it (done/total/failed) unconditionally, whether or
    not any files in that pass failed, so a caller scanning the output can
    always see each stage's outcome at a glance rather than only when
    something went wrong.
    """
    if len(argv) != 1:
        print("Usage: python -m webui.indexer_extra <footage_root>")
        raise SystemExit(1)
    root = argv[0]

    def _print_progress(stage: str, done: int, total: int) -> None:
        print(f"[{stage}] {done}/{total}")

    def _print_summary(stage: str, result: dict) -> None:
        print(f"[{stage}] done={result['done']} total={result['total']} failed={result['failed']}")
        if result["failed"]:
            print(
                f"[indexer_extra] {stage}: {result['failed']} file(s) failed and were skipped",
                file=sys.stderr,
            )

    result = run(root, progress_cb=_print_progress)
    _print_summary("metadata", result)

    ocr_result = run_ocr(root, progress_cb=_print_progress)
    _print_summary("ocr", ocr_result)

    speech_result = run_speech(root, progress_cb=_print_progress)
    _print_summary("speech", speech_result)

    faces_result = run_faces(root, progress_cb=_print_progress)
    _print_summary("faces", faces_result)


if __name__ == "__main__":
    main(sys.argv[1:])
