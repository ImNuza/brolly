"""Media-kind helpers: video vs photo discovery and accepted still formats.

Photos mode walks stills independently of the video indexer. v1 indexes
``.jpg`` / ``.jpeg`` / ``.png`` only (case-insensitive). ``.heic`` and
``.arw`` are skipped entirely: they are not decoded and must not be claimed
as supported until a later change adds a real decode path.
"""

from __future__ import annotations

from pathlib import Path

MEDIA_VIDEO = "video"
MEDIA_PHOTO = "photo"
MEDIA_KINDS = (MEDIA_VIDEO, MEDIA_PHOTO)

VIDEO_EXTENSIONS = (".mp4", ".mov")
PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")
# Known stills we deliberately do not index in v1. Listed so walkers can
# skip them with a reason rather than treating them as "unknown junk".
SKIPPED_STILL_EXTENSIONS = (".heic", ".arw")


def is_hidden_name(name: str) -> bool:
    """True for dotfiles, including AppleDouble ``._`` sidecars."""
    return name.startswith(".")


def is_supported_video_file(name: str) -> bool:
    """Return whether *name* is a supported video, case-insensitive."""
    if is_hidden_name(name):
        return False
    return name.lower().endswith(VIDEO_EXTENSIONS)


def is_supported_photo_file(name: str) -> bool:
    """Return whether *name* is a v1-supported still, case-insensitive."""
    if is_hidden_name(name):
        return False
    return name.lower().endswith(PHOTO_EXTENSIONS)


def is_skipped_still_file(name: str) -> bool:
    """True for known still formats that v1 must not decode."""
    if is_hidden_name(name):
        return False
    return name.lower().endswith(SKIPPED_STILL_EXTENSIONS)


def iter_photo_files(root: str | Path) -> list[Path]:
    """Return supported stills under *root*, sorted for deterministic progress.

    Unsupported or unreadable entries are simply absent; the caller is
    responsible for per-file decode failures later in the pipeline.
    """
    root = Path(root)
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and is_supported_photo_file(p.name)
    ]
    files.sort()
    return files


def iter_video_files(root: str | Path) -> list[Path]:
    """Return supported videos under *root*, sorted for deterministic progress."""
    root = Path(root)
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and is_supported_video_file(p.name)
    ]
    files.sort()
    return files


def describe_folder(root: str | Path) -> str:
    """Return ``photos``, ``videos``, ``both``, or ``none`` for *root*.

    Used by the CLI so a photo-only folder never loads the video indexer
    (which would load Qwen before noticing there are no clips).
    """
    root = Path(root)
    has_photos = False
    has_videos = False
    try:
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if not has_photos and is_supported_photo_file(p.name):
                has_photos = True
            elif not has_videos and is_supported_video_file(p.name):
                has_videos = True
            if has_photos and has_videos:
                return "both"
    except OSError:
        return "none"
    if has_photos and has_videos:
        return "both"
    if has_photos:
        return "photos"
    if has_videos:
        return "videos"
    return "none"


def parse_media_kind(value: str | None, *, default: str = MEDIA_VIDEO) -> str:
    """Normalize a client-supplied media kind, or *default* when empty."""
    raw = (value or default or MEDIA_VIDEO).strip().lower()
    if raw not in MEDIA_KINDS:
        raise ValueError(f"media must be one of {MEDIA_KINDS}, got {value!r}")
    return raw
