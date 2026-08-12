"""FastAPI backend for Brolly, a local semantic search UI for B-roll footage.

Wraps the sentrysearch local (Qwen3-VL) embedder and ChromaDB store behind a
small HTTP API and keeps the model resident, so every search is fast instead of
paying a cold model load each time. Single-user localhost tool, so there is no
authentication by design.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from shutil import which
from urllib.parse import quote, urlparse

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from sentrysearch.highlights import SCORING_METHODS, rank_highlights
from sentrysearch.local_embedder import LocalEmbedder
from sentrysearch.store import SentryStore

from webui import (
    capcut,
    heal,
    index_package,
    index_settings,
    indexer_extra,
    indexer_photos,
    media,
    person_export,
    relink,
    sidecar,
)
from webui.faces import CLUSTER_THRESHOLDS, FACE_CLUSTER_THRESHOLD, cluster_faces
from webui.index_package import IndexPackageError
from webui.person_export import MODES as PERSON_EXPORT_MODES


# --- Configuration -------------------------------------------------------

# Scene embedding model key (qwen2b / qwen8b). Mutable so Settings can switch
# it at runtime; also written to brolly.conf as BROLL_MODEL for the next start.
MODEL = os.environ.get("BROLL_MODEL", "qwen2b")
ALLOWED_MODELS = ("qwen2b", "qwen8b")
_MODEL_BLURBS = {
    "qwen2b": "Faster index, ~11GB RAM. Good default for large libraries.",
    "qwen8b": "Higher scene quality, slower index. Needs ~32GB+ RAM.",
}
# Falls back to the BRolls folder beside the repo (webui/ -> repo root -> BRolls)
# rather than a hardcoded absolute path, so renaming or moving the checkout
# never leaves the default pointing at a directory that no longer exists.
# brolly.conf normally sets BROLL_FOOTAGE explicitly and overrides this.
_DEFAULT_FOOTAGE = Path(
    os.environ.get(
        "BROLL_FOOTAGE",
        str(Path(__file__).resolve().parent.parent / "BRolls"),
    )
).resolve()

# Brolly indexes a *set* of folders, not just one. Adding a folder keeps the
# folders already indexed (a sibling drive, or a parent that swallows a folder
# already tracked), instead of the old "switching wipes the index" behavior.
# The list is the source of truth, persisted as JSON next to the sidecar DB so
# it survives a restart independently of the shell's single BROLL_FOOTAGE var
# (which stays the bootstrap default and mirrors the first folder for the CLI).
# Resolved live via sidecar.data_dir() so a Settings change to BROLL_DATA
# (portable index on an SSD) picks up the new roots file without a process restart.
def _roots_file() -> Path:
    return sidecar.data_dir() / "footage_roots.json"


def _dedupe_roots(roots: list[Path]) -> list[Path]:
    """Return *roots* with duplicates removed, order preserved."""
    seen: set[str] = set()
    unique: list[Path] = []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def _load_footage_roots() -> list[Path]:
    """Read the tracked footage folders from ROOTS_FILE.

    Falls back to the single default folder when the file is absent, empty, or
    unreadable. Kept deliberately tolerant: a corrupt or hand-edited file must
    never wedge startup, so any parse failure quietly behaves like a fresh
    install pointing at the default folder.
    """
    try:
        raw = json.loads(_roots_file().read_text())
        roots = [Path(p).resolve() for p in raw if isinstance(p, str) and p.strip()]
        roots = _dedupe_roots(roots)
        if roots:
            return roots
    except (OSError, ValueError, TypeError):
        pass
    return [_DEFAULT_FOOTAGE]


FOOTAGE_ROOTS = _load_footage_roots()
# Back-compat alias: a few call sites (and tests) still name a single root; it
# always mirrors the first tracked folder and is kept in sync on every change.
FOOTAGE_ROOT = FOOTAGE_ROOTS[0]

# --- Indexing preferences ------------------------------------------------
# Two things live here: the "skip long videos" length limit, and which of the
# optional index passes (on-screen text, speech) run at all. Both are stored
# in one JSON file next to the sidecar DB, the same place the folder list
# lives, so the choices survive a restart.
#
# The load/save/interpret logic is in webui.index_settings, not here, because
# the command-line pass has to honor the same stored choice and must be able
# to read it without importing this module. See that module for the defaults
# and for why the two passes default to off.
#
# INDEX_SETTINGS caches the file at import time (the server re-reads it on
# every POST to /api/index_settings, so the cache is never stale in a running
# process). A clip the user later chooses to "add anyway" is force-indexed
# regardless of the length limit (tracked in the sidecar's force_index table).
INDEX_SETTINGS = index_settings.load()


def _max_index_seconds() -> float:
    """The active length limit in seconds, or 0.0 when the feature is off."""
    return index_settings.max_index_seconds(INDEX_SETTINGS)


CACHE_DIR = Path(
    os.environ.get("BROLL_CACHE", str(Path.home() / ".sentrysearch" / "webui_cache"))
)
THUMB_DIR = CACHE_DIR / "thumbs"
PREVIEW_DIR = CACHE_DIR / "previews"
# On-demand face-crop chips for the faces page (design D9): disposable like
# thumbs and previews, keyed by the stable faces.id, so wiping the cache
# only costs re-extraction and nothing per-detection ever persists.
FACE_CROP_DIR = CACHE_DIR / "face_crops"
WEB_DIR = Path(__file__).parent / "static"
FONTS_DIR = WEB_DIR / "fonts"

# Where /api/export writes: a destination subfolder per export (symlinked or
# copied clips), never anywhere else on disk. Read live via os.environ.get
# like FOOTAGE_ROOT rather than cached, so tests can point it at a tmp dir at
# module-reload time the same way they do for FOOTAGE_ROOT.
EXPORT_ROOT = Path(
    os.environ.get("BROLL_EXPORT_DIR", str(Path.home() / "broll-exports"))
).resolve()
DEFAULT_EXPORT_NAME = "export"

# brolly.conf lives at the repo root (webui/ -> repo root). The Settings panel
# writes the chosen footage folder back into it so the choice survives a
# restart (brolly.sh sources this file and exports BROLL_FOOTAGE from it).
# BROLL_CONF can redirect it: the test suite points it at a tmp file so a
# footage-root save under test never rewrites the developer's real brolly.conf
# (which would silently repoint their whole library at a pytest fixture dir).
CONFIG_FILE = Path(
    os.environ.get("BROLL_CONF", str(Path(__file__).resolve().parent.parent / "brolly.conf"))
)


def _persist_conf_var(name: str, value: str) -> None:
    """Write ``NAME="value"`` into brolly.conf (create or rewrite in place).

    Used for BROLL_FOOTAGE and BROLL_DATA so UI choices survive a restart.
    Best-effort from callers' point of view: the running process is updated
    regardless; a write failure only means the choice would not persist.
    """
    line = f'{name}="{value}"'
    text = CONFIG_FILE.read_text() if CONFIG_FILE.exists() else ""
    pattern = rf"^\s*{re.escape(name)}\s*=.*$"
    if re.search(pattern, text, flags=re.M):
        text = re.sub(pattern, line, text, count=1, flags=re.M)
    elif text:
        text = text.rstrip("\n") + "\n" + line + "\n"
    else:
        text = line + "\n"
    CONFIG_FILE.write_text(text)


def _persist_footage_root(path: Path) -> None:
    """Write ``BROLL_FOOTAGE`` into brolly.conf so a folder change made from
    the UI is still in effect after the app is restarted.
    """
    _persist_conf_var("BROLL_FOOTAGE", str(path))


def _persist_index_location(path: Path) -> None:
    """Write ``BROLL_DATA`` into brolly.conf for the portable index root."""
    _persist_conf_var("BROLL_DATA", str(path))


def _save_footage_roots(roots: list[Path]) -> bool:
    """Persist the tracked footage folders to ROOTS_FILE and mirror the first
    one into brolly.conf's BROLL_FOOTAGE for the shell launcher.

    Returns True when the JSON list was written. brolly.conf is best-effort:
    it only seeds the shell bootstrap default, so a failure there never fails
    the save.
    """
    ok = True
    try:
        roots_path = _roots_file()
        roots_path.parent.mkdir(parents=True, exist_ok=True)
        roots_path.write_text(json.dumps([str(r) for r in roots], indent=2))
    except OSError:
        ok = False
    if roots:
        try:
            _persist_footage_root(roots[0])
        except OSError:
            pass
    return ok


# ---------------------------------------------------------------------------
# Idle-unload settings: drop the resident model after a quiet spell so an 8B
# model does not squat on ~18GB (swapping a 48GB Mac) while Brolly just sits
# open. Persisted next to the footage-roots file so the toggle survives a
# restart; the next search reloads the model lazily.
# ---------------------------------------------------------------------------

def _idle_settings_file() -> Path:
    return sidecar.data_dir() / "settings.json"

# The durations the Settings picker offers (seconds): 5 / 10 / 15 / 30 minutes.
IDLE_TIMEOUT_CHOICES = (300, 600, 900, 1800)
IDLE_SETTINGS_DEFAULT = {"enabled": True, "timeout_s": 600}


def _now() -> float:
    """Monotonic clock for idle timing, wrapped so tests can pin it."""
    return time.monotonic()


def _load_idle_settings() -> dict:
    """Read the idle-unload setting from SETTINGS_FILE, falling back to the
    default (on, 10 min) when the file is absent, unreadable, or malformed. Kept
    tolerant like the footage-roots loader: a hand-edited file never wedges
    startup, and an unknown timeout snaps back to the default."""
    s = dict(IDLE_SETTINGS_DEFAULT)
    try:
        raw = json.loads(_idle_settings_file().read_text())
        if isinstance(raw.get("enabled"), bool):
            s["enabled"] = raw["enabled"]
        if raw.get("timeout_s") in IDLE_TIMEOUT_CHOICES:
            s["timeout_s"] = raw["timeout_s"]
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return s


def _save_idle_settings(settings: dict) -> bool:
    """Persist the idle-unload setting to SETTINGS_FILE. Returns True on write."""
    try:
        path = _idle_settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2))
        return True
    except OSError:
        return False


def _idle_unload_armed(settings: dict, model_loaded: bool, reindexing: bool) -> bool:
    """Whether the idle timer is meaningfully running: the setting is on, the
    model is actually loaded (nothing to drop otherwise), and no re-index is in
    flight (a re-index manages the model itself)."""
    return bool(settings.get("enabled")) and model_loaded and not reindexing


def _seconds_until_idle_unload(
    now: float, last_activity: float, settings: dict, model_loaded: bool, reindexing: bool
) -> int | None:
    """Seconds until the model is dropped for being idle, or None when the timer
    is not armed (feature off, already unloaded, or re-indexing). Floors at 0."""
    if not _idle_unload_armed(settings, model_loaded, reindexing):
        return None
    return max(0, int(round(settings["timeout_s"] - (now - last_activity))))


def _should_idle_unload(
    now: float, last_activity: float, settings: dict, model_loaded: bool, reindexing: bool
) -> bool:
    """Whether the idle monitor should drop the model right now."""
    if not _idle_unload_armed(settings, model_loaded, reindexing):
        return False
    return (now - last_activity) >= settings["timeout_s"]


def _model_loaded() -> bool:
    """Whether the resident embedding model is in memory right now."""
    return state.embedder is not None and state.embedder.is_loaded()


def _idle_unload_loop(interval_s: float = 5.0) -> None:
    """Background monitor: every interval, drop the resident model if it has sat
    idle past the timeout (feature on, model loaded, no re-index running). The
    next search reloads it lazily. Daemon loop; runs for the life of the process
    and must never die, so every iteration is wrapped."""
    while True:
        time.sleep(interval_s)
        try:
            reindexing = bool(state.reindex_status.get("running"))
            if not _should_idle_unload(
                _now(), state.last_activity, state.idle_settings, _model_loaded(), reindexing
            ):
                continue
            with state.embedder_lock:
                # Re-check under the lock: a search may have refreshed activity
                # (or reloaded the model) while we waited to acquire it.
                reindexing = bool(state.reindex_status.get("running"))
                if state.embedder is not None and _should_idle_unload(
                    _now(), state.last_activity, state.idle_settings, _model_loaded(), reindexing
                ):
                    state.embedder.unload()
                    print("[webui] model unloaded after idle timeout")
        except Exception as exc:  # noqa: BLE001 - the monitor must outlive any error
            print(f"[webui] idle-unload monitor error: {exc}")


def _is_within(child: Path, parent: Path) -> bool:
    """True when *child* is *parent* itself or nested beneath it."""
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _under_any_footage_root(p: Path) -> bool:
    """True when *p* lives inside any currently tracked footage folder."""
    return any(_is_within(p, r) for r in FOOTAGE_ROOTS)


def _clip_availability(file: str) -> tuple[bool, str | None]:
    """Whether *file* can be played/exported right now, and if not, why.

    Returns ``(available, reason)``. ``reason`` is None when available,
    ``"offline"`` when the file is gone because its footage drive is
    unplugged (it comes back when the drive is reconnected), or ``"moved"``
    when the drive IS connected but nothing is at that path anymore -- the
    file was moved, renamed, or deleted after indexing, so it is a stale index
    entry that will never resolve here. The UI shows the two differently, and
    only "moved" clips get pruned on the next index.
    """
    if os.path.exists(file):
        return True, None
    p = Path(file)
    for r in FOOTAGE_ROOTS:
        if _is_within(p, r):
            # Root mounted but file gone -> moved; root unplugged -> offline.
            return (False, "moved") if r.is_dir() else (False, "offline")
    # Under no tracked folder: nothing will bring it back at this path.
    return False, "moved"


def _connected_roots() -> list[Path]:
    """The tracked folders whose drive is reachable right now.

    A folder on an unplugged drive is skipped by every indexing pass: pointing
    the indexer at a missing directory would abort, and its clips keep whatever
    was indexed before, ready to reappear when the drive is back.
    """
    return [r for r in FOOTAGE_ROOTS if r.is_dir()]


def _root_readable(root: Path) -> bool:
    """Whether *root* is not just present but actually READABLE right now -- we
    can enumerate it. A drive that mounted slowly, half-mounted, or whose Full
    Disk Access hasn't been granted to this process can leave the mount point
    as a directory (is_dir True) whose contents we still can't list; treating
    that as "connected" is what lets a raw exists() check mistake every clip on
    it for deleted. Requiring a successful listing is positive proof the files
    we can't see really aren't there."""
    try:
        os.listdir(root)
        return True
    except OSError:
        return False


def _file_truly_gone(path: str) -> bool:
    """Whether *path* is genuinely absent (checked only for files under a root
    already proven readable by `_root_readable`). Uses lexists, not exists, so
    a broken symlink -- one whose target lives on an unplugged drive -- counts
    as still-present and is never pruned as a ghost."""
    return not os.path.lexists(path)


# A sweep that would delete more than this fraction of a single connected
# root's indexed clips is treated as a mount/permission glitch, not a real
# batch of moved files, and is refused for that root -- the whole point being
# that "the entire folder vanished at once" is far likelier a drive that came
# up unreadable (yet still listable-but-empty) than the user hand-moving
# hundreds of clips.
_PRUNE_MAX_FRACTION = 0.5


def _prune_missing_files(hold_probable_renames: bool = False) -> int:
    """Drop indexed clips whose file has vanished while its footage folder is
    still connected -- it was moved, renamed, or deleted after indexing, so the
    old path is a stale "ghost" entry that shows a dead, ungreyable card.
    Returns the number pruned.

    Only clips under a *connected* root are considered, so a clip on an
    unplugged drive is never touched -- it comes back when the drive is. The
    video files on disk are never touched either; only the search index and the
    sidecar rows for paths that no longer exist are removed.

    Safety valves, because this runs unattended on every startup and re-index:
    a path is pruned only when `_file_truly_gone` can PROVE it is absent (a
    readable parent that doesn't contain it), and a root that would lose more
    than `_PRUNE_MAX_FRACTION` of its clips in one sweep is skipped wholesale --
    a whole folder reading as empty is almost always a drive that mounted
    unreadable (slow spin-up, Full Disk Access not yet granted), not hundreds
    of hand-moved files. Every prune is logged to prune.log so a wrong sweep is
    diagnosable and the removed favorites/collections are recoverable by hand.

    *hold_probable_renames* (startup) keeps any missing clip whose basename
    still exists among not-yet-indexed files on disk: that pattern is a
    renamed folder, and the clip's expensive derived data must survive until
    the next re-index gets the chance to reconnect it. The re-index itself
    passes False -- it runs the reconnect first, so whatever is still missing
    afterwards really is gone (or was too ambiguous to trust) and pruning is
    the correct end state.
    """
    connected = _connected_roots()
    if not connected:
        return 0

    # Bucket every indexed path under the connected root it belongs to, so the
    # per-root "too much at once" guard can reason about each root separately.
    by_root: dict[Path, list[str]] = {r: [] for r in connected}
    for path in sidecar.list_paths():
        p = Path(path)
        for r in connected:
            if _is_within(p, r):
                by_root[r].append(path)
                break

    # Built lazily on the first missing file: the disk walk costs nothing on
    # the overwhelmingly common startup where nothing has moved.
    unindexed_basenames: set[str] | None = None

    pruned_paths: list[str] = []
    for root, paths in by_root.items():
        if not paths:
            continue
        # Positive proof the drive is readable before deleting anything under
        # it. If we can't list the root, every file "missing" underneath is
        # untrustworthy -- keep them all and wait for the drive to come up.
        if not _root_readable(root):
            print(f"[webui] prune skipped for {root}: folder not readable yet")
            continue
        gone = [path for path in paths if _file_truly_gone(path)]
        if gone and hold_probable_renames:
            if unindexed_basenames is None:
                unindexed_basenames = {
                    p.name.casefold() for p in relink.find_unindexed_files(connected)
                }
            held = [
                path for path in gone
                if Path(path).name.casefold() in unindexed_basenames
            ]
            if held:
                print(
                    f"[webui] prune held back {len(held)} clip(s) under {root}: "
                    f"same-named files exist unindexed -- likely a renamed "
                    f"folder; re-index will reconnect them"
                )
                gone = [path for path in gone if path not in set(held)]
        if not gone:
            continue
        # Refuse a sweep that empties (most of) a root in one go: that reads as
        # an unreadable mount, not a real batch of moved clips. Keep everything
        # and let the user sort out the drive.
        if len(gone) > max(1, int(len(paths) * _PRUNE_MAX_FRACTION)):
            print(
                f"[webui] prune skipped for {root}: {len(gone)}/{len(paths)} clips "
                f"look missing -- likely an unreadable drive, not moved files"
            )
            continue
        for path in gone:
            _remove_from_stores(path)
            try:
                sidecar.remove_file(path)
            except Exception:  # noqa: BLE001
                pass
            pruned_paths.append(path)

    if pruned_paths:
        _log_pruned(pruned_paths)
    return len(pruned_paths)


def _log_pruned(paths: list[str]) -> None:
    """Append the paths a prune removed to prune.log next to the sidecar DB, so
    an over-eager sweep leaves a trail: the user can see exactly what was
    dropped and re-index (or re-favorite) from it. Best-effort; never raises."""
    try:
        log = sidecar.data_dir() / "prune.log"
        stamp = datetime.now().isoformat(timespec="seconds")
        with log.open("a", encoding="utf-8") as fh:
            for path in paths:
                fh.write(f"{stamp}\t{path}\n")
    except Exception:  # noqa: BLE001 - logging must never block the prune
        pass


# Renamed roots this process auto-followed, oldest first, exposed via
# /api/status so the page can tell the user their folder path updated itself.
RENAMED_ROOTS: list[dict] = []

# A tracked folder directly under /Volumes IS a drive: when it goes missing,
# an unplugged drive and a renamed drive look identical from here (both leave
# /Volumes readable), and a mounted backup clone could then pass validation
# and hijack the whole library onto the wrong disk. Folders deeper than one
# level are safe: their drive is still mounted, so a missing path really was
# renamed or moved.
_VOLUMES_DIR = Path("/Volumes")


def _relocation_sample(root: Path, k: int = 8) -> list[tuple[str, Path]]:
    """Up to *k* indexed (path, relative-path) samples spread across *root*,
    used to test whether a candidate folder holds the same files."""
    under = sorted(p for p in sidecar.list_paths() if _is_within(Path(p), root))
    if not under:
        return []
    step = max(1, len(under) // k)
    picked = under[::step][:k]
    return [(p, Path(p).relative_to(root)) for p in picked]


def _relocation_content_ok(samples: list[tuple[str, Path]], candidate: Path) -> bool:
    """Content-verify a candidate folder against up to two sampled clips: the
    file at the same relative spot must probe to the same duration and
    fingerprint the library recorded. Structure alone (same names in the same
    places) could be a different shoot with the same card layout."""
    checked = 0
    for old_path, rel in samples:
        if checked >= 2:
            break
        row = sidecar.get_file(old_path)
        if not row:
            continue
        try:
            meta = indexer_extra.probe_metadata(candidate / rel)
        except Exception:  # noqa: BLE001 - unreadable candidate file: not a match
            return False
        if not relink._fingerprints_match(row, meta, allow_date_fallback=True):
            return False
        checked += 1
    return checked > 0


def _relocate_missing_roots() -> list[tuple[str, str]]:
    """Follow tracked footage folders that were renamed or moved on the same
    drive, re-pointing the folder list and every stored record -- so a rename
    never strands the library. Returns the (old, new) pairs followed.

    A root qualifies only when its own path is gone but the folder holding it
    is still readable (the drive is mounted; an unplugged drive fails this and
    is left alone, exactly like before). The new location must be the ONE
    sibling folder that contains the indexed files at their same relative
    paths, with sampled clips content-verified -- anything ambiguous is left
    for the user, and behaves exactly as it does today.
    """
    global FOOTAGE_ROOTS, FOOTAGE_ROOT
    followed: list[tuple[str, str]] = []
    for root in list(FOOTAGE_ROOTS):
        try:
            if root.is_dir():
                continue
            parent = root.parent
            if parent == root or parent == _VOLUMES_DIR:
                continue
            if not parent.is_dir() or not _root_readable(parent):
                continue
            samples = _relocation_sample(root)
            if not samples:
                # Nothing indexed under it: nothing to preserve, and nothing
                # to validate a candidate against.
                continue
            candidates = []
            for sib in sorted(parent.iterdir()):
                try:
                    if not sib.is_dir():
                        continue
                except OSError:
                    continue
                if all((sib / rel).is_file() for _, rel in samples):
                    candidates.append(sib)
            if len(candidates) != 1:
                continue
            new_root = candidates[0]
            if not _relocation_content_ok(samples, new_root):
                continue
            pairs = sidecar.rename_under_root(str(root), str(new_root))
            if state.store is not None:
                for old, new in pairs:
                    try:
                        state.store.rename_file(old, new)
                    except Exception:  # noqa: BLE001 - vectors best-effort per file
                        pass
            # The new location may already be tracked (the user re-added the
            # renamed folder by hand): swapping then deduping collapses the
            # two entries instead of listing the folder twice.
            kept = [new_root if r == root else r for r in FOOTAGE_ROOTS]
            FOOTAGE_ROOTS = _dedupe_roots(kept)
            FOOTAGE_ROOT = FOOTAGE_ROOTS[0]
            _save_footage_roots(FOOTAGE_ROOTS)
            followed.append((str(root), str(new_root)))
            print(f"[webui] followed renamed folder: {root} -> {new_root}")
        except Exception as exc:  # noqa: BLE001 - one root must not wedge the rest
            print(f"[webui] rename-follow skipped for {root}: {exc}")
    if followed:
        RENAMED_ROOTS.extend({"from": a, "to": b} for a, b in followed)
    return followed


def _add_footage_root(candidate: Path) -> tuple[str, bool]:
    """Add *candidate* to the tracked footage folders, collapsing overlaps.

    Returns ``(outcome, persisted)``. ``outcome`` is one of: "already"
    (candidate is a tracked folder or nested inside one, so nothing changes,
    the parent already indexes it), or "added" (appended, after dropping any
    tracked folders nested inside candidate so a parent never double-indexes a
    folder already tracked below it). ``persisted`` reports whether the tracked
    list is safely written to disk, so the caller can warn when a save failed
    and the change would not survive a restart.
    """
    global FOOTAGE_ROOTS, FOOTAGE_ROOT
    candidate = candidate.resolve()
    for r in FOOTAGE_ROOTS:
        if _is_within(candidate, r):
            return "already", _roots_file().exists()
    # candidate subsumes any tracked folders nested inside it: drop them so the
    # library never walks the same clips under two overlapping roots.
    subsumed = [r for r in FOOTAGE_ROOTS if _is_within(r, candidate)]
    kept = [r for r in FOOTAGE_ROOTS if r not in subsumed]
    kept.append(candidate)
    FOOTAGE_ROOTS = _dedupe_roots(kept)
    FOOTAGE_ROOT = FOOTAGE_ROOTS[0]
    persisted = _save_footage_roots(FOOTAGE_ROOTS)
    # Any clips already indexed under a now-subsumed child folder carry a
    # folder label relative to that old, narrower root; re-label them relative
    # to the new parent so the folder-scope filter stays meaningful.
    if subsumed:
        try:
            sidecar.reroot_folders(str(candidate))
        except Exception:  # noqa: BLE001 - a label refresh must not fail the add
            pass
    return "added", persisted


def _remove_footage_root(target: Path) -> bool:
    """Remove *target* from the tracked footage folders. Returns whether the
    list changed. Does not touch the index: the caller drops the folder's
    clips separately so a caller can order the two steps as it needs."""
    global FOOTAGE_ROOTS, FOOTAGE_ROOT
    target = target.resolve()
    kept = [r for r in FOOTAGE_ROOTS if r != target]
    if len(kept) == len(FOOTAGE_ROOTS):
        return False
    FOOTAGE_ROOTS = kept
    FOOTAGE_ROOT = FOOTAGE_ROOTS[0] if FOOTAGE_ROOTS else _DEFAULT_FOOTAGE
    _save_footage_roots(FOOTAGE_ROOTS)
    return True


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

# Minimum cosine similarity between a person's reference embedding and a
# stored face detection to count as that person. ArcFace cosine: unrelated
# people land near 0, the same person across settings typically 0.4-0.8
# (measured on the real library during milestone 0; calibrated in milestone
# 5). Overridable per query via min_sim, and the UI exposes a strictness
# control.
FACE_MATCH_THRESHOLD = 0.4

# Consecutive matched detections in the same clip merge into one presence
# span when their gap is at or below this. Slightly over the faces pass's
# 2.0s sampling interval, so an unbroken on-screen stretch is one clickable
# range while separate visits stay separate.
FACE_SPAN_MERGE_GAP_SEC = 3.0

# How many of a cluster's detections become reference embeddings when the
# user names it (design D5): the top few by det_score make enrollment
# multi-angle by construction while bounding contamination from an
# over-merged cluster to a handful of references.
FACE_ENROLL_REFERENCES = 5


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
    # Photo scene vectors live in a separate Chroma collection so Video-mode
    # search cannot rank stills. Opened alongside the video store.
    photo_store: SentryStore | None = None
    # Serializes model use (embed) against the idle monitor's unload, so the
    # timer can never drop the model out from under an in-flight search. Embeds
    # on one MPS device are already effectively serial, so this adds no real
    # latency.
    embedder_lock = threading.Lock()
    # Monotonic timestamp of the last model use, and the persisted idle-unload
    # setting. Both are set for real right after the instance is built; these
    # are safe defaults for the (never-lifespan) test path.
    last_activity: float = 0.0
    idle_settings: dict = dict(IDLE_SETTINGS_DEFAULT)
    # Held for the *entire* duration of an indexing run, so it must never be
    # acquired on a request path (that would block the request until indexing
    # finishes). Serializes the worker itself.
    reindex_lock = threading.Lock()
    # Short-lived: guards only the check-and-set of the "running" flag when a
    # re-index is kicked off, so two near-simultaneous presses can't both start
    # a worker. Never held while indexing runs, so requests never wait on it.
    reindex_start_lock = threading.Lock()
    # Resident InsightFace analyzer for the person-library endpoints, loaded
    # lazily on the first face endpoint use (never at startup: a user who
    # never touches People pays nothing). Guarded by its own lock so two
    # concurrent enrollments from FastAPI's threadpool cannot double-load.
    face_analyzer = None
    face_analyzer_lock = threading.Lock()
    # stage cycles through "vectors" (sentrysearch index), then "metadata"
    # (webui.indexer_extra.run, ffprobe/phash only, no Qwen model), then
    # "ocr" (webui.indexer_extra.run_ocr, ffmpeg + on-device Apple Vision,
    # also no Qwen model), then "speech" (webui.indexer_extra.run_speech,
    # ffmpeg + a resident, on-device Whisper model, also no Qwen model),
    # then "faces" (webui.indexer_extra.run_faces, ffmpeg + on-device
    # InsightFace via onnxruntime, also no Qwen model).
    reindex_status: dict = {
        "running": False,
        "stage": "idle",
        "done": 0,
        "total": 0,
        "message": "idle",
    }


state = _State()
state.idle_settings = _load_idle_settings()
state.last_activity = _now()


@asynccontextmanager
async def lifespan(app: FastAPI):
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    FACE_CROP_DIR.mkdir(parents=True, exist_ok=True)
    # Durable data dir for the sidecar DB, kept separate from the disposable
    # thumb/preview cache above so clearing the cache never loses it.
    sidecar.data_dir().mkdir(parents=True, exist_ok=True)
    sidecar.init_db()
    state.embedder = LocalEmbedder(MODEL)
    state.store = SentryStore(backend="local", model=MODEL)
    state.photo_store = SentryStore(backend="local", model=MODEL, media_kind="photo")
    # Follow tracked folders that were renamed/moved on a still-mounted drive
    # BEFORE the prune below can see their clips as missing: the whole library
    # under a renamed root re-points in seconds, nothing re-processes.
    try:
        _relocate_missing_roots()
    except Exception as exc:  # noqa: BLE001 - never block startup on cleanup
        print(f"[webui] rename-follow skipped: {exc}")
    # Clear out "ghost" clips whose file was moved/renamed/deleted while their
    # drive stayed connected, so a restart tidies stale cards without waiting
    # for a full re-index. Clips on an unplugged drive are left alone, and so
    # is anything that looks like a renamed folder (same names still on disk,
    # unindexed) -- the next re-index reconnects those instead of losing them.
    try:
        gone = _prune_missing_files(hold_probable_renames=True)
        if gone:
            print(f"[webui] pruned {gone} moved/deleted clip(s) from the index")
    except Exception as exc:  # noqa: BLE001 - never block startup on cleanup
        print(f"[webui] prune-missing skipped: {exc}")
    # Warm the model so the first user search is instant, not a cold start.
    try:
        state.embedder.embed_query("warmup")
        print(f"[webui] model {MODEL} loaded and ready")
    except Exception as exc:  # noqa: BLE001
        print(f"[webui] model warmup failed: {exc}")
    # Start the idle countdown fresh now that the model is ready, then run the
    # monitor that drops it after a quiet spell (see _idle_unload_loop).
    state.last_activity = _now()
    threading.Thread(target=_idle_unload_loop, daemon=True).start()
    yield
    # Shutdown: don't leave a hand-off chip orphaned on screen when the server
    # stops (Stop Brolly, Ctrl-C, reload). Its parent is gone; terminate it.
    with _shelf_lock:
        if _shelf_proc is not None and _shelf_proc.poll() is None:
            _shelf_proc.terminate()


app = FastAPI(title="Brolly", lifespan=lifespan)

# Brolly binds to 127.0.0.1 and has no auth by design. A request whose Host
# header names anything but this machine is a DNS-rebinding attempt from a page
# the user is visiting, so refuse it for EVERY route — including the GETs that
# carry no Origin for _reject_cross_origin to check. Some endpoints act on the
# machine (the drag hand-off can move the mouse; re-index and folder export
# write files), so this outer guard matters more than it did for search-only
# Brolly. "testserver" is FastAPI TestClient's default Host, kept so the suite
# exercises the real middleware stack.
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "testserver"],
)


# --- Helpers --------------------------------------------------------------


def _reject_null_byte(value: str) -> None:
    """Reject a client-supplied string with an embedded null byte before it
    reaches any Path() construction. Path.resolve()/lstat raise ValueError
    ("embedded null character in path") on a null byte, which would otherwise
    surface as an unhandled 500 rather than a clean 4xx. Not reachable through
    a real browser form field, but closed here for defense in depth so no
    stack trace leaks to the client."""
    if "\x00" in value:
        raise HTTPException(status_code=400, detail="Invalid path: contains a null byte")


def _safe_media_path(file: str) -> Path:
    """Resolve *file* and confirm it lives under a tracked footage folder
    (path-traversal guard)."""
    _reject_null_byte(file)
    p = Path(file).resolve()
    if not _under_any_footage_root(p):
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
    _reject_null_byte(candidate)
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


def _parse_media(value: str | None, *, default: str = media.MEDIA_VIDEO) -> str:
    """Normalize a request media kind; 422 on an unknown value."""
    try:
        return media.parse_media_kind(value, default=default)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _store_for(kind: str) -> SentryStore | None:
    """Return the Chroma handle for *kind* (video or photo)."""
    if kind == media.MEDIA_PHOTO:
        return state.photo_store
    return state.store


def _remove_from_stores(path: str) -> None:
    """Drop *path* from both scene collections. Missing ids are a no-op."""
    for store in (state.store, state.photo_store):
        if store is None:
            continue
        try:
            store.remove_file(path)
        except Exception:  # noqa: BLE001
            pass


def _hit_passes_filters(
    source_file: str,
    *,
    folder: str | None,
    min_dur: float | None,
    max_dur: float | None,
    after: str | None,
    before: str | None,
    min_res: int | None,
    media_type: str | None = None,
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

    if media_type is not None and (meta.get("media_type") or media.MEDIA_VIDEO) != media_type:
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
    # `available` is False when the clip's file is not reachable right now; when
    # so, `missing` says why -- "offline" (its drive is unplugged; comes back on
    # reconnect) vs "moved" (drive connected but the file was moved/deleted).
    # The UI greys the card either way but labels the two differently, and only
    # a "moved" clip is a stale entry pruned on the next index. A handful of
    # os.path.exists calls per result page is cheap.
    available, missing = _clip_availability(file)
    meta = sidecar.get_file(file) or {}
    media_type = meta.get("media_type") or media.MEDIA_VIDEO
    is_photo = media_type == media.MEDIA_PHOTO
    return {
        "file": file,
        "filename": os.path.basename(file),
        "start": start,
        "end": end,
        "duration": 0.0 if is_photo else round(max(0.0, end - start), 2),
        "score": best["score"],
        "thumb": f"/api/thumb?file={quote(file)}&t={0.0 if is_photo else mid:.2f}",
        "preview": (
            f"/api/file?file={quote(file)}" if is_photo else f"/api/preview?file={quote(file)}"
        ),
        "ranges": ranges,
        "available": available,
        "missing": missing,
        "media_type": media_type,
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
        # A degenerate/corrupt chunk embedding yields a non-finite cosine
        # distance, so score (1.0 - distance) comes back NaN. Such a hit has no
        # meaningful similarity: drop it rather than let it ride into a result's
        # ranges, where it serializes to a JSON null and crashes the grid (the
        # UI calls score.toFixed on it). A file whose every hit is NaN falls out.
        score = h["score"]
        if score is None or not math.isfinite(score):
            continue
        f = h["source_file"]
        by_file.setdefault(f, []).append(
            _range_dict(float(h["start_time"]), float(h["end_time"]), score)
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
        # Each take is a distinct file whose drive may be connected or not,
        # independent of the representative clip, so it carries its own flag for
        # the UI to gate play/drag the same way it does for a primary result,
        # plus the same offline/moved reason.
        "available": result.get("available", True),
        "missing": result.get("missing"),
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
def folders(media: str | None = None) -> dict:
    kind = _parse_media(media) if media else None
    return {"folders": sidecar.list_folders(media_type=kind)}


_VIDEO_SUFFIXES = {".mp4", ".mov"}


@app.get("/api/browse")
def browse(path: str | None = None) -> dict:
    """Back the Settings folder picker: list the sub-folders of *path*.

    With no path, returns starting points (the home folder and each mounted
    drive under /Volumes) so the user never has to type one. Folders only
    (this picker chooses a folder to index); hidden dot-folders and any child
    that raises on stat are skipped. This is a localhost, single-user tool, so
    walking the machine's own filesystem here is intended, not a leak.

    ``covered`` reports whether the browsed folder is already inside a tracked
    root, so the picker can offer "check for new clips" up front instead of
    letting an Add dead-end on the server's "already" answer.
    """
    if not path:
        entries = []
        home = Path.home()
        entries.append({"name": f"Home ({home.name})", "path": str(home)})
        volumes = Path("/Volumes")
        if volumes.is_dir():
            for child in sorted(volumes.iterdir(), key=lambda x: x.name.lower()):
                try:
                    if child.is_dir():
                        entries.append({"name": child.name, "path": str(child)})
                except OSError:
                    continue
        return {"path": None, "parent": None, "entries": entries, "video_count": 0, "covered": False}

    target = Path(path).expanduser()
    try:
        target = target.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail="That folder is not there (is the drive connected?)")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="That is a file, not a folder")

    entries = []
    video_count = 0
    try:
        for child in sorted(target.iterdir(), key=lambda x: x.name.lower()):
            if child.name.startswith("."):
                continue
            try:
                if child.is_dir():
                    entries.append({"name": child.name, "path": str(child)})
                elif child.suffix.lower() in _VIDEO_SUFFIXES:
                    video_count += 1
            except OSError:
                continue
    except PermissionError:
        raise HTTPException(status_code=403, detail="No permission to open that folder")

    parent = str(target.parent) if target.parent != target else None
    return {
        "path": str(target),
        "parent": parent,
        "entries": entries,
        "video_count": video_count,
        "covered": _under_any_footage_root(target),
    }


def _roots_payload() -> list[dict]:
    """Describe every tracked footage folder for the Settings panel: its path
    and whether the drive holding it is connected right now."""
    return [{"path": str(r), "exists": r.is_dir()} for r in FOOTAGE_ROOTS]


@app.get("/api/footage")
def get_footage() -> dict:
    """The tracked footage folders and whether each is reachable right now.

    Keeps the legacy single ``path``/``exists`` fields (the first folder) for
    older callers, alongside the full ``roots`` list the Settings panel uses.
    """
    return {
        "path": str(FOOTAGE_ROOT),
        "exists": FOOTAGE_ROOT.is_dir(),
        "roots": _roots_payload(),
    }


class FootageBody(BaseModel):
    path: str


@app.post("/api/footage")
def set_footage(body: FootageBody) -> dict:
    """Add a folder to the set Brolly indexes (the Settings panel's Add action).

    "Add" semantics, not "replace": the folders already indexed are kept, so a
    sibling folder or a second drive stacks onto the library instead of wiping
    it. Adding a parent folder that already contains a tracked folder collapses
    to just the parent (no double-indexing). Refuses to change the set mid-index
    (a running pass still targets the current set). The caller kicks off a
    re-index afterwards, which walks every tracked folder incrementally.
    """
    if state.reindex_status["running"]:
        raise HTTPException(status_code=409, detail="Indexing is running; wait for it to finish before changing folders.")

    raw = (body.path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="No folder chosen")
    candidate = Path(raw).expanduser()
    try:
        candidate = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail="That folder is not there (is the drive connected?)")
    if not candidate.is_dir():
        raise HTTPException(status_code=400, detail="That is a file, not a folder")

    outcome, persisted = _add_footage_root(candidate)
    return {
        "ok": True,
        "path": str(candidate),
        "added": outcome == "added",
        "already": outcome == "already",
        "persisted": persisted,
        "roots": _roots_payload(),
    }


@app.post("/api/footage/remove")
def remove_footage(body: FootageBody) -> dict:
    """Stop indexing a folder: drop it from the set and delete its clips from
    the index. The actual video files on disk are never touched.

    Refuses mid-index (a running pass may still be writing that folder's
    clips). Removes the folder's rows from every footage-derived table and its
    vectors from the store, so its clips stop appearing in search while the
    other folders, the person library, and collection names are left intact.
    """
    if state.reindex_status["running"]:
        raise HTTPException(status_code=409, detail="Indexing is running; wait for it to finish before changing folders.")

    raw = (body.path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="No folder chosen")
    target = Path(raw).expanduser().resolve()

    # Match the folder the user asked to remove against the tracked list by
    # either its stored path (what the Settings panel sends back verbatim) or
    # its resolved form, then act on the *stored* entry. Re-resolving alone can
    # miss the match when the drive is unplugged (its symlinks can no longer be
    # followed), which would wrongly refuse to remove an offline folder.
    match = next(
        (r for r in FOOTAGE_ROOTS if raw == str(r) or target == r),
        None,
    )
    if match is None:
        raise HTTPException(status_code=404, detail="That folder is not in the list")
    # Brolly always keeps at least one folder: with none tracked, every clip in
    # search would report "outside the footage folder" and the default folder
    # would quietly come back on the next restart. To switch to a different
    # folder, add the new one first, then remove this one.
    if len(FOOTAGE_ROOTS) <= 1:
        raise HTTPException(
            status_code=400,
            detail="You need at least one folder. Add another folder first, then remove this one.",
        )

    removed_paths = sidecar.remove_folder(str(match))
    if state.store is not None:
        # Drop this folder's scene vectors too. Start from the sidecar's list,
        # then also sweep the store's own file list for anything still keyed
        # under this folder: the store and the sidecar can normalize a path
        # differently (for example when a symlink sits inside the footage
        # tree), and matching against the store directly guarantees no clip is
        # left searchable after its folder is gone.
        to_drop = list(removed_paths)
        try:
            source_files = state.store.get_stats().get("source_files", [])
        except Exception:  # noqa: BLE001 - a stats hiccup must not fail the removal
            source_files = []
        scope = {str(match), raw}
        for sf in source_files:
            if sf not in to_drop and any(_is_within(Path(sf), Path(rt)) for rt in scope):
                to_drop.append(sf)
        for path in to_drop:
            try:
                state.store.remove_file(path)
            except Exception:  # noqa: BLE001 - a stale/missing id must not fail the removal
                pass
    _remove_footage_root(match)
    return {
        "ok": True,
        "path": str(match),
        "removed_clips": len(removed_paths),
        "roots": _roots_payload(),
    }


# --- Indexing preferences: length limit, optional passes, add-anyway -----


class IndexSettingsBody(BaseModel):
    skip_long: bool
    max_minutes: float
    # The optional index passes. Omitted rather than required so a caller
    # that only wants to change the length limit does not have to restate
    # them, and, more importantly, cannot silently turn a pass off by leaving
    # it out of the payload. None means "leave this one as it is".
    ocr: bool | None = None
    speech: bool | None = None


@app.get("/api/index_settings")
def get_index_settings() -> dict:
    """Current indexing preferences: {skip_long, max_minutes, ocr, speech}."""
    return dict(INDEX_SETTINGS)


@app.post("/api/index_settings")
def set_index_settings(body: IndexSettingsBody) -> dict:
    """Save the indexing preferences. Takes effect on the next re-index.

    max_minutes is clamped to a sane floor (0.5 min) so a stray 0 or negative
    value can never mean "skip everything"; there is no hard ceiling since a
    very large value simply behaves like the feature being off.

    An omitted pass flag keeps its current value (see IndexSettingsBody), so
    a partial update never switches an expensive pass off by accident.
    """
    global INDEX_SETTINGS
    minutes = body.max_minutes
    if not isinstance(minutes, (int, float)) or minutes < 0.5:
        minutes = 0.5
    updated = {
        "skip_long": bool(body.skip_long),
        "max_minutes": float(minutes),
    }
    for name in index_settings.OPTIONAL_PASSES:
        given = getattr(body, name)
        updated[name] = bool(INDEX_SETTINGS.get(name)) if given is None else bool(given)
    INDEX_SETTINGS = updated
    persisted = index_settings.save(INDEX_SETTINGS)
    return {**INDEX_SETTINGS, "persisted": persisted}


@app.get("/api/skipped")
def get_skipped() -> dict:
    """Videos discovered but not indexed because they exceed the length limit.

    Each entry carries the file's basename (for display), its folder, and its
    duration in seconds, so the UI can show a human length and offer an
    "add anyway" button per clip.
    """
    skipped = [
        {
            "path": row["path"],
            "name": Path(row["path"]).name,
            "folder": row.get("folder"),
            "duration": row.get("duration", 0.0),
        }
        for row in sidecar.list_skipped()
    ]
    return {"skipped": skipped}


class IndexOneBody(BaseModel):
    path: str


@app.post("/api/index_one")
def index_one(body: IndexOneBody) -> dict:
    """Force-add one over-length clip the user picked from the skipped list.

    Marks the path as force-indexed (so every stage, and a targeted vectors
    pass, will process it despite the length limit), drops it from the skipped
    list, then kicks off a re-index to actually pull it in. Refuses if a
    re-index is already running.
    """
    raw = (body.path or "").strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="No clip chosen")
    target = Path(raw).expanduser()
    try:
        target = target.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail="That clip is not there (is the drive connected?)")
    if not _under_any_footage_root(target):
        raise HTTPException(status_code=403, detail="That clip is outside your footage folders")

    resolved = str(target)
    sidecar.add_force_index(resolved)
    sidecar.unrecord_skipped(resolved)

    with state.reindex_start_lock:
        if state.reindex_status["running"]:
            # The clip is queued (force-indexed); it will be pulled in by the
            # run already in progress or the next one, so this is not an error.
            return {"ok": False, "message": "Indexing is already running; this clip will be added on the next run."}
        state.reindex_status["running"] = True
    threading.Thread(target=_run_reindex, daemon=True).start()
    return {"ok": True}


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
    min_score: float | None = None,
    exclude_file: str | None = None,
    media_type: str = media.MEDIA_VIDEO,
) -> list[dict]:
    """Run the shared search-and-grouping pipeline for any query embedding
    (text, reference image, or an existing chunk's own embedding), so text
    search, image search, and find-similar all render identically.

    *exclude_file*, when given, drops every hit from that source file before
    grouping. Find-similar uses this to keep the query clip's own file out
    of its own results, since embedding a chunk and searching for it would
    otherwise always return that same clip as the trivial top hit.

    *min_score*, when given, drops results whose best-chunk similarity is
    below it, so the caller can hide low-confidence (weak) matches. Applied
    after grouping (so it compares each clip's best chunk) and before the
    trim to n, so the n slots fill with confident matches only.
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
    store = _store_for(media_type)
    hits = store.search(embedding, n_results=n_results) if store is not None else []

    if exclude_file is not None:
        hits = [h for h in hits if h["source_file"] != exclude_file]

    passing_hits = []
    for h in hits:
        if filters_active and not _hit_passes_filters(
            h["source_file"], folder=folder, min_dur=min_dur, max_dur=max_dur,
            after=after, before=before, min_res=min_res, media_type=media_type,
        ):
            continue
        # Collection already isolates video vs photo. If a sidecar row exists
        # and names the other kind, drop the hit; if there is no row yet
        # (metadata pass not reached), keep it so scene search still works.
        if not filters_active:
            meta = sidecar.get_file(h["source_file"])
            if meta is not None and (meta.get("media_type") or media.MEDIA_VIDEO) != media_type:
                continue
        passing_hits.append(h)
    # Group by file (one result per clip, ranked by that clip's best chunk),
    # then trim to n FILES, not n chunks, so a clip that matched several
    # times still only takes one of the n result slots.
    grouped = _group_hits_by_file(passing_hits)
    if min_score is not None:
        # Hide low-confidence (weak) matches: keep only clips whose best chunk
        # scored at or above the threshold. Done before the trim so the n slots
        # fill with confident matches rather than being spent on weak ones.
        grouped = [r for r in grouped if r["score"] >= min_score]
    results = grouped[:n]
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
    min_score: float | None = None,
    group: bool = False,
    media: str = media.MEDIA_VIDEO,
) -> dict:
    q = (q or "").strip()
    if not q:
        return {"query": q, "results": []}

    kind = _parse_media(media)
    with state.embedder_lock:
        state.last_activity = _now()
        embedding = state.embedder.embed_query(q)
    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, min_score=min_score,
        group=group, media_type=kind,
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
    min_score: float | None = Form(None),
    group: bool = Form(False),
    media: str = Form(media.MEDIA_VIDEO),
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
        with state.embedder_lock:
            state.last_activity = _now()
            embedding = state.embedder.embed_image(str(temp_path))
    finally:
        temp_path.unlink(missing_ok=True)

    kind = _parse_media(media)
    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, min_score=min_score,
        group=group, media_type=kind,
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
    min_score: float | None = None,
    group: bool = False,
    media: str = media.MEDIA_VIDEO,
) -> dict:
    """Find clips visually similar to an existing result's matched chunk.

    The query clip's own file is excluded from the results (see
    _grouped_search's exclude_file), since it would otherwise always be the
    trivial top hit.
    """
    p = _safe_media_path(file)
    kind = _parse_media(media)
    store = _store_for(kind)
    embedding = store.get_chunk_embedding(str(p), start) if store is not None else None
    if embedding is None:
        raise HTTPException(status_code=404, detail="No indexed chunk at that file and start time")

    results = _grouped_search(
        embedding, n=n, folder=folder, min_dur=min_dur, max_dur=max_dur,
        after=after, before=before, min_res=min_res, min_score=min_score,
        group=group, exclude_file=str(p), media_type=kind,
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
    media: str = media.MEDIA_VIDEO,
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

    # OCR and speech are optional passes, so an empty result set is ambiguous
    # on its own: the library may hold no match, or that pass may simply never
    # have run. Report both facts per queried source so the UI can tell the
    # user which it is instead of showing a bare "no results". Computed for
    # the queried source only (or both, when the caller did not narrow it),
    # and carried on every return so callers never have to guard for the key.
    passes = {
        name: {
            "enabled": bool(INDEX_SETTINGS.get(name)),
            "indexed": sidecar.has_segments(name),
        }
        for name in ((source,) if source else _TEXT_SEARCH_SOURCES)
    }

    q = (q or "").strip()
    if not q:
        return {"query": q, "source": source, "results": [], "passes": passes}

    folder = (folder or "").strip() or None
    kind = _parse_media(media)
    filters_active = bool(
        folder or min_dur is not None or max_dur is not None
        or after or before or min_res is not None
    )

    segments = sidecar.search_segments(q, source=source)
    passing_segments = []
    for s in segments:
        if filters_active and not _hit_passes_filters(
            s["file"], folder=folder, min_dur=min_dur, max_dur=max_dur,
            after=after, before=before, min_res=min_res, media_type=kind,
        ):
            continue
        meta = sidecar.get_file(s["file"])
        row_kind = (meta.get("media_type") or "video") if meta else "video"
        if row_kind != kind:
            continue
        passing_segments.append(s)

    results = _group_segments_by_file(passing_segments)[:n]
    return {"query": q, "source": source, "results": results, "passes": passes}


def _merge_face_spans(detections: list[tuple[float, float]]) -> list[dict]:
    """Merge per-detection (t, similarity) pairs for ONE file into presence
    spans: consecutive detections whose gap is at or below
    FACE_SPAN_MERGE_GAP_SEC become one {start, end, score} range carrying
    the span's best similarity. Ten unbroken seconds on screen is one
    clickable range, not five chips; a reappearance later in the clip stays
    its own span. Returned best score first, matching _group_hits_by_file's
    ranges convention (the first range becomes the card's primary seek).
    """
    detections = sorted(detections)
    spans: list[dict] = []
    for t, sim in detections:
        if spans and t - spans[-1]["end"] <= FACE_SPAN_MERGE_GAP_SEC:
            spans[-1]["end"] = t
            spans[-1]["score"] = max(spans[-1]["score"], round(float(sim), 3))
        else:
            spans.append(_range_dict(t, t, sim))
    spans.sort(key=lambda s: s["score"], reverse=True)
    return spans


def _face_search_results(
    query_embeddings,
    *,
    n: int,
    min_sim: float,
    folder: str | None,
    min_dur: float | None,
    max_dur: float | None,
    after: str | None,
    before: str | None,
    min_res: int | None,
    media_type: str = media.MEDIA_VIDEO,
) -> list[dict]:
    """Shared matching pipeline for person search and photo search: each
    stored detection scores as its best cosine (a plain dot product, both
    sides L2-normalized) against *query_embeddings*, one embedding per
    reference photo (photo search passes exactly one). Max-over-photos, not
    similarity to the averaged embedding: the mean dilutes hard poses and
    its re-normalization inflates impostor scores (measured during
    calibration; see design D5). Thresholded, filtered, grouped into
    per-file presence spans, ranked by best span.

    Brute force over the whole faces table by design: at this library's
    scale (thousands of detections, ~2KB each) one full read plus one small
    numpy matmul per query is milliseconds; see the change design before
    reaching for an ANN index.
    """
    rows = sidecar.all_faces()
    if not rows:
        return []

    queries = np.stack([np.asarray(q, dtype=np.float32) for q in query_embeddings])
    matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    sims = (matrix @ queries.T).max(axis=1)

    folder = (folder or "").strip() or None
    filters_active = bool(
        folder or min_dur is not None or max_dur is not None
        or after or before or min_res is not None
    )

    by_file: dict[str, list[tuple[float, float]]] = {}
    for row, sim in zip(rows, sims):
        if sim < min_sim:
            continue
        by_file.setdefault(row["file"], []).append((float(row["t"]), float(sim)))

    results = []
    for file, detections in by_file.items():
        meta = sidecar.get_file(file)
        row_kind = (meta.get("media_type") or media.MEDIA_VIDEO) if meta else media.MEDIA_VIDEO
        if row_kind != media_type:
            continue
        if filters_active and not _hit_passes_filters(
            file, folder=folder, min_dur=min_dur, max_dur=max_dur,
            after=after, before=before, min_res=min_res, media_type=media_type,
        ):
            continue
        result = _build_result(file, _merge_face_spans(detections))
        result["source"] = "face"
        results.append(result)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:n]


@app.get("/api/search_face")
def search_face(
    person_id: int | None = None,
    face_id: int | None = None,
    n: int = 24,
    min_sim: float = FACE_MATCH_THRESHOLD,
    folder: str | None = None,
    min_dur: float | None = None,
    max_dur: float | None = None,
    after: str | None = None,
    before: str | None = None,
    min_res: int | None = None,
    media: str = media.MEDIA_VIDEO,
) -> dict:
    """Find the clips a face appears in, each pointing at the moments they
    are on screen: either an enrolled person (person_id) or a single stored
    detection (face_id, the faces page's and highlighter's find-clips
    action, which reuses the stored embedding so nothing is re-detected or
    re-embedded). Same response envelope as /api/search_text ({query,
    source, results}) with source "face", so the frontend renders face
    results through the existing card path.
    """
    if (person_id is None) == (face_id is None):
        raise HTTPException(
            status_code=422, detail="Provide exactly one of person_id or face_id"
        )

    if face_id is not None:
        rows = sidecar.faces_by_ids([face_id])
        if not rows:
            raise HTTPException(status_code=404, detail="Face not found")
        references = [np.frombuffer(rows[0]["embedding"], dtype=np.float32)]
        query_label = f"face {face_id}"
    else:
        person = sidecar.get_person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail="Person not found")

        # Match against every reference photo (max wins; see design D5). The
        # stored mean is only a fallback for a person row that somehow has no
        # per-photo embeddings.
        references = [
            np.frombuffer(raw, dtype=np.float32)
            for raw in sidecar.person_photo_embeddings(person_id)
        ]
        if not references and person["embedding"]:
            references = [np.frombuffer(person["embedding"], dtype=np.float32)]
        if not references:
            raise HTTPException(status_code=404, detail="Person has no reference embedding")
        query_label = person["name"]

    kind = _parse_media(media)
    results = _face_search_results(
        references, n=n, min_sim=min_sim, folder=folder, min_dur=min_dur,
        max_dur=max_dur, after=after, before=before, min_res=min_res,
        media_type=kind,
    )
    return {"query": query_label, "source": "face", "results": results}


def _person_or_face_references(
    person_id: int | None, face_id: int | None
) -> tuple[list[np.ndarray], str, dict | None]:
    """Resolve query embeddings for a person or a single face id.

    Returns (references, label, person_row_or_None).
    """
    if (person_id is None) == (face_id is None):
        raise HTTPException(
            status_code=422, detail="Provide exactly one of person_id or face_id"
        )
    if face_id is not None:
        rows = sidecar.faces_by_ids([face_id])
        if not rows:
            raise HTTPException(status_code=404, detail="Face not found")
        refs = [np.frombuffer(rows[0]["embedding"], dtype=np.float32)]
        return refs, f"face {face_id}", None

    person = sidecar.get_person(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found")
    refs = [
        np.frombuffer(raw, dtype=np.float32)
        for raw in sidecar.person_photo_embeddings(person_id)
    ]
    if not refs and person["embedding"]:
        refs = [np.frombuffer(person["embedding"], dtype=np.float32)]
    if not refs:
        raise HTTPException(status_code=404, detail="Person has no reference embedding")
    return refs, person["name"], person


def _matched_clip_inventory(
    references: list[np.ndarray],
    *,
    min_sim: float,
    folder: str | None = None,
    media_type: str = media.MEDIA_VIDEO,
) -> dict:
    """Unique files matching *references*, with on-disk sizes for batch export."""
    # High n: export wants every matching clip, not a search-card page.
    results = _face_search_results(
        references, n=50_000, min_sim=min_sim, folder=folder,
        min_dur=None, max_dur=None, after=None, before=None, min_res=None,
        media_type=media_type,
    )
    clips: list[dict] = []
    missing: list[dict] = []
    total_bytes = 0
    seen: set[str] = set()
    for r in results:
        path = r.get("file")
        if not path or path in seen:
            continue
        seen.add(path)
        p = Path(path)
        meta = sidecar.get_file(path) or {}
        size = person_export.file_size(p) if p.is_file() else None
        entry = {
            "file": path,
            "name": p.name,
            "folder": meta.get("folder") or r.get("folder"),
            "duration": meta.get("duration") if meta else r.get("duration"),
            "score": r.get("score"),
            "size": size,
            "size_human": person_export.human_bytes(size) if size is not None else None,
            "exists": size is not None,
        }
        if size is None:
            missing.append(entry)
        else:
            total_bytes += size
            clips.append(entry)
    return {
        "clips": clips,
        "missing": missing,
        "count": len(clips),
        "missing_count": len(missing),
        "total_bytes": total_bytes,
        "total_human": person_export.human_bytes(total_bytes),
    }


@app.get("/api/person_clips")
def person_clips(
    person_id: int | None = None,
    face_id: int | None = None,
    min_sim: float = FACE_MATCH_THRESHOLD,
    folder: str | None = None,
    media: str = media.MEDIA_VIDEO,
) -> dict:
    """List every reachable clip matching a person or face, plus total size.

    Powers the People "Export all" dialog: count, GB total, and offline paths.
    """
    refs, label, person = _person_or_face_references(person_id, face_id)
    kind = _parse_media(media)
    inv = _matched_clip_inventory(refs, min_sim=min_sim, folder=folder, media_type=kind)
    return {
        "query": label,
        "person": _person_payload(person["id"]) if person else None,
        "person_id": person_id,
        "face_id": face_id,
        "min_sim": min_sim,
        **inv,
    }


class PersonExportBody(BaseModel):
    person_id: int | None = None
    face_id: int | None = None
    destination: str
    # copy (default) | hardlink | zip
    mode: str = "copy"
    min_sim: float = FACE_MATCH_THRESHOLD
    folder: str | None = None
    # Optional zip filename (path segment only). Defaults to the person name.
    zip_name: str | None = None
    media: str = media.MEDIA_VIDEO


@app.post("/api/person_clips/export")
def export_person_clips(body: PersonExportBody) -> dict:
    """Copy, hardlink, or zip every matching clip into *destination*."""
    mode = (body.mode or "copy").strip().lower()
    if mode not in PERSON_EXPORT_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"mode must be one of {list(PERSON_EXPORT_MODES)}",
        )
    dest_raw = (body.destination or "").strip()
    if not dest_raw:
        raise HTTPException(status_code=400, detail="destination is required")
    dest = Path(dest_raw).expanduser()
    try:
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest.resolve()
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not use that destination folder: {exc}"
        ) from exc
    if not dest.is_dir():
        raise HTTPException(status_code=400, detail="Destination must be a folder")

    refs, label, person = _person_or_face_references(body.person_id, body.face_id)
    kind = _parse_media(body.media)
    inv = _matched_clip_inventory(
        refs, min_sim=body.min_sim, folder=body.folder, media_type=kind,
    )
    if not inv["clips"]:
        raise HTTPException(
            status_code=400,
            detail="No reachable clips for that person (files may be offline).",
        )

    sources = [Path(c["file"]) for c in inv["clips"]]
    zip_name = body.zip_name
    if mode == "zip" and not zip_name:
        safe = re.sub(r"[^\w.\- ]+", "", label).strip() or "person-export"
        zip_name = f"{safe}.zip"

    try:
        result = person_export.export_files(
            sources, dest, mode=mode, zip_name=zip_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc

    result["query"] = label
    result["person_id"] = body.person_id
    result["face_id"] = body.face_id
    result["missing_count"] = inv["missing_count"]
    result["skipped_offline"] = inv["missing_count"]
    return result


@app.post("/api/search_face_photo")
def search_face_photo(
    file: UploadFile,
    n: int = Form(24),
    min_sim: float = Form(FACE_MATCH_THRESHOLD),
    folder: str | None = Form(None),
    min_dur: float | None = Form(None),
    max_dur: float | None = Form(None),
    after: str | None = Form(None),
    before: str | None = Form(None),
    min_res: int | None = Form(None),
    media: str = Form(media.MEDIA_VIDEO),
) -> dict:
    """Find clips of the person in an uploaded photo without enrolling them:
    embed the photo's most prominent face on-device and run the same
    matching as enrolled-person search. Sync handler for the same
    threadpool reason as create_person (first-touch model load must not
    block the event loop).
    """
    if not _is_supported_image_upload(file.content_type, file.filename):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Use jpg, jpeg, png, webp, gif, bmp, heic, tif, or tiff.",
        )
    faces = _embed_photo_faces(file.file.read())
    if not faces or faces[0]["det_score"] < indexer_extra.FACE_MIN_DET_SCORE:
        raise HTTPException(
            status_code=400,
            detail="No detectable face in the photo. Use a clear, well-lit photo with one visible face.",
        )

    kind = _parse_media(media)
    results = _face_search_results(
        [faces[0]["embedding"]], n=n, min_sim=min_sim, folder=folder, min_dur=min_dur,
        max_dur=max_dur, after=after, before=before, min_res=min_res,
        media_type=kind,
    )
    return {"query": file.filename or "photo", "source": "face", "results": results}


@app.get("/api/thumb")
def _write_still_thumb(src: Path, dest: Path) -> bool:
    """Resize a still to a 480px-wide JPEG thumb. Returns whether dest exists."""
    try:
        from PIL import Image

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{os.urandom(4).hex()}.part.jpg")
        with Image.open(src) as img:
            img = img.convert("RGB")
            img.thumbnail((480, 480))
            img.save(tmp, "JPEG", quality=85)
        if tmp.exists():
            os.replace(tmp, dest)
            return True
    except Exception:
        pass
    return dest.exists()


def thumb(file: str, t: float = 1.0):
    p = _safe_media_path(file)
    out = THUMB_DIR / f"{_cache_key(p, round(t, 2))}.jpg"
    if not out.exists():
        if media.is_supported_photo_file(p.name):
            _write_still_thumb(p, out)
        else:
            # Render to a REQUEST-UNIQUE temp name and publish atomically, only
            # on ffmpeg success. A shared temp name would let two simultaneous
            # requests for the same uncached frame truncate each other's
            # half-written output and cache a corrupt jpeg forever; the
            # returncode gate keeps a failed or killed encode from publishing a
            # truncated file as if it succeeded.
            tmp = out.with_name(f"{out.name}.{os.urandom(4).hex()}.part.jpg")
            proc = subprocess.run(
                [FFMPEG, "-y", "-ss", str(max(0.0, t)), "-i", str(p),
                 "-frames:v", "1", "-vf", "scale=480:-1", str(tmp)],
                capture_output=True,
            )
            if proc.returncode == 0 and tmp.exists():
                os.replace(tmp, out)
            else:
                tmp.unlink(missing_ok=True)
    if not out.exists():
        raise HTTPException(status_code=500, detail="Thumbnail generation failed")
    # Cacheable for a day: the cache key bakes in the file path and time, and
    # source clips don't change in place, so the browser can reuse thumbs
    # across searches and page loads instead of refetching every render.
    return FileResponse(
        out, media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/preview")
def preview(file: str):
    """Return a cached 480p transcode so 4K clips preview smoothly in-browser.

    Encoded with dense keyframes (-g 15, one every ~0.5s at 30fps) so hover
    scrubbing seeks land within a frame or two instead of decoding from a
    keyframe up to ~8s away. The cache token is bumped to preview480v2 so
    previews made with the old sparse-keyframe args regenerate on next
    request. ffmpeg writes to a REQUEST-UNIQUE temp name and, only on
    success, os.replace publishes it atomically: hover-scrub and the viewer
    can request the same uncached clip near-simultaneously, and neither may
    ever be served (or cache forever) a half-written or interleaved file.
    """
    p = _safe_media_path(file)
    out = PREVIEW_DIR / f"{_cache_key(p, 'preview480v2')}.mp4"
    if not out.exists():
        tmp = out.with_name(f"{out.name}.{os.urandom(4).hex()}.part.mp4")
        proc = subprocess.run(
            [FFMPEG, "-y", "-i", str(p),
             "-vf", "scale=-2:480", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "26", "-g", "15", "-sc_threshold", "0",
             "-c:a", "aac", "-movflags", "+faststart", str(tmp)],
            capture_output=True,
        )
        if proc.returncode == 0 and tmp.exists():
            os.replace(tmp, out)
        else:
            tmp.unlink(missing_ok=True)
    if not out.exists():
        raise HTTPException(status_code=500, detail="Preview generation failed")
    # Cacheable for a day (same reasoning as /api/thumb): this is what lets
    # the front-end's render-time prefetch make the FIRST hover scrub
    # instantly; the video element replays the prefetched bytes from the
    # browser cache instead of re-downloading them.
    return FileResponse(
        out, media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/file")
def original_file(file: str):
    """Serve the original clip untouched, backing drag-out-of-browser: the
    UI puts a DownloadURL on each card's dragstart, and Chrome fetches this
    URL with a plain GET when the thumbnail is dropped on the Desktop or
    Finder. Same traversal guard as /api/thumb and /api/preview; filename=
    makes FileResponse emit Content-Disposition so the saved file keeps the
    clip's real name.
    """
    p = _safe_media_path(file)
    media_type = (
        {".mp4": "video/mp4", ".mov": "video/quicktime", ".m4v": "video/x-m4v"}.get(p.suffix.lower())
        or mimetypes.guess_type(p.name)[0]
        or "application/octet-stream"
    )
    return FileResponse(p, media_type=media_type, filename=p.name)


class RevealBody(BaseModel):
    file: str


def _safe_reveal_path(file: str) -> Path:
    """Resolve *file* and confirm it lives under FOOTAGE_ROOT or EXPORT_ROOT.

    Reveal-in-Finder is meaningful for two distinct trees: a source clip
    under FOOTAGE_ROOT (the original behavior, still handled the same way as
    _safe_media_path) and an export destination under EXPORT_ROOT (the
    folder /api/export just wrote, so the export tray's reveal action has
    somewhere valid to point). Neither guard is loosened: a path outside both
    roots is still rejected exactly like before.
    """
    _reject_null_byte(file)
    p = Path(file).resolve()
    if not (_under_any_footage_root(p) or _is_within(p, EXPORT_ROOT)):
        raise HTTPException(status_code=403, detail="File is outside the footage or export folder")
    if not p.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return p


@app.post("/api/reveal")
def reveal(body: RevealBody) -> dict:
    p = _safe_reveal_path(body.file)
    subprocess.run(["open", "-R", str(p)])
    return {"ok": True}


class ShelfBody(BaseModel):
    # `files` is the batch form (drag several selected cards at once); `file`
    # is the backward-compatible single-clip form the page still sends for a
    # lone card. `files` wins when it carries at least one usable path (see the
    # handler), matching shelf.py's SHELF_FILES-over-SHELF_FILE precedence.
    # Both are optional so either shape validates; the handler rejects a body
    # that carries no usable path in either field.
    file: str | None = None
    files: list[str] | None = None
    x: float
    y: float


def _clamp_screen_coord(v: float) -> float:
    """Neutralize NaN/Infinity and pin to a generous screen range before the
    value reaches synthetic mouse events / window geometry in the helper. The
    real frontend can never send a non-finite value (JSON.stringify can't emit
    NaN), so this only guards a hand-crafted local request on a mouse-moving
    path. Checked here (not in a pydantic validator) so the rejection can be a
    plain-string HTTPException, a validator error would echo the raw `inf`
    back in the response body, which then fails to JSON-encode."""
    return max(-100_000.0, min(100_000.0, v))


_shelf_proc: subprocess.Popen | None = None
_shelf_lock = threading.Lock()

# A release on any of these means the drag ended back on a web page (almost
# always Brolly's own), not on an app that should receive the file. Matched
# on the owner name's FIRST word (or first two for the vendor-prefixed
# names), never as a substring, "Arc" is a browser but "Archive Utility"
# is not, and a wrong match here silently swallows a real hand-off.
_BROWSER_FIRST_WORDS = frozenset(
    ("chrome", "chromium", "safari", "firefox", "brave", "opera", "vivaldi", "orion", "arc", "dia")
)
_BROWSER_FIRST_TWO_WORDS = frozenset(("google chrome", "microsoft edge"))


def _is_browser(owner: str) -> bool:
    words = owner.lower().split()
    return bool(words) and (
        words[0] in _BROWSER_FIRST_WORDS
        or " ".join(words[:2]) in _BROWSER_FIRST_TWO_WORDS
    )


def _pointer_location() -> tuple[float, float] | None:
    """The mouse's true position in global screen points (top-left origin),
    or None when the lookup is unavailable (non-mac / headless test runs).

    Preferred over the browser-reported release point: with two displays of
    different pixel densities Chrome reports dragend screen coordinates in
    the wrong space (observed live: releases on a second display above the
    laptop never counted as outside the window), while the OS cursor is
    always right; and at the instant the page POSTs, the cursor still sits
    where the user let go."""
    try:
        import Quartz  # noqa: PLC0415 - macOS-only, optional like AppKit

        ev = Quartz.CGEventCreate(None)
        if ev is None:
            # CGEventGetLocation(None) "succeeds" with (0, 0), the primary
            # display's corner, not an error, so bail out explicitly.
            return None
        loc = Quartz.CGEventGetLocation(ev)
        return float(loc.x), float(loc.y)
    except Exception:  # noqa: BLE001
        return None


def _owner_under_point(x: float, y: float) -> str | None:
    """Name of the app owning the frontmost normal window under (x, y), or
    None (empty desktop, or lookup unavailable). Duplicates the helper's
    CGWindowList walk on purpose: the browser check must run BEFORE the
    helper spawns, since it decides the SHELF_AUTO env the helper is born
    with (a browser-owned release downgrades to the manual card)."""
    try:
        import Quartz  # noqa: PLC0415

        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        for w in wins or []:
            if w.get("kCGWindowLayer", 1) != 0:
                continue
            b = w.get("kCGWindowBounds") or {}
            if (
                b.get("X", 1e9) <= x <= b.get("X", 0) + b.get("Width", 0)
                and b.get("Y", 1e9) <= y <= b.get("Y", 0) + b.get("Height", 0)
            ):
                return w.get("kCGWindowOwnerName")
        return None
    except Exception:  # noqa: BLE001
        return None


def _reject_cross_origin(request: Request) -> None:
    """Refuse a state-changing request that carries a foreign Origin.

    /api/shelf can move the real mouse and drop a file on the desktop (with
    Accessibility granted), so it gets an explicit same-origin guard on top
    of the implicit protection FastAPI already provides (its JSON body forces
    a CORS preflight that a cross-site page can't pass). A same-origin fetch
    from the Brolly page sends this host's Origin (or none for a direct
    client); anything else is refused. Belt-and-suspenders that also documents
    intent, so a future CORS change can't silently open this up."""
    origin = request.headers.get("origin")
    if origin is None:
        return
    if urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
        raise HTTPException(status_code=403, detail="Cross-origin request refused")


@app.post("/api/shelf")
def shelf(body: ShelfBody, request: Request) -> dict:
    """Finish a drag-out natively: spawn the hand-off chip (webui/shelf.py)
    at the screen point where the user released a card drag off the Brolly
    page. The body's x/y are the browser's idea of that point, used only as
    a fallback, the OS cursor position is authoritative.

    A web-page drag cannot deliver a real file to another macOS app, Chrome
    blocks file:// URLs on the drag pasteboard and never fulfils its
    DownloadURL drag-out promises on current Chrome/macOS, so a drop into
    CapCut (or even Finder) lands nothing. The chip carries a real file URL
    on a real drag session, which every app accepts; with event-posting
    permission it even completes the drop by itself at the release point.

    One chip at a time: a newer drag replaces the previous chip, so stale
    chips never pile up on screen.
    """
    global _shelf_proc
    _reject_cross_origin(request)
    if not (math.isfinite(body.x) and math.isfinite(body.y)):
        raise HTTPException(status_code=400, detail="Coordinates must be finite")
    # Pick the hand-off set: the batch `files` list wins whenever it carries at
    # least one non-empty path (matching shelf.py's SHELF_FILES-over-SHELF_FILE
    # precedence), otherwise the legacy single `file`. A body with neither is a
    # bad request. EVERY chosen path is then validated through the same
    # _safe_media_path guard the single-file path always used, so one bad path
    # (outside the footage folder, missing, or null-byte) fails the whole
    # request with the same 403/404/400 the single-clip drag returned, before
    # any process spawns.
    batch = bool(body.files) and any(
        isinstance(f, str) and f.strip() for f in body.files
    )
    if batch:
        requested = [f for f in body.files if isinstance(f, str) and f.strip()]
    elif body.file and body.file.strip():
        requested = [body.file]
    else:
        raise HTTPException(status_code=400, detail="No clip to hand off")
    validated = [_safe_media_path(f) for f in requested]
    # The helper is useless without PyObjC; surface a clear error the browser
    # can show instead of spawning a process that dies on `import AppKit` and
    # leaves the user's drag doing nothing with only a traceback in the log.
    if importlib.util.find_spec("AppKit") is None:
        raise HTTPException(
            status_code=503,
            detail="Drag hand-off needs the macOS PyObjC packages (run: uv sync).",
        )
    # Where did the user actually let go? Trust the OS cursor over the
    # browser's numbers, Chrome's dragend coordinates go wrong across
    # displays with different pixel densities, and refuse a release that
    # landed on a browser window: the page reports every off-page release
    # (it cannot always tell what's under the cursor), so releases back onto
    # a web page end up here too, and acting on one would both pop a chip
    # nobody asked for and kill a live chip from a previous real hand-off.
    point = _pointer_location()
    x, y = point if point is not None else (body.x, body.y)
    owner = _owner_under_point(x, y)
    # A release on a browser window still spawns the chip, card-only. This
    # used to be a silent ignore ("a drag back onto a web page asked for
    # nothing"), but with a maximized browser window nearly EVERY reachable
    # release point is browser-owned (CapCut full-screen on its own Space,
    # or stacked behind the browser), so real hand-offs died with zero
    # evidence: no chip, no toast, no log line. Spawning card-only keeps
    # both original safety properties, the synthetic mouse never acts on a
    # web page, and the user's own hand finishes the drop wherever they
    # take the card, even across a Space swipe to a full-screen editor.
    card_only = owner is not None and _is_browser(owner)
    if card_only:
        print(f"[webui] shelf release on browser window ({owner}) at ({x:.0f}, {y:.0f}): card-only hand-off")
    log_path = sidecar.data_dir() / "shelf.log"
    env = dict(
        os.environ,
        SHELF_X=str(_clamp_screen_coord(x)),
        SHELF_Y=str(_clamp_screen_coord(y)),
    )
    # Scrub any SHELF_* riders inherited from the server's own environment:
    # the child must see exactly the contract this handler sets. A stale
    # SHELF_FILE alongside SHELF_FILES is shadowed by shelf.py's precedence,
    # but a stale SHELF_LABEL would silently override the derived
    # "N clips" label on every batch drag, and a stale SHELF_AUTO=0 would
    # silently downgrade every drop to the manual card.
    for stale in ("SHELF_FILE", "SHELF_FILES", "SHELF_LABEL", "SHELF_AUTO"):
        env.pop(stale, None)
    if card_only:
        env["SHELF_AUTO"] = "0"
    if batch:
        # One NSDraggingSession carries the whole set; shelf.py derives the
        # card label itself (the sole basename for one clip, "N clips" for
        # several), so no SHELF_LABEL is forced here.
        env["SHELF_FILES"] = json.dumps([str(p) for p in validated])
    else:
        # Legacy single-clip path, byte-for-byte the env the page relied on
        # before batches existed: the bare path plus its basename as the label.
        env["SHELF_FILE"] = str(validated[0])
        env["SHELF_LABEL"] = validated[0].name
    # Serialize the read-terminate-reap-spawn-store sequence: this sync
    # endpoint runs on Starlette's threadpool, so two overlapping drags could
    # otherwise both see the old proc, both spawn, and leak the one that loses
    # the assignment, a chip nothing later terminates.
    with _shelf_lock:
        if _shelf_proc is not None and _shelf_proc.poll() is None:
            _shelf_proc.terminate()
            try:
                _shelf_proc.wait(timeout=2)  # reap so it can't linger as a zombie
            except subprocess.TimeoutExpired:
                _shelf_proc.kill()
        with open(log_path, "ab") as log_f:
            _shelf_proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name("shelf.py"))],
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
    return {"ok": True}


# --- CapCut hand-off --------------------------------------------------------
#
# Push an explicit selection of clips into a CLOSED CapCut project's media
# panel (webui/capcut.py), the additive-only successor to the removed sync
# bin. Every path is validated through _safe_media_path exactly like /api/shelf
# and /api/export, and every draft the send/undo endpoints touch must be one
# CapCut itself lists, matched by its exact stored path (a made-up path can
# never steer a write). All three sit behind the same _reject_cross_origin
# guard as /api/shelf, since send/undo write files on the user's disk.


class CapcutSendBody(BaseModel):
    draft: str
    files: list[str]


class CapcutDraftBody(BaseModel):
    draft: str


def _resolve_capcut_draft(draft: str) -> str:
    """Confirm *draft* is exactly the path of one of CapCut's own projects,
    returning it unchanged, or raise 404.

    The send/undo endpoints only ever act on a draft the user could have
    picked from GET /api/capcut/projects. Matching by the exact stored path
    both gives a clean 404 for a stale or unknown project and blocks a client
    from steering a write at an arbitrary folder by passing a hand-crafted path
    (capcut.send_clips would otherwise treat any folder holding a
    draft_meta_info.json as a project). list_projects() reads CapCut's own
    library and may raise CapCutError (e.g. CapCut not installed); that surfaces
    as a 500 with its message, the same way GET /api/capcut/projects does.
    """
    try:
        projects = capcut.list_projects()
    except capcut.CapCutError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if not any(p["path"] == draft for p in projects):
        raise HTTPException(status_code=404, detail="That CapCut project is not there")
    return draft


@app.get("/api/capcut/projects")
def capcut_projects(request: Request) -> dict:
    """List CapCut projects for the target picker (name, path, open, modified).

    Read-only, but guarded like the write endpoints so a foreign page can't
    even enumerate the user's projects. A missing or unreadable CapCut library
    is a CapCutError, surfaced as a 500 whose detail the UI shows verbatim
    (for example, telling the user CapCut is not installed).
    """
    _reject_cross_origin(request)
    try:
        return {"projects": capcut.list_projects()}
    except capcut.CapCutError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/capcut/send")
def capcut_send(body: CapcutSendBody, request: Request) -> dict:
    """Append the selected clips to a closed CapCut project's media panel.

    Validates the whole request before writing anything: at least one clip,
    every clip path through _safe_media_path (same guard as export), and a
    draft CapCut actually lists. capcut.send_clips is additive and atomic, so
    its result dict (added / skipped / backup / panel_count) is returned
    verbatim. Error mapping: an open draft is a 409 the user can act on (close
    it, then resend); a clip that does not exist or a non-project path is the
    ValueError -> 400; any other schema/write surprise is a 500 with the
    engine's own message.
    """
    _reject_cross_origin(request)
    if not body.files:
        raise HTTPException(status_code=400, detail="Select clips first, then send.")
    # Validate every path up front: a mixed selection (one good clip, one
    # outside the footage folder or missing) fails the whole request rather
    # than half-populate the panel, mirroring /api/export.
    safe_paths = [_safe_media_path(f) for f in body.files]
    draft = _resolve_capcut_draft(body.draft)
    try:
        return capcut.send_clips(draft, [str(p) for p in safe_paths])
    except capcut.DraftOpenError:
        raise HTTPException(
            status_code=409,
            detail="That project is open in CapCut. Close it there first, then send again.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except capcut.CapCutError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/capcut/undo")
def capcut_undo(body: CapcutDraftBody, request: Request) -> dict:
    """Undo the last send to a CapCut project by restoring its newest backup.

    Same draft validation as send. capcut.restore_last_backup is returned
    verbatim (restored / backup / restored_files); an open draft is the only
    error it raises, mapped to a 409 the user can act on the same way send does.
    """
    _reject_cross_origin(request)
    draft = _resolve_capcut_draft(body.draft)
    try:
        return capcut.restore_last_backup(draft)
    except capcut.DraftOpenError:
        raise HTTPException(
            status_code=409,
            detail="That project is open in CapCut. Close it there first, then undo.",
        )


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


# --- Person library (face recognition) --------------------------------------
#
# Enroll a named person from reference photos, then find their clips (the
# search side lives with the other search endpoints). Photos are processed
# transiently and never sent anywhere off-device or persisted: only the
# derived embeddings and one small display crop are stored in the sidecar
# (multipart parsing may spool a large upload to a temp file that dies with
# the request, same as /api/search_image), and deleting a person removes
# all of it. Uses the same on-device InsightFace models as the faces index
# pass, resident in app state after first use.


# Enrollment crops are downscaled to this height for the People rail; a face
# chip does not need more pixels, and persons.crop stays a few KB.
_PERSON_CROP_HEIGHT = 160

# Padding around the detected face box (as a fraction of the box size) when
# cutting the display crop, so the chip reads as a small portrait rather
# than a tightly masked face.
_PERSON_CROP_PAD_FRAC = 0.25


def _face_analyzer():
    """Return the resident face analyzer, loading it on first use.

    Load-checked under a dedicated lock: the person endpoints are sync
    handlers served from FastAPI's threadpool, and two first-touch
    enrollments must not both pay the model load (or, on the very first
    ever run, the one-time model download). The unlocked reads elsewhere
    are safe because the analyzer is only ever set once, never reset.
    """
    with state.face_analyzer_lock:
        if state.face_analyzer is None:
            state.face_analyzer = indexer_extra.load_face_analyzer()
    return state.face_analyzer


def _person_crop_jpeg(img, bbox) -> bytes | None:
    """Cut a small padded JPEG portrait around *bbox* from *img* (BGR), for
    the People rail. Returns None when the padded box collapses or encoding
    fails; a person without a crop is fully functional, just faceless in
    the list."""
    import cv2

    height, width = img.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = (x2 - x1) * _PERSON_CROP_PAD_FRAC
    pad_y = (y2 - y1) * _PERSON_CROP_PAD_FRAC
    cx1 = int(max(0.0, x1 - pad_x))
    cy1 = int(max(0.0, y1 - pad_y))
    cx2 = int(min(float(width), x2 + pad_x))
    cy2 = int(min(float(height), y2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    face_img = img[cy1:cy2, cx1:cx2]
    crop_h = face_img.shape[0]
    if crop_h > _PERSON_CROP_HEIGHT:
        scale = _PERSON_CROP_HEIGHT / crop_h
        face_img = cv2.resize(
            face_img, (max(1, int(face_img.shape[1] * scale)), _PERSON_CROP_HEIGHT)
        )
    ok, encoded = cv2.imencode(".jpg", face_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return encoded.tobytes() if ok else None


def _embed_photo_faces(data: bytes) -> list[dict]:
    """Decode one uploaded reference photo and return one dict per detected
    face, most prominent (largest box) first: detector confidence, the
    L2-normalized float32 identity embedding, and a small JPEG display crop.

    Fully on-device; cv2.imdecode with IMREAD_COLOR also collapses RGBA and
    grayscale inputs to BGR (reference screenshots are often RGBA PNGs). An
    empty or undecodable upload simply has no faces (imdecode returns None
    for garbage bytes but RAISES on an empty buffer, so the empty case is
    guarded explicitly). This thin wrapper is the seam tests monkeypatch,
    mirroring indexer_extra._detect_faces.
    """
    import cv2

    if not data:
        return []
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return []
    faces = _face_analyzer().get(img)
    faces = sorted(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        reverse=True,
    )
    results = []
    for face in faces:
        results.append(
            {
                "det_score": float(face.det_score),
                "embedding": np.asarray(face.normed_embedding, dtype=np.float32),
                "crop": _person_crop_jpeg(img, tuple(float(v) for v in face.bbox)),
            }
        )
    return results


def _usable_reference_faces(
    photos: list[tuple[str, str | None, bytes]],
) -> tuple[list[dict], list[str]]:
    """Embed the most prominent face of each uploaded reference photo.

    *photos* is (filename, content_type, bytes) per upload. Returns
    (usable, skipped_filenames): a photo is skipped, never fatal, when its
    type is unsupported, it fails to decode, no face is found, or the best
    face is below the same detection floor the index pass uses, so weak
    references never silently poison a person's mean embedding.
    """
    usable: list[dict] = []
    skipped: list[str] = []
    for filename, content_type, data in photos:
        if not _is_supported_image_upload(content_type, filename):
            skipped.append(filename)
            continue
        faces = _embed_photo_faces(data)
        if not faces or faces[0]["det_score"] < indexer_extra.FACE_MIN_DET_SCORE:
            skipped.append(filename)
            continue
        usable.append(faces[0])
    return usable, skipped


def _recompute_person_reference(person_id: int, crop: bytes | None) -> None:
    """Recompute and store *person_id*'s reference embedding as the
    L2-normalized mean of every stored per-photo embedding. *crop* is stored
    only when given (None preserves the existing display crop)."""
    embeddings = [
        np.frombuffer(raw, dtype=np.float32)
        for raw in sidecar.person_photo_embeddings(person_id)
    ]
    mean = np.mean(np.stack(embeddings), axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0:
        mean = mean / norm
    sidecar.set_person_reference(
        person_id, embedding=mean.astype(np.float32).tobytes(), crop=crop
    )


def _person_payload(person_id: int) -> dict:
    """The JSON-safe person shape ({id, name, created_at, folder,
    photo_count}), blobs excluded; the crop is served by its own route."""
    person = sidecar.get_person(person_id)
    return {
        "id": person["id"],
        "name": person["name"],
        "created_at": person["created_at"],
        "folder": person["folder"],
        "photo_count": person["photo_count"],
    }


def _read_uploads(files: list[UploadFile]) -> list[tuple[str, str | None, bytes]]:
    """Materialize multipart uploads into (filename, content_type, bytes)
    tuples via the underlying spooled file, keeping the person endpoints
    fully synchronous (see create_person's docstring for why)."""
    return [
        (f.filename or "photo", f.content_type, f.file.read()) for f in files
    ]


def _enroll_photos_into(person_id: int, photos, *, keep_existing_crop: bool) -> dict:
    """Shared core of POST /api/persons and POST /api/persons/{id}/photos:
    embed the uploads, append the usable per-photo embeddings, recompute the
    mean reference, and store a display crop unless one is kept.

    Raises 400 when nothing usable was uploaded; the caller decides whether
    the person existed beforehand (and thus whether a crop is kept).
    """
    usable, skipped = _usable_reference_faces(photos)
    if not usable:
        raise HTTPException(
            status_code=400,
            detail="No usable face found in the uploaded photos. Use clear, "
            "well-lit photos with one visible face.",
        )
    for face in usable:
        sidecar.add_person_photo(person_id, face["embedding"].tobytes())
    crop = None
    if not keep_existing_crop:
        crop = next((f["crop"] for f in usable if f["crop"]), None)
    _recompute_person_reference(person_id, crop)
    return {
        "person": _person_payload(person_id),
        "photos_used": len(usable),
        "photos_skipped": skipped,
    }


@app.get("/api/persons")
def list_persons(folder: str | None = None) -> dict:
    """List the persons visible under the active *folder* scope: every
    global person, plus those scoped to that folder (or nested beneath it).
    No folder means global persons only; a folder-scoped person is listed
    when their folder is active and not elsewhere (design D6)."""
    folder = (folder or "").strip() or None
    return {"persons": sidecar.list_persons(folder=folder)}


@app.post("/api/persons")
def create_person(name: str = Form(...), files: list[UploadFile] = File(...)) -> dict:
    """Enroll a person from reference photos, or add photos to an existing
    person when the (trimmed) name is already enrolled: re-enrolling a name
    means "add to that person", mirroring create_collection.

    Deliberately a sync handler (unlike async search_image): FastAPI runs it
    in the threadpool, so the heavy work inside (the first-touch analyzer
    load, or on the very first run the one-time model download, plus
    per-photo inference) never blocks the event loop that is also serving
    status polls, thumbs, and previews.
    """
    name = (name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Person name is required")
    photos = _read_uploads(files)
    # Scope-blind existence probe: names are globally UNIQUE, and the
    # listing is folder-filtered now, so probing via list_persons() would
    # misclassify an existing folder-scoped person as brand new (and then
    # wrongly overwrite their crop, or delete them on a failed enrollment).
    existing = sidecar.get_person_by_name(name)
    person_id = sidecar.create_person(name)
    had_crop = existing is not None and existing["crop"] is not None
    try:
        return _enroll_photos_into(person_id, photos, keep_existing_crop=had_crop)
    except BaseException:
        # Any failure mid-enroll (a 400 for unusable photos, but also an
        # unexpected decode or inference error) must not leave a brand-new,
        # photo-less person behind; an existing person is never deleted.
        if existing is None:
            sidecar.delete_person(person_id)
        raise


@app.post("/api/persons/{person_id}/photos")
def add_person_photos(person_id: int, files: list[UploadFile] = File(...)) -> dict:
    """Add reference photos to an already-enrolled person, improving their
    mean embedding. Sync handler for the same threadpool reason as
    create_person. An existing display crop is kept; a person who somehow
    has none yet (enrollment crop encoding failed) gains one from these
    photos instead of staying faceless forever."""
    person = sidecar.get_person(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found")
    photos = _read_uploads(files)
    return _enroll_photos_into(
        person_id, photos, keep_existing_crop=person["crop"] is not None
    )


@app.delete("/api/persons/{person_id}")
def delete_person(person_id: int) -> dict:
    """Remove a person and every artifact derived from their photos.

    Deleting an unknown id is success, not an error, mirroring DELETE
    /api/collections/{id}. Footage face detections are unlabeled and belong
    to the index, not the person, so they are untouched.
    """
    sidecar.delete_person(person_id)
    return {"ok": True}


@app.get("/api/persons/{person_id}/crop")
def person_crop(person_id: int) -> Response:
    person = sidecar.get_person(person_id)
    if person is None or not person["crop"]:
        raise HTTPException(status_code=404, detail="No face image stored for this person")
    return Response(content=person["crop"], media_type="image/jpeg")


class PersonPatchBody(BaseModel):
    name: str | None = None
    folder: str | None = None


@app.patch("/api/persons/{person_id}")
def update_person(person_id: int, body: PersonPatchBody) -> dict:
    """Rename a person and/or change their scope (folder null promotes to
    global). Renaming onto a name a DIFFERENT person holds is a 409 whose
    detail carries both ids, so the UI can offer merging as the follow-up
    instead of ever silently fusing two people (design D7).

    Absent fields are left untouched (model_fields_set distinguishes "not
    sent" from an explicit null, which for folder means promote-to-global).
    """
    if sidecar.get_person(person_id) is None:
        raise HTTPException(status_code=404, detail="Person not found")
    fields = body.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=400, detail="Nothing to update: provide name and/or folder"
        )
    if "name" in fields:
        name = (body.name or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Person name is required")
        try:
            sidecar.rename_person(person_id, name)
        except sidecar.PersonNameConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "name_conflict",
                    "person_id": person_id,
                    "existing_id": exc.existing_id,
                    "name": name,
                },
            )
    if "folder" in fields:
        folder = (body.folder or "").strip() or None
        sidecar.set_person_folder(person_id, folder)
    return {"person": _person_payload(person_id)}


class PersonMergeBody(BaseModel):
    into_id: int


@app.post("/api/persons/{person_id}/merge")
def merge_person(person_id: int, body: PersonMergeBody) -> dict:
    """Merge person {person_id} into into_id: references move, matching
    strength combines (the target's mean is recomputed over the union), the
    target keeps its name and crop (backfilled from the source only if the
    target has none), and the source ceases to exist. The footage face
    index is never touched (design D7).
    """
    if person_id == body.into_id:
        raise HTTPException(status_code=400, detail="Cannot merge a person into themselves")
    if sidecar.get_person(person_id) is None or sidecar.get_person(body.into_id) is None:
        raise HTTPException(status_code=404, detail="Person not found")
    sidecar.merge_persons(person_id, into_id=body.into_id)
    # Recompute the combined mean at this layer (embeddings are opaque in
    # the sidecar). Skipped when neither person had photo references: there
    # is nothing to average, and the target's stored mean stays valid.
    if sidecar.person_photo_embeddings(body.into_id):
        _recompute_person_reference(body.into_id, crop=None)
    return {"person": _person_payload(body.into_id)}


# --- Face browser (faces overview, crops, enroll-from-faces) -----------------
#
# The cast-list surface over the unlabeled faces index: detections cluster
# on demand (webui.faces.cluster_faces, design D1) and the clusters exist
# only in the response (D2). Everything a client does with a cluster
# references stable faces.id values, so re-clustering never breaks an
# action. Crops are cut on demand into the disposable cache (D9); nothing
# persists until the user names a cluster, which enrolls the person from
# the cluster's own best detections (D5).


def _face_crop_jpeg_for_row(row: dict) -> bytes | None:
    """Cut the standard padded portrait JPEG for one stored detection: seek
    the frame at (file, t), map the fractional bbox to pixels, and reuse the
    person-chip crop (same padding and chip height as enrollment crops).

    Returns None on ANY failure, never raises: a missing or moved source
    file, or a wiped cache dir (recreated here on demand, since the cache
    is disposable by design), should degrade to "no image", not break the
    caller (enrollment proceeds faceless, the crop route 500s). Everything
    including the temp-file setup sits inside the try for that reason. This
    thin wrapper is also the seam tests monkeypatch, mirroring
    _embed_photo_faces.
    """
    import cv2

    frame_path = None
    try:
        FACE_CROP_DIR.mkdir(parents=True, exist_ok=True)
        src = Path(row["file"])
        if media.is_supported_photo_file(src.name):
            img = cv2.imread(str(src))
            if img is None:
                return None
        else:
            fd, frame_path_str = tempfile.mkstemp(suffix=".jpg", dir=str(FACE_CROP_DIR))
            os.close(fd)
            frame_path = Path(frame_path_str)
            if not indexer_extra._extract_frame_at(
                src, frame_path, float(row["t"]),
                width=indexer_extra._FACE_FRAME_WIDTH,
            ):
                return None
            img = cv2.imread(str(frame_path))
        if img is None:
            return None
        height, width = img.shape[:2]
        x1 = float(row["x"]) * width
        y1 = float(row["y"]) * height
        bbox = (x1, y1, x1 + float(row["w"]) * width, y1 + float(row["h"]) * height)
        return _person_crop_jpeg(img, bbox)
    except Exception:  # noqa: BLE001
        return None
    finally:
        if frame_path is not None:
            frame_path.unlink(missing_ok=True)


@app.get("/api/faces_overview")
def faces_overview(
    folder: str | None = None,
    strictness: str = "normal",
    media: str = media.MEDIA_VIDEO,
) -> dict:
    """Browse the indexed faces as frequency-sorted clusters, scoped to a
    folder (or the whole library without one). Clusters are computed per
    request and never persisted; each carries its stable detection ids, its
    best detection (the det_score seed, whose crop represents the cluster),
    and the enrolled person it matches above FACE_MATCH_THRESHOLD, labeled
    rather than hidden so recognition coverage stays visible (design D3).
    """
    if strictness not in CLUSTER_THRESHOLDS:
        raise HTTPException(
            status_code=422,
            detail=f"strictness must be one of {sorted(CLUSTER_THRESHOLDS)}",
        )
    folder = (folder or "").strip() or None
    kind = _parse_media(media)
    if folder is None:
        # Video-mode with no folder keeps detections that have no sidecar
        # row yet (metadata pass not reached, and the existing tests).
        # Photo-mode only shows faces whose files row is a still.
        rows = []
        for row in sidecar.all_faces():
            meta = sidecar.get_file(row["file"])
            row_kind = (meta.get("media_type") or "video") if meta else "video"
            if row_kind == kind:
                rows.append(row)
    else:
        rows = sidecar.faces_for_files(sidecar.files_in_folder(folder, media_type=kind))

    clusters = cluster_faces(rows, threshold=CLUSTER_THRESHOLDS[strictness])

    references = sidecar.all_person_references()
    ref_matrix = None
    if references:
        ref_matrix = np.stack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in references]
        )

    payload = []
    for cluster in clusters:
        members = [rows[i] for i in cluster["indexes"]]
        files = sorted({m["file"] for m in members})
        # Join order within a cluster is det_score-descending (the walk
        # order), so the first member is the seed and best detection.
        best = members[0]
        person = None
        if ref_matrix is not None:
            sims = ref_matrix @ cluster["centroid"]
            top = int(np.argmax(sims))
            if float(sims[top]) >= FACE_MATCH_THRESHOLD:
                person = {
                    "id": references[top]["person_id"],
                    "name": references[top]["name"],
                }
        payload.append(
            {
                "count": len(files),
                "detections": len(members),
                "files": files,
                "best": {
                    "face_id": best["id"],
                    "file": best["file"],
                    "t": best["t"],
                    "bbox": {"x": best["x"], "y": best["y"], "w": best["w"], "h": best["h"]},
                    "det_score": best["det_score"],
                },
                "sample_face_ids": [m["id"] for m in members[:FACE_ENROLL_REFERENCES]],
                "person": person,
            }
        )

    # Most frequently appearing first (clip count, then detection count);
    # the sort is stable, so ties keep founding order and the response is
    # deterministic for a given index state.
    payload.sort(key=lambda c: (-c["count"], -c["detections"]))
    for index, cluster in enumerate(payload):
        cluster["cluster_index"] = index
    return {"clusters": payload, "strictness": strictness}


@app.get("/api/face_crop")
def face_crop(face_id: int):
    """Serve the small portrait JPEG for one stored detection, cut on
    demand and cached in the disposable cache keyed by the stable face id
    (design D9). 404 for an unknown id; the detection's file passes the
    same footage-root guard as every file-taking endpoint."""
    rows = sidecar.faces_by_ids([face_id])
    if not rows:
        raise HTTPException(status_code=404, detail="Face not found")
    row = rows[0]
    _safe_media_path(row["file"])
    FACE_CROP_DIR.mkdir(parents=True, exist_ok=True)
    out = FACE_CROP_DIR / f"{_cache_key('face_crop', face_id)}.jpg"
    if not out.exists():
        data = _face_crop_jpeg_for_row(row)
        if data is None:
            raise HTTPException(status_code=500, detail="Face crop generation failed")
        out.write_bytes(data)
    return FileResponse(out, media_type="image/jpeg")


def _label_embedding(embedding: np.ndarray, references: list[dict], ref_matrix) -> dict | None:
    """Return the {id, name} of the enrolled person best matching
    *embedding* at or above FACE_MATCH_THRESHOLD, or None. Max-cosine over
    per-reference rows, the shipped matching; scope-blind by design D6."""
    if ref_matrix is None:
        return None
    sims = ref_matrix @ embedding
    top = int(np.argmax(sims))
    if float(sims[top]) < FACE_MATCH_THRESHOLD:
        return None
    return {"id": references[top]["person_id"], "name": references[top]["name"]}


@app.get("/api/clip_faces")
def clip_faces(file: str, t: float) -> dict:
    """The player highlighter's data: the stored detections at the sampled
    moment nearest *t*, within one sampling interval, plus that moment's
    timestamp so the UI can say which moment the boxes belong to when the
    playhead sits between samples (design D8). Beyond one interval there
    are no honest boxes to draw, so the payload is empty rather than
    showing far-away detections on the wrong content. Each detection
    carries the enrolled person it matches, so a known face is identified
    in place.
    """
    p = _safe_media_path(file)
    # Look up by both the raw client string and the resolved path: faces
    # rows key on whatever string the indexer stored, which the UI echoes
    # back verbatim, but a caller may also pass an unresolved variant.
    rows = sidecar.faces_for_files({file, str(p)})
    empty = {"file": file, "t": None, "faces": []}
    if not rows:
        return empty
    # Deterministic tie-break: a playhead exactly between two samples takes
    # the earlier one, rather than set-iteration order.
    nearest = min({r["t"] for r in rows}, key=lambda s: (abs(s - t), s))
    if abs(nearest - t) > indexer_extra.FACE_FRAME_INTERVAL_SEC:
        return empty

    references = sidecar.all_person_references()
    ref_matrix = None
    if references:
        ref_matrix = np.stack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in references]
        )
    faces = []
    for row in rows:
        if row["t"] != nearest:
            continue
        embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        faces.append(
            {
                "face_id": row["id"],
                "bbox": {"x": row["x"], "y": row["y"], "w": row["w"], "h": row["h"]},
                "det_score": row["det_score"],
                "person": _label_embedding(embedding, references, ref_matrix),
            }
        )
    return {"file": file, "t": nearest, "faces": faces}


class PersonFromFacesBody(BaseModel):
    name: str
    face_ids: list[int]
    folder: str | None = None
    # The highlighter's name-from-one-box path: the index is searched for
    # the detections closest to the given ones (at the calibrated
    # same-footage cluster threshold) to fill the reference set up to the
    # cap, so a single-detection enrollment still gets multi-angle
    # references ("strengthened by matching detections the index already
    # holds", face-highlighter spec).
    strengthen: bool = False


def _strengthen_from_index(rows: list[dict]) -> list[dict]:
    """Fill *rows* (already det_score-capped) up to FACE_ENROLL_REFERENCES
    with the stored detections most similar to them: max-cosine against the
    given embeddings, admitted at or above FACE_CLUSTER_THRESHOLD, the M0-
    calibrated same-person-in-footage bar, best matches first. Same
    brute-force full-table read as search, so a single-detection enrollment
    costs one extra scan."""
    given = {r["id"] for r in rows}
    queries = np.stack(
        [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
    )
    candidates = [r for r in sidecar.all_faces() if r["id"] not in given]
    if not candidates:
        return rows
    matrix = np.stack(
        [np.frombuffer(r["embedding"], dtype=np.float32) for r in candidates]
    )
    sims = (matrix @ queries.T).max(axis=1)
    ranked = sorted(zip(candidates, sims), key=lambda cs: -float(cs[1]))
    extra = [
        c for c, s in ranked if float(s) >= FACE_CLUSTER_THRESHOLD
    ][: FACE_ENROLL_REFERENCES - len(rows)]
    return rows + extra


@app.post("/api/persons/from_faces")
def create_person_from_faces(body: PersonFromFacesBody) -> dict:
    """Enroll a person directly from stored detections (naming a cluster):
    the detections' embeddings become the person's reference embeddings, no
    external photos needed, and the display crop is cut from the best
    detection's frame (design D5). *folder* scopes the person to that
    folder; omitted means global (design D6).

    An existing name means add-to-that-person, mirroring photo enrollment:
    references extend the person, and their crop and scope stay untouched.
    Unknown face ids are rejected before anything is written.
    """
    name = (body.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Person name is required")
    if not body.face_ids:
        raise HTTPException(status_code=400, detail="face_ids is required")

    rows = sidecar.faces_by_ids(body.face_ids)
    found = {r["id"] for r in rows}
    missing = sorted(set(body.face_ids) - found)
    if missing:
        raise HTTPException(status_code=400, detail=f"Unknown face ids: {missing}")

    # Cap references at the top FACE_ENROLL_REFERENCES by det_score even if
    # the client sends more: the design's over-merge mitigation counts on
    # this bound (a contaminated cluster pollutes at most a handful of
    # references), so it is enforced here rather than trusted client-side.
    rows = sorted(rows, key=lambda r: -float(r["det_score"]))[:FACE_ENROLL_REFERENCES]

    # The display crop comes from the detections the CLIENT chose, before
    # any strengthening: a highlighter click is a pointing gesture, and the
    # chip must show the face that was pointed at, not a sharper frame of
    # the same person from elsewhere in the library (M4 review). Strengthen
    # only ever widens the reference embeddings.
    given_rows = rows
    if body.strengthen and len(rows) < FACE_ENROLL_REFERENCES:
        rows = _strengthen_from_index(rows)

    folder = (body.folder or "").strip() or None
    existing = sidecar.get_person_by_name(name)
    person_id = sidecar.create_person(name, folder=folder)
    try:
        for row in rows:
            sidecar.add_person_photo(person_id, row["embedding"])
        crop = None
        if existing is None or existing["crop"] is None:
            # The client-chosen sharpest face becomes the chip; an
            # uncuttable frame (moved file, decode failure) degrades to a
            # faceless person rather than failing the enrollment, since the
            # references are already safely in the sidecar.
            best = max(given_rows, key=lambda r: r["det_score"])
            crop = _face_crop_jpeg_for_row(best)
        _recompute_person_reference(person_id, crop)
    except BaseException:
        # A failure mid-enroll must not leave a brand-new person behind in
        # a half-written state; an existing person is never deleted (same
        # cleanup contract as photo enrollment).
        if existing is None:
            sidecar.delete_person(person_id)
        raise
    return {"person": _person_payload(person_id), "references_added": len(rows)}


# --- Export to editor -------------------------------------------------------
#
# Hands a selection of clips to a video editor (CapCut) as a folder: either
# symlinks to the real source files (lightweight, gathers clips without
# copying gigabytes of 4K video, but footage must stay in place) or portable
# copies (self-contained, the folder can be moved). Writes only under
# EXPORT_ROOT, guarded the same way every other write/read boundary in this
# file is: a client-supplied name is sanitized (_safe_export_name) before it
# becomes part of a filesystem path, and every client-supplied `file` still
# goes through _safe_media_path, same as any other endpoint that touches a
# client path.


class ExportItem(BaseModel):
    file: str
    start: float | None = None


class ExportBody(BaseModel):
    items: list[ExportItem]
    name: str | None = None
    copy: bool = False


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

    for p in safe_paths:
        entry_path = _unique_export_path(dest_dir, p.name)
        if body.copy:
            # A real copy: self-contained and portable, so the exported
            # folder can be moved or handed off without keeping the source
            # footage connected. shutil.copy2 preserves metadata (mtime etc.)
            # like a Finder copy would.
            shutil.copy2(p, entry_path)
        else:
            # A symlink, not a copy: avoids duplicating gigabytes of 4K
            # source video on every export. macOS Finder and CapCut both
            # follow symlinks transparently when importing, but the source
            # footage must stay connected and in place.
            entry_path.symlink_to(p)
    return {"ok": True, "path": str(dest_dir), "count": len(safe_paths), "copied": body.copy}


def _idle_block() -> dict:
    """The idle-unload state for /api/status and the settings endpoint: the
    setting, whether the model is loaded, and the live countdown to sleep."""
    reindexing = bool(state.reindex_status.get("running"))
    loaded = _model_loaded()
    return {
        "enabled": bool(state.idle_settings["enabled"]),
        "timeout_s": int(state.idle_settings["timeout_s"]),
        "model_loaded": loaded,
        "seconds_until_sleep": _seconds_until_idle_unload(
            _now(), state.last_activity, state.idle_settings, loaded, reindexing
        ),
    }


class IdleUnloadBody(BaseModel):
    enabled: bool
    timeout_s: int | None = None


@app.post("/api/settings/idle_unload")
def set_idle_unload(body: IdleUnloadBody) -> dict:
    """Toggle idle-unload and optionally set the sleep timeout, taking effect
    immediately and persisting across restarts. An unknown timeout is rejected
    so the Settings picker and the server stay in step."""
    if body.timeout_s is not None and body.timeout_s not in IDLE_TIMEOUT_CHOICES:
        raise HTTPException(
            status_code=400,
            detail=f"timeout_s must be one of {list(IDLE_TIMEOUT_CHOICES)} seconds.",
        )
    state.idle_settings = {
        "enabled": bool(body.enabled),
        "timeout_s": body.timeout_s if body.timeout_s is not None
        else state.idle_settings["timeout_s"],
    }
    _save_idle_settings(state.idle_settings)
    return _idle_block()


def _reload_index_bindings() -> None:
    """After BROLL_DATA changes, re-open SQLite + Chroma and reload roots/settings.

    Callers must already have set os.environ["BROLL_DATA"] (and created the
    directory). Safe to call when the new location is empty: init_db creates
    schema, the store opens an empty collection, roots fall back to default.
    """
    global FOOTAGE_ROOTS, FOOTAGE_ROOT, INDEX_SETTINGS
    sidecar.data_dir().mkdir(parents=True, exist_ok=True)
    sidecar.init_db()
    FOOTAGE_ROOTS = _load_footage_roots()
    FOOTAGE_ROOT = FOOTAGE_ROOTS[0]
    INDEX_SETTINGS = index_settings.load()
    state.idle_settings = _load_idle_settings()
    # Drop any resident chromadb handle pointing at the previous path.
    state.store = SentryStore(backend="local", model=MODEL)
    state.photo_store = SentryStore(backend="local", model=MODEL, media_kind="photo")


def _apply_index_location(path: Path) -> dict:
    """Point the live process at *path* as BROLL_DATA and persist to conf."""
    path = path.expanduser()
    try:
        path.mkdir(parents=True, exist_ok=True)
        path = path.resolve()
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not use that folder as the index location: {exc}",
        ) from exc
    if not path.is_dir():
        raise HTTPException(status_code=400, detail="Index location must be a folder")

    os.environ["BROLL_DATA"] = str(path)
    # Clear an explicit BROLL_DB override so vectors follow the new root's db/.
    os.environ.pop("BROLL_DB", None)
    _reload_index_bindings()

    persisted = True
    try:
        _persist_index_location(path)
    except OSError:
        persisted = False

    summary = index_package.summarize_location(path, model=MODEL)
    summary["ok"] = True
    summary["persisted"] = persisted
    return summary


def _model_has_vectors(model_key: str) -> bool:
    """True when the Chroma collection for *model_key* already has chunks."""
    try:
        store = SentryStore(backend="local", model=model_key)
        return int(store.collection.count()) > 0
    except Exception:  # noqa: BLE001 - status probe must never wedge Settings
        return False


def _model_payload() -> dict:
    options = []
    for key in ALLOWED_MODELS:
        has = _model_has_vectors(key)
        options.append({
            "id": key,
            "label": key,
            "blurb": _MODEL_BLURBS.get(key, ""),
            "has_vectors": has,
        })
    current_has = _model_has_vectors(MODEL)
    return {
        "model": MODEL,
        "options": options,
        "needs_reindex": not current_has,
        "ram_hint": "qwen2b fits ~24GB Macs; qwen8b wants ~32GB+ (your choice is saved to brolly.conf).",
    }


def _apply_model(model_key: str) -> dict:
    """Switch the resident scene model, persist BROLL_MODEL, reopen the store."""
    global MODEL
    key = (model_key or "").strip().lower()
    if key not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"model must be one of {list(ALLOWED_MODELS)}",
        )
    if state.reindex_status.get("running"):
        raise HTTPException(
            status_code=409,
            detail="Wait for the current re-index to finish before changing the model.",
        )

    prev = MODEL
    MODEL = key
    os.environ["BROLL_MODEL"] = key

    # Drop the old weights and open the collection for the new key. The
    # embedder reloads on the next search (or we warm it lazily); unload
    # frees RAM immediately when leaving an 8B model.
    with state.embedder_lock:
        if state.embedder is not None:
            try:
                state.embedder.unload()
            except Exception:  # noqa: BLE001
                pass
        state.embedder = LocalEmbedder(key)
    try:
        state.store = SentryStore(backend="local", model=key)
        state.photo_store = SentryStore(backend="local", model=key, media_kind="photo")
    except Exception as exc:  # noqa: BLE001
        # Roll back the label if the store cannot open, so status stays honest.
        MODEL = prev
        os.environ["BROLL_MODEL"] = prev
        raise HTTPException(
            status_code=500, detail=f"Could not open the vector store for {key}: {exc}"
        ) from exc

    persisted = True
    try:
        _persist_conf_var("BROLL_MODEL", key)
    except OSError:
        persisted = False

    payload = _model_payload()
    payload["ok"] = True
    payload["persisted"] = persisted
    payload["changed"] = prev != key
    payload["previous"] = prev
    return payload


@app.get("/api/model")
def get_model() -> dict:
    """Current scene model and whether each option already has an index."""
    return _model_payload()


class ModelBody(BaseModel):
    model: str


@app.post("/api/model")
def set_model(body: ModelBody) -> dict:
    """Set the scene model from Settings (writes BROLL_MODEL in brolly.conf).

    Switching models does not convert existing vectors: if the new model has
    no index yet, scene search stays empty until Re-index runs.
    """
    return _apply_model(body.model)


@app.get("/api/index_location")
def get_index_location() -> dict:
    """Where the durable index lives (SQLite + scene vectors) and basic stats."""
    return index_package.summarize_location(model=MODEL)


class IndexLocationBody(BaseModel):
    path: str


@app.post("/api/index_location")
def set_index_location(body: IndexLocationBody) -> dict:
    """Set the durable index root (Settings: Index location).

    Creates the folder if needed, switches BROLL_DATA for this process, reloads
    the sidecar and vector store, and writes BROLL_DATA into brolly.conf so
    CLI index and the next start use the same place.
    """
    if state.reindex_status.get("running"):
        raise HTTPException(
            status_code=409,
            detail="Wait for the current re-index to finish before changing the index location.",
        )
    raw = (body.path or "").strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Path is required")
    return _apply_index_location(Path(raw))


class IndexExportBody(BaseModel):
    destination: str


@app.post("/api/index/export")
def export_index_api(body: IndexExportBody) -> dict:
    """Copy the current index into *destination* for moving with an SSD."""
    if state.reindex_status.get("running"):
        raise HTTPException(
            status_code=409,
            detail="Wait for the current re-index to finish before exporting.",
        )
    dest = (body.destination or "").strip()
    if not dest:
        raise HTTPException(status_code=400, detail="destination is required")
    try:
        return index_package.export_index(dest, model=MODEL)
    except IndexPackageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class IndexImportBody(BaseModel):
    source: str
    # When set, copy into this folder and switch to it. When omitted, copy into
    # the current index location (or use source in place if it is already there).
    destination: str | None = None
    use_as_location: bool = True


@app.post("/api/index/import")
def import_index_api(body: IndexImportBody) -> dict:
    """Import an exported index folder, optionally switching BROLL_DATA to it.

    Default: if *destination* is omitted and *use_as_location* is true, the
    source folder becomes the active index location (ideal when the export
    already lives on the shared SSD). If destination is set, files are copied
    there and that path becomes active when use_as_location is true.
    """
    if state.reindex_status.get("running"):
        raise HTTPException(
            status_code=409,
            detail="Wait for the current re-index to finish before importing.",
        )
    source = (body.source or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="source is required")

    dest_raw = (body.destination or "").strip() or None
    try:
        if dest_raw:
            result = index_package.import_index(
                source, destination=dest_raw, model=MODEL,
            )
            active = Path(dest_raw)
        else:
            # Use the export folder itself as the live index (no second copy).
            src_path = Path(source).expanduser().resolve()
            result = index_package.import_index(
                source, destination=src_path, model=MODEL, in_place=True,
            )
            active = src_path
    except IndexPackageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    switched = False
    persisted = False
    if body.use_as_location:
        summary = _apply_index_location(active)
        switched = True
        persisted = bool(summary.get("persisted"))
        result["location"] = summary
    result["switched"] = switched
    result["persisted"] = persisted
    return result


@app.get("/api/status")
def status() -> dict:
    stats = state.store.get_stats() if state.store is not None else {
        "unique_source_files": 0,
        "total_chunks": 0,
    }
    photo_stats = state.photo_store.get_stats() if state.photo_store is not None else {
        "unique_source_files": 0,
        "total_chunks": 0,
    }
    return {
        "model": MODEL,
        "footage_root": str(FOOTAGE_ROOT),
        "footage_roots": _roots_payload(),
        "indexed_clips": stats["unique_source_files"],
        "indexed_chunks": stats["total_chunks"],
        "indexed_photos": photo_stats["unique_source_files"],
        "indexed_photo_chunks": photo_stats["total_chunks"],
        "sidecar": sidecar.counts(),
        "faces": sidecar.face_counts(),
        "reindex": state.reindex_status,
        # Which optional passes are currently on, so the progress stepper can
        # size itself to the stages a run will actually execute instead of a
        # hard-coded five.
        "index_passes": index_settings.enabled_passes(INDEX_SETTINGS),
        "idle_unload": _idle_block(),
        "index_location": index_package.summarize_location(model=MODEL),
        "scene_model": _model_payload(),
        # Folder renames this server followed automatically, so the page can
        # mention it once -- the user's one chance to notice a wrong guess.
        "renamed_roots": RENAMED_ROOTS,
    }


def _run_metadata_stage(max_seconds: float = 0.0, force_paths: set[str] | None = None) -> None:
    """Run the incremental metadata/phash pass and report it in reindex_status.

    A separate stage from the vector index above: it shells out to ffprobe
    and ffmpeg only and never loads the Qwen model, so it is safe to run
    right after the vector index without stacking a second model on the
    resident one.

    *max_seconds*/*force_paths* carry the skip-long-videos limit: this stage
    is the authoritative walk that records over-limit clips into the skipped
    list (and clears them when they drop back under the limit).
    """
    state.reindex_status.update(stage="metadata", done=0, total=0, message="metadata")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    for root in _connected_roots():
        indexer_extra.run(
            root, progress_cb=_on_progress,
            max_seconds=max_seconds, force_paths=force_paths,
        )


def _run_ocr_stage(max_seconds: float = 0.0, force_paths: set[str] | None = None) -> None:
    """Run the incremental OCR pass and report it in reindex_status.

    Runs after the metadata stage: on-screen text search wants a clip's
    duration/folder recorded first, though the OCR pass itself only needs
    ffmpeg (frame sampling) and the on-device Apple Vision recognizer, so
    like the metadata stage it never loads the Qwen model either.
    """
    state.reindex_status.update(stage="ocr", done=0, total=0, message="ocr")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    try:
        for root in _connected_roots():
            indexer_extra.run_ocr(
                root, progress_cb=_on_progress,
                max_seconds=max_seconds, force_paths=force_paths,
            )
    except ImportError as exc:
        # The recognizer itself is missing, so every clip would fail the same
        # way. Report it once and let the remaining stages run rather than
        # failing the whole re-index over one optional pass.
        print(f"[webui] OCR pass unavailable: {exc}")


def _run_speech_stage(max_seconds: float = 0.0, force_paths: set[str] | None = None) -> None:
    """Run the incremental transcript pass and report it in reindex_status.

    Runs after the OCR stage: spoken-word search wants a clip's
    duration/folder recorded first, though the transcript pass itself only
    needs ffmpeg (audio extraction) and a resident, on-device Whisper model,
    so like the metadata and OCR stages it never loads the Qwen model
    either.
    """
    state.reindex_status.update(stage="speech", done=0, total=0, message="speech")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    try:
        for root in _connected_roots():
            indexer_extra.run_speech(
                root, progress_cb=_on_progress,
                max_seconds=max_seconds, force_paths=force_paths,
            )
    except ImportError as exc:
        # Missing whisper binding. Same policy as the OCR stage: report once,
        # keep the rest of the re-index going.
        print(f"[webui] speech pass unavailable: {exc}")


def _run_photo_vectors_stage() -> None:
    """Embed stills into the photo Chroma collection (one vector per file)."""
    state.reindex_status.update(stage="vectors", done=0, total=0, message="photos")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message="photos")

    for root in _connected_roots():
        indexer_photos.run_vectors(root, model=MODEL, progress_cb=_on_progress)


def _run_photo_metadata_stage() -> None:
    state.reindex_status.update(stage="metadata", done=0, total=0, message="photo metadata")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    for root in _connected_roots():
        indexer_photos.run_metadata(root, progress_cb=_on_progress)


def _run_photo_ocr_stage() -> None:
    state.reindex_status.update(stage="ocr", done=0, total=0, message="photo ocr")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    try:
        for root in _connected_roots():
            indexer_photos.run_ocr(root, progress_cb=_on_progress)
    except ImportError as exc:
        print(f"[webui] photo OCR pass unavailable: {exc}")


def _run_photo_faces_stage() -> None:
    state.reindex_status.update(stage="faces", done=0, total=0, message="photo faces")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    for root in _connected_roots():
        indexer_photos.run_faces(root, progress_cb=_on_progress)


def _run_faces_stage(max_seconds: float = 0.0, force_paths: set[str] | None = None) -> None:
    """Run the incremental faces pass and report it in reindex_status.

    Runs after the speech stage (final stage in the reindex sequence):
    person search wants a clip's duration/folder recorded first, though the
    faces pass itself only needs ffmpeg (frame sampling) and on-device
    InsightFace models via onnxruntime, so like every other extra stage it
    never loads the Qwen model either.
    """
    state.reindex_status.update(stage="faces", done=0, total=0, message="faces")

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(stage=stage, done=done, total=total, message=stage)

    for root in _connected_roots():
        indexer_extra.run_faces(
            root, progress_cb=_on_progress,
            max_seconds=max_seconds, force_paths=force_paths,
        )


def _run_heal_stage() -> None:
    """Re-link clips that moved on disk, BEFORE the vector pass runs.

    Ordering is the whole point (see the call site): a clip that was renamed or
    dragged to another folder keeps valid vectors/segments/faces, only its path
    changed. heal_moves re-keys the existing index onto the new path so the
    `sentrysearch index` pass that follows sees it as already-indexed and does
    not re-probe and re-embed multi-GB footage as if it were new.

    Skipped silently when the store is not open (state.store is None): there is
    nothing to re-key against. Isolated in its own try/except: heal is
    best-effort housekeeping, and heal_moves already tolerates offline drives
    itself, so any failure here is recorded to the log and the reindex carries
    on rather than aborting. The agreed summary counts land in
    reindex_status["heal"] so /api/status carries them to the frontend; on a
    failure the key is left cleared (it was reset at reindex start) rather than
    reporting a half-computed count.
    """
    if state.store is None:
        return
    state.reindex_status.update(
        stage="heal", done=0, total=0, message="re-linking moved clips"
    )

    def _on_progress(stage: str, done: int, total: int) -> None:
        state.reindex_status.update(
            stage=stage, done=done, total=total, message="re-linking moved clips"
        )

    try:
        result = heal.heal_moves(
            state.store, sidecar, _connected_roots(), progress_cb=_on_progress
        )
        state.reindex_status["heal"] = {
            "healed": len(result["healed"]),
            "ambiguous": len(result["ambiguous"]),
            "vanished_unmatched": len(result["vanished_unmatched"]),
            "errors": len(result["errors"]),
        }
    except Exception as exc:  # noqa: BLE001 - heal must never abort the reindex
        print(f"[webui] heal stage error: {exc}")


def _run_reindex() -> None:
    with state.reindex_lock:
        state.reindex_status.update(
            running=True, stage="vectors", done=0, total=0, message="starting"
        )
        # Drop any heal summary left over from a previous run so /api/status
        # never shows a stale count before this run's heal stage recomputes it.
        # The key is (re)added only when the heal stage actually runs below.
        state.reindex_status.pop("heal", None)
        # The index runs in a separate `sentrysearch` process with its own model
        # copy. The web server's resident search model is idle during indexing,
        # so drop it first: otherwise an 8B model is held twice (~16GB wasted),
        # which pushes a 48GB Mac into swap. It reloads on the next search.
        if state.embedder is not None:
            try:
                state.embedder.unload()
            except Exception:  # noqa: BLE001 - freeing the model must not block indexing
                pass
        try:
            # Ensure the sidecar schema exists before this function reads the
            # skipped/force-index tables (the per-stage passes call init_db too,
            # but the length-limit bookkeeping below runs before any of them).
            sidecar.init_db()
            # The "skip long videos" limit (0 = off) and the user's "add
            # anyway" set, read once for the whole run. Every stage below honors
            # them: the vectors pass via --max-duration, the extra passes via
            # their own gate, and a force-added clip is indexed regardless.
            max_seconds = _max_index_seconds()
            force_paths = set(sidecar.list_force_index())
            # Which optional passes this run will execute, also read once, for
            # the same reason: a toggle flipped mid-run must not change the
            # stages of a run already in flight (the progress stepper is sized
            # from this at the moment the run starts). Changing a preference
            # takes effect on the next run.
            passes = index_settings.enabled_passes(INDEX_SETTINGS)
            # Publish what THIS run locked in, so the progress stepper sizes
            # itself to the stages actually queued rather than to the live
            # preference (which the user may flip while the run is going).
            state.reindex_status["passes"] = dict(passes)

            # Reconnect before cleaning: a renamed root is followed whole, then
            # renamed/moved clips are matched back to their records, and only
            # what still can't be found gets pruned. Order matters -- pruning
            # first would destroy the derived data a reconnect preserves, and
            # the scene pass after would re-embed everything from scratch.
            state.reindex_status.update(
                stage="vectors", done=0, total=0, message="finding renamed folders"
            )
            try:
                _relocate_missing_roots()
            except Exception:  # noqa: BLE001 - reconnects are best-effort
                pass
            state.reindex_status.update(
                stage="vectors", done=0, total=0, message="finding moved clips"
            )
            try:
                def _relink_progress(done: int, total: int) -> None:
                    state.reindex_status.update(
                        stage="vectors", done=done, total=total,
                        message="finding moved clips",
                    )

                # Readable roots only: a half-mounted drive's clips all look
                # missing, and relinking them onto same-content copies under
                # another root would strand the real files when it recovers.
                readable = [r for r in _connected_roots() if _root_readable(r)]
                moved = relink.relink_moved_files(
                    state.store, readable,
                    file_gone=_file_truly_gone, progress_cb=_relink_progress,
                )
                if moved:
                    print(f"[webui] reconnected {moved} moved/renamed clip(s)")
            except Exception:  # noqa: BLE001 - reconnects are best-effort
                pass

            # Content-exact fallback, after the rename-shaped relink above and
            # before the prune below: heal re-keys any clip relink left
            # unclaimed onto its new path by content fingerprint, so the vector
            # pass sees it as already-indexed instead of re-probing and
            # re-embedding multi-GB footage as new. Ordering is the whole point
            # -- a clip rescued by either relink or heal must survive the prune
            # that follows. Self-isolated (see _run_heal_stage), so a heal
            # failure never reaches the outer except and aborts the
            # vector/metadata/OCR/speech/faces passes that follow.
            _run_heal_stage()

            # Prune ghosts: clips whose file was moved/renamed/deleted while
            # their drive stayed connected and that neither the relink nor the
            # heal pass above could (safely) match. They can never resolve at
            # the old path, so drop them before re-indexing pulls the file in at
            # its new location. Offline-drive clips are untouched.
            state.reindex_status.update(
                stage="vectors", done=0, total=0, message="clearing moved clips"
            )
            try:
                _prune_missing_files()
            except Exception:  # noqa: BLE001 - cleanup must not wedge the run
                pass

            # Retroactive cleanup: if the limit is on, drop clips already in the
            # library that now exceed it (limit just turned on, or lowered), so
            # the limit is honored everywhere and not just for new clips. A clip
            # the user force-added is exempt. The video files on disk are never
            # touched, only the search index and the sidecar rows.
            if max_seconds:
                state.reindex_status.update(
                    stage="vectors", done=0, total=0, message="tidying long clips"
                )
                for row in sidecar.files_over_duration(max_seconds):
                    path = row["path"]
                    if path in force_paths:
                        continue
                    _remove_from_stores(path)
                    try:
                        sidecar.remove_file(path)
                        sidecar.record_skipped(path, row["folder"], row["duration"])
                    except Exception:  # noqa: BLE001
                        pass

            # Photos-mode re-index walks stills only: separate collection,
            # no speech, no video chunker. Video-mode re-index is unchanged.
            reindex_media = state.reindex_status.get("media") or media.MEDIA_VIDEO
            if reindex_media == media.MEDIA_PHOTO:
                connected = _connected_roots()
                if not connected:
                    state.reindex_status.update(
                        message="error: no connected folders to index (is the drive plugged in?)"
                    )
                else:
                    _run_photo_vectors_stage()
                    _run_photo_metadata_stage()
                    if passes["ocr"]:
                        _run_photo_ocr_stage()
                    _run_photo_faces_stage()
                    state.reindex_status.update(message="done")
                return

            # Index every tracked folder in turn. Disconnected folders (drive
            # unplugged) are skipped rather than indexed: the CLI's directory
            # argument requires the folder to exist, so pointing it at a missing
            # drive would abort. The connected folders still index, and the
            # skipped ones keep whatever was indexed before, ready to reappear
            # when the drive is back.
            connected = _connected_roots()
            n = len(connected)
            ok_count = 0
            for i, root in enumerate(connected, 1):
                # --retry-failed: chunks that errored in a previous run are
                # parked in the DLQ and silently skipped by default. A user
                # pressing Re-index means "make my library right", so previously
                # failed chunks must be re-attempted, otherwise a fixed bug (or a
                # transient failure like an unplugged drive) leaves those clips
                # permanently missing from scene search with no visible cause.
                cmd = [
                    "sentrysearch", "index", str(root),
                    "--model", MODEL, "--retry-failed",
                ]
                # --max-duration skips long clips (interviews, full recordings)
                # in the expensive scene-embedding pass. 0/off omits the flag.
                if max_seconds:
                    cmd += ["--max-duration", str(max_seconds)]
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
                            message=f"indexing folder {i}/{n}" if n > 1 else "indexing",
                        )
                proc.wait()
                if proc.returncode == 0:
                    ok_count += 1

            # Force-add pass: clips the user chose to index despite the length
            # limit are embedded one by one WITHOUT --max-duration, so the bulk
            # pass above skipped them but this pulls them in. Only files that
            # exist under a connected folder are attempted; the call is
            # incremental, so an already-indexed forced clip is a cheap no-op.
            if n > 0 and force_paths:
                state.reindex_status.update(
                    stage="vectors", done=0, total=0, message="adding chosen clips"
                )
                for fp in sorted(force_paths):
                    fpath = Path(fp)
                    if not fpath.is_file() or not _under_any_footage_root(fpath):
                        continue
                    proc = subprocess.Popen(
                        ["sentrysearch", "index", fp, "--model", MODEL, "--retry-failed"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    )
                    proc.wait()

            if n == 0:
                # Nothing to do: every tracked folder is on an unplugged drive.
                # Surface it as a stop so the user knows to reconnect a drive,
                # rather than silently reporting a clean finish.
                state.reindex_status.update(
                    message="error: no connected folders to index (is the drive plugged in?)"
                )
            elif ok_count > 0:
                # Metadata/phash, OCR, transcript, and faces passes run when at
                # least one folder's scene index finished; there is little point
                # recording metadata, on-screen text, speech, or faces for a
                # footage set whose scene index did not finish at all. A single
                # folder that failed (a bad clip, a drive that dropped mid-pass)
                # must not block these passes for the folders that succeeded, so
                # this is gated on "some folder succeeded", not "all did". The
                # passes themselves are incremental and per-folder, so a failed
                # folder simply contributes nothing. Order matters: metadata
                # before the others, so each later pass's clip already has its
                # files row instead of needing to insert one of its own.
                #
                # OCR and speech are optional and off by default: both scale
                # with total footage duration and dominate a run's wall clock.
                # The gate is here, in the orchestrator, and deliberately NOT
                # inside run_ocr/run_speech. Those passes are incremental
                # against the sidecar's ocr_done/speech_done marks, which they
                # set only after actually processing a file, so a pass that is
                # never called leaves every clip unmarked and backfills the
                # whole library the first time it is switched on. Gating inside
                # the pass would risk some later edit marking a file done on
                # the skip path and silently breaking that backfill.
                _run_metadata_stage()
                if passes["ocr"]:
                    _run_ocr_stage()
                if passes["speech"]:
                    _run_speech_stage()
                _run_faces_stage()
                if ok_count == n:
                    state.reindex_status.update(message="done")
                else:
                    # Some folders finished and some did not: the library is
                    # updated for the ones that did, so this is a success, not a
                    # stop. A distinct "partial:" prefix lets the UI show a
                    # calm heads-up notice (not the red error banner) telling
                    # the user how many folders updated and how many to retry.
                    state.reindex_status.update(
                        message=(
                            f"partial: {ok_count} of {n} folders updated; "
                            f"{n - ok_count} could not be fully indexed"
                        )
                    )
            else:
                state.reindex_status.update(message="error")
        except Exception as exc:  # noqa: BLE001
            state.reindex_status.update(message=f"error: {exc}")
        finally:
            # The vectors were written by a separate `sentrysearch` process, so
            # our chromadb client is now stale: count() sees the new rows but
            # get()/query() raise "Error finding id". Re-open the store (the
            # embedder reloads lazily on the next search) so search and
            # highlights see the freshly indexed clips without a server restart.
            try:
                state.store = SentryStore(backend="local", model=MODEL)
                state.photo_store = SentryStore(
                    backend="local", model=MODEL, media_kind="photo"
                )
            except Exception:  # noqa: BLE001 - a refresh failure must not wedge the server
                pass
            state.reindex_status["running"] = False


@app.post("/api/reindex")
def reindex(media: str = media.MEDIA_VIDEO) -> dict:
    # Claim the "running" flag before starting the worker, so two
    # near-simultaneous presses can't both pass the check and launch a second
    # indexing process. Use the short start-lock, never reindex_lock (which the
    # worker holds for the whole run: acquiring it here would hang the request
    # until indexing finished). The worker re-affirms the flag and always clears
    # it in its finally block.
    kind = _parse_media(media)
    with state.reindex_start_lock:
        if state.reindex_status["running"]:
            return {"ok": False, "message": "Re-index already running"}
        state.reindex_status["running"] = True
        state.reindex_status["media"] = kind
    threading.Thread(target=_run_reindex, daemon=True).start()
    return {"ok": True}
