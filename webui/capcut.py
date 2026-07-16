"""Push explicit clip lists into a CLOSED CapCut project's media panel.

This is the safe, additive-only core of Brolly's CapCut hand-off, revived after
the mirror-sync engine was removed. Live sync cannot work (CapCut only re-reads
a project's files when the project is opened), so nothing here tries to keep a
panel "in sync". It does exactly one thing: append the clips the caller names
to a draft that is not currently open, dedupe against what is already there,
and never touch anything else in the panel.

How CapCut stores a project ("draft"), verified against CapCut for Mac 8.9.1 on
this machine and stable across the JianYing/CapCut draft format for years:

* Every draft is a folder under
  ``~/Movies/CapCut/User Data/Projects/com.lveditor.draft/<name>/``.
* ``root_meta_info.json`` in the drafts root lists all projects with their
  display names and last-modified times. CapCut's home screen renders it.
* Inside a draft, ``draft_meta_info.json`` holds ``draft_materials``: an array
  of ``{type, value[]}`` groups where the type-0 group is the media panel.
  Each item records an ABSOLUTE ``file_Path`` to the original file. CapCut
  imports by reference (a real draft on this machine points its entries at
  ``/Volumes/...``), so appending an entry that points at the footage drive is
  exactly what CapCut itself writes.
* ``draft_virtual_store.json`` mirrors panel membership under its own type-1
  group (one ``{child_id, parent_id}`` row per panel item, ``""`` = panel
  root). On a real draft the mirror is a superset of the panel (it can carry an
  extra dangling row), so we only ever ADD a row per new entry and never assume
  a strict one-to-one mapping.
* ``draft_info.json`` is the timeline. Media-panel-only items never appear in
  it, so adding to the panel touches only the two small JSON files above.
* A zero-byte ``.locked`` file sits in a draft folder while that draft is open
  in the editor. CapCut holds an open draft's state in memory and autosaves
  over these files about once a minute, so writing to an open draft is futile
  (silently clobbered at best). This module refuses open drafts outright.

Nothing here launches or touches the CapCut app itself. A closed draft is plain
JSON on disk, and the clip simply shows up in the media panel the next time the
user opens that project.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import unicodedata
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

# The drafts root is resolved live (not cached at import time) so tests can
# point it at a tmp fixture via the CAPCUT_DRAFTS_ROOT env var without reloading
# the module, and so a long-running server picks up an env change made before
# the first call. Callers may also pass an explicit root to list_projects.
_DEFAULT_DRAFTS_ROOT = "~/Movies/CapCut/User Data/Projects/com.lveditor.draft"

# Keep this many injection backups per draft. Each backup is the two panel JSON
# files (a few KB each), so a heavy user clicking "send" all day cannot grow the
# data dir without bound while still leaving plenty of snapshots to undo from.
BACKUP_KEEP = 40


class CapCutError(RuntimeError):
    """A send failed for a reason the UI should explain (schema surprise, a
    torn write caught by read-back, a panel changed underneath us). The message
    is written for the user."""


class DraftOpenError(CapCutError):
    """The target draft is open in the CapCut editor right now. Writing would be
    clobbered by CapCut's in-memory autosave, so the caller must close it first
    rather than have Brolly write into thin air."""


# ---------------------------------------------------------------------------
# Discovering projects
# ---------------------------------------------------------------------------


def _drafts_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    return Path(
        os.environ.get("CAPCUT_DRAFTS_ROOT", _DEFAULT_DRAFTS_ROOT)
    ).expanduser()


def draft_is_open(draft_path: str | Path) -> bool:
    """True while CapCut has this draft open in the editor.

    The ``.locked`` marker is created on open and removed on close, but a
    crashed CapCut can leave it behind. A stale lock would permanently wall off
    the draft, so the marker only counts when the CapCut process is actually
    running. (pgrep over the bundle executable name: CapCut's helper processes
    all carry "CapCut" in their paths, and a match only widens the lock's
    meaning back to its documented one.)
    """
    draft_dir = Path(draft_path)
    if not (draft_dir / ".locked").exists():
        return False
    return _capcut_running()


def _capcut_running() -> bool:
    try:
        return (
            subprocess.run(
                ["pgrep", "-x", "CapCut"],
                capture_output=True,
                timeout=5,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        # If we cannot tell, believe the lock file. Worst case we refuse a draft
        # that was actually closed, which is safe: the user just closes the
        # phantom lock's app or retries, and no write is ever risked blind.
        return True


def list_projects(root: str | Path | None = None) -> list[dict]:
    """All CapCut projects, newest first, shaped for a target picker.

    Read from root_meta_info.json (the file CapCut's own home screen uses)
    rather than scanning folders, so names and ordering match what the user
    sees in CapCut. Skips drafts CapCut has tombstoned (``tm_draft_removed``),
    whose folder has vanished, and the invisible/cloud-temp bookkeeping drafts
    that are not projects the user would recognize. Each entry is::

        {"name": str, "path": str, "open": bool, "modified": float}

    ``modified`` is epoch SECONDS (root_meta_info.json stores microseconds);
    ``open`` reflects the live ``.locked`` + running-process check.
    """
    root_dir = _drafts_root(root)
    root_meta = root_dir / "root_meta_info.json"
    try:
        with open(root_meta) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise CapCutError(
            "CapCut's projects folder was not found on this Mac. Open CapCut "
            "once so it creates its library, then try again."
        )
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read CapCut's project list: {e}") from e

    projects: list[dict] = []
    for d in data.get("all_draft_store", []):
        if not isinstance(d, dict):
            continue
        fold = d.get("draft_fold_path") or ""
        if not fold:
            continue
        if d.get("tm_draft_removed"):
            continue
        if d.get("draft_is_invisible") or d.get("draft_is_cloud_temp_draft"):
            continue
        try:
            folder = _contained_draft_dir(fold, root_dir)
        except CapCutError:
            # A symlinked or hand-edited entry that points outside the drafts
            # root: skip it rather than ever offer to write there.
            continue
        if not (folder / "draft_meta_info.json").exists():
            continue
        projects.append(
            {
                "name": d.get("draft_name") or folder.name,
                "path": str(folder),
                "open": draft_is_open(folder),
                # us epoch in the file; seconds are friendlier to a browser.
                "modified": (d.get("tm_draft_modified") or 0) / 1_000_000,
            }
        )
    projects.sort(key=lambda p: (not p["open"], -p["modified"]))
    return projects


def _contained_draft_dir(path_str: str, root_dir: Path) -> Path:
    """Resolve a draft folder path from root_meta_info.json and confirm it still
    lives under the drafts root. The names in that file are CapCut's own, but a
    symlinked or hand-edited entry must not turn "rewrite two JSONs in the draft
    folder" into a write anywhere else on disk."""
    folder = Path(path_str).resolve()
    try:
        folder.relative_to(root_dir.resolve())
    except ValueError:
        raise CapCutError("That CapCut project is outside CapCut's own folder.")
    return folder


# ---------------------------------------------------------------------------
# Reading the clip
# ---------------------------------------------------------------------------


def probe_clip(path: Path) -> dict:
    """Duration (microseconds) and DISPLAY width/height for a media-panel entry.

    CapCut records the displayed orientation, not the raw stream: for a rotated
    phone-style clip it stores 2160x3840 where ffprobe's stream says 3840x2160
    (verified against an entry CapCut itself wrote for the same file). So the
    rotation side data must be applied before recording width/height, or the
    panel thumbnail renders with the wrong aspect.
    """
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:stream_side_data=rotation",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            timeout=30,
            check=True,
        ).stdout
    except FileNotFoundError:
        raise CapCutError("ffprobe is not installed (run: brew install ffmpeg).")
    except subprocess.TimeoutExpired:
        raise CapCutError(f"Reading the clip took too long: {path.name}")
    except subprocess.CalledProcessError:
        raise CapCutError(f"Could not read this clip's format: {path.name}")

    info = json.loads(out)
    streams = info.get("streams") or [{}]
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    rotation = 0
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if rotation % 180 != 0:
        width, height = height, width
    try:
        duration_us = int(float(info["format"]["duration"]) * 1_000_000)
    except (KeyError, ValueError):
        raise CapCutError(f"Could not read this clip's duration: {path.name}")
    # Microseconds vs milliseconds is the classic silent corruption here (a
    # 1000x slip makes every clip "0:00" in the panel). A real footage clip is
    # seconds-to-hours long; anything outside that says we misread it.
    if not (0 < duration_us < 24 * 3600 * 1_000_000):
        raise CapCutError(f"Clip duration looks wrong ({duration_us}us): {path.name}")
    return {"duration": duration_us, "width": width, "height": height}


# ---------------------------------------------------------------------------
# Draft JSON shape
# ---------------------------------------------------------------------------


def _canonical(path: str) -> str:
    """The single key that decides whether two paths are 'the same clip'.

    APFS returns NFD-normalized names for some files while other code paths (and
    CapCut's own records) carry NFC; comparing raw strings would read the two
    spellings of an accented name as different clips and add a duplicate the
    panel already holds. Every membership test goes through here."""
    return unicodedata.normalize("NFC", str(path))


def _panel_group(meta: dict) -> list | None:
    """Return the type-0 media-panel value list from a parsed
    draft_meta_info.json, or None if the schema is not what we expect."""
    groups = meta.get("draft_materials")
    if isinstance(groups, list):
        for g in groups:
            if isinstance(g, dict) and g.get("type") == 0 and isinstance(g.get("value"), list):
                return g["value"]
    return None


def _panel_token(panel: list) -> str:
    """A short fingerprint of the panel's membership (its sorted entry ids).

    Captured right after we read the panel and re-checked just before we write:
    if CapCut (or a racing send) changed the panel while we were probing clips,
    the token will not match and the write is refused so we never clobber a
    change we did not see. Not a security token, a change detector, so a fast
    digest is fine."""
    ids = sorted(item.get("id", "") for item in panel if isinstance(item, dict))
    return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()  # noqa: S324


def _read_panel_token(meta_path: Path) -> str | None:
    """Re-read draft_meta_info.json from disk and fingerprint its panel, or None
    when it cannot be read or parsed. None means 'cannot verify' and the caller
    proceeds (the backup and atomic write remain the safety net); a token that
    differs from the one captured at read time means a real concurrent change."""
    try:
        with open(meta_path) as f:
            panel = _panel_group(json.load(f))
    except (OSError, json.JSONDecodeError):
        return None
    if panel is None:
        return None
    return _panel_token(panel)


def _media_entry(clip: Path, probe: dict) -> dict:
    """One media-panel item, field-for-field the shape CapCut 8.9.1 writes for a
    local video (copied from an entry it wrote itself, including the quirks: md5
    left empty, import_time left 0, item_source 1). Verified against a real
    draft: these 17 keys are exactly what a video entry carries."""
    return {
        "ai_group_type": "",
        "create_time": 0,
        "duration": probe["duration"],
        "enter_from": 0,
        "extra_info": clip.name,
        "file_Path": str(clip),
        "height": probe["height"],
        "id": str(uuid.uuid4()),
        "import_time": 0,
        "import_time_ms": 0,
        "item_source": 1,
        "md5": "",
        "metetype": "video",
        "roughcut_time_range": {"duration": probe["duration"], "start": 0},
        "sub_time_range": {"duration": -1, "start": -1},
        "type": 0,
        "width": probe["width"],
    }


# ---------------------------------------------------------------------------
# Backups
# ---------------------------------------------------------------------------


def _data_dir() -> Path:
    """Brolly's durable data dir, honoring BROLL_DATA the same way the rest of
    the app does. Read live so tests can point it at a tmp dir. Backups live
    HERE, never under the CapCut drafts root, so a snapshot can never be mistaken
    for part of a project."""
    return Path(
        os.environ.get("BROLL_DATA", str(Path.home() / ".sentrysearch" / "broll_data"))
    ).expanduser()


def _backup_root() -> Path:
    return _data_dir() / "capcut_backups"


def _backup(draft_dir: Path, files: list[Path]) -> Path:
    """Copy the files we are about to rewrite into Brolly's data dir, timestamped
    to microsecond resolution (so two sends in the same second never share a
    folder and the newest sorts last), and prune to BACKUP_KEEP. Restoring is a
    plain copy back."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    parent = _backup_root() / draft_dir.name
    dest = parent / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.exists():
            shutil.copy2(f, dest / f.name)
    for old in sorted(parent.iterdir())[:-BACKUP_KEEP]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def _latest_backup(draft_dir: Path) -> Path | None:
    """The most recent backup folder for this draft, or None if there is none.
    Timestamps sort lexically because the format is fixed-width, so the max entry
    is the newest."""
    parent = _backup_root() / draft_dir.name
    if not parent.is_dir():
        return None
    stamps = [p for p in parent.iterdir() if p.is_dir()]
    if not stamps:
        return None
    return max(stamps, key=lambda p: p.name)


def _restore_files(backup_dir: Path, targets: list[Path]) -> list[str]:
    """Copy the named files back from *backup_dir* (atomic per file). Returns the
    names actually restored (a backup made before draft_virtual_store.json
    existed will not carry it)."""
    restored: list[str] = []
    for target in targets:
        src = backup_dir / target.name
        if src.exists():
            tmp = target.with_name(target.name + ".brolly-tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, target)
            restored.append(target.name)
    return restored


# ---------------------------------------------------------------------------
# Writing the draft
# ---------------------------------------------------------------------------


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write via temp file + rename in the same directory, so a crash midway can
    never leave CapCut a half-written project file. Compact separators match the
    byte style CapCut itself writes. The tmp file is removed on any failure so a
    torn attempt leaves no partial sibling behind, and the read-back is a cheap
    proof that what landed on disk parses (the one failure a backup cannot
    forgive is telling the user "sent" while the file is torn)."""
    tmp = path.with_name(path.name + ".brolly-tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        # os.replace never ran (or failed), so the target is untouched; drop the
        # temp so no draft_meta_info.json.brolly-tmp lingers next to the draft.
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    with open(path, encoding="utf-8") as f:
        json.load(f)


def send_clips(
    draft_path: str | Path,
    files: list[str],
    *,
    probe: Callable[[Path], dict] | None = None,
) -> dict:
    """Append *files* to a closed draft's media panel, additively. Returns::

        {
          "added":       [path, ...],   # newly written into the panel
          "skipped":     [path, ...],   # already in the panel (a no-op)
          "backup":      str | None,    # backup folder when a write happened
          "panel_count": int,           # panel size after the operation
        }

    Additive by construction: existing panel entries are never removed,
    reordered, or rewritten; new entries are appended after them and every add
    gets a matching row in draft_virtual_store.json. Duplicates are collapsed by
    NFC-canonicalized ``file_Path`` (both an already-present clip and a repeat
    within *files* are dropped, never stacked). ``backup`` is None when there was
    nothing to add (no file is touched in that case).

    Raises:
      * DraftOpenError when the draft is open in CapCut (writing would be
        clobbered by its in-memory autosave), before touching anything;
      * ValueError when *draft_path* is not a CapCut draft, or a clip to add does
        not exist on disk;
      * CapCutError when the project schema is unexpected, the panel changed
        underneath us mid-send, or the draft was opened while we were writing.
    """
    probe = probe or probe_clip
    draft_dir = Path(draft_path)
    meta_path = draft_dir / "draft_meta_info.json"
    store_path = draft_dir / "draft_virtual_store.json"

    # Unknown draft: nothing named draft_meta_info.json lives here.
    if not meta_path.exists():
        raise ValueError(f"Not a CapCut project (no draft_meta_info.json): {draft_dir}")

    # Open-draft guard runs first and before any preflight, so an open draft
    # fails fast and provably writes nothing.
    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut right now. Close it, then send again."
        )

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read that CapCut project: {e}") from e

    panel = _panel_group(meta)
    if panel is None:
        # Unknown schema (a future CapCut update?). Refuse rather than guess at a
        # structure we would be rewriting.
        raise CapCutError(
            "This CapCut version stores projects differently than expected. "
            "Import the clips by hand instead."
        )

    # Fingerprint the panel as we read it; re-checked just before the write.
    token_before = _panel_token(panel)

    existing_keys = {
        _canonical(item.get("file_Path", ""))
        for item in panel
        if isinstance(item, dict)
    }

    # Classify each requested file, and preflight (probe) only the ones we will
    # actually add, so a missing clip aborts with nothing written. A clip already
    # in the panel is a skip; a repeat within *files* is collapsed silently.
    added_paths: list[str] = []
    skipped_paths: list[str] = []
    new_entries: list[dict] = []
    batch_keys: set[str] = set()
    for f in files:
        key = _canonical(f)
        if key in existing_keys:
            skipped_paths.append(f)
            continue
        if key in batch_keys:
            continue  # duplicate within this call, already queued to add
        clip = Path(f)
        if not clip.exists():
            raise ValueError(f"Clip file does not exist: {f}")
        new_entries.append(_media_entry(clip, probe(clip)))
        added_paths.append(f)
        batch_keys.add(key)

    if not new_entries:
        # Nothing to do: no write, no backup. (A double-click on "send" that hits
        # only already-present clips must not churn the files or spawn a backup.)
        return {
            "added": [],
            "skipped": skipped_paths,
            "backup": None,
            "panel_count": len(panel),
        }

    # Append after the existing entries. panel is the list inside meta, so this
    # mutates meta in place while leaving prior entries byte-for-byte untouched.
    panel.extend(new_entries)

    # Mirror the additions into draft_virtual_store.json's type-1 membership
    # group (child_id -> panel root). Only ADD rows; the mirror can legitimately
    # carry more rows than the panel, so we never rewrite or reconcile it. An
    # absent or unreadable mirror is left for CapCut to rebuild.
    store = None
    if store_path.exists():
        try:
            with open(store_path) as f:
                store = json.load(f)
        except (OSError, json.JSONDecodeError):
            store = None
        if isinstance(store, dict):
            for g in store.get("draft_virtual_store") or []:
                if isinstance(g, dict) and g.get("type") == 1 and isinstance(g.get("value"), list):
                    g["value"].extend(
                        {"child_id": e["id"], "parent_id": ""} for e in new_entries
                    )
                    break

    # Concurrency check: if the on-disk panel changed while we were probing
    # (CapCut wrote it, or another send raced us), our in-memory copy is stale
    # and writing it would drop that change. Refuse so the caller re-reads. A
    # re-read that cannot parse returns None and we proceed (backup + atomic
    # write still cover us).
    token_now = _read_panel_token(meta_path)
    if token_now is not None and token_now != token_before:
        raise CapCutError(
            "That project changed in CapCut while Brolly was preparing the send. "
            "Nothing was written. Try again."
        )

    # One backup of both files, then write with rollback so the panel and its
    # membership mirror can never end up disagreeing about what the panel holds.
    backup = _backup(draft_dir, [meta_path, store_path])
    try:
        _atomic_write_json(meta_path, meta)
    except (OSError, CapCutError) as e:
        # The atomic write failed before replacing the file, so the project is
        # untouched. Report honestly rather than claim a partial send.
        raise CapCutError(
            f"The send could not be written, so the project was left unchanged: {e}"
        ) from e
    if isinstance(store, dict):
        try:
            _atomic_write_json(store_path, store)
        except (OSError, CapCutError) as e:
            _restore_files(backup, [meta_path])
            raise CapCutError(
                f"The send could not finish, so the project was rolled back: {e}"
            ) from e

    # Opened mid-write? CapCut read the files before or after our replace: either
    # it has the clips or its next autosave erases them. Say so instead of
    # guessing a happy outcome.
    if draft_is_open(draft_dir):
        raise CapCutError(
            "That project was opened in CapCut mid-send. If the clips are not in "
            "its media panel, close CapCut and send again."
        )

    return {
        "added": added_paths,
        "skipped": skipped_paths,
        "backup": str(backup),
        "panel_count": len(panel),
    }


def restore_last_backup(draft_path: str | Path) -> dict:
    """Undo the most recent send to *draft_path* by copying the two panel JSON
    files back from its newest backup. Returns::

        {
          "restored":       bool,        # True when a backup was put back
          "backup":         str | None,  # the folder restored from, if any
          "restored_files": [name, ...], # files copied back
        }

    ``restored`` is False (with backup None) when no backup exists for this
    draft. Refuses an open draft (DraftOpenError) for the same reason a send
    does: CapCut would clobber the restore from memory the moment it autosaves.
    """
    draft_dir = Path(draft_path)
    backup_dir = _latest_backup(draft_dir)
    if backup_dir is None:
        return {"restored": False, "backup": None, "restored_files": []}
    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut right now. Close it, then undo."
        )
    restored_files = _restore_files(
        backup_dir,
        [draft_dir / "draft_meta_info.json", draft_dir / "draft_virtual_store.json"],
    )
    return {
        "restored": bool(restored_files),
        "backup": str(backup_dir),
        "restored_files": restored_files,
    }
