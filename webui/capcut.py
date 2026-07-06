"""Put a Brolly clip into a CapCut project's media panel — no drag needed.

How CapCut stores a project (verified against CapCut for Mac 8.9.1 on this
machine, and stable across the JianYing/CapCut draft format for years):

* Every project ("draft") is a folder under
  ``~/Movies/CapCut/User Data/Projects/com.lveditor.draft/<name>/``.
* ``root_meta_info.json`` in the drafts root lists all projects with their
  display names and last-modified times — CapCut's home screen renders it.
* Inside a draft, ``draft_meta_info.json`` holds ``draft_materials``: an
  array of ``{type, value[]}`` groups, where the **type 0 group is the media
  panel**. Each item records an ABSOLUTE ``file_Path`` to the original file —
  CapCut imports by reference (1,649 items across this machine's existing
  drafts point at ``/Volumes/...``), so appending an entry that points at the
  footage drive is exactly what CapCut itself writes.
* ``draft_info.json`` is the timeline. Media-panel-only items never appear
  in it, so adding to the panel touches only the two small JSON files above
  (``draft_virtual_store.json`` mirrors panel membership; see below).
* A zero-byte ``.locked`` file sits in a draft folder while that draft is
  open in the editor. CapCut holds an open draft's state in memory and
  autosaves over these files about once a minute, so **writing to an open
  draft is futile** (silently clobbered at best). The caller must route open
  drafts to the live-import robot (webui/capcut_import.py) instead; this
  module refuses them.

Nothing here launches or touches the CapCut app itself — a closed draft is
plain JSON on disk, and the clip simply shows up in the media panel the next
time the user opens that project.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import unicodedata
import uuid
from collections.abc import Callable
from pathlib import Path

from . import sidecar

DRAFTS_ROOT = Path(
    os.environ.get(
        "CAPCUT_DRAFTS_ROOT",
        "~/Movies/CapCut/User Data/Projects/com.lveditor.draft",
    )
).expanduser()

# Keep this many injection backups per draft. Each backup is the two JSON
# files (a few KB each), so 20 is generous while still bounded — a heavy user
# clicking "send" all day can't grow the data dir without limit.
BACKUP_KEEP = 20


class CapCutError(RuntimeError):
    """A send failed for a reason the UI should explain (draft open, schema
    surprise, missing files). The message is written for the user."""


class DraftOpenError(CapCutError):
    """The target draft is open in the CapCut editor right now — the caller
    should fall back to the live-import path instead of writing files."""


# ---------------------------------------------------------------------------
# Discovering projects
# ---------------------------------------------------------------------------


def _root_meta_path() -> Path:
    return DRAFTS_ROOT / "root_meta_info.json"


def draft_is_open(draft_dir: Path) -> bool:
    """True while CapCut has this draft open in the editor.

    The ``.locked`` marker is created on open and removed on close — but a
    crashed CapCut can leave it behind. A stale lock would permanently wall
    off the draft, so the marker only counts when the CapCut process is
    actually running. (pgrep over the bundle executable name: CapCut's helper
    processes all carry "CapCut" in their paths, and a match only widens the
    lock's meaning back to its documented one.)
    """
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
        # If we can't tell, believe the lock file: worst case we route to the
        # live-import robot, which verifies CapCut itself before acting.
        return True


def list_drafts() -> list[dict]:
    """All CapCut projects, newest first, shaped for the UI's target picker.

    Read from root_meta_info.json (the file CapCut's own home screen uses)
    rather than scanning folders, so names and ordering match what the user
    sees in CapCut. Entries whose folder has vanished are skipped — CapCut
    keeps tombstones for deleted drafts (tm_draft_removed) and we must never
    offer to write into one. Invisible/cloud-temp drafts are internal
    bookkeeping, not projects the user recognizes, so they're hidden too.
    """
    try:
        with open(_root_meta_path()) as f:
            root = json.load(f)
    except FileNotFoundError:
        raise CapCutError(
            "CapCut's projects folder was not found on this Mac — open CapCut "
            "once so it creates its library, then try again."
        )
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read CapCut's project list: {e}") from e

    drafts = []
    for d in root.get("all_draft_store", []):
        fold = d.get("draft_fold_path") or ""
        name = d.get("draft_name") or Path(fold).name
        if not fold:
            continue
        if d.get("tm_draft_removed"):
            continue
        if d.get("draft_is_invisible") or d.get("draft_is_cloud_temp_draft"):
            continue
        try:
            folder = _contained_draft_dir(fold)
        except CapCutError:
            continue
        if not (folder / "draft_meta_info.json").exists():
            continue
        drafts.append(
            {
                "name": name,
                "path": str(folder),
                # µs epoch in the file; seconds are friendlier to a browser.
                "modified": (d.get("tm_draft_modified") or 0) / 1_000_000,
                "open": draft_is_open(folder),
            }
        )
    drafts.sort(key=lambda d: (not d["open"], -d["modified"]))
    return drafts


def _contained_draft_dir(path_str: str) -> Path:
    """Resolve a draft folder path from root_meta_info.json and confirm it
    still lives under the drafts root. The names in that file are CapCut's
    own, but a symlinked or hand-edited entry must not turn "rewrite two
    JSONs in the draft folder" into a write anywhere else on disk — the same
    resolve-then-contain guard as _safe_media_path in app.py."""
    folder = Path(path_str).resolve()
    try:
        folder.relative_to(DRAFTS_ROOT.resolve())
    except ValueError:
        raise CapCutError("That CapCut project is outside CapCut's own folder.")
    return folder


def resolve_draft(name: str | None) -> dict:
    """Pick the target draft: by name when given, else the open one, else the
    most recently edited. Raises CapCutError when there's nothing to pick or
    the name doesn't match (message written for the toast)."""
    drafts = list_drafts()
    if not drafts:
        raise CapCutError("No CapCut projects found — create one in CapCut first.")
    if name is None:
        return drafts[0]  # sorted: open draft first, then newest
    for d in drafts:
        if d["name"] == name:
            return d
    raise CapCutError(f'No CapCut project named "{name}" — pick another project.')


# ---------------------------------------------------------------------------
# Reading the clip
# ---------------------------------------------------------------------------


def probe_clip(path: Path) -> dict:
    """Duration (µs) and DISPLAY width/height for the media-panel entry.

    CapCut records the displayed orientation, not the raw stream: for a
    rotated phone-style clip it stores 2160x3840 where ffprobe's stream says
    3840x2160 (verified against an entry CapCut itself wrote for the same
    file). So the rotation side data must be applied before recording
    width/height, or the panel thumbnail renders with the wrong aspect.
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
    # 1000x slip makes every clip "0:00" in the panel). A real footage clip
    # is seconds-to-hours long; anything outside that says we misread it.
    if not (0 < duration_us < 24 * 3600 * 1_000_000):
        raise CapCutError(f"Clip duration looks wrong ({duration_us}µs): {path.name}")
    return {"duration": duration_us, "width": width, "height": height}


# ---------------------------------------------------------------------------
# Writing the draft
# ---------------------------------------------------------------------------


def _backup_dir() -> Path:
    return sidecar.data_dir() / "capcut_backups"


def _backup(draft_dir: Path, files: list[Path]) -> Path:
    """Copy the files we are about to rewrite into the Brolly data dir,
    timestamped, and prune old backups. Restoring is a plain copy back —
    documented in the README section this feature ships with."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = _backup_dir() / draft_dir.name / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.exists():
            shutil.copy2(f, dest / f.name)
    siblings = sorted((_backup_dir() / draft_dir.name).iterdir())
    for old in siblings[:-BACKUP_KEEP]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write via temp file + rename in the same directory, so a crash midway
    can never leave CapCut a half-written project file. Compact separators
    match the byte style CapCut itself writes. The read-back is a cheap
    proof that what landed on disk parses — the one failure mode a backup
    can't forgive is telling the user "sent" while the file is torn."""
    tmp = path.with_name(path.name + ".brolly-tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, encoding="utf-8") as f:
        json.load(f)


def _media_entry(clip: Path, probe: dict) -> dict:
    """One media-panel item, field-for-field the shape CapCut 8.9.1 writes
    for a local video (copied from an entry it wrote itself, including the
    quirks: md5 left empty, import_time left 0, item_source 1)."""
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


def add_to_media_panel(draft_dir: Path, clip: Path, probe: dict) -> dict:
    """Append *clip* to the draft's media panel. Returns
    ``{"id": ..., "duplicate": bool}``; ``duplicate`` means the clip was
    already in the panel and nothing was written (a double-click on the send
    button must not fill the panel with copies — CapCut itself would happily
    add a second one).

    Raises DraftOpenError when the draft is open in the editor (the caller
    falls back to live import) and CapCutError for anything malformed. The
    open check runs twice — before touching anything and again after writing
    — because the user can open the draft in the seconds between; the second
    check turns that silent clobber into a visible error the UI can retry.
    """
    meta_path = draft_dir / "draft_meta_info.json"
    store_path = draft_dir / "draft_virtual_store.json"

    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut right now — sending it live instead."
        )

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise CapCutError("That CapCut project has moved or was deleted.")
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read that CapCut project: {e}") from e

    groups = meta.get("draft_materials")
    panel = None
    if isinstance(groups, list):
        for g in groups:
            if isinstance(g, dict) and g.get("type") == 0:
                panel = g.setdefault("value", [])
                break
    if panel is None:
        # Unknown schema (a future CapCut update?) — refuse rather than guess
        # at a structure we'd be rewriting.
        raise CapCutError(
            "This CapCut version stores projects differently than expected — "
            "use the drag hand-off instead."
        )

    # NFC-normalize both sides of the duplicate check: APFS hands back NFD
    # for some names while CapCut records what the drag gave it, and the
    # same clip must not stack up in the panel just because the two spellings
    # of "é" differ.
    clip_key = unicodedata.normalize("NFC", str(clip))
    for item in panel:
        if isinstance(item, dict) and unicodedata.normalize(
            "NFC", str(item.get("file_Path", ""))
        ) == clip_key:
            return {"id": item.get("id", ""), "duplicate": True}

    entry = _media_entry(clip, probe)
    panel.append(entry)

    # The virtual store mirrors panel membership (child_id -> panel folder,
    # "" = root). Every media item in a CapCut-written draft has a row, so
    # keep the invariant when the file exists. Empty drafts don't have the
    # file yet; CapCut creates it lazily, so its absence is left alone.
    store = None
    if store_path.exists():
        try:
            with open(store_path) as f:
                store = json.load(f)
        except (OSError, json.JSONDecodeError):
            store = None  # unreadable mirror: leave it for CapCut to rebuild
        if isinstance(store, dict):
            store_groups = store.get("draft_virtual_store")
            if isinstance(store_groups, list):
                for g in store_groups:
                    if isinstance(g, dict) and g.get("type") == 1:
                        g.setdefault("value", []).append(
                            {"child_id": entry["id"], "parent_id": ""}
                        )
                        break

    _backup(draft_dir, [meta_path, store_path])
    _atomic_write_json(meta_path, meta)
    if store is not None and isinstance(store, dict):
        _atomic_write_json(store_path, store)

    if draft_is_open(draft_dir):
        # The user opened the project while we were writing: CapCut read the
        # files before or after our replace — either it has the clip or its
        # next autosave erases it. Report honestly instead of guessing.
        raise CapCutError(
            "That project was opened in CapCut mid-send — if the clip isn't "
            "in its media panel, send it again."
        )

    return {"id": entry["id"], "duplicate": False}


def remove_from_media_panel(draft_dir: Path, ids: list[str]) -> int:
    """Undo for a just-finished silent send: remove the entries (by the ids
    add_to_media_panel returned) from the panel and the virtual store.
    Only ids we generated can match, so this can never remove media the user
    imported themselves. Returns how many entries were actually removed.

    Same rules as adding: refuse while the draft is open (CapCut would
    clobber or, worse, half-see the removal), back up, write atomically.
    """
    wanted = set(ids)
    if not wanted:
        return 0
    meta_path = draft_dir / "draft_meta_info.json"
    store_path = draft_dir / "draft_virtual_store.json"

    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut now — remove the clip there instead."
        )

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read that CapCut project: {e}") from e

    removed = 0
    for g in meta.get("draft_materials") or []:
        if isinstance(g, dict) and g.get("type") == 0 and isinstance(g.get("value"), list):
            kept = [v for v in g["value"] if not (isinstance(v, dict) and v.get("id") in wanted)]
            removed = len(g["value"]) - len(kept)
            g["value"] = kept
            break
    if removed == 0:
        return 0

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
                    g["value"] = [
                        r
                        for r in g["value"]
                        if not (isinstance(r, dict) and r.get("child_id") in wanted)
                    ]
                    break

    _backup(draft_dir, [meta_path, store_path])
    _atomic_write_json(meta_path, meta)
    if isinstance(store, dict):
        _atomic_write_json(store_path, store)
    return removed


# ---------------------------------------------------------------------------
# Mirroring the whole panel — the "CapCut bin" exact-match sync
# ---------------------------------------------------------------------------
#
# The functions above are additive by construction (add appends; remove only
# touches ids Brolly minted). The sync below is categorically more powerful: it
# rewrites the panel to MATCH a target set, which means removing entries Brolly
# did not create. Every safeguard here exists because that guarantee is gone —
# the plan is computed and shown before anything is written, timeline-used and
# non-managed entries are protected, and each apply is one pinned, verified,
# reversible transaction.


def _canonical(path: str) -> str:
    """The single key that decides whether two paths are 'the same clip'.

    APFS returns NFD-normalized names for some files while other code paths
    (and CapCut's own records) carry NFC; comparing raw strings would read the
    two spellings of an accented name as different clips and, every sync, both
    re-add a duplicate AND remove the 'stale' one. Every membership test in the
    sync — bin vs panel, panel vs timeline — goes through here."""
    return unicodedata.normalize("NFC", str(path))


def _under(path: str, root: Path) -> bool:
    """True when *path* sits inside *root*. Pure string containment on
    normalized absolute paths — no disk access, so a sleeping footage drive
    can't turn this into a stat that blocks or (worse) reads as 'gone' and
    widens what a sync would remove."""
    try:
        p = os.path.normpath(os.path.abspath(path))
    except (ValueError, OSError):
        return False
    r = os.path.normpath(str(root))
    return p == r or p.startswith(r + os.sep)


def _panel_group(meta: dict) -> list | None:
    """Return the type-0 media-panel value list from a parsed
    draft_meta_info.json, or None if the schema isn't what we expect."""
    groups = meta.get("draft_materials")
    if isinstance(groups, list):
        for g in groups:
            if isinstance(g, dict) and g.get("type") == 0 and isinstance(g.get("value"), list):
                return g["value"]
    return None


def _panel_token(panel: list) -> str:
    """A short fingerprint of the panel's membership (its sorted entry ids).

    Handed to the UI with a plan and echoed back at apply time: if CapCut (or
    anything) changed the panel in between, the token won't match and the
    destructive write is refused so the user re-previews rather than applying a
    stale diff. Not a security token — a change detector — so a fast digest is
    fine."""
    ids = sorted(item.get("id", "") for item in panel if isinstance(item, dict))
    return hashlib.sha1("\n".join(ids).encode("utf-8")).hexdigest()  # noqa: S324


def timeline_referenced_paths(draft_dir: Path) -> set[str]:
    """The set of source paths (canonical) the draft's TIMELINE uses — clips
    actually placed in the edit, not merely sitting in the media panel.

    Built from draft_info.json: map every material that carries a file path by
    its id, then walk each track's segments and resolve their material_id back
    to a path. A clip counts as 'on the timeline' only if a segment references
    it. These paths are protected from removal so a sync can never leave the
    user's edit pointing at media that vanished from the panel.

    A brand-new project has no draft_info.json (nothing is on any timeline), so
    a missing file legitimately means 'protect nothing' → empty set. But a
    draft_info.json that EXISTS and won't parse is different: proceeding would
    silently drop the protection the user asked for, so that raises."""
    info_path = draft_dir / "draft_info.json"
    try:
        with open(info_path) as f:
            info = json.load(f)
    except FileNotFoundError:
        return set()
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(
            "Couldn't read this project's timeline, so Brolly can't tell which "
            "clips are in your edit. Open and re-save the project in CapCut, or "
            "pick another project."
        ) from e

    id_to_path: dict[str, str] = {}
    materials = info.get("materials")
    if isinstance(materials, dict):
        for pool in materials.values():
            if not isinstance(pool, list):
                continue
            for m in pool:
                if isinstance(m, dict) and m.get("id") and m.get("path"):
                    id_to_path[m["id"]] = m["path"]

    used: set[str] = set()
    for track in info.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        for seg in track.get("segments") or []:
            if isinstance(seg, dict):
                path = id_to_path.get(seg.get("material_id"))
                if path:
                    used.add(_canonical(path))
    return used


def plan_sync(
    draft_dir: Path,
    want_paths: list[str],
    *,
    footage_root: Path,
    brolly_added: set[str],
    keep_timeline: bool = True,
) -> dict:
    """Compute — WITHOUT writing anything — what an exact-match sync would do to
    *draft_dir*'s media panel to mirror *want_paths* (the bin). Returns a plain
    dict the UI shows for confirmation:

        {
          "to_add":        [absolute path, ...],       # in bin, not in panel
          "to_remove":     [{"id","file","origin"}],   # video entries to drop
          "kept_timeline": [absolute path, ...],       # would-drop but in edit
          "kept_other":    int,                         # entries left untouched
          "panel_token":   "<hash>",                    # detects panel changes
        }

    Removal scope is deliberately conservative — the destructive half only
    considers type-0 media-panel VIDEO entries whose file lives under
    *footage_root*, and never one whose path is on the timeline (when
    keep_timeline). Everything else — music, images, clips imported from
    outside the footage folder, timeline clips — is counted in
    kept_other/kept_timeline and reported, never removed. `origin` is "brolly"
    when the path is in *brolly_added* (safe to drop quietly) or "capcut" when
    the user imported it inside CapCut (the UI flags these loudly)."""
    meta_path = draft_dir / "draft_meta_info.json"
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise CapCutError("That CapCut project has moved or was deleted.")
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read that CapCut project: {e}") from e

    panel = _panel_group(meta)
    if panel is None:
        raise CapCutError(
            "This CapCut version stores projects differently than expected — "
            "Brolly can't sync it safely."
        )

    want_keys = {_canonical(p) for p in want_paths}
    panel_keys = {
        _canonical(item.get("file_Path", "")) for item in panel if isinstance(item, dict)
    }
    timeline = timeline_referenced_paths(draft_dir) if keep_timeline else set()
    root = footage_root.resolve()

    to_add = [p for p in want_paths if _canonical(p) not in panel_keys]

    to_remove: list[dict] = []
    kept_timeline: list[str] = []
    kept_other = 0
    for item in panel:
        if not isinstance(item, dict):
            kept_other += 1
            continue
        path = item.get("file_Path", "")
        key = _canonical(path)
        if key in want_keys:
            continue  # stays: the bin wants it
        if item.get("metetype") != "video" or not _under(path, root):
            kept_other += 1  # not Brolly's to manage (music, image, elsewhere)
            continue
        if key in timeline:
            kept_timeline.append(path)  # in the edit — protected
            continue
        to_remove.append(
            {
                "id": item.get("id", ""),
                "file": path,
                "origin": "brolly" if key in brolly_added else "capcut",
            }
        )

    return {
        "to_add": to_add,
        "to_remove": to_remove,
        "kept_timeline": kept_timeline,
        "kept_other": kept_other,
        "panel_token": _panel_token(panel),
    }


# Pinned sync backups live apart from the additive send ring so a busy day of
# one-click sends can never evict the one snapshot that predates a destructive
# sync. Kept deep enough to cover many syncs; each is two small JSON files.
PINNED_BACKUP_KEEP = 40


def _pinned_backup(draft_dir: Path, files: list[Path]) -> Path:
    """Snapshot the given files into a pinned, timestamped folder for sync undo
    and prune to PINNED_BACKUP_KEEP. Separate from _backup's ring so additive
    sends and destructive syncs don't compete for the same 20 slots."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    parent = _backup_dir() / draft_dir.name / "sync"
    dest = parent / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.exists():
            shutil.copy2(f, dest / f.name)
    for old in sorted(parent.iterdir())[:-PINNED_BACKUP_KEEP]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def apply_sync(
    draft_dir: Path,
    *,
    to_add: list[str],
    remove_ids: list[str],
    probe: Callable[[Path], dict] | None = None,
) -> dict:
    """Apply a planned exact-match sync in ONE reversible transaction: drop the
    panel entries in *remove_ids* and append the clips in *to_add*. Returns
    ``{"added", "removed", "backup"}`` — backup is the pinned folder for undo.

    Order is chosen so a failure leaves the project untouched, not half-synced:
      1. refuse an open draft (CapCut would clobber the write from memory);
      2. PREFLIGHT — probe every add (existence + dimensions) BEFORE any write,
         so a sleeping drive or a moved file aborts with nothing changed;
      3. one PINNED backup of both JSON files;
      4. write draft_meta_info.json, then draft_virtual_store.json, atomically;
         if the second write fails, roll the first back from the backup so the
         panel and its membership mirror never disagree;
      5. re-check the open marker (the user may have opened the draft mid-write);
      6. read the panel back and assert it is EXACTLY (kept ∪ added) — a
         parse-clean file with wrong contents is the one corruption a backup
         can't forgive, so it is caught here and the backup restored.
    """
    probe = probe or probe_clip
    meta_path = draft_dir / "draft_meta_info.json"
    store_path = draft_dir / "draft_virtual_store.json"

    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut right now — close it, then sync."
        )

    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise CapCutError(f"Could not read that CapCut project: {e}") from e
    panel = _panel_group(meta)
    if panel is None:
        raise CapCutError(
            "This CapCut version stores projects differently than expected — "
            "Brolly can't sync it safely."
        )

    # (2) Preflight every add before touching disk. Probe raises CapCutError
    # for a missing/unreadable file, which aborts the whole sync untouched.
    survivors_keys = {
        _canonical(item.get("file_Path", ""))
        for item in panel
        if isinstance(item, dict) and item.get("id") not in set(remove_ids)
    }
    new_entries: list[dict] = []
    added_paths: list[str] = []
    seen = set(survivors_keys)
    for path_str in to_add:
        key = _canonical(path_str)
        if key in seen:
            continue  # already present (or a dup within to_add) — never stack
        clip = Path(path_str)
        entry = _media_entry(clip, probe(clip))
        new_entries.append(entry)
        added_paths.append(path_str)
        seen.add(key)

    wanted_removed = set(remove_ids)
    kept = [
        item
        for item in panel
        if not (isinstance(item, dict) and item.get("id") in wanted_removed)
    ]
    removed = len(panel) - len(kept)
    new_panel = kept + new_entries

    # The membership mirror: drop removed child rows, add rows for new entries.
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
                    g["value"] = [
                        r
                        for r in g["value"]
                        if not (isinstance(r, dict) and r.get("child_id") in wanted_removed)
                    ]
                    g["value"].extend(
                        {"child_id": e["id"], "parent_id": ""} for e in new_entries
                    )
                    break

    # Replace the panel value list in place, preserving the rest of meta.
    for g in meta.get("draft_materials") or []:
        if isinstance(g, dict) and g.get("type") == 0 and isinstance(g.get("value"), list):
            g["value"] = new_panel
            break

    # (3) One pinned backup, then (4) write with rollback.
    backup = _pinned_backup(draft_dir, [meta_path, store_path])
    _atomic_write_json(meta_path, meta)
    if isinstance(store, dict):
        try:
            _atomic_write_json(store_path, store)
        except OSError:
            # The mirror failed to write; roll the panel back so the two files
            # can never disagree about what the panel contains.
            _restore_files(backup, [meta_path])
            raise CapCutError(
                "The sync couldn't finish writing — the project was left "
                "unchanged. Try again."
            )

    # (5) Opened mid-write? CapCut read the files before or after our replace;
    # either it has the new panel or its next autosave erases it. Say so.
    if draft_is_open(draft_dir):
        raise CapCutError(
            "That project was opened in CapCut mid-sync — if it doesn't look "
            "right, use Undo and sync again with it closed."
        )

    # (6) Verify what landed is exactly what we intended.
    expected = {_canonical(item.get("file_Path", "")) for item in new_panel if isinstance(item, dict)}
    try:
        with open(meta_path) as f:
            back = _panel_group(json.load(f)) or []
        got = {_canonical(item.get("file_Path", "")) for item in back if isinstance(item, dict)}
    except (OSError, json.JSONDecodeError):
        got = None
    if got != expected:
        _restore_files(backup, [meta_path, store_path])
        raise CapCutError(
            "The synced project didn't verify, so Brolly put it back the way it "
            "was. Nothing was changed."
        )

    return {"added": len(added_paths), "removed": removed, "backup": str(backup)}


def _restore_files(backup_dir: Path, targets: list[Path]) -> None:
    """Copy the named files back from *backup_dir* (atomic per file). Used both
    by the internal rollback paths and by restore_backup (the user's undo)."""
    for target in targets:
        src = backup_dir / target.name
        if src.exists():
            tmp = target.with_name(target.name + ".brolly-tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, target)


def restore_backup(draft_dir: Path, backup_dir: Path) -> None:
    """Undo a sync by restoring both JSON files from *backup_dir*. Refuses an
    open draft for the same reason a sync does (CapCut would clobber the
    restore from memory), and contains the backup path under Brolly's own
    backup dir so an undo can only ever read from where syncs write."""
    backup_dir = backup_dir.resolve()
    try:
        backup_dir.relative_to(_backup_dir().resolve())
    except ValueError:
        raise CapCutError("That backup is outside Brolly's own backups folder.")
    if not backup_dir.is_dir():
        raise CapCutError("That sync backup is no longer available to undo.")
    if draft_is_open(draft_dir):
        raise DraftOpenError(
            "That project is open in CapCut right now — close it, then undo."
        )
    _restore_files(
        backup_dir,
        [draft_dir / "draft_meta_info.json", draft_dir / "draft_virtual_store.json"],
    )
