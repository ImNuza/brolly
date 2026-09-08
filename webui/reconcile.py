"""Reconcile the sidecar's locations with what is actually on disk.

Under the asset model a clip's identity is its bytes (the asset, keyed by a
content fingerprint) and a path is merely one location of those bytes. That
turns "a file moved" from a six-table rewrite plus a Chroma re-upsert into a
bookkeeping change on the locations table alone, and this module is where
that bookkeeping happens. It replaces the old heal pass (fingerprint-matched
re-keying) and the startup prune (deleting rows whose path vanished): nothing
here ever deletes an asset. A location that cannot be found is flagged, not
dropped, and a flagged location is dropped only once the same bytes turn up
somewhere else, which proves the move.

The pass has two steps, sharing the registration rules ensure_asset uses:

1. Check every known location under a connected root (always). Gone: flag
   missing_since. Present and unchanged (same size and mtime_ns): refresh
   last_seen_at and clear the flag. Present and changed: re-fingerprint;
   the same bytes just re-stat, different bytes re-point the location to the
   asset for the new bytes (a clip replaced in place carries its favorites
   over and the old asset is deleted, the one deletion in this module, and
   it is a replacement, not a loss). A present location whose asset was
   never fingerprinted (a legacy row, or one registered while its drive was
   unplugged) is backfilled, merging into another asset if that asset already
   owns the bytes.
2. Discover (optional). Walk the connected roots for video files with no
   location row, fingerprint each, and either attach it to the asset that
   already owns those bytes (dropping that asset's missing locations: the
   file moved here) or register a new asset. The indexing passes that run
   afterwards then only see genuinely new assets. A "targeted" variant, for
   startup, fingerprints only candidates whose size matches a currently
   missing location, so a library where nothing moved costs one stat per
   new file and no hashing.

THE OFFLINE-DRIVE RULE (inherited from heal, still the load-bearing invariant)
------------------------------------------------------------------------------
Footage lives on external drives that get unplugged all the time, and an
unplugged drive makes an entire library look missing at once. A location is
therefore only ever judged, flagged, detached, or fingerprinted when the
footage root covering it is connected right now: its directory exists AND
the caller's root_readable proves it can be listed (a half-mounted drive or
one without Full Disk Access shows an empty, unreadable mount point). A
location under any other root is offline, not moved, and this pass leaves
it completely alone, including when the same bytes are found under a
connected root: that is recorded as a copy, never as a move away from the
offline drive.

Every per-location and per-candidate step is wrapped so one unreadable or
vanishing file is recorded in the result's errors and never aborts the pass,
matching the resilience of the indexer's own passes.
"""

from __future__ import annotations

import os
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from webui import fingerprint, sidecar

# Video extensions Brolly indexes. A local copy of
# indexer_extra.VIDEO_EXTENSIONS rather than an import: indexer_extra pulls in
# heavy on-device model bindings at import time, and reconcile runs at startup
# where it must stay a light, pure-library module.
_VIDEO_EXTENSIONS = (".mp4", ".mov")

# The discover flag's third value: fingerprint only size-matching candidates.
TARGETED = "targeted"


def _is_supported_video_file(name: str) -> bool:
    """Mirror of indexer_extra.is_supported_video_file, so discovery sees
    exactly the files the indexer will: hidden dotfiles are rejected (which
    also drops the AppleDouble "._" stubs macOS writes on exFAT/SMB volumes)
    and the extension match is case-insensitive."""
    if name.startswith("."):
        return False
    return name.lower().endswith(_VIDEO_EXTENSIONS)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_within(path: str, root: Path) -> bool:
    """Lexical containment (no disk access): a missing file cannot be stat'd
    or resolved, and both sides are already in the resolved absolute form
    the indexer stores, so a pure path comparison is exactly right."""
    try:
        return Path(path).is_relative_to(root)
    except (TypeError, ValueError):
        return False


def _covering_root(path: str, roots: list[Path]) -> Path | None:
    """The deepest of *roots* containing *path*, or None. Deepest, so a
    folder label computed against it matches what the indexer wrote when it
    walked that nested root."""
    best: Path | None = None
    for r in roots:
        if _is_within(path, r) and (best is None or len(r.parts) > len(best.parts)):
            best = r
    return best


def _same_spelling(a: str, b: str) -> bool:
    """Whether two paths differ only by case or Unicode normalization (D10),
    the two shapes a case-insensitive or NFD-normalizing filesystem presents
    the same file under."""
    if a.casefold() == b.casefold():
        return True
    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)


def _stat_pair(st: dict) -> tuple[int, int]:
    return (st["size"], st["mtime_ns"])


def _fingerprint_stable(path: str, st: dict) -> tuple[str | None, dict | None]:
    """D7 double-stat: fingerprint *path* and confirm its (size, mtime_ns)
    did not change across the read. Returns (fingerprint, second stat), or
    (None, None) when the file is still being written (a Finder copy in
    progress, an export mid-flight) and must be left for the next pass."""
    fp = fingerprint.compute_fingerprint(path)
    after = sidecar.stat_location(path)
    if after is None or _stat_pair(after) != _stat_pair(st):
        return None, None
    return fp, after


def _drop_chunks(store, asset_id: str, result: dict, path: str) -> None:
    """Remove a deleted asset's vectors, recording rather than raising."""
    if store is None:
        return
    try:
        store.remove_asset(asset_id)
    except Exception as exc:  # noqa: BLE001 - a stale id must not wedge the pass
        result["errors"].append({"path": path, "error": f"store.remove_asset: {exc}"})


def _rekey_chunks(store, old_id: str, new_id: str, result: dict, path: str) -> None:
    """After a sidecar merge, move *old_id*'s vectors under the survivor.
    The store refuses to fold onto an id that already owns chunks (that
    would mix two clips' embeddings), and in that case the survivor's own
    chunks are the ones to keep, so the merged asset's are removed."""
    if store is None:
        return
    try:
        store.rekey_asset(old_id, new_id)
    except ValueError:
        _drop_chunks(store, old_id, result, path)
    except Exception as exc:  # noqa: BLE001
        result["errors"].append({"path": path, "error": f"store.rekey_asset: {exc}"})


# --- Step 1: known locations ------------------------------------------------


def _check_location(
    loc: dict,
    root: Path,
    *,
    fp_by_path: dict[str, str | None],
    file_gone,
    store,
    result: dict,
    now: str,
) -> None:
    """Reconcile one location row under a connected root (step 1 body)."""
    path = loc["path"]
    if file_gone(path):
        sidecar.mark_missing([path], at=now)
        result["marked_missing"].append(path)
        return

    st = sidecar.stat_location(path)
    if st is None:
        # lexists said present but stat failed: a broken symlink to an
        # unplugged target, or a permission problem. Neither is proof of
        # anything, so the row is left exactly as it was.
        return

    if fp_by_path.get(path) is None and sidecar.get_fingerprint(path) is None:
        _backfill_fingerprint(path, st, store=store, result=result, now=now)
        return

    if _stat_pair(st) == (loc["size"], loc["mtime_ns"]):
        sidecar.mark_present(path, **st, at=now)
        return

    # Size or mtime changed: ensure_asset_ex applies D8 (same bytes: refresh
    # the stat columns; different bytes: re-point this location, carrying
    # selections over and deleting the old asset when nothing else points at
    # it). It also enforces the D6 size floor and the OSError rule itself.
    old_id = loc["asset_id"]
    new_id, replaced = sidecar.ensure_asset_ex(path, root=root)
    if replaced is not None:
        result["replaced"].append({"path": path, "old": replaced, "new": new_id})
        _drop_chunks(store, replaced, result, path)
    elif new_id != old_id:
        # Re-pointed onto an asset that still has other locations: the old
        # asset survives with its remaining locations, nothing to remove.
        result["replaced"].append({"path": path, "old": old_id, "new": new_id})


def _backfill_fingerprint(path: str, st: dict, *, store, result: dict, now: str) -> None:
    """D11: a present location whose asset has no fingerprint yet gets one.
    If the fingerprint already belongs to another asset, the two are the
    same bytes registered twice and this one merges into the owner."""
    if st["size"] < sidecar.MIN_FINGERPRINT_SIZE:
        # D6: below the floor a fingerprint would identify the wrong bytes
        # (a placeholder, a copy in its first instant). Just note it is here.
        sidecar.mark_present(path, **st, at=now)
        return
    fp, after = _fingerprint_stable(path, st)
    if fp is None:
        return  # being written; next pass
    old_id = sidecar.asset_for_path(path)
    survivor = sidecar.set_fingerprint(path, fp)
    if survivor is None or old_id is None:
        return  # the row vanished under us (another writer); nothing to do
    sidecar.mark_present(path, **after, at=now)
    if survivor != old_id:
        result["merged"].append({"path": path, "src": old_id, "dst": survivor})
        _rekey_chunks(store, old_id, survivor, result, path)


# --- Step 2: discovery ------------------------------------------------------


class _FingerprintOwners:
    """fingerprint -> asset id, resolved lazily.

    Built from sidecar.fingerprint_map() (fingerprint -> location paths, one
    query). The asset id behind a fingerprint is looked up only when a
    candidate actually hits it, via the first of its paths that still has a
    row (an earlier candidate in the same pass may have detached one), so a
    library with thousands of assets and nothing moved costs no per-asset
    queries. get() returns None for an unknown fingerprint; set() records
    the asset a new fingerprint was just registered under.
    """

    def __init__(self, paths_by_fp: dict[str, list[str]]):
        self._paths = paths_by_fp
        self._owner: dict[str, str] = {}

    def get(self, fp: str) -> str | None:
        if fp in self._owner:
            return self._owner[fp]
        for path in self._paths.get(fp, ()):
            asset_id = sidecar.asset_for_path(path)
            if asset_id is not None:
                self._owner[fp] = asset_id
                return asset_id
        return None

    def set(self, fp: str, asset_id: str) -> None:
        self._owner[fp] = asset_id


def _walk_candidates(
    connected: list[Path], *, is_supported, result: dict
) -> list[tuple[str, Path]]:
    """Unregistered video files under the connected roots as (resolved path,
    covering root), sorted. Mirrors indexer_extra._iter_video_files (rglob +
    the supported-name test) so "has a location row" lines up with what the
    indexer writes. A file whose RESOLVED path escapes every connected root
    (a symlink pointing out of the tree, D25) is skipped: registering it
    would let a link inside the footage folder pull arbitrary files into
    the library and make them reachable through the app."""
    known = set(sidecar.list_paths())
    seen: set[str] = set()
    out: list[tuple[str, Path]] = []
    for root in connected:
        try:
            for p in root.rglob("*"):
                try:
                    if not is_supported(p.name) or not p.is_file():
                        continue
                    resolved = str(p.resolve())
                except OSError:
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                covering = _covering_root(resolved, connected)
                if covering is None:
                    continue  # D25: symlink escaping the tracked tree
                if resolved in known:
                    continue
                out.append((resolved, covering))
        except OSError as exc:
            result["errors"].append({"path": str(root), "error": str(exc)})
    out.sort()
    return out


def _attach_discovered(
    path: str,
    root: Path,
    st: dict,
    fp: str,
    fp_owner: "_FingerprintOwners",
    *,
    offline_roots: list[Path],
    result: dict,
    now: str,
) -> None:
    """Register one fingerprinted candidate (step 2 body).

    Fingerprint already owned: the bytes are known. If the owner has a
    location that is the same file under another spelling (case-only or
    Unicode-normalization rename, proven by samefile), re-spell that row
    (D10). Otherwise attach the path as a new location; the owner's missing
    locations under connected roots are then detached (the file moved here)
    and reported as rediscovered, while a missing location under an OFFLINE
    root is kept (see the module docstring). Fingerprint unknown: a new
    asset via ensure_asset, which hashes the file once more; that second
    read is accepted because the passes that follow read the whole file
    anyway to embed it.
    """
    folder = sidecar.folder_for(path, root)
    asset_id = fp_owner.get(fp)
    if asset_id is None:
        asset_id = sidecar.ensure_asset(path, root=root)
        fp_owner.set(fp, asset_id)
        result["new_assets"].append(path)
        return

    locations = sidecar.locations_for(asset_id)
    for existing in locations:
        old = existing["path"]
        if old == path or not _same_spelling(old, path):
            continue
        try:
            same = os.path.samefile(old, path)
        except OSError:
            same = False
        if same:
            sidecar.relocate(old, path, folder)
            sidecar.mark_present(path, **st, at=now)
            result["rediscovered"].append({"asset_id": asset_id, "old": old, "new": path})
            return

    sidecar.attach_location(asset_id, path, folder=folder, **st)
    moved_from = [
        loc["path"]
        for loc in locations
        if loc["missing_since"] is not None
        and loc["path"] != path
        and _covering_root(loc["path"], offline_roots) is None
    ]
    if not moved_from:
        result["attached_copies"].append({"asset_id": asset_id, "path": path})
        return
    for old in moved_from:
        sidecar.detach_location(old)
        result["rediscovered"].append({"asset_id": asset_id, "old": old, "new": path})


def _discover(
    connected: list[Path],
    offline_roots: list[Path],
    *,
    targeted: bool,
    is_supported,
    progress_cb,
    result: dict,
    now: str,
) -> None:
    """Step 2: find files on disk that have no location row and register
    them against the assets that already own their bytes, or as new."""
    candidates = _walk_candidates(connected, is_supported=is_supported, result=result)
    result["scanned"] = len(candidates)
    if not candidates:
        return

    # Cheap prefilter for startup: a candidate whose size equals no missing
    # location's size cannot be a moved clip, so it is not hashed. Sizes are
    # read after step 1 so a location flagged moments ago counts.
    wanted_sizes: set[int] | None = None
    if targeted:
        wanted_sizes = {
            loc["size"] for loc in sidecar.missing_locations() if loc["size"] is not None
        }

    # fingerprint -> owning asset. Resolved lazily from fingerprint_map (one
    # query for the whole library) on the first candidate that hits, and kept
    # current as the pass registers new assets so two identical new copies in
    # one walk collapse into one asset.
    fp_owner = _FingerprintOwners(sidecar.fingerprint_map())

    total = len(candidates)
    for done, (path, root) in enumerate(candidates, 1):
        try:
            st = sidecar.stat_location(path)
            if st is None or st["size"] < sidecar.MIN_FINGERPRINT_SIZE:
                continue  # vanished, or under the D6 floor
            if wanted_sizes is not None and st["size"] not in wanted_sizes:
                continue  # targeted mode: cannot be a moved clip
            fp, after = _fingerprint_stable(path, st)
            if fp is None:
                continue  # being written (D7)
            _attach_discovered(
                path, root, after, fp, fp_owner,
                offline_roots=offline_roots, result=result, now=now,
            )
        except Exception as exc:  # noqa: BLE001 - one bad file never aborts the pass
            result["errors"].append({"path": path, "error": str(exc)})
        finally:
            if progress_cb is not None:
                progress_cb(stage="reconcile", done=done, total=total)


# --- Entry point ------------------------------------------------------------


def reconcile(
    roots,
    *,
    discover,
    root_readable,
    file_gone,
    store=None,
    progress_cb=None,
    is_supported=None,
) -> dict:
    """Bring the locations table in line with the disk under *roots*.

    *roots* are the tracked footage folders as resolved Paths. A root is
    connected when its directory exists and *root_readable(root)* proves it
    can be listed; everything under any other root is offline and untouched.
    *file_gone(path)* is the caller's proof-of-absence predicate for a path
    under a connected root (app.py passes _file_truly_gone, which uses
    lexists so a broken symlink still counts as present). *discover* is
    False (step 1 only), True (walk the roots for unregistered files) or
    "targeted" (walk, but fingerprint only files whose size matches a
    currently missing location). *store*, when given, is the SentryStore
    whose chunks must follow a replaced or merged asset (remove_asset /
    rekey_asset); the sidecar itself never touches vectors. *progress_cb*
    is called as progress_cb(stage="reconcile", done=n, total=N) once per
    discovery candidate. *is_supported(name)* overrides the video-name test
    (tests use it; production keeps the indexer's rule).

    Returns a dict:
      marked_missing:   [path]  locations confirmed gone this pass (flagged,
                        never deleted; includes ones flagged on an earlier pass)
      rediscovered:     [{asset_id, old, new}]  moves proven by content: the
                        old location was detached (or re-spelled), the new attached
      attached_copies:  [{asset_id, path}]  a second copy of known bytes
      new_assets:       [path]  files registered as brand-new assets
      replaced:         [{path, old, new}]  a path whose bytes changed, now
                        pointing at asset new; old was deleted when nothing
                        else pointed at it (its chunks removed from *store*)
      merged:           [{path, src, dst}]  a never-fingerprinted asset that
                        turned out to be bytes another asset owns
      detached_changed: []  kept for the contract; D8 re-points instead of
                        detaching, so this stays empty
      scanned:          int  unregistered video files seen under connected roots
      errors:           [{path, error}]  per-file failures that were skipped
    """
    result: dict = {
        "marked_missing": [],
        "rediscovered": [],
        "attached_copies": [],
        "new_assets": [],
        "replaced": [],
        "merged": [],
        "detached_changed": [],
        "scanned": 0,
        "errors": [],
    }
    is_supported = is_supported or _is_supported_video_file
    now = _now_iso()

    connected: list[Path] = []
    offline: list[Path] = []
    for r in roots:
        rp = Path(r)
        try:
            up = rp.is_dir() and root_readable(rp)
        except OSError:
            up = False
        if up:
            connected.append(rp.resolve())
        else:
            offline.append(rp)

    # Nothing connected: no scan surface and no way to tell a moved clip
    # from an unplugged one, so the only safe answer is to do nothing.
    if not connected:
        return result

    # --- Step 1 -----------------------------------------------------------
    fp_by_path: dict[str, str | None] = {}
    for fp, paths in sidecar.fingerprint_map().items():
        for p in paths:
            fp_by_path[p] = fp

    seen: set[str] = set()
    for root in connected:
        for loc in sidecar.locations_under(str(root)):
            path = loc["path"]
            if path in seen:
                continue  # nested roots list the same row twice
            seen.add(path)
            try:
                _check_location(
                    loc, root, fp_by_path=fp_by_path, file_gone=file_gone,
                    store=store, result=result, now=now,
                )
            except Exception as exc:  # noqa: BLE001 - one bad row never aborts the pass
                result["errors"].append({"path": path, "error": str(exc)})

    # --- Step 2 -----------------------------------------------------------
    if discover:
        _discover(
            connected, offline,
            targeted=(discover == TARGETED),
            is_supported=is_supported,
            progress_cb=progress_cb,
            result=result,
            now=now,
        )

    return result
