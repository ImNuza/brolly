"""Reconnect indexed clips to files that were renamed or moved on disk.

Everything Brolly derives -- scene vectors, OCR/speech segments, face
detections, favorites, collection memberships -- is keyed by a clip's
absolute file path. Renaming a folder (or a file) therefore used to orphan
every clip inside it: the old paths became prunable ghosts and the new paths
were re-processed from scratch, hours of embedding work redone and every
favorite lost. This module fixes that by matching the vanished paths to
not-yet-indexed files on disk and re-pointing the records instead.

Matching is deliberately conservative -- a wrong relink (attaching one clip's
embeddings to a different clip) is worse than falling back to a re-index, so
anything ambiguous is skipped and left to the existing prune + re-index:

1. Case pass: a path that differs only by letter case AND provably names the
   same file on disk (os.path.samefile) is a Finder case-rename; relink
   directly. On the case-insensitive filesystems Macs ship with, the old
   path still resolves, so these never look "missing" and would otherwise
   quietly index twice.
2. Same name elsewhere (folder renamed/moved): candidates share the missing
   file's basename; content must agree -- duration within tolerance, same
   frame dimensions, and matching perceptual hash (or, when either side has
   no hash, matching capture date).
3. Renamed in place (single file renamed): candidates sit in the missing
   file's own folder under a different name; content must agree on the
   strict rule only (duration + dimensions + non-empty perceptual hash) --
   without the name anchoring the match, the weaker capture-date fallback
   could pair two takes shot in the same second.

A candidate may satisfy at most one missing clip and vice versa, checked
globally across every root; any many-to-one crowd is dropped whole. Probing
a candidate uses the exact probe the indexer used to fingerprint the clip
originally, so equal inputs produce equal fingerprints.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from webui import sidecar
from webui.indexer_extra import _folder_for, _iter_video_files, probe_metadata

# Durations within this many seconds count as the same recording. ffprobe is
# deterministic for an unchanged file, so this only needs to absorb float
# formatting, not re-encode drift (a re-encoded file is a different file and
# must NOT relink).
_DURATION_TOLERANCE = 0.05


def find_unindexed_files(roots: list[Path]) -> list[Path]:
    """On-disk video files under *roots* that have no library row yet.

    These are the only legal relink targets: a file already in the library
    belongs to some other clip. Deliberately ignores the skip-long-videos
    limit -- a force-added long clip that was renamed must still be findable,
    and merely *matching* a long file costs nothing."""
    out: list[Path] = []
    for root in roots:
        try:
            for p in _iter_video_files(root):
                if not sidecar.has_file(str(p)):
                    out.append(p)
        except OSError:
            # An unreadable root contributes no candidates; the prune side
            # has its own guards for that state.
            continue
    return out


def _covering_root(path: Path, roots: list[Path]) -> Path | None:
    for r in roots:
        try:
            path.relative_to(r)
            return r
        except ValueError:
            continue
    return None


def _fingerprints_match(row: dict, meta: dict, *, allow_date_fallback: bool) -> bool:
    """Whether a library row and a probed candidate describe the same file.

    Duration and frame size must always agree. Identity then needs the
    perceptual hash equal -- and non-empty on BOTH sides, since the probe
    returns "" when it cannot extract a frame and ""=="" would match any two
    unprobeable files. With a hash missing on either side, the capture date
    stands in (when *allow_date_fallback*), which a rename never changes.
    """
    row_dur = float(row.get("duration") or 0)
    meta_dur = float(meta.get("duration") or 0)
    if row_dur <= 0 or meta_dur <= 0 or abs(row_dur - meta_dur) > _DURATION_TOLERANCE:
        return False
    for dim in ("width", "height"):
        a, b = row.get(dim), meta.get(dim)
        if a and b and int(a) != int(b):
            return False
    row_hash = (row.get("phash") or "").strip()
    meta_hash = (meta.get("phash") or "").strip()
    if row_hash and meta_hash:
        return row_hash == meta_hash
    if not allow_date_fallback:
        return False
    row_date = (row.get("captured_at") or "").strip()
    meta_date = (meta.get("captured_at") or "").strip()
    return bool(row_date) and row_date == meta_date


def _relink_one(store, missing: str, target: Path, roots: list[Path]) -> str | None:
    """Re-point one clip and return its new folder label (None on failure)."""
    root = _covering_root(target, roots)
    folder = _folder_for(target, root) if root is not None else None
    sidecar.rename_file(missing, str(target), folder)
    if store is not None:
        try:
            store.rename_file(missing, str(target))
        except Exception:  # noqa: BLE001 - vectors best-effort; sidecar moved
            pass
    return folder


def _log_relinked(pairs: list[tuple[str, str]]) -> None:
    """Append old -> new lines to relink.log next to the sidecar DB, so a
    wrong match is diagnosable and reversible by hand. Best-effort."""
    try:
        log = sidecar.data_dir() / "relink.log"
        stamp = datetime.now().isoformat(timespec="seconds")
        with log.open("a", encoding="utf-8") as fh:
            for old, new in pairs:
                fh.write(f"{stamp}\t{old}\t->\t{new}\n")
    except Exception:  # noqa: BLE001 - logging must never block the relink
        pass


def relink_moved_files(
    store,
    roots: list[Path],
    *,
    file_gone,
    progress_cb=None,
) -> int:
    """Match library clips whose file vanished to unindexed files on disk and
    re-point every record, preserving all derived data. Returns how many
    clips were reconnected.

    *file_gone* is the caller's proof-of-absence predicate (the same one the
    prune uses), so relink and prune can never disagree about what counts as
    missing. *progress_cb(done, total)* reports matching progress.

    Only clips under one of *roots* may relink -- callers pass the connected,
    provably readable roots. A clip on an unplugged or unreadable drive looks
    exactly like a missing file, and "relinking" it onto a same-content copy
    under another root would strand the real file's records when the drive
    returns; those clips are left strictly alone, like the prune leaves them.
    """
    missing = [
        p for p in sidecar.list_paths()
        if _covering_root(Path(p), roots) is not None and file_gone(p)
    ]
    candidates = find_unindexed_files(roots)

    relinked: list[tuple[str, str]] = []
    folder_map: dict[str, str] = {}
    folder_map_rows: dict[str, str] = {}
    # Labels whose clips scattered to different new labels: permanently
    # blocked, so a later consistent pair can't sneak the mapping back in.
    poisoned_labels: set[str] = set()

    def _note(old_path: str, target: Path, new_folder: str | None) -> None:
        relinked.append((old_path, str(target)))
        old_row_folder = folder_map_rows.get(old_path)
        if new_folder is not None and old_row_folder and old_row_folder != new_folder:
            # Only keep label renames that stay consistent: one old label
            # mapping to two different new labels is ambiguous, drop it.
            if old_row_folder in poisoned_labels:
                return
            if folder_map.get(old_row_folder, new_folder) == new_folder:
                folder_map[old_row_folder] = new_folder
            else:
                folder_map.pop(old_row_folder, None)
                poisoned_labels.add(old_row_folder)

    # --- Case pass: same file, different letter case ----------------------
    # A case-only rename never shows up in *missing*: on the case-insensitive
    # volumes Macs ship with, the old spelling still resolves. It shows up on
    # the OTHER side instead -- the on-disk spelling is a "new" unindexed
    # file. So walk the candidates, and when one casefolds onto a library
    # path AND provably names the same file on disk (same inode), adopt the
    # on-disk spelling. On a case-sensitive volume two genuinely different
    # files fail the samefile proof and are left alone.
    db_by_casefold: dict[str, str] = {}
    for p in sidecar.list_paths():
        db_by_casefold.setdefault(p.casefold(), p)
    taken: set[str] = set()
    for cand in candidates:
        db_path = db_by_casefold.get(str(cand).casefold())
        if db_path is None or db_path == str(cand):
            continue
        try:
            same = os.path.samefile(db_path, str(cand))
        except OSError:
            same = False
        if not same:
            continue
        row = sidecar.get_file(db_path) or {}
        folder_map_rows[db_path] = row.get("folder") or ""
        new_folder = _relink_one(store, db_path, cand, roots)
        _note(db_path, cand, new_folder)
        taken.add(str(cand))

    still_missing = [m for m in missing if not any(m == old for old, _ in relinked)]

    # --- Content passes ----------------------------------------------------
    pool = [c for c in candidates if str(c) not in taken]
    by_basename: dict[str, list[Path]] = {}
    by_parent: dict[str, list[Path]] = {}
    for c in pool:
        by_basename.setdefault(c.name.casefold(), []).append(c)
        by_parent.setdefault(str(c.parent), []).append(c)

    probes: dict[str, dict | None] = {}

    def _probe(path: Path) -> dict | None:
        key = str(path)
        if key not in probes:
            try:
                probes[key] = probe_metadata(path)
            except Exception:  # noqa: BLE001 - a corrupt candidate is no candidate
                probes[key] = None
        return probes[key]

    proposals: dict[str, list[Path]] = {}
    total = len(still_missing)
    for done, m in enumerate(still_missing, 1):
        if progress_cb is not None:
            progress_cb(done, total)
        row = sidecar.get_file(m)
        if not row:
            continue
        folder_map_rows[m] = row.get("folder") or ""
        mp = Path(m)
        matched: list[Path] = []
        # Same basename anywhere (folder renamed/moved): date fallback OK.
        for cand in by_basename.get(mp.name.casefold(), []):
            meta = _probe(cand)
            if meta and _fingerprints_match(row, meta, allow_date_fallback=True):
                matched.append(cand)
        if not matched:
            # Renamed in place (same folder, new name): strict rule only.
            for cand in by_parent.get(str(mp.parent), []):
                meta = _probe(cand)
                if meta and _fingerprints_match(row, meta, allow_date_fallback=False):
                    matched.append(cand)
        if matched:
            proposals[m] = matched

    # Global 1:1 uniqueness: a candidate claimed by two missing clips (or a
    # clip matching two candidates) is ambiguous -- relinking a guess would
    # attach one clip's history to another's file, so drop the whole crowd.
    claims: dict[str, int] = {}
    for matched in proposals.values():
        for cand in matched:
            claims[str(cand)] = claims.get(str(cand), 0) + 1
    for m, matched in proposals.items():
        if len(matched) != 1 or claims[str(matched[0])] != 1:
            continue
        target = matched[0]
        new_folder = _relink_one(store, m, target, roots)
        _note(m, target, new_folder)

    if folder_map:
        try:
            sidecar.remap_person_folders(folder_map)
        except Exception:  # noqa: BLE001 - scope labels are cosmetic
            pass
    if relinked:
        _log_relinked(relinked)
    return len(relinked)
