"""Reconnect legacy clips (no content fingerprint) to files that moved.

Under the asset model a move is normally proven by content fingerprint and
handled by webui.reconcile: the moved file turns up with a fingerprint the
sidecar already knows, so its location row is re-pointed and nothing else
changes. That proof needs a fingerprint on the asset, and some assets have
none: rows migrated from an index built before fingerprints existed, and
clips registered while their drive was unplugged. When such a clip's file
vanishes, reconcile can flag the location missing but has nothing to match
the new file against. This module is the fallback for exactly those rows.
It matches on the metadata the original index DID record (duration, frame
size, perceptual hash, capture date) by probing the unindexed files on disk,
and on a match re-points the location with sidecar.relocate. Assets, their
derived data, and the vector store are never touched: a location is a path,
and only the path changes.

Matching is deliberately conservative. A wrong relink (attaching one clip's
embeddings to a different clip) is worse than falling back to a re-index, so
anything ambiguous is skipped and the row stays flagged missing:

1. Same name elsewhere (folder renamed or moved): candidates share the
   missing file's basename; content must agree on duration within tolerance,
   frame dimensions, and matching perceptual hash (or, when either side has
   no hash, matching capture date).
2. Renamed in place (single file renamed): candidates sit in the missing
   file's own folder under a different name; content must agree on the
   strict rule only (duration, dimensions, and a non-empty perceptual hash).
   Without the name anchoring the match, the weaker capture-date fallback
   could pair two takes shot in the same second.

A candidate may satisfy at most one missing clip and vice versa, checked
globally across every root; any many-to-one crowd is dropped whole. Probing
a candidate uses the exact probe the indexer used originally, so equal
inputs produce equal metadata.

Case-only renames are no longer handled here: reconcile's discovery step
folds a re-spelled path onto its existing location (D10) once step 1 has
backfilled the fingerprint, which it does for any present file.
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
    """On-disk video files under *roots* that have no location row yet.

    These are the only legal relink targets: a file already in the library
    belongs to some other clip. A file whose resolved path escapes every
    root (a symlink pointing out of the tree) is skipped, as reconcile's
    walk skips it (D25). Deliberately ignores the skip-long-videos limit: a
    force-added long clip that was renamed must still be findable, and
    merely matching a long file costs nothing."""
    out: list[Path] = []
    resolved_roots = [Path(r).resolve() for r in roots]
    for root in roots:
        try:
            for p in _iter_video_files(root):
                try:
                    real = p.resolve()
                except OSError:
                    continue
                if _covering_root(real, resolved_roots) is None:
                    continue
                if not sidecar.has_file(str(p)):
                    out.append(p)
        except OSError:
            # An unreadable root contributes no candidates; reconcile's
            # offline-drive rule keeps its rows untouched too.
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
    perceptual hash equal, and non-empty on BOTH sides, since the probe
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


def _relink_one(missing: str, target: Path, roots: list[Path]) -> tuple[bool, str | None]:
    """Re-point one location; return (moved, new folder label).

    moved is False, with nothing written, when the target already belongs
    to a different asset (relocate refuses to fuse two identities) or when
    the missing row vanished meanwhile; the caller then leaves the clip
    alone. On success the row's stat columns are refreshed and its missing
    flag cleared, since the file is demonstrably here.
    """
    root = _covering_root(target, roots)
    folder = _folder_for(target, root) if root is not None else None
    try:
        moved = sidecar.relocate(missing, str(target), folder)
    except ValueError:
        return False, None
    if not moved:
        return False, None
    st = sidecar.stat_location(str(target))
    if st is not None:
        sidecar.mark_present(str(target), **st)
    return True, folder


def _log_relinked(pairs: list[tuple[str, str]]) -> None:
    """Append old -> new lines to relink.log next to the sidecar DB, so a
    wrong match is diagnosable and reversible by hand. The file is created
    owner-only (D25): it lists the user's footage paths. Best-effort."""
    try:
        log = sidecar.data_dir() / "relink.log"
        stamp = datetime.now().isoformat(timespec="seconds")
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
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
    """Match legacy clips (asset without a fingerprint) whose file vanished
    to unindexed files on disk and re-point their location. Returns how many
    clips were reconnected.

    *store* is accepted for call-site compatibility and ignored: a move
    never touches the vector store under the asset model (chunk ids derive
    from the asset id, not the path). *file_gone* is the caller's
    proof-of-absence predicate (the same one reconcile uses), so relink and
    reconcile can never disagree about what counts as missing.
    *progress_cb(done, total)* reports matching progress.

    Only clips under one of *roots* may relink; callers pass the connected,
    provably readable roots. A clip on an unplugged or unreadable drive looks
    exactly like a missing file, and "relinking" it onto a same-content copy
    under another root would strand the real file's records when the drive
    returns; those clips are left strictly alone. Clips whose asset HAS a
    fingerprint are left alone too: reconcile proves their moves by content,
    and a metadata guess must never override that.
    """
    del store  # see docstring: kept only so existing call sites need no edit
    missing = [
        p for p in sidecar.files_missing_fingerprint()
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

    by_basename: dict[str, list[Path]] = {}
    by_parent: dict[str, list[Path]] = {}
    for c in candidates:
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
    total = len(missing)
    for done, m in enumerate(missing, 1):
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
    # clip matching two candidates) is ambiguous. Relinking a guess would
    # attach one clip's history to another's file, so drop the whole crowd.
    claims: dict[str, int] = {}
    for matched in proposals.values():
        for cand in matched:
            claims[str(cand)] = claims.get(str(cand), 0) + 1
    for m, matched in proposals.items():
        if len(matched) != 1 or claims[str(matched[0])] != 1:
            continue
        target = matched[0]
        moved, new_folder = _relink_one(m, target, roots)
        if moved:
            _note(m, target, new_folder)

    if folder_map:
        try:
            sidecar.remap_person_folders(folder_map)
        except Exception:  # noqa: BLE001 - scope labels are cosmetic
            pass
    if relinked:
        _log_relinked(relinked)
    return len(relinked)
