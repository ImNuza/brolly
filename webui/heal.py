"""Move-healing: re-key a clip that moved or was renamed instead of re-embedding.

When a clip changes its path on disk but not its bytes (a rename, or a drag into
another folder), every expensive artifact Brolly built for it, the vector
embeddings, the OCR/transcript segments, the face detections, is still valid;
only the clip's identity (its path) changed. Re-indexing from scratch would
re-probe and re-embed multi-GB footage for nothing. heal_moves detects the move
by content fingerprint (webui.fingerprint) and re-keys the existing index in
place: store.rename_file for the vectors, sidecar.rename_file for everything
keyed by path in SQLite. No model is loaded and no byte is re-embedded.

THE OFFLINE-DRIVE RULE (the single most important invariant here)
----------------------------------------------------------------
Brolly's footage lives on external drives that get unplugged all the time, and
every pass in the app already tolerates that. Heal MUST too, because heal is the
one pass whose job is to reason about files that are "missing", and an unplugged
drive makes an entire library look missing at once. If heal ever confused
"offline" with "moved or deleted", a single unplugged drive could make it try to
re-key or drop thousands of clips.

So a sidecar path is only treated as vanished (a heal candidate) when the
footage root that covers it is *connected right now*, meaning that root
directory exists on disk, and yet the file itself is gone. If no root among
*roots* covers the path, or the covering root's directory is itself absent (the
drive is unplugged), the path is skipped entirely. It is offline, not moved, and
heal leaves it completely alone. Candidate scanning obeys the same rule: heal
only ever walks roots that are currently connected.

Matching is deliberately conservative. A move is healed only when a single
vanished clip and a single new file share one fingerprint. Any tie in either
direction (one vanished clip matching several new files, or several identical
vanished clips matching the same new file) is reported as ambiguous and left
untouched: re-keying a whole clip's index onto the wrong file is far worse than
leaving a move for the next reindex to pick up.
"""

from __future__ import annotations

import os
from pathlib import Path

from webui import fingerprint


# Video extensions Brolly indexes. Kept as a local copy of
# indexer_extra.VIDEO_EXTENSIONS rather than an import: indexer_extra pulls in
# heavy, on-device model bindings (ocrmac, pywhispercpp, numpy) at import time,
# and heal must stay a light, pure-library module with no such dependencies.
_VIDEO_EXTENSIONS = (".mp4", ".mov")


def _is_supported_video_file(name: str) -> bool:
    """Return whether *name* is a video the indexer would pick up.

    Mirror of indexer_extra.is_supported_video_file so the heal scan sees
    exactly the files the indexer did: hidden dotfiles are rejected, which also
    drops the AppleDouble "._" sidecars macOS writes on exFAT/FAT/SMB volumes
    (they carry a clip's extension but are non-video stubs), and the extension
    match is case-insensitive.
    """
    if name.startswith("."):
        return False
    return name.lower().endswith(_VIDEO_EXTENSIONS)


def _is_within(path: Path, root: Path) -> bool:
    """Return whether *path* sits inside *root*, lexically (no disk access).

    Used to find the connected footage root that covers a sidecar path. The
    check must not touch the disk: a vanished path's file is gone, so it cannot
    be stat'd or resolved. Both sides are already the resolved, absolute strings
    the indexer stores (str(path.resolve())), so a lexical containment test is
    exactly right.
    """
    return path.is_relative_to(root)


def _covered_by_connected(path: str, connected_roots: list[Path]) -> bool:
    """Return whether *path* lives under any currently connected root.

    A False here means the path is offline (its drive is unplugged) or is not
    managed by any of *roots* at all; either way heal must leave it alone. See
    the module docstring's offline-drive rule.
    """
    p = Path(path)
    return any(_is_within(p, cr) for cr in connected_roots)


def _candidate_fingerprint(path: str, vanished_sizes: set[int]) -> str | None:
    """Return *path*'s content fingerprint, but only when its byte size matches
    one of *vanished_sizes*; otherwise None (no fingerprint is computed).

    The size gate is the cheap prefilter that keeps heal from hashing every new
    file on the drive: a candidate whose size equals no vanished clip's size
    cannot be that clip, so it never pays for the head+tail read that
    compute_fingerprint does. On a library where nothing moved, vanished_sizes
    is empty and not a single fingerprint is ever computed. A file that vanishes
    or turns unreadable between the directory walk and here is treated as
    "cannot fingerprint" (None) rather than aborting the whole pass, matching the
    resilience the indexer's per-file passes already use.
    """
    try:
        size = os.stat(path).st_size
    except OSError:
        return None
    if size not in vanished_sizes:
        return None
    try:
        return fingerprint.compute_fingerprint(path)
    except OSError:
        return None


def _heal_one(store, sidecar, old_path: str, new_path: str, result: dict) -> None:
    """Re-key one proven move: vector store first, then sidecar, with rollback.

    The order is deliberate and not symmetric. The vector store is re-keyed
    first because it holds the embeddings that are the expensive thing to
    rebuild. If store.rename_file raises (for example new_path already owns
    chunks), nothing has changed yet, so the sidecar is left untouched and the
    failure is recorded. If the store succeeds but the sidecar then fails, the
    two would disagree (store at new_path, sidecar still at old_path), so we roll
    the store move back with the reverse rename before recording the error. Both
    stores guard against renaming onto an occupied path, so a rollback that
    itself somehow collides is caught and recorded rather than left to escape.
    """
    try:
        store.rename_file(old_path, new_path)
    except Exception as exc:  # noqa: BLE001 - any store failure is reported, not raised
        result["errors"].append({"old": old_path, "new": new_path, "error": str(exc)})
        return

    try:
        sidecar.rename_file(old_path, new_path)
    except Exception as exc:  # noqa: BLE001 - roll the store back so the two agree
        try:
            store.rename_file(new_path, old_path)
        except Exception as rollback_exc:  # noqa: BLE001
            result["errors"].append({
                "old": old_path,
                "new": new_path,
                "error": f"{exc} (store rollback failed: {rollback_exc})",
            })
            return
        result["errors"].append({"old": old_path, "new": new_path, "error": str(exc)})
        return

    result["healed"].append({"old": old_path, "new": new_path})


def heal_moves(store, sidecar, roots, progress_cb=None) -> dict:
    """Detect clips that moved on disk and re-key their index in place.

    *store* is a SentryStore, *sidecar* is the webui.sidecar module (or anything
    exposing the same fingerprint_map / files_missing_fingerprint / has_file /
    rename_file surface), and *roots* is a list of footage root paths (str or
    Path). *progress_cb*, if given, is called as
    progress_cb(stage="heal", done, total) once per scanned candidate, matching
    the shape indexer_extra's passes use.

    Returns a dict:
      - "healed":              [{"old": str, "new": str}]   moves re-keyed
      - "ambiguous":           [{"old": str, "candidates": [str]}]   ties, no action
      - "vanished_unmatched":  [str]   gone clips that had no fingerprint to match on
      - "scanned_candidates":  int     unindexed videos scanned under connected roots
      - "errors":              [{"old": str, "new": str, "error": str}]

    A clip is only judged vanished when its covering root is connected but its
    file is missing (see the offline-drive rule in the module docstring); a path
    on an unplugged drive is skipped and appears in none of these lists. A gone
    clip that was never fingerprinted cannot be matched by content, so it is
    reported in vanished_unmatched rather than healed. A gone clip that was
    fingerprinted but whose content reappears nowhere is simply not acted on and
    not reported.
    """
    result: dict = {
        "healed": [],
        "ambiguous": [],
        "vanished_unmatched": [],
        "scanned_candidates": 0,
        "errors": [],
    }

    # Resolve to the same absolute form the indexer stored (Path.resolve follows
    # the /var -> /private/var style symlinks macOS uses), then keep only the
    # roots whose directory exists right now. An unplugged drive's mount point is
    # simply absent, so is_dir() is False and that root is neither scanned for
    # candidates nor allowed to make any of its clips look vanished.
    connected_roots: list[Path] = []
    for r in roots:
        rp = Path(r).resolve()
        if rp.is_dir():
            connected_roots.append(rp)

    # Nothing connected means the whole library is offline: there is no scan
    # surface and no way to tell a moved clip from an unplugged one, so the only
    # safe answer is to do nothing.
    if not connected_roots:
        return result

    # --- Phase 1: classify sidecar rows -------------------------------------
    # fingerprint_map groups rows by content fingerprint already; a row is
    # vanished only when it sits under a connected root yet its file is gone.
    vanished_by_fp: dict[str, list[str]] = {}
    for fp, paths in sidecar.fingerprint_map().items():
        for old_path in paths:
            if not _covered_by_connected(old_path, connected_roots):
                continue  # offline or unmanaged: leave it be
            if os.path.exists(old_path):
                continue  # still on disk: nothing to heal
            vanished_by_fp.setdefault(fp, []).append(old_path)

    # Sizes of the vanished clips drive the candidate prefilter below. Parsed
    # once per fingerprint; a malformed stored fingerprint (should never happen,
    # compute_fingerprint always emits a valid one) is skipped so one bad row
    # cannot abort the pass.
    vanished_sizes: set[int] = set()
    for fp in vanished_by_fp:
        try:
            vanished_sizes.add(fingerprint.parse_size(fp))
        except ValueError:
            pass

    # Rows that were never fingerprinted cannot be matched by content. A
    # genuinely gone one (connected root, missing file) is reported unmatched.
    for old_path in sidecar.files_missing_fingerprint():
        if not _covered_by_connected(old_path, connected_roots):
            continue
        if os.path.exists(old_path):
            continue
        result["vanished_unmatched"].append(old_path)

    # --- Phase 2: gather candidates -----------------------------------------
    # Candidates are unindexed videos under the connected roots. The walk mirrors
    # indexer_extra (rglob, _is_supported_video_file, the resolved-absolute-path
    # form it stores) so "has a files row" lines up with what the indexer wrote.
    # A seen-set dedupes files reachable through overlapping/nested roots.
    seen: set[str] = set()
    candidates: list[str] = []
    for cr in connected_roots:
        for p in cr.rglob("*"):
            if not _is_supported_video_file(p.name):
                continue
            if not p.is_file():
                continue
            new_path = str(p.resolve())
            if new_path in seen:
                continue
            seen.add(new_path)
            if sidecar.has_file(new_path):
                continue  # already indexed: not a new location
            candidates.append(new_path)
    candidates.sort()
    result["scanned_candidates"] = len(candidates)

    # --- Phase 3: fingerprint the size-matching candidates ------------------
    candidate_by_fp: dict[str, list[str]] = {}
    total = len(candidates)
    done = 0
    for new_path in candidates:
        done += 1
        fp = _candidate_fingerprint(new_path, vanished_sizes)
        if fp is not None:
            candidate_by_fp.setdefault(fp, []).append(new_path)
        if progress_cb is not None:
            progress_cb(stage="heal", done=done, total=total)

    # --- Phase 4: resolve each fingerprint to a heal, an ambiguity, or nothing
    for fp, old_paths in vanished_by_fp.items():
        new_paths = candidate_by_fp.get(fp, [])
        if not new_paths:
            # Vanished clip whose content reappeared nowhere under the connected
            # roots: not a move we can prove, so no action and no report. (This
            # differs from vanished_unmatched, which is for clips that never had
            # a fingerprint to match on in the first place.)
            continue
        if len(old_paths) == 1 and len(new_paths) == 1:
            _heal_one(store, sidecar, old_paths[0], new_paths[0], result)
        else:
            # A tie in either direction is unsafe to auto-resolve: guessing could
            # re-key a clip's whole index onto the wrong file. Report every
            # vanished path in the group with the full candidate set, act on none.
            for old_path in old_paths:
                result["ambiguous"].append({
                    "old": old_path,
                    "candidates": list(new_paths),
                })

    return result
