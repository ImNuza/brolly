"""Tests for webui.heal, the move-healing engine.

heal_moves re-keys a clip that moved or was renamed on disk (same bytes, new
path) instead of paying to re-embed it: store.rename_file for the vectors,
sidecar.rename_file for the SQLite side. These tests drive it end to end against
a real SentryStore on a tmp ChromaDB and a real sidecar on a tmp sqlite (via the
BROLL_DATA env override, reloaded per test), with real small files on disk whose
distinct or identical bytes give distinct or identical content fingerprints.

The load-bearing case is the offline-drive rule: a clip whose covering root is
unplugged must read as "not here right now", never as "moved or deleted", so it
appears in none of the result lists and nothing about it is touched. That rule
has its own test, plus the per-path skip is exercised alongside a connected
sibling root.
"""

from __future__ import annotations

import importlib
import math
import os
import shutil

import pytest

from webui import fingerprint


def _fake_embedding(seed: float = 1.0, dim: int = 768) -> list[float]:
    """Return a deterministic unit-normalized 768-dim vector, like the store
    tests use. Distinct seeds give distinct-but-valid embeddings; searching with
    the exact vector back is a near-perfect self-match."""
    vec = [math.sin(seed + i * 0.1) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


def _key(path) -> str:
    """The indexed key for *path*: the resolved absolute string form the indexer
    stores (str(path.resolve())), which is exactly what heal derives for a
    candidate. Roots in these tests are resolved, so this is stable across a
    move (the parent dir still exists even after the leaf file is gone)."""
    return str(path.resolve())


def _write(path, data: bytes) -> None:
    """Create *path* (making parents) with *data* bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _index_clip(store, sidecar, path, data: bytes, *, folder: str = "shoot",
                starts=(0.0,)) -> tuple[str, str]:
    """Record *path* as an already-indexed clip: write the file, add a sidecar
    row with its real content fingerprint, and add one store chunk per start.
    Returns (indexed_key, fingerprint)."""
    _write(path, data)
    key = _key(path)
    sidecar.upsert_file(key, folder=folder, duration=1.0)
    fp = fingerprint.compute_fingerprint(path)
    sidecar.set_fingerprint(key, fp)
    for start in starts:
        store.add_chunk(
            store.make_chunk_id(key, start),
            _fake_embedding(seed=start + 1.0),
            {"source_file": key, "start_time": start, "end_time": start + 1.0},
        )
    return key, fp


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Point the sidecar at a tmp sqlite, build a real tmp SentryStore, and make
    a resolved footage root. Returns (heal, store, sidecar, root).

    The sidecar reads BROLL_DATA at call time, so setting it then reloading the
    module gives a fresh, isolated DB (the same pattern the sidecar tests use).
    heal takes the sidecar as an argument, so it always uses the one returned
    here rather than a module-global."""
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "broll_data"))
    from webui import heal, sidecar

    importlib.reload(sidecar)
    sidecar.init_db()

    from sentrysearch.store import SentryStore

    store = SentryStore(db_path=tmp_path / "vectordb")

    root = tmp_path / "footage"
    root.mkdir()
    root = root.resolve()
    return heal, store, sidecar, root


class TestSimpleMove:
    def test_move_healed_end_to_end(self, env):
        """A clip renamed within the same folder is re-keyed in both stores: the
        vectors search under the new path, the old path is gone, the sidecar row
        moved, and the fingerprint carried over untouched."""
        heal, store, sidecar, root = env
        original = root / "a" / "clip.mp4"
        old_key, fp = _index_clip(
            store, sidecar, original, b"the-original-bytes" * 512, starts=(0.0, 1.0)
        )

        # Move it on disk: same bytes, new name. The old path is now gone.
        moved = root / "a" / "renamed.mp4"
        os.rename(original, moved)
        new_key = _key(moved)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["healed"] == [{"old": old_key, "new": new_key}]
        assert result["ambiguous"] == []
        assert result["vanished_unmatched"] == []
        assert result["errors"] == []
        assert result["scanned_candidates"] == 1

        # Vectors: searchable under the new path, absent under the old, count kept.
        assert store.is_indexed(new_key) is True
        assert store.is_indexed(old_key) is False
        assert store.get_stats()["total_chunks"] == 2
        top = store.search(_fake_embedding(seed=1.0), n_results=1)
        assert top[0]["source_file"] == new_key

        # Sidecar: row moved, fingerprint preserved (a move does not change bytes).
        assert sidecar.has_file(new_key) is True
        assert sidecar.has_file(old_key) is False
        assert sidecar.get_fingerprint(new_key) == fp

    def test_rename_plus_folder_move_healed(self, env):
        """The same heal holds when the clip crosses folders and changes both
        its name and its extension: identity is byte content, not location."""
        heal, store, sidecar, root = env
        original = root / "shoot-a" / "IMG_0001.mp4"
        old_key, fp = _index_clip(
            store, sidecar, original, b"folder-crossing-bytes" * 400, folder="shoot-a"
        )

        moved = root / "archive" / "2024" / "sunset.mov"
        moved.parent.mkdir(parents=True)
        os.rename(original, moved)
        new_key = _key(moved)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["healed"] == [{"old": old_key, "new": new_key}]
        assert store.is_indexed(new_key) is True
        assert store.is_indexed(old_key) is False
        assert sidecar.has_file(new_key) is True
        assert sidecar.has_file(old_key) is False
        assert sidecar.get_fingerprint(new_key) == fp


class TestOfflineDrive:
    def test_offline_root_not_reported_and_no_action(self, env):
        """A clip whose covering root is unplugged must not be treated as gone.

        Two roots are passed: one whose directory was removed (the unplugged
        drive) and one that is present. The clip lives under the removed root, so
        heal skips it entirely: it appears in no result list, and its sidecar row
        and store chunks are left exactly as they were."""
        heal, store, sidecar, root = env
        tmp_path = root.parent

        offline_root = tmp_path / "drive_offline"
        online_root = tmp_path / "drive_online"
        online_root.mkdir()

        # Index a clip on the "drive" while it is plugged in, then unplug it by
        # removing the whole root directory.
        offline_clip = offline_root / "clip.mp4"
        old_key, _fp = _index_clip(store, sidecar, offline_clip, b"offline-bytes" * 300)
        shutil.rmtree(offline_root)
        assert not offline_root.exists()

        result = heal.heal_moves(
            store, sidecar, [str(offline_root), str(online_root)]
        )

        # Nothing at all is reported or acted on for the offline clip.
        assert result["healed"] == []
        assert result["ambiguous"] == []
        assert result["vanished_unmatched"] == []
        assert result["errors"] == []
        assert result["scanned_candidates"] == 0

        # Its index survives untouched, ready for when the drive returns.
        assert sidecar.has_file(old_key) is True
        assert store.is_indexed(old_key) is True

    def test_no_connected_roots_returns_empty_and_touches_nothing(self, env):
        """When every passed root is offline (absent), heal can tell nothing
        apart from an unplugged drive, so it returns an all-empty result and
        leaves the index alone."""
        heal, store, sidecar, root = env
        tmp_path = root.parent

        gone_root = tmp_path / "gone"
        clip = gone_root / "clip.mp4"
        old_key, _fp = _index_clip(store, sidecar, clip, b"bytes" * 1000)
        shutil.rmtree(gone_root)

        result = heal.heal_moves(store, sidecar, [str(gone_root)])

        assert result == {
            "healed": [],
            "ambiguous": [],
            "vanished_unmatched": [],
            "scanned_candidates": 0,
            "errors": [],
        }
        assert sidecar.has_file(old_key) is True
        assert store.is_indexed(old_key) is True


class TestAmbiguous:
    def test_two_identical_copies_are_ambiguous(self, env):
        """A vanished clip whose exact bytes reappear as two new files cannot be
        matched to one of them, so it is reported ambiguous and nothing is
        re-keyed."""
        heal, store, sidecar, root = env
        original = root / "clip.mp4"
        data = b"identical-content" * 500
        old_key, _fp = _index_clip(store, sidecar, original, data)

        # The clip is gone; two byte-identical copies now sit on disk.
        os.remove(original)
        copy1 = root / "copies" / "copy1.mp4"
        copy2 = root / "copies" / "copy2.mp4"
        _write(copy1, data)
        _write(copy2, data)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["healed"] == []
        assert result["ambiguous"] == [
            {"old": old_key, "candidates": sorted([_key(copy1), _key(copy2)])}
        ]
        assert result["scanned_candidates"] == 2

        # No action taken: the vector chunks and sidecar row still sit at the old
        # path, waiting for the tie to be broken (by a reindex, or by the user).
        assert store.is_indexed(old_key) is True
        assert sidecar.has_file(old_key) is True
        assert sidecar.has_file(_key(copy1)) is False
        assert sidecar.has_file(_key(copy2)) is False


class TestVanishedUnmatched:
    def test_vanished_without_fingerprint_goes_to_unmatched(self, env):
        """A gone clip that was indexed before it ever got a fingerprint cannot
        be matched by content, so it is surfaced in vanished_unmatched rather
        than healed."""
        heal, store, sidecar, root = env
        clip = root / "old_style.mp4"
        _write(clip, b"pre-fingerprint-bytes" * 100)
        key = _key(clip)
        # A row with NO fingerprint (the pre-fingerprint backfill state), then
        # the file disappears while its root stays connected.
        sidecar.upsert_file(key, folder="shoot", duration=1.0)
        assert sidecar.get_fingerprint(key) is None
        os.remove(clip)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["vanished_unmatched"] == [key]
        assert result["healed"] == []
        assert result["ambiguous"] == []
        assert result["scanned_candidates"] == 0


class TestUnrelatedFile:
    def test_unrelated_new_file_untouched_and_counted(self, env):
        """A brand-new file that matches no vanished clip is left completely
        alone but is still counted among the scanned candidates, proving heal
        scans candidates even when nothing vanished."""
        heal, store, sidecar, root = env
        newcomer = root / "fresh.mov"
        _write(newcomer, b"a-clip-nobody-indexed-yet" * 200)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["scanned_candidates"] == 1
        assert result["healed"] == []
        assert result["ambiguous"] == []
        assert result["vanished_unmatched"] == []
        assert result["errors"] == []

        # Untouched: no sidecar row was created and the store stayed empty.
        assert sidecar.has_file(_key(newcomer)) is False
        assert store.get_stats()["total_chunks"] == 0


class TestErrors:
    def test_store_collision_recorded_and_sidecar_untouched(self, env):
        """When the vector store refuses the rename (the new path already owns
        chunks), the failure is recorded and the sidecar is never touched: store
        is re-keyed first precisely so a store rejection leaves SQLite intact."""
        heal, store, sidecar, root = env
        original = root / "clip.mp4"
        data = b"colliding-bytes" * 500
        old_key, _fp = _index_clip(store, sidecar, original, data)

        # The clip moved to a new path that, unknown to the sidecar, already has
        # stray chunks in the vector store (a prior partial index). It is still a
        # heal candidate because it has no sidecar row.
        moved = root / "moved.mp4"
        os.rename(original, moved)
        new_key = _key(moved)
        store.add_chunk(
            store.make_chunk_id(new_key, 0.0),
            _fake_embedding(seed=9.0),
            {"source_file": new_key, "start_time": 0.0, "end_time": 1.0},
        )

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result["healed"] == []
        assert len(result["errors"]) == 1
        err = result["errors"][0]
        assert err["old"] == old_key
        assert err["new"] == new_key
        assert "already indexed" in err["error"]

        # Sidecar untouched: the old row stayed, no new row was created.
        assert sidecar.has_file(old_key) is True
        assert sidecar.has_file(new_key) is False
        # Store untouched too: the guard runs before any write, so the old
        # chunks and the pre-existing new chunk both survive.
        assert store.is_indexed(old_key) is True
        assert store.is_indexed(new_key) is True

    def test_sidecar_failure_rolls_back_the_store(self, env):
        """If the store rename succeeds but the sidecar rename then fails, the
        store move is rolled back so the two never disagree, and the failure is
        recorded. Driven with a sidecar wrapper whose rename_file raises while
        every read still hits the real tmp sqlite."""
        heal, store, sidecar, root = env
        original = root / "clip.mp4"
        old_key, _fp = _index_clip(store, sidecar, original, b"rollback-bytes" * 500)
        moved = root / "moved.mp4"
        os.rename(original, moved)
        new_key = _key(moved)

        class _SidecarRenameFails:
            """Delegates every call to the real sidecar module except
            rename_file, which raises to drive heal's rollback path."""

            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def rename_file(self, old_path, new_path):
                raise RuntimeError("sidecar boom")

        wrapper = _SidecarRenameFails(sidecar)
        result = heal.heal_moves(store, wrapper, [str(root)])

        assert result["healed"] == []
        assert len(result["errors"]) == 1
        err = result["errors"][0]
        assert err["old"] == old_key
        assert err["new"] == new_key
        assert "boom" in err["error"]

        # Store rolled back to the old path; the real sidecar row never moved.
        assert store.is_indexed(old_key) is True
        assert store.is_indexed(new_key) is False
        assert sidecar.has_file(old_key) is True
        assert sidecar.has_file(new_key) is False


class TestProgressCallback:
    def test_progress_cb_called_once_per_candidate(self, env):
        """progress_cb fires once per scanned candidate with the run's shape
        (stage="heal", done, total), matching the indexer's other passes."""
        heal, store, sidecar, root = env
        _write(root / "one.mp4", b"first-candidate" * 100)
        _write(root / "two.mp4", b"second-candidate" * 100)

        calls = []

        def progress_cb(*, stage, done, total):
            calls.append((stage, done, total))

        result = heal.heal_moves(store, sidecar, [str(root)], progress_cb=progress_cb)

        assert result["scanned_candidates"] == 2
        assert calls == [("heal", 1, 2), ("heal", 2, 2)]


class TestPresentFilesUntouched:
    def test_present_clip_is_not_misclassified(self, env):
        """A clip still on disk under a connected root is neither vanished nor a
        candidate: heal is a no-op for a library where nothing moved."""
        heal, store, sidecar, root = env
        clip = root / "present.mp4"
        key, fp = _index_clip(store, sidecar, clip, b"still-here" * 300)

        result = heal.heal_moves(store, sidecar, [str(root)])

        assert result == {
            "healed": [],
            "ambiguous": [],
            "vanished_unmatched": [],
            "scanned_candidates": 0,
            "errors": [],
        }
        assert sidecar.has_file(key) is True
        assert sidecar.get_fingerprint(key) == fp
        assert store.is_indexed(key) is True
