"""Tests for webui.reconcile: locations versus disk under the asset model.

Real files under tmp_path (at or above the 65536-byte fingerprint floor,
each with distinct content) and the real sidecar with BROLL_DATA pointed at
a tmp dir, so every path goes through the same stat/fingerprint/SQL the
app runs. The only monkeypatching is of fingerprint.compute_fingerprint,
to count calls or to simulate a file changing under the hash.
"""

from __future__ import annotations

import importlib
import os
import shutil
from pathlib import Path

import pytest

from webui import fingerprint

BIG = 70_000  # above sidecar.MIN_FINGERPRINT_SIZE (65536)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Fresh sidecar on a tmp BROLL_DATA, the reconcile module, and a
    connected footage root (resolved, so paths match what the indexer
    stores)."""
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "broll_data"))
    from webui import reconcile, sidecar

    importlib.reload(sidecar)
    sidecar.init_db()
    root = (tmp_path / "footage").resolve()
    root.mkdir()
    return reconcile, sidecar, root


def _write(path: Path, seed: int, size: int = BIG) -> str:
    """Create *path* with *size* bytes of content unique to *seed*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    block = seed.to_bytes(4, "little") + b"brolly"
    data = (block * (size // len(block) + 1))[:size]
    path.write_bytes(data)
    return str(path)


def _readable(root: Path) -> bool:
    try:
        os.listdir(root)
        return True
    except OSError:
        return False


def _gone(path: str) -> bool:
    return not os.path.lexists(path)


def _run(reconcile, roots, *, discover=True, **kw):
    return reconcile.reconcile(
        roots, discover=discover, root_readable=_readable, file_gone=_gone, **kw
    )


class _FakeStore:
    """Records the chunk operations reconcile asks for. *indexed* lists the
    asset ids that already own chunks, so rekey_asset onto one of them
    raises ValueError exactly as SentryStore does."""

    def __init__(self, indexed=()):
        self.indexed = set(indexed)
        self.removed: list[str] = []
        self.rekeyed: list[tuple[str, str]] = []

    def remove_asset(self, asset_id):
        self.removed.append(asset_id)
        return 1

    def rekey_asset(self, old_id, new_id):
        if new_id in self.indexed:
            raise ValueError(f"{new_id} is already indexed")
        self.rekeyed.append((old_id, new_id))
        return 1


def _locations(sidecar, asset_id):
    return [loc["path"] for loc in sidecar.locations_for(asset_id)]


class TestMoves:
    def test_plain_move_keeps_asset_and_selections(self, env):
        reconcile, sidecar, root = env
        old = _write(root / "day1" / "C0001.mp4", 1)
        asset = sidecar.ensure_asset(old, root=root)
        sidecar.add_favorite(old)
        new = root / "day2" / "C0001.mp4"
        new.parent.mkdir()
        shutil.move(old, new)

        result = _run(reconcile, [root])

        assert result["marked_missing"] == [old]
        assert result["rediscovered"] == [{"asset_id": asset, "old": old, "new": str(new)}]
        assert result["new_assets"] == [] and result["attached_copies"] == []
        assert _locations(sidecar, asset) == [str(new)]
        assert sidecar.get_file(str(new))["folder"] == "day2"
        assert [f["file"] for f in sidecar.list_favorites()] == [str(new)]

    def test_rename_and_move_together(self, env):
        reconcile, sidecar, root = env
        old = _write(root / "day1" / "C0001.mp4", 2)
        asset = sidecar.ensure_asset(old, root=root)
        new = root / "final" / "sunset take 3.MOV"
        new.parent.mkdir()
        shutil.move(old, new)

        result = _run(reconcile, [root])

        assert result["rediscovered"] == [{"asset_id": asset, "old": old, "new": str(new)}]
        assert _locations(sidecar, asset) == [str(new)]
        assert sidecar.locations_for(asset)[0]["missing_since"] is None

    def test_missing_without_a_match_is_flagged_not_deleted(self, env):
        reconcile, sidecar, root = env
        old = _write(root / "C0001.mp4", 3)
        asset = sidecar.ensure_asset(old, root=root)
        os.remove(old)

        first = _run(reconcile, [root])
        second = _run(reconcile, [root])

        assert first["marked_missing"] == [old] == second["marked_missing"]
        loc = sidecar.locations_for(asset)[0]
        assert loc["path"] == old and loc["missing_since"] is not None
        assert sidecar.get_asset(asset) is not None

    def test_present_unchanged_clears_missing_flag(self, env):
        reconcile, sidecar, root = env
        path = _write(root / "C0001.mp4", 4)
        asset = sidecar.ensure_asset(path, root=root)
        sidecar.mark_missing([path], at="2026-01-01T00:00:00+00:00")

        result = _run(reconcile, [root], discover=False)

        assert result["marked_missing"] == []
        assert sidecar.locations_for(asset)[0]["missing_since"] is None

    def test_discover_false_never_walks(self, env):
        reconcile, sidecar, root = env
        new = _write(root / "C0009.mp4", 5)

        result = _run(reconcile, [root], discover=False)

        assert result["scanned"] == 0 and result["new_assets"] == []
        assert not sidecar.has_file(new)


class TestOfflineRule:
    def test_offline_root_untouched_and_copy_is_not_a_move(self, env, tmp_path):
        """A root whose directory is gone (drive unplugged) is offline: its
        location is neither flagged nor detached, and the same bytes found
        under a connected root are a copy, not proof it moved."""
        reconcile, sidecar, root = env
        drive = (tmp_path / "drive").resolve()
        offline = _write(drive / "shoot" / "C0001.mp4", 6)
        asset = sidecar.ensure_asset(offline, root=drive)
        copy = root / "backup" / "C0001.mp4"
        copy.parent.mkdir()
        shutil.copy2(offline, copy)
        shutil.rmtree(drive)

        result = _run(reconcile, [root, drive])

        assert result["marked_missing"] == [] and result["rediscovered"] == []
        assert result["attached_copies"] == [{"asset_id": asset, "path": str(copy)}]
        assert _locations(sidecar, asset) == sorted([str(copy), offline])
        assert all(loc["missing_since"] is None for loc in sidecar.locations_for(asset))

    def test_unreadable_root_untouched(self, env, tmp_path):
        """The directory exists but cannot be listed (half-mounted drive,
        no Full Disk Access): a gone file under it proves nothing."""
        reconcile, sidecar, root = env
        drive = (tmp_path / "drive").resolve()
        path = _write(drive / "C0001.mp4", 7)
        asset = sidecar.ensure_asset(path, root=drive)
        os.remove(path)

        result = reconcile.reconcile(
            [root, drive], discover=True,
            root_readable=lambda r: r != drive, file_gone=_gone,
        )

        assert result["marked_missing"] == []
        assert sidecar.locations_for(asset)[0]["missing_since"] is None

    def test_missing_under_offline_root_is_kept_when_copy_appears(self, env, tmp_path):
        """A location flagged missing while its drive was connected, whose
        drive has since gone offline, is never detached: the drive coming
        back may prove the file is still there."""
        reconcile, sidecar, root = env
        drive = (tmp_path / "drive").resolve()
        old = _write(drive / "C0001.mp4", 8)
        asset = sidecar.ensure_asset(old, root=drive)
        sidecar.mark_missing([old], at="2026-01-01T00:00:00+00:00")
        new = root / "C0001.mp4"
        shutil.copy2(old, new)
        shutil.rmtree(drive)

        result = _run(reconcile, [root, drive])

        assert result["rediscovered"] == []
        assert result["attached_copies"] == [{"asset_id": asset, "path": str(new)}]
        assert _locations(sidecar, asset) == sorted([old, str(new)])

    def test_nothing_connected_does_nothing(self, env, tmp_path):
        reconcile, sidecar, root = env
        result = _run(reconcile, [tmp_path / "nope"])
        assert result["scanned"] == 0 and result["errors"] == []


class TestCopies:
    def test_identical_copy_attached_as_second_location(self, env):
        reconcile, sidecar, root = env
        a = _write(root / "a" / "C0001.mp4", 9)
        asset = sidecar.ensure_asset(a, root=root)
        b = root / "b" / "C0001.mp4"
        b.parent.mkdir()
        shutil.copy2(a, b)

        result = _run(reconcile, [root])

        assert result["attached_copies"] == [{"asset_id": asset, "path": str(b)}]
        assert result["rediscovered"] == [] and result["new_assets"] == []
        assert _locations(sidecar, asset) == [a, str(b)]
        assert sidecar.get_file(str(b))["folder"] == "b"
        assert sidecar.locations_for(asset)[0]["missing_since"] is None

    def test_copy_then_original_deleted_leaves_one_location(self, env):
        reconcile, sidecar, root = env
        a = _write(root / "a" / "C0001.mp4", 10)
        asset = sidecar.ensure_asset(a, root=root)
        sidecar.add_favorite(a)
        b = root / "b" / "C0001.mp4"
        b.parent.mkdir()
        shutil.copy2(a, b)
        os.remove(a)

        result = _run(reconcile, [root])

        assert result["rediscovered"] == [{"asset_id": asset, "old": a, "new": str(b)}]
        assert _locations(sidecar, asset) == [str(b)]
        assert sidecar.is_favorite(str(b))
        assert sidecar.get_asset(asset) is not None

    def test_two_new_identical_files_collapse_into_one_asset(self, env):
        reconcile, sidecar, root = env
        a = _write(root / "a.mp4", 11)
        b = root / "b.mp4"
        shutil.copy2(a, b)

        result = _run(reconcile, [root])

        assert result["new_assets"] == [a]
        assert len(result["attached_copies"]) == 1
        assert sidecar.asset_for_path(a) == sidecar.asset_for_path(str(b))


class TestChangedBytes:
    def test_replaced_in_place_carries_favorite_and_drops_old_asset(self, env):
        reconcile, sidecar, root = env
        path = _write(root / "C0001.mp4", 12)
        old_asset = sidecar.ensure_asset(path, root=root)
        sidecar.add_favorite(path)
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, path)
        _write(Path(path), 13)  # different bytes, same size
        os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        store = _FakeStore()

        result = _run(reconcile, [root], store=store)

        new_asset = sidecar.asset_for_path(path)
        assert new_asset is not None and new_asset != old_asset
        assert result["replaced"] == [{"path": path, "old": old_asset, "new": new_asset}]
        assert sidecar.get_asset(old_asset) is None
        assert store.removed == [old_asset]
        assert sidecar.is_favorite(path)
        assert [m["asset_id"] for m in sidecar.get_collection_members(cid)] == [new_asset]
        assert result["new_assets"] == [] and result["marked_missing"] == []

    def test_touched_but_same_bytes_only_refreshes_stat(self, env):
        reconcile, sidecar, root = env
        path = _write(root / "C0001.mp4", 14)
        asset = sidecar.ensure_asset(path, root=root)
        os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

        result = _run(reconcile, [root], store=_FakeStore())

        assert result["replaced"] == []
        assert sidecar.asset_for_path(path) == asset
        assert sidecar.locations_for(asset)[0]["mtime_ns"] == 1_700_000_000_000_000_000


class TestRegistrationGuards:
    def test_growing_file_is_skipped_this_pass(self, env, monkeypatch):
        """D7: bytes appended while the hash runs mean the file is still
        being written; no row until a pass sees it stable."""
        reconcile, sidecar, root = env
        path = _write(root / "export.mp4", 15)
        real = fingerprint.compute_fingerprint

        def growing(p):
            fp = real(p)
            with open(p, "ab") as fh:
                fh.write(b"more")
            return fp

        monkeypatch.setattr(fingerprint, "compute_fingerprint", growing)
        result = _run(reconcile, [root])
        assert result["scanned"] == 1
        assert result["new_assets"] == [] and result["errors"] == []
        assert not sidecar.has_file(path)

        monkeypatch.setattr(fingerprint, "compute_fingerprint", real)
        assert _run(reconcile, [root])["new_assets"] == [path]

    def test_tiny_file_is_never_registered(self, env, monkeypatch):
        reconcile, sidecar, root = env
        path = _write(root / "stub.mp4", 16, size=4096)
        calls = []
        real = fingerprint.compute_fingerprint
        monkeypatch.setattr(
            fingerprint, "compute_fingerprint", lambda p: calls.append(p) or real(p)
        )

        result = _run(reconcile, [root])

        assert result["new_assets"] == [] and calls == []
        assert not sidecar.has_file(path)

    def test_symlink_escaping_root_is_skipped(self, env, tmp_path):
        """D25: a link inside the footage folder must not pull a file from
        outside the tracked tree into the library."""
        reconcile, sidecar, root = env
        outside = _write(tmp_path / "elsewhere" / "secret.mp4", 17)
        link = root / "link.mp4"
        os.symlink(outside, link)

        result = _run(reconcile, [root])

        assert result["new_assets"] == [] and result["scanned"] == 0
        assert not sidecar.has_file(str(link)) and not sidecar.has_file(outside)

    def test_symlink_inside_root_resolves_to_its_target(self, env):
        reconcile, sidecar, root = env
        target = _write(root / "real" / "C0001.mp4", 18)
        os.symlink(target, root / "alias.mp4")

        result = _run(reconcile, [root])

        assert result["new_assets"] == [target]
        assert not sidecar.has_file(str(root / "alias.mp4"))

    def test_dotfiles_and_other_extensions_ignored(self, env):
        reconcile, sidecar, root = env
        _write(root / "._C0001.mp4", 19)
        _write(root / "notes.txt", 20)
        assert _run(reconcile, [root])["scanned"] == 0

    def test_is_supported_override(self, env):
        reconcile, sidecar, root = env
        path = _write(root / "clip.bin", 21)
        result = _run(reconcile, [root], is_supported=lambda n: n.endswith(".bin"))
        assert result["new_assets"] == [path]


class TestCaseRename:
    def test_case_only_rename_updates_row_in_place(self, env):
        reconcile, sidecar, root = env
        old = _write(root / "Day 4" / "C0001.mp4", 22)
        asset = sidecar.ensure_asset(old, root=root)
        os.rename(old, root / "Day 4" / "c0001.mp4")
        if not os.path.exists(old):
            pytest.skip("filesystem is case-sensitive; case renames are plain moves")
        # The spelling the walk will see (the directory keeps its own case).
        new = next((root / "Day 4").iterdir())
        assert str(new) != old and str(new).casefold() == old.casefold()

        result = _run(reconcile, [root])

        assert result["rediscovered"] == [{"asset_id": asset, "old": old, "new": str(new)}]
        assert result["new_assets"] == [] and result["attached_copies"] == []
        assert _locations(sidecar, asset) == [str(new)]
        assert sidecar.get_file(str(new))["folder"] == "Day 4"
        assert sidecar.locations_for(asset)[0]["missing_since"] is None


class TestNullFingerprintBackfill:
    def test_present_null_fp_location_gets_fingerprinted(self, env):
        reconcile, sidecar, root = env
        path = str(root / "later.mp4")
        sidecar.upsert_file(path, root=root)  # registered while absent
        asset = sidecar.asset_for_path(path)
        assert sidecar.get_fingerprint(path) is None
        _write(Path(path), 23)

        result = _run(reconcile, [root], discover=False)

        assert result["merged"] == [] and result["errors"] == []
        assert sidecar.asset_for_path(path) == asset
        assert sidecar.get_fingerprint(path) == fingerprint.compute_fingerprint(path)
        loc = sidecar.locations_for(asset)[0]
        assert loc["size"] == BIG and loc["missing_since"] is None

    def test_backfill_merges_into_owner_and_rekeys_chunks(self, env):
        reconcile, sidecar, root = env
        a = _write(root / "a.mp4", 24)
        owner = sidecar.ensure_asset(a, root=root)
        b = str(root / "b.mp4")
        sidecar.upsert_file(b, root=root)  # legacy-style row, NULL fp
        legacy = sidecar.asset_for_path(b)
        sidecar.add_favorite(b)
        shutil.copy2(a, b)
        store = _FakeStore()

        result = _run(reconcile, [root], discover=False, store=store)

        assert result["merged"] == [{"path": b, "src": legacy, "dst": owner}]
        assert sidecar.asset_for_path(b) == owner
        assert sidecar.get_asset(legacy) is None
        assert _locations(sidecar, owner) == [a, b]
        assert sidecar.is_favorite(a)
        assert store.rekeyed == [(legacy, owner)] and store.removed == []

    def test_backfill_merge_removes_chunks_when_owner_already_indexed(self, env):
        reconcile, sidecar, root = env
        a = _write(root / "a.mp4", 25)
        owner = sidecar.ensure_asset(a, root=root)
        b = str(root / "b.mp4")
        sidecar.upsert_file(b, root=root)
        legacy = sidecar.asset_for_path(b)
        shutil.copy2(a, b)
        store = _FakeStore(indexed=[owner])

        result = _run(reconcile, [root], discover=False, store=store)

        assert result["merged"] == [{"path": b, "src": legacy, "dst": owner}]
        assert store.rekeyed == [] and store.removed == [legacy]

    def test_tiny_null_fp_location_stays_null(self, env):
        reconcile, sidecar, root = env
        path = str(root / "stub.mp4")
        sidecar.upsert_file(path, root=root)
        _write(Path(path), 26, size=1000)

        _run(reconcile, [root], discover=False)

        assert sidecar.get_fingerprint(path) is None
        assert sidecar.locations_for(sidecar.asset_for_path(path))[0]["size"] == 1000


class TestTargetedMode:
    def test_only_size_matching_candidates_are_fingerprinted(self, env, monkeypatch):
        reconcile, sidecar, root = env
        old = _write(root / "shoot" / "C0001.mp4", 27)
        asset = sidecar.ensure_asset(old, root=root)
        moved = root / "moved" / "C0001.mp4"
        moved.parent.mkdir()
        shutil.move(old, moved)
        unrelated = _write(root / "new.mp4", 28, size=BIG + 100)
        calls = []
        real = fingerprint.compute_fingerprint
        monkeypatch.setattr(
            fingerprint, "compute_fingerprint", lambda p: calls.append(p) or real(p)
        )

        result = _run(reconcile, [root], discover="targeted")

        assert calls == [str(moved)]
        assert result["rediscovered"] == [{"asset_id": asset, "old": old, "new": str(moved)}]
        assert result["new_assets"] == [] and result["scanned"] == 2
        assert not sidecar.has_file(unrelated)

        full = _run(reconcile, [root], discover=True)
        assert full["new_assets"] == [unrelated]

    def test_nothing_missing_means_no_hashing(self, env, monkeypatch):
        reconcile, sidecar, root = env
        _write(root / "new.mp4", 29)
        calls = []
        monkeypatch.setattr(fingerprint, "compute_fingerprint", lambda p: calls.append(p))

        result = _run(reconcile, [root], discover="targeted")

        assert calls == [] and result["scanned"] == 1 and result["new_assets"] == []


class TestResilience:
    def test_progress_cb_called_once_per_candidate(self, env):
        reconcile, sidecar, root = env
        for i in range(3):
            _write(root / f"C000{i}.mp4", 30 + i)
        calls = []

        _run(reconcile, [root], progress_cb=lambda **kw: calls.append(kw))

        assert calls == [
            {"stage": "reconcile", "done": 1, "total": 3},
            {"stage": "reconcile", "done": 2, "total": 3},
            {"stage": "reconcile", "done": 3, "total": 3},
        ]

    def test_one_bad_file_does_not_abort(self, env, monkeypatch):
        reconcile, sidecar, root = env
        good = _write(root / "a.mp4", 33)
        bad = _write(root / "b.mp4", 34)
        other = _write(root / "c.mp4", 35)
        real = fingerprint.compute_fingerprint

        def flaky(p):
            if str(p) == bad:
                raise RuntimeError("boom")
            return real(p)

        monkeypatch.setattr(fingerprint, "compute_fingerprint", flaky)
        result = _run(reconcile, [root])

        assert result["new_assets"] == [good, other]
        assert result["errors"] == [{"path": bad, "error": "boom"}]
        assert not sidecar.has_file(bad)

    def test_bad_store_is_recorded_not_raised(self, env):
        reconcile, sidecar, root = env
        path = _write(root / "C0001.mp4", 36)
        old_asset = sidecar.ensure_asset(path, root=root)
        _write(Path(path), 37)
        os.utime(path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))

        class Broken:
            def remove_asset(self, asset_id):
                raise RuntimeError("chroma down")

        result = _run(reconcile, [root], store=Broken())

        assert len(result["replaced"]) == 1
        assert result["errors"] == [{"path": path, "error": "store.remove_asset: chroma down"}]
        assert sidecar.get_asset(old_asset) is None

    def test_result_shape(self, env):
        reconcile, sidecar, root = env
        result = _run(reconcile, [root])
        assert set(result) == {
            "marked_missing", "rediscovered", "attached_copies", "new_assets",
            "replaced", "merged", "detached_changed", "scanned", "errors",
        }
        assert result["detached_changed"] == []
