"""Tests for webui.relink: reconnecting renamed/moved clips to their records.

The engine's file probing is monkeypatched (no ffmpeg/ffprobe in tests): each
test declares what every on-disk candidate would fingerprint as, and the DB
row carries the fingerprint recorded at index time. Real tmp files stand in
for the on-disk side so existence checks behave exactly like production.
"""

from __future__ import annotations

import importlib
import os

import pytest


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A fresh sidecar on a tmp BROLL_DATA plus the relink module, and a
    footage root with helpers to seed both sides of a rename."""
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "broll_data"))
    from webui import relink, sidecar

    importlib.reload(sidecar)
    sidecar.init_db()
    root = tmp_path / "footage"
    root.mkdir()
    return relink, sidecar, root


def _seed_row(sidecar, path: str, *, folder: str, phash: str = "aaaa111122223333",
              duration: float = 12.0, captured_at: str = "2026-07-01T10:00:00") -> None:
    sidecar.upsert_file(
        path, folder=folder, duration=duration, captured_at=captured_at,
        width=1920, height=1080, phash=phash,
    )


def _touch(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _fake_probe(monkeypatch, relink, table: dict) -> None:
    """probe_metadata driven by a {path: fingerprint} table. A path not in the
    table raises, like a corrupt file would."""

    def probe(path):
        key = str(path)
        if key not in table:
            raise RuntimeError("unreadable")
        meta = {"duration": 12.0, "width": 1920, "height": 1080,
                "captured_at": "2026-07-01T10:00:00", "captured_approx": 0,
                "phash": "aaaa111122223333"}
        meta.update(table[key])
        return meta

    monkeypatch.setattr(relink, "probe_metadata", probe)


class _FakeStore:
    def __init__(self):
        self.renames: list[tuple[str, str]] = []

    def rename_file(self, old, new):
        self.renames.append((old, new))
        return 1


def _gone(path: str) -> bool:
    return not os.path.lexists(path)


class TestFolderRename:
    def test_renamed_folder_relinks_everything(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day4 final" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4")
        sidecar.add_favorite(old)
        sidecar.mark_ocr_done(old)
        pid = sidecar.create_person("Aiman", folder="day 4")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {}})
        store = _FakeStore()
        progress = []

        moved = relink.relink_moved_files(
            store, [root], file_gone=_gone,
            progress_cb=lambda d, t: progress.append((d, t)),
        )

        assert moved == 1
        assert not sidecar.has_file(old)
        row = sidecar.get_file(str(new))
        assert row["folder"] == "day4 final"
        assert sidecar.is_ocr_done(str(new))
        assert [f["file"] for f in sidecar.list_favorites()] == [str(new)]
        assert store.renames == [(old, str(new))]
        # The person scoped to the old label follows the clips.
        assert sidecar.get_person(pid)["folder"] == "day4 final"
        assert progress and progress[-1] == (1, 1)
        assert (sidecar.data_dir() / "relink.log").exists()

    def test_content_mismatch_never_relinks(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day4 final" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="aaaa111122223333")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": "ffff000011112222"}})

        moved = relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(old)

    def test_two_identical_candidates_are_ambiguous(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        cand_a = root / "day4 final" / "C0001.MP4"
        cand_b = root / "backup" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(cand_a)
        _touch(cand_b)
        _fake_probe(monkeypatch, relink, {str(cand_a): {}, str(cand_b): {}})
        store = _FakeStore()

        moved = relink.relink_moved_files(store, [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(old)
        assert store.renames == []

    def test_one_candidate_claimed_by_two_missing_is_ambiguous(self, env, monkeypatch):
        """Fixed-length recordings (dashcam-style) can fingerprint alike:
        two missing clips matching the same lone candidate must not guess."""
        relink, sidecar, root = env
        old_a = str(root / "cam" / "C0001.MP4")
        old_b = str(root / "cam2" / "C0001.MP4")
        cand = root / "moved" / "C0001.MP4"
        _seed_row(sidecar, old_a, folder="cam")
        _seed_row(sidecar, old_b, folder="cam2")
        _touch(cand)
        _fake_probe(monkeypatch, relink, {str(cand): {}})

        moved = relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone)

        assert moved == 0

    def test_empty_phash_falls_back_to_capture_date(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0002.MP4")
        new = root / "renamed" / "C0002.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": ""}})

        assert relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone) == 1

    def test_empty_phash_with_different_date_never_matches(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0002.MP4")
        new = root / "renamed" / "C0002.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink,
                    {str(new): {"phash": "", "captured_at": "2020-01-01T00:00:00"}})

        assert relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone) == 0

    def test_unreadable_candidate_is_skipped_not_fatal(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0003.MP4")
        bad = root / "renamed" / "C0003.MP4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(bad)
        _fake_probe(monkeypatch, relink, {})  # every probe raises

        assert relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone) == 0
        assert sidecar.has_file(old)

    def test_candidate_in_another_root_relinks_with_that_roots_label(self, env, monkeypatch):
        relink, sidecar, root = env
        second = root.parent / "second_drive"
        old = str(root / "day 4" / "C0004.MP4")
        new = second / "imported" / "C0004.MP4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {}})

        moved = relink.relink_moved_files(
            _FakeStore(), [root, second], file_gone=_gone
        )

        assert moved == 1
        assert sidecar.get_file(str(new))["folder"] == "imported"


class TestSingleFileRename:
    def test_renamed_in_place_relinks_on_strict_match(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day 4" / "sunset take 3.mp4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {}})

        assert relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone) == 1
        assert sidecar.has_file(str(new))

    def test_renamed_in_place_needs_a_real_phash(self, env, monkeypatch):
        """Without the name anchoring the match, the capture-date fallback
        could pair two takes shot in the same second -- so it is not allowed."""
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day 4" / "sunset take 3.mp4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": ""}})

        assert relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone) == 0


class TestCaseOnlyRename:
    def test_case_rename_relinks_without_probing(self, env, monkeypatch):
        relink, sidecar, root = env
        on_disk = root / "Day 4" / "C0001.MP4"
        _touch(on_disk)
        recased = str(root / "day 4" / "C0001.MP4")
        if not os.path.exists(recased):
            pytest.skip("filesystem is case-sensitive; case renames look like moves")
        _seed_row(sidecar, recased, folder="day 4")

        def no_probe(path):  # pragma: no cover - must never be called
            raise AssertionError("case pass must not probe")

        monkeypatch.setattr(relink, "probe_metadata", no_probe)
        store = _FakeStore()

        # The old spelling still resolves on a case-insensitive volume, so
        # file_gone must see it as present; the engine catches it by spotting
        # the unindexed on-disk spelling pointing at the same file.
        moved = relink.relink_moved_files(store, [root], file_gone=_gone)

        assert moved == 1
        assert sidecar.has_file(str(on_disk))
        assert not sidecar.has_file(recased)
        assert store.renames == [(recased, str(on_disk))]


class TestOfflineRootsUntouched:
    def test_clip_outside_given_roots_never_relinks(self, env, monkeypatch):
        """A clip on an unplugged/unreadable drive looks exactly like a
        missing file; relinking it onto a same-content copy under a
        connected root would strand the real file's records when its drive
        returns. Only clips under the roots the caller passed may move."""
        relink, sidecar, root = env
        offline = str(root.parent / "unplugged_drive" / "day 4" / "C0001.MP4")
        copy = root / "backup" / "C0001.MP4"
        _seed_row(sidecar, offline, folder="day 4")
        _touch(copy)
        _fake_probe(monkeypatch, relink, {str(copy): {}})
        store = _FakeStore()

        moved = relink.relink_moved_files(store, [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(offline)
        assert store.renames == []


class TestFolderLabelPoisoning:
    def test_scattered_labels_never_remap_persons(self, env, monkeypatch):
        """Clips from one folder relinking into two different folders makes
        the label mapping ambiguous; a later consistent pair must not sneak
        it back in, whatever order the clips are processed."""
        relink, sidecar, root = env
        pid = sidecar.create_person("Aiman", folder="day 4")
        plan = [
            ("C0001.MP4", "day4 final", "aaaa000000000001"),
            ("C0002.MP4", "other", "aaaa000000000002"),
            ("C0003.MP4", "day4 final", "aaaa000000000003"),
        ]
        probes = {}
        for name, dest, phash in plan:
            old = str(root / "day 4" / name)
            new = root / dest / name
            _seed_row(sidecar, old, folder="day 4", phash=phash)
            _touch(new)
            probes[str(new)] = {"phash": phash}
        _fake_probe(monkeypatch, relink, probes)

        moved = relink.relink_moved_files(_FakeStore(), [root], file_gone=_gone)

        assert moved == 3
        assert sidecar.get_person(pid)["folder"] == "day 4"
