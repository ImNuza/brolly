"""Tests for webui.relink: the metadata fallback for legacy (unfingerprinted)
clips whose file moved.

The engine's file probing is monkeypatched (no ffmpeg/ffprobe in tests): each
test declares what every on-disk candidate would probe as, and the DB row
carries the metadata recorded at index time. Real tmp files stand in for the
on-disk side so existence checks behave exactly like production. Every seeded
row is registered while its file is absent, which is how a NULL-fingerprint
asset arises; content-proven moves are reconcile's job (test_reconcile.py).
"""

from __future__ import annotations

import importlib
import os
import stat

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


def _gone(path: str) -> bool:
    return not os.path.lexists(path)


class TestFolderRename:
    def test_renamed_folder_relinks_everything(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day4 final" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4")
        asset_id = sidecar.asset_for_path(old)
        sidecar.add_favorite(old)
        sidecar.mark_ocr_done(old)
        sidecar.mark_missing([old], at="2026-01-01T00:00:00+00:00")
        pid = sidecar.create_person("Aiman", folder="day 4")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {}})
        progress = []

        moved = relink.relink_moved_files(
            None, [root], file_gone=_gone,
            progress_cb=lambda d, t: progress.append((d, t)),
        )

        assert moved == 1
        assert not sidecar.has_file(old)
        row = sidecar.get_file(str(new))
        assert row["folder"] == "day4 final"
        assert sidecar.is_ocr_done(str(new))
        assert [f["file"] for f in sidecar.list_favorites()] == [str(new)]
        # The asset itself is untouched: only its location's path changed.
        assert row["asset_id"] == asset_id
        assert row["fingerprint"] is None
        assert sidecar.locations_for(asset_id)[0]["missing_since"] is None
        # The person scoped to the old label follows the clips.
        assert sidecar.get_person(pid)["folder"] == "day4 final"
        assert progress and progress[-1] == (1, 1)
        log = sidecar.data_dir() / "relink.log"
        assert log.exists()
        assert stat.S_IMODE(log.stat().st_mode) == 0o600

    def test_content_mismatch_never_relinks(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day4 final" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="aaaa111122223333")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": "ffff000011112222"}})

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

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

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(old)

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

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

        assert moved == 0

    def test_empty_phash_falls_back_to_capture_date(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0002.MP4")
        new = root / "renamed" / "C0002.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": ""}})

        assert relink.relink_moved_files(None, [root], file_gone=_gone) == 1

    def test_empty_phash_with_different_date_never_matches(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0002.MP4")
        new = root / "renamed" / "C0002.MP4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink,
                    {str(new): {"phash": "", "captured_at": "2020-01-01T00:00:00"}})

        assert relink.relink_moved_files(None, [root], file_gone=_gone) == 0

    def test_unreadable_candidate_is_skipped_not_fatal(self, env, monkeypatch):
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0003.MP4")
        bad = root / "renamed" / "C0003.MP4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(bad)
        _fake_probe(monkeypatch, relink, {})  # every probe raises

        assert relink.relink_moved_files(None, [root], file_gone=_gone) == 0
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
            None, [root, second], file_gone=_gone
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

        assert relink.relink_moved_files(None, [root], file_gone=_gone) == 1
        assert sidecar.has_file(str(new))

    def test_renamed_in_place_needs_a_real_phash(self, env, monkeypatch):
        """Without the name anchoring the match, the capture-date fallback
        could pair two takes shot in the same second, so it is not allowed."""
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day 4" / "sunset take 3.mp4"
        _seed_row(sidecar, old, folder="day 4", phash="")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {"phash": ""}})

        assert relink.relink_moved_files(None, [root], file_gone=_gone) == 0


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

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(offline)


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

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

        assert moved == 3
        assert sidecar.get_person(pid)["folder"] == "day 4"


class TestFingerprintedRowsAreNotRelinksBusiness:
    def test_fingerprinted_missing_clip_is_left_to_reconcile(self, env, monkeypatch):
        """A clip whose asset carries a content fingerprint can have its move
        proven exactly by reconcile; a metadata guess must never pre-empt
        that, even when a same-named candidate probes identically."""
        relink, sidecar, root = env
        old = root / "day 4" / "C0001.MP4"
        old.parent.mkdir()
        old.write_bytes(b"x" * 70_000)  # above the fingerprint floor
        sidecar.upsert_file(str(old), folder="day 4", duration=12.0,
                            captured_at="2026-07-01T10:00:00", width=1920,
                            height=1080, phash="aaaa111122223333")
        assert sidecar.get_fingerprint(str(old)) is not None
        new = root / "day4 final" / "C0001.MP4"
        _touch(new)
        os.remove(old)
        _fake_probe(monkeypatch, relink, {str(new): {}})

        moved = relink.relink_moved_files(None, [root], file_gone=_gone)

        assert moved == 0
        assert sidecar.has_file(str(old)) and not sidecar.has_file(str(new))

    def test_relink_never_touches_a_store(self, env, monkeypatch):
        """The store argument survives for call-site compatibility only."""
        relink, sidecar, root = env
        old = str(root / "day 4" / "C0001.MP4")
        new = root / "day4 final" / "C0001.MP4"
        _seed_row(sidecar, old, folder="day 4")
        _touch(new)
        _fake_probe(monkeypatch, relink, {str(new): {}})

        class Exploding:
            def __getattr__(self, name):
                raise AssertionError(f"store.{name} must not be called")

        assert relink.relink_moved_files(Exploding(), [root], file_gone=_gone) == 1


class TestCandidateHygiene:
    def test_symlink_escaping_roots_is_not_a_candidate(self, env, tmp_path):
        relink, sidecar, root = env
        outside = tmp_path / "elsewhere" / "C0001.MP4"
        _touch(outside)
        os.symlink(outside, root / "C0001.MP4")

        assert relink.find_unindexed_files([root]) == []
