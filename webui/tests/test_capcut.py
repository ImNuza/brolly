"""Tests for the CapCut bin sync engine (webui/capcut.py).

These focus on the destructive exact-match path: the diff planner, timeline
protection, NFC identity, and the reversible apply. Every test builds a
throwaway draft folder on disk (the two panel JSON files, and a draft_info.json
timeline where relevant) and drives the engine against it, so nothing here
needs a real CapCut install. ffprobe is never invoked — apply_sync takes a fake
probe so adds don't shell out.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from webui import capcut


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point Brolly's data dir (where sync backups live) at a tmp dir."""
    d = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(d))
    return d


@pytest.fixture
def footage_root(tmp_path):
    root = tmp_path / "footage"
    root.mkdir()
    return root


def _fake_probe(_clip: Path) -> dict:
    return {"duration": 5_000_000, "width": 1920, "height": 1080}


def _panel_item(path: str, *, id: str, metetype: str = "video") -> dict:
    return {"id": id, "file_Path": path, "metetype": metetype, "type": 0}


def _write_draft(
    draft_dir: Path,
    panel: list[dict],
    *,
    store_ids: list[str] | None = None,
    timeline_paths: list[str] | None = None,
) -> None:
    """Write a minimal but real draft folder: the media panel, its membership
    mirror, and (optionally) a timeline that references timeline_paths."""
    draft_dir.mkdir(parents=True, exist_ok=True)
    meta = {"draft_materials": [{"type": 0, "value": panel}]}
    (draft_dir / "draft_meta_info.json").write_text(json.dumps(meta))

    store_ids = store_ids if store_ids is not None else [p["id"] for p in panel]
    store = {
        "draft_virtual_store": [
            {"type": 1, "value": [{"child_id": i, "parent_id": ""} for i in store_ids]}
        ]
    }
    (draft_dir / "draft_virtual_store.json").write_text(json.dumps(store))

    if timeline_paths is not None:
        materials = {"videos": [{"id": f"m{n}", "path": p} for n, p in enumerate(timeline_paths)]}
        tracks = [
            {"type": "video", "segments": [{"material_id": f"m{n}"} for n in range(len(timeline_paths))]}
        ]
        (draft_dir / "draft_info.json").write_text(
            json.dumps({"materials": materials, "tracks": tracks})
        )


class TestTimelineReferencedPaths:
    def test_missing_draft_info_is_empty(self, tmp_path):
        # A brand-new project has no timeline yet — protect nothing.
        (tmp_path / "draft_meta_info.json").write_text("{}")
        assert capcut.timeline_referenced_paths(tmp_path) == set()

    def test_collects_only_segment_referenced_materials(self, tmp_path, footage_root):
        used = str(footage_root / "used.mp4")
        unused = str(footage_root / "unused.mp4")
        materials = {"videos": [{"id": "a", "path": used}, {"id": "b", "path": unused}]}
        # Only material "a" is placed on a track; "b" sits unused in the pool.
        tracks = [{"type": "video", "segments": [{"material_id": "a"}]}]
        (tmp_path / "draft_info.json").write_text(json.dumps({"materials": materials, "tracks": tracks}))
        assert capcut.timeline_referenced_paths(tmp_path) == {used}

    def test_corrupt_draft_info_raises(self, tmp_path):
        # A timeline that exists but won't parse must NOT silently drop
        # protection — refuse rather than risk removing an in-edit clip.
        (tmp_path / "draft_info.json").write_text("{ not json")
        with pytest.raises(capcut.CapCutError):
            capcut.timeline_referenced_paths(tmp_path)


class TestPlanSync:
    def test_add_only(self, tmp_path, footage_root):
        keep = str(footage_root / "keep.mp4")
        _write_draft(tmp_path, [_panel_item(keep, id="1")])
        add = str(footage_root / "new.mp4")
        plan = capcut.plan_sync(
            tmp_path, [keep, add], footage_root=footage_root, brolly_added=set()
        )
        assert plan["to_add"] == [add]
        assert plan["to_remove"] == []

    def test_remove_classifies_origin(self, tmp_path, footage_root):
        by_brolly = str(footage_root / "brolly.mp4")
        by_user = str(footage_root / "user.mp4")
        _write_draft(tmp_path, [_panel_item(by_brolly, id="1"), _panel_item(by_user, id="2")])
        # Bin is empty → both are removal candidates; only by_brolly is in the
        # ledger, so by_user must be flagged as imported-in-CapCut.
        plan = capcut.plan_sync(
            tmp_path, [], footage_root=footage_root, brolly_added={by_brolly}
        )
        origins = {r["file"]: r["origin"] for r in plan["to_remove"]}
        assert origins == {by_brolly: "brolly", by_user: "capcut"}

    def test_timeline_clips_are_protected(self, tmp_path, footage_root):
        on_timeline = str(footage_root / "edit.mp4")
        loose = str(footage_root / "loose.mp4")
        _write_draft(
            tmp_path,
            [_panel_item(on_timeline, id="1"), _panel_item(loose, id="2")],
            timeline_paths=[on_timeline],
        )
        plan = capcut.plan_sync(
            tmp_path, [], footage_root=footage_root, brolly_added=set()
        )
        # The clip in the edit is kept; only the loose one is removed.
        assert plan["kept_timeline"] == [on_timeline]
        assert [r["file"] for r in plan["to_remove"]] == [loose]

    def test_non_video_and_out_of_footage_are_kept(self, tmp_path, footage_root, monkeypatch):
        music = str(footage_root / "song.mp3")
        elsewhere = "/somewhere/else/clip.mp4"
        video = str(footage_root / "v.mp4")
        _write_draft(
            tmp_path,
            [
                _panel_item(music, id="1", metetype="music"),
                _panel_item(elsewhere, id="2"),
                _panel_item(video, id="3"),
            ],
        )
        plan = capcut.plan_sync(
            tmp_path, [], footage_root=footage_root, brolly_added=set()
        )
        # Music (not video) and the out-of-footage clip are left alone; only the
        # in-footage video is a removal candidate.
        assert plan["kept_other"] == 2
        assert [r["file"] for r in plan["to_remove"]] == [video]

    def test_nfc_and_nfd_are_the_same_clip(self, tmp_path, footage_root):
        # Panel stores the NFD spelling (as APFS often hands back); bin has NFC.
        name_nfc = unicodedata.normalize("NFC", "café.mp4")
        name_nfd = unicodedata.normalize("NFD", "café.mp4")
        panel_path = str(footage_root / name_nfd)
        bin_path = str(footage_root / name_nfc)
        _write_draft(tmp_path, [_panel_item(panel_path, id="1")])
        plan = capcut.plan_sync(
            tmp_path, [bin_path], footage_root=footage_root, brolly_added=set()
        )
        # Same file: nothing to add, nothing to remove — no churn.
        assert plan["to_add"] == []
        assert plan["to_remove"] == []


class TestApplySync:
    def test_add_and_remove_round_trip(self, tmp_path, footage_root, data_dir):
        stay = str(footage_root / "stay.mp4")
        drop = str(footage_root / "drop.mp4")
        _write_draft(tmp_path, [_panel_item(stay, id="1"), _panel_item(drop, id="2")])
        add = str(footage_root / "add.mp4")
        Path(add).write_bytes(b"x")  # preflight only checks the probe, but be real

        result = capcut.apply_sync(
            tmp_path, to_add=[add], remove_ids=["2"], probe=_fake_probe
        )
        assert result["added"] == 1
        assert result["removed"] == 1

        meta = json.loads((tmp_path / "draft_meta_info.json").read_text())
        paths = {i["file_Path"] for i in meta["draft_materials"][0]["value"]}
        assert paths == {stay, add}  # drop gone, add present, stay kept

    def test_virtual_store_mirror_tracks_changes(self, tmp_path, footage_root, data_dir):
        stay = str(footage_root / "stay.mp4")
        drop = str(footage_root / "drop.mp4")
        _write_draft(tmp_path, [_panel_item(stay, id="1"), _panel_item(drop, id="2")])
        add = str(footage_root / "add.mp4")
        capcut.apply_sync(tmp_path, to_add=[add], remove_ids=["2"], probe=_fake_probe)

        meta = json.loads((tmp_path / "draft_meta_info.json").read_text())
        store = json.loads((tmp_path / "draft_virtual_store.json").read_text())
        panel_ids = {i["id"] for i in meta["draft_materials"][0]["value"]}
        mirror_ids = {r["child_id"] for r in store["draft_virtual_store"][0]["value"]}
        assert panel_ids == mirror_ids  # mirror stays 1:1 with the panel

    def test_missing_add_aborts_untouched(self, tmp_path, footage_root, data_dir):
        stay = str(footage_root / "stay.mp4")
        _write_draft(tmp_path, [_panel_item(stay, id="1")])
        before = (tmp_path / "draft_meta_info.json").read_text()

        def _probe_that_fails(_clip):
            raise capcut.CapCutError("drive asleep")

        with pytest.raises(capcut.CapCutError):
            capcut.apply_sync(
                tmp_path,
                to_add=[str(footage_root / "gone.mp4")],
                remove_ids=["1"],
                probe=_probe_that_fails,
            )
        # Nothing was written — the whole sync aborted before any change.
        assert (tmp_path / "draft_meta_info.json").read_text() == before

    def test_refuses_open_draft(self, tmp_path, footage_root, data_dir, monkeypatch):
        stay = str(footage_root / "stay.mp4")
        _write_draft(tmp_path, [_panel_item(stay, id="1")])
        (tmp_path / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)
        with pytest.raises(capcut.DraftOpenError):
            capcut.apply_sync(tmp_path, to_add=[], remove_ids=["1"], probe=_fake_probe)

    def test_undo_restores_previous_state(self, tmp_path, footage_root, data_dir):
        stay = str(footage_root / "stay.mp4")
        drop = str(footage_root / "drop.mp4")
        _write_draft(tmp_path, [_panel_item(stay, id="1"), _panel_item(drop, id="2")])
        before = (tmp_path / "draft_meta_info.json").read_text()

        result = capcut.apply_sync(tmp_path, to_add=[], remove_ids=["2"], probe=_fake_probe)
        # It really changed.
        assert (tmp_path / "draft_meta_info.json").read_text() != before

        capcut.restore_backup(tmp_path, Path(result["backup"]))
        # ...and undo puts the exact bytes back.
        restored = json.loads((tmp_path / "draft_meta_info.json").read_text())
        assert {i["id"] for i in restored["draft_materials"][0]["value"]} == {"1", "2"}

    def test_restore_backup_rejects_path_outside_backup_dir(self, tmp_path, footage_root, data_dir):
        _write_draft(tmp_path, [_panel_item(str(footage_root / "a.mp4"), id="1")])
        with pytest.raises(capcut.CapCutError):
            capcut.restore_backup(tmp_path, tmp_path)  # not under the backups dir
