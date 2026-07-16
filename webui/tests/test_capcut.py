"""Tests for the additive-only CapCut engine (webui/capcut.py).

Every test builds throwaway fixtures on disk (a drafts root with a
root_meta_info.json, or a single draft folder with its two panel JSON files) and
drives the engine against them, so nothing here needs a real CapCut install.
ffprobe is never invoked: send_clips takes a fake probe so adds do not shell
out, and BROLL_DATA is pointed at a tmp dir so backups land there instead of
~/.sentrysearch/broll_data. CAPCUT_DRAFTS_ROOT (or the root= parameter) points
list_projects at a fixture root.

The engine is ADDITIVE ONLY: it appends named clips to a closed draft's panel,
dedupes against what is already there (NFC-canonicalized), and never removes,
reorders, or rewrites an existing entry. These tests pin exactly that.
"""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path

import pytest

from webui import capcut


# ---------------------------------------------------------------------------
# Fixtures and builders
# ---------------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Point Brolly's data dir (where send backups live) at a tmp dir, the same
    BROLL_DATA pattern the rest of the suite uses."""
    d = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(d))
    return d


@pytest.fixture
def footage_root(tmp_path):
    root = tmp_path / "footage"
    root.mkdir()
    return root


@pytest.fixture(autouse=True)
def capcut_closed(monkeypatch):
    """Default every test to 'CapCut is not running', so a stray .locked left by
    a builder never reads as an open draft. Tests that exercise the open guard
    flip this back on explicitly."""
    monkeypatch.setattr(capcut, "_capcut_running", lambda: False)


def _fake_probe(_clip: Path) -> dict:
    # Duration in microseconds, display dimensions, matching probe_clip's shape.
    return {"duration": 5_000_000, "width": 1920, "height": 1080}


def _compact(obj) -> str:
    """Serialize the way capcut writes, so byte-level comparisons line up."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _panel_item(path: str, *, id: str, metetype: str = "video") -> dict:
    """A stand-in for an entry CapCut already wrote. Deliberately minimal: the
    engine must leave whatever shape it finds untouched, so these carry fewer
    fields than a Brolly-minted entry and the test proves they survive verbatim.
    """
    return {"id": id, "file_Path": path, "metetype": metetype, "type": 0}


def _write_draft(
    draft_dir: Path,
    panel: list[dict],
    *,
    store_ids: list[str] | None = None,
    extra_groups: bool = True,
) -> None:
    """Write a minimal but real draft folder: the type-0 media panel and its
    type-1 membership mirror. With extra_groups, a type-8 material group and a
    type-0 folder-config group are added around the ones the engine touches, to
    prove it selects the right group by type rather than by position (a real
    draft interleaves several groups)."""
    draft_dir.mkdir(parents=True, exist_ok=True)

    materials = []
    if extra_groups:
        materials.append({"type": 8, "value": [{"id": "canvas0"}]})
    materials.append({"type": 0, "value": panel})
    (draft_dir / "draft_meta_info.json").write_text(
        _compact({"draft_materials": materials})
    )

    ids = store_ids if store_ids is not None else [p["id"] for p in panel]
    store_groups = []
    if extra_groups:
        # A type-0 folder-config group like the one a real store carries, which
        # the engine must skip when it looks for the type-1 membership mirror.
        store_groups.append({"type": 0, "value": [{"id": "", "display_name": ""}]})
    store_groups.append(
        {"type": 1, "value": [{"child_id": i, "parent_id": ""} for i in ids]}
    )
    (draft_dir / "draft_virtual_store.json").write_text(
        _compact({"draft_virtual_store": store_groups})
    )


def _panel_of(draft_dir: Path) -> list[dict]:
    meta = json.loads((draft_dir / "draft_meta_info.json").read_text())
    return capcut._panel_group(meta)


def _store_mirror(draft_dir: Path) -> list[dict]:
    store = json.loads((draft_dir / "draft_virtual_store.json").read_text())
    for g in store["draft_virtual_store"]:
        if g.get("type") == 1:
            return g["value"]
    raise AssertionError("no type-1 membership group")


def _write_root_meta(root_dir: Path, entries: list[dict]) -> None:
    root_dir.mkdir(parents=True, exist_ok=True)
    (root_dir / "root_meta_info.json").write_text(_compact({"all_draft_store": entries}))


def _root_entry(folder: Path, name: str, *, modified_us: int = 0, **flags) -> dict:
    entry = {
        "draft_fold_path": str(folder),
        "draft_name": name,
        "tm_draft_modified": modified_us,
        "tm_draft_removed": 0,
        "draft_is_invisible": False,
        "draft_is_cloud_temp_draft": False,
    }
    entry.update(flags)
    return entry


# ---------------------------------------------------------------------------
# list_projects
# ---------------------------------------------------------------------------


class TestListProjects:
    def test_lists_visible_skips_tombstone_and_flags_open(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "drafts"
        # A normal closed draft, a currently-open one, a tombstoned one, an
        # invisible one, a cloud-temp one, and one whose folder never existed.
        good = root / "good"
        opened = root / "opened"
        removed = root / "removed"
        invisible = root / "invisible"
        cloud = root / "cloudtemp"
        for d in (good, opened, removed, invisible, cloud):
            _write_draft(d, [_panel_item(str(tmp_path / f"{d.name}.mp4"), id="a")])
        # The open one carries a live .locked; make the running-check say yes so
        # the marker counts.
        (opened / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)

        _write_root_meta(
            root,
            [
                _root_entry(good, "good", modified_us=1_000_000),
                _root_entry(opened, "opened", modified_us=2_000_000),
                _root_entry(removed, "removed", modified_us=9_000_000, tm_draft_removed=1),
                _root_entry(invisible, "invisible", modified_us=8_000_000, draft_is_invisible=True),
                _root_entry(cloud, "cloudtemp", modified_us=7_000_000, draft_is_cloud_temp_draft=True),
                _root_entry(root / "ghost", "ghost", modified_us=6_000_000),
            ],
        )
        monkeypatch.setenv("CAPCUT_DRAFTS_ROOT", str(root))

        projects = capcut.list_projects()
        names = [p["name"] for p in projects]
        # Tombstoned, invisible, cloud-temp, and vanished-folder drafts are all
        # gone; only the two real ones remain.
        assert names == ["opened", "good"]  # open first, then by newest
        by_name = {p["name"]: p for p in projects}
        assert by_name["opened"]["open"] is True
        assert by_name["good"]["open"] is False
        # Microsecond epoch in the file is handed back as float seconds.
        assert by_name["good"]["modified"] == pytest.approx(1.0)
        assert by_name["good"]["path"] == str(good)

    def test_root_parameter_overrides_env(self, tmp_path, monkeypatch):
        # The parameter is honored even when the env var points elsewhere, so a
        # caller can target a specific root without touching process env.
        monkeypatch.setenv("CAPCUT_DRAFTS_ROOT", str(tmp_path / "nowhere"))
        root = tmp_path / "viaparam"
        d = root / "solo"
        _write_draft(d, [_panel_item(str(tmp_path / "s.mp4"), id="a")])
        _write_root_meta(root, [_root_entry(d, "solo")])
        projects = capcut.list_projects(root=root)
        assert [p["name"] for p in projects] == ["solo"]

    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(capcut.CapCutError):
            capcut.list_projects(root=tmp_path / "no_such_library")

    def test_entry_pointing_outside_root_is_skipped(self, tmp_path, monkeypatch):
        # A hand-edited root_meta entry that points a draft outside the drafts
        # root must never be listed (we would otherwise offer to write there).
        root = tmp_path / "drafts"
        outside = tmp_path / "outside"
        _write_draft(outside, [_panel_item(str(tmp_path / "x.mp4"), id="a")])
        _write_root_meta(root, [_root_entry(outside, "escapee")])
        monkeypatch.setenv("CAPCUT_DRAFTS_ROOT", str(root))
        assert capcut.list_projects() == []


# ---------------------------------------------------------------------------
# draft_is_open
# ---------------------------------------------------------------------------


class TestDraftIsOpen:
    def test_no_lock_is_closed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)
        assert capcut.draft_is_open(tmp_path) is False

    def test_lock_plus_running_is_open(self, tmp_path, monkeypatch):
        (tmp_path / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)
        assert capcut.draft_is_open(tmp_path) is True

    def test_stale_lock_without_process_is_closed(self, tmp_path, monkeypatch):
        # A crashed CapCut can leave .locked behind; without a running process
        # the marker must not wall the draft off forever.
        (tmp_path / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: False)
        assert capcut.draft_is_open(tmp_path) is False


# ---------------------------------------------------------------------------
# send_clips: the open guard
# ---------------------------------------------------------------------------


class TestSendClipsOpenGuard:
    def test_open_draft_refuses_and_writes_nothing(
        self, tmp_path, footage_root, data_dir, monkeypatch
    ):
        draft = tmp_path / "draft"
        stay = str(footage_root / "stay.mp4")
        _write_draft(draft, [_panel_item(stay, id="1")])
        (draft / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)

        before_meta = (draft / "draft_meta_info.json").read_bytes()
        before_store = (draft / "draft_virtual_store.json").read_bytes()
        add = str(footage_root / "new.mp4")
        Path(add).write_bytes(b"x")

        with pytest.raises(capcut.DraftOpenError):
            capcut.send_clips(draft, [add], probe=_fake_probe)

        # Not one byte changed, and no backup folder was spawned.
        assert (draft / "draft_meta_info.json").read_bytes() == before_meta
        assert (draft / "draft_virtual_store.json").read_bytes() == before_store
        assert not (data_dir / "capcut_backups").exists()


# ---------------------------------------------------------------------------
# send_clips: additive add + skip + byte-identical prior entries + mirror
# ---------------------------------------------------------------------------


class TestSendClipsAdditive:
    def test_adds_missing_skips_existing_and_leaves_prior_bytes(
        self, tmp_path, footage_root, data_dir
    ):
        keep = str(footage_root / "keep.mp4")
        other = str(footage_root / "other.mp4")
        e1 = _panel_item(keep, id="1")
        e2 = _panel_item(other, id="2")
        draft = tmp_path / "draft"
        _write_draft(draft, [e1, e2])
        e1_bytes, e2_bytes = _compact(e1), _compact(e2)

        add = str(footage_root / "add.mp4")
        Path(add).write_bytes(b"x")  # must exist so the add preflight passes

        result = capcut.send_clips(draft, [keep, add], probe=_fake_probe)

        assert result["added"] == [add]
        assert result["skipped"] == [keep]
        assert result["panel_count"] == 3
        assert result["backup"] is not None and Path(result["backup"]).is_dir()

        panel = _panel_of(draft)
        assert len(panel) == 3
        # Prior entries are byte-identical and in their original order.
        assert panel[0] == e1 and _compact(panel[0]) == e1_bytes
        assert panel[1] == e2 and _compact(panel[1]) == e2_bytes
        # The appended entry has the full CapCut media-entry shape.
        new = panel[2]
        assert new["file_Path"] == add
        assert new["metetype"] == "video"
        assert new["duration"] == 5_000_000
        assert new["width"] == 1920 and new["height"] == 1080
        assert sorted(new.keys()) == sorted(capcut._media_entry(Path(add), _fake_probe(add)).keys())

        # The membership mirror gained exactly one row, for the new entry.
        mirror = _store_mirror(draft)
        assert {"child_id": "1", "parent_id": ""} in mirror
        assert {"child_id": "2", "parent_id": ""} in mirror
        assert {"child_id": new["id"], "parent_id": ""} in mirror
        assert len(mirror) == 3

    def test_all_present_is_a_noop_without_backup(self, tmp_path, footage_root, data_dir):
        keep = str(footage_root / "keep.mp4")
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(keep, id="1")])
        before = (draft / "draft_meta_info.json").read_bytes()

        result = capcut.send_clips(draft, [keep], probe=_fake_probe)
        assert result == {
            "added": [],
            "skipped": [keep],
            "backup": None,
            "panel_count": 1,
        }
        # A no-op must not rewrite the file or spawn a backup.
        assert (draft / "draft_meta_info.json").read_bytes() == before
        assert not (data_dir / "capcut_backups").exists()

    def test_duplicate_within_call_is_collapsed(self, tmp_path, footage_root, data_dir):
        draft = tmp_path / "draft"
        _write_draft(draft, [])
        add = str(footage_root / "twice.mp4")
        Path(add).write_bytes(b"x")

        result = capcut.send_clips(draft, [add, add], probe=_fake_probe)
        # One instance added, the repeat silently dropped (never stacked).
        assert result["added"] == [add]
        assert result["panel_count"] == 1
        assert len(_panel_of(draft)) == 1


# ---------------------------------------------------------------------------
# send_clips: input validation
# ---------------------------------------------------------------------------


class TestSendClipsValidation:
    def test_unknown_draft_raises_value_error(self, tmp_path, footage_root, data_dir):
        # A directory with no draft_meta_info.json is not a CapCut project.
        add = str(footage_root / "a.mp4")
        Path(add).write_bytes(b"x")
        with pytest.raises(ValueError):
            capcut.send_clips(tmp_path / "not_a_draft", [add], probe=_fake_probe)

    def test_missing_clip_raises_value_error_and_writes_nothing(
        self, tmp_path, footage_root, data_dir
    ):
        keep = str(footage_root / "keep.mp4")
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(keep, id="1")])
        before = (draft / "draft_meta_info.json").read_bytes()

        gone = str(footage_root / "gone.mp4")  # never created on disk
        with pytest.raises(ValueError):
            capcut.send_clips(draft, [gone], probe=_fake_probe)
        # Preflight caught it before any write or backup.
        assert (draft / "draft_meta_info.json").read_bytes() == before
        assert not (data_dir / "capcut_backups").exists()

    def test_unexpected_schema_raises_capcut_error(self, tmp_path, footage_root, data_dir):
        draft = tmp_path / "draft"
        draft.mkdir()
        # draft_materials with no type-0 group: a shape we refuse to rewrite.
        (draft / "draft_meta_info.json").write_text(_compact({"draft_materials": [{"type": 8, "value": []}]}))
        add = str(footage_root / "a.mp4")
        Path(add).write_bytes(b"x")
        with pytest.raises(capcut.CapCutError):
            capcut.send_clips(draft, [add], probe=_fake_probe)


# ---------------------------------------------------------------------------
# send_clips: NFC / NFD dedupe
# ---------------------------------------------------------------------------


class TestNFCDedupe:
    def test_nfd_spelling_of_existing_nfc_path_is_a_skip(
        self, tmp_path, footage_root, data_dir
    ):
        # "cafe" with a combining acute accent. The panel stores NFC; the caller
        # hands the NFD spelling APFS often returns. Same clip: it must skip, not
        # add a second copy. Source stays ASCII via explicit escapes.
        base = "caf" + chr(0x00E9) + ".mp4"  # e-acute built at runtime so the source stays ASCII
        name_nfc = unicodedata.normalize("NFC", base)
        name_nfd = unicodedata.normalize("NFD", base)
        assert name_nfc != name_nfd  # the two spellings really differ as strings

        panel_path = str(footage_root / name_nfc)
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(panel_path, id="1")])
        before = (draft / "draft_meta_info.json").read_bytes()

        input_nfd = str(footage_root / name_nfd)
        result = capcut.send_clips(draft, [input_nfd], probe=_fake_probe)

        assert result["added"] == []
        assert result["skipped"] == [input_nfd]
        assert result["backup"] is None
        assert result["panel_count"] == 1
        # No churn: the file is untouched and the panel still holds one entry.
        assert (draft / "draft_meta_info.json").read_bytes() == before
        assert len(_panel_of(draft)) == 1


# ---------------------------------------------------------------------------
# Backup + restore
# ---------------------------------------------------------------------------


class TestBackupRestore:
    def test_restore_brings_back_byte_identical_json(
        self, tmp_path, footage_root, data_dir
    ):
        keep = str(footage_root / "keep.mp4")
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(keep, id="1")])
        orig_meta = (draft / "draft_meta_info.json").read_bytes()
        orig_store = (draft / "draft_virtual_store.json").read_bytes()

        add = str(footage_root / "add.mp4")
        Path(add).write_bytes(b"x")
        capcut.send_clips(draft, [add], probe=_fake_probe)
        # The send really changed the files.
        assert (draft / "draft_meta_info.json").read_bytes() != orig_meta

        result = capcut.restore_last_backup(draft)
        assert result["restored"] is True
        assert result["backup"] is not None
        assert set(result["restored_files"]) == {
            "draft_meta_info.json",
            "draft_virtual_store.json",
        }
        # Undo puts the exact bytes back.
        assert (draft / "draft_meta_info.json").read_bytes() == orig_meta
        assert (draft / "draft_virtual_store.json").read_bytes() == orig_store

    def test_restore_with_no_backup_reports_false(self, tmp_path, data_dir):
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item("/x/y.mp4", id="1")])
        result = capcut.restore_last_backup(draft)
        assert result == {"restored": False, "backup": None, "restored_files": []}

    def test_restore_uses_the_newest_backup(self, tmp_path, footage_root, data_dir):
        # Two sends make two backups; restore must pick the most recent, which
        # snapshots the state right before the second send (one entry present).
        draft = tmp_path / "draft"
        _write_draft(draft, [])
        a = str(footage_root / "a.mp4")
        b = str(footage_root / "b.mp4")
        Path(a).write_bytes(b"x")
        Path(b).write_bytes(b"x")
        capcut.send_clips(draft, [a], probe=_fake_probe)
        after_first = (draft / "draft_meta_info.json").read_bytes()
        capcut.send_clips(draft, [b], probe=_fake_probe)

        capcut.restore_last_backup(draft)
        # Newest backup = the pre-second-send state (just clip a in the panel).
        assert (draft / "draft_meta_info.json").read_bytes() == after_first
        panel = _panel_of(draft)
        assert [i["file_Path"] for i in panel] == [a]

    def test_restore_refuses_open_draft(self, tmp_path, footage_root, data_dir, monkeypatch):
        draft = tmp_path / "draft"
        _write_draft(draft, [])
        add = str(footage_root / "a.mp4")
        Path(add).write_bytes(b"x")
        capcut.send_clips(draft, [add], probe=_fake_probe)
        # Now the user opens it in CapCut; undo must refuse.
        (draft / ".locked").write_text("")
        monkeypatch.setattr(capcut, "_capcut_running", lambda: True)
        with pytest.raises(capcut.DraftOpenError):
            capcut.restore_last_backup(draft)


# ---------------------------------------------------------------------------
# Atomic write: no partial file on an injected failure
# ---------------------------------------------------------------------------


class TestAtomicWrite:
    def test_injected_replace_failure_leaves_no_partial_file(
        self, tmp_path, footage_root, data_dir, monkeypatch
    ):
        keep = str(footage_root / "keep.mp4")
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(keep, id="1")])
        before = (draft / "draft_meta_info.json").read_bytes()

        add = str(footage_root / "add.mp4")
        Path(add).write_bytes(b"x")

        def _boom(src, dst):
            raise OSError("disk full mid-rename")

        monkeypatch.setattr(os, "replace", _boom)

        with pytest.raises(capcut.CapCutError):
            capcut.send_clips(draft, [add], probe=_fake_probe)

        # The real file is exactly as it was (atomic rename never completed)...
        assert (draft / "draft_meta_info.json").read_bytes() == before
        # ...and no half-written temp sibling was left behind.
        leftovers = list(draft.glob("*.brolly-tmp"))
        assert leftovers == []


# ---------------------------------------------------------------------------
# Panel-token concurrency check
# ---------------------------------------------------------------------------


class TestPanelTokenConcurrency:
    def test_panel_changed_mid_send_is_refused_without_clobber(
        self, tmp_path, footage_root, data_dir
    ):
        keep = str(footage_root / "keep.mp4")
        draft = tmp_path / "draft"
        _write_draft(draft, [_panel_item(keep, id="1")])
        meta_path = draft / "draft_meta_info.json"

        add = str(footage_root / "add.mp4")
        Path(add).write_bytes(b"x")

        def _probe_that_races(clip: Path) -> dict:
            # Simulate CapCut (or a second send) writing the panel while we probe
            # this clip: append a stranger entry straight to disk.
            meta = json.loads(meta_path.read_text())
            panel = capcut._panel_group(meta)
            panel.append({"id": "intruder", "file_Path": "/other/z.mp4", "type": 0, "metetype": "video"})
            meta_path.write_text(_compact(meta))
            return _fake_probe(clip)

        with pytest.raises(capcut.CapCutError):
            capcut.send_clips(draft, [add], probe=_probe_that_races)

        # The refusal happened before any write: the racing change survives and
        # our clip was never appended (no clobber of a change we did not see).
        keys = {i["file_Path"] for i in _panel_of(draft)}
        assert "/other/z.mp4" in keys
        assert add not in keys
        # And no backup was taken, since we bailed before the write.
        assert not (data_dir / "capcut_backups").exists()
