"""Tests for webui.app, the FastAPI backend.

These are the first tests to exercise app.py via FastAPI's TestClient. The
app's lifespan constructs a real LocalEmbedder (Qwen3-VL) and SentryStore
(ChromaDB) on startup, both far too heavy for a test process and explicitly
forbidden here. TestClient(app) constructed without a `with` block (and
without ever calling it as a context manager) never runs the lifespan, so
state.embedder / state.store stay None until a test sets them. Every test
therefore monkeypatches webui.app.state.embedder and state.store directly
with lightweight fakes before issuing requests, and never triggers startup.

BROLL_DATA is pointed at a tmp dir (via the isolated_data_dir fixture, the
same pattern as test_sidecar.py and test_indexer_extra.py) so sidecar rows
seeded here never touch the real ~/.sentrysearch/broll_data.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fakes for the resident model/store, so tests never load Qwen or ChromaDB.
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Stands in for LocalEmbedder: embed_query/embed_image return a fixed
    dummy vector, so tests never load the real Qwen3-VL model. Tracks a
    loaded flag so idle-unload tests can drop and (via an embed call) lazily
    reload it, mirroring the real embedder's unload/reload behavior."""

    def __init__(self):
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded

    def embed_query(self, query_text: str, verbose: bool = False) -> list[float]:
        self._loaded = True
        return [0.1, 0.2, 0.3]

    def embed_image(self, image_path: str, verbose: bool = False) -> list[float]:
        self._loaded = True
        return [0.4, 0.5, 0.6]


class FakeStore:
    """Stands in for SentryStore: search() returns a pre-seeded hit list,
    trimmed to n_results the same way the real store trims to n.
    get_chunk_embedding() answers from an optional seeded {(file, start):
    embedding} map, returning None for anything not seeded, matching the
    real store's "no match" behavior. get_stats() answers from an optional
    seeded source_files list, defaulting to empty like a fresh index."""

    def __init__(
        self,
        hits: list[dict],
        chunk_embeddings: dict | None = None,
        source_files: list[str] | None = None,
    ):
        self._hits = hits
        self._chunk_embeddings = chunk_embeddings or {}
        self._source_files = source_files or []
        # Records every source_file passed to remove_file, so the folder-remove
        # tests can assert which clips the endpoint dropped from the vector
        # store. The real SentryStore.remove_file deletes a file's vectors.
        self.removed_files: list[str] = []
        self.renamed_files: list[tuple[str, str]] = []

    def search(self, query_embedding: list[float], n_results: int = 5) -> list[dict]:
        return self._hits[:n_results]

    def remove_file(self, source_file: str) -> int:
        self.removed_files.append(source_file)
        return 1

    def rename_file(self, old_path: str, new_path: str) -> int:
        # Records every (old, new) pair, so rename-recovery tests can assert
        # which clips' vectors the code re-pointed.
        self.renamed_files.append((old_path, new_path))
        return 1

    def get_chunk_embedding(self, source_file: str, start_time: float) -> list[float] | None:
        return self._chunk_embeddings.get((source_file, start_time))

    def get_stats(self) -> dict:
        return {
            "total_chunks": len(self._source_files),
            "unique_source_files": len(self._source_files),
            "source_files": self._source_files,
        }


def _hit(source_file: str, start: float, end: float, score: float) -> dict:
    return {
        "source_file": source_file,
        "start_time": start,
        "end_time": end,
        "score": score,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Point BROLL_DATA at a tmp dir and return a fresh sidecar module.

    Reloaded the same way test_sidecar.py and test_indexer_extra.py do, so
    sidecar's data_dir() (read live from the env) picks up the tmp path.
    """
    data_dir = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(data_dir))
    from webui import sidecar

    importlib.reload(sidecar)
    sidecar.init_db()
    return sidecar


@pytest.fixture
def footage_root(tmp_path, monkeypatch):
    """Point BROLL_FOOTAGE at a tmp dir, so tests that need a real file under
    FOOTAGE_ROOT (for _safe_media_path's existence + containment check) never
    touch the real BRolls/ footage folder. Depended on by app_module (below)
    so the env var is always set before FOOTAGE_ROOT is computed at reload
    time, regardless of whether the requesting test cares about it."""
    root = tmp_path / "footage_root"
    root.mkdir()
    monkeypatch.setenv("BROLL_FOOTAGE", str(root))
    return root


@pytest.fixture
def export_root(tmp_path, monkeypatch):
    """Point BROLL_EXPORT_DIR at a tmp dir, so /api/export tests never write
    under the real default (~/broll-exports). Depended on by app_module
    (below) so the env var is always set before EXPORT_ROOT (a module-level
    constant computed at import time) is computed at reload time, regardless
    of whether the requesting test cares about it. Unlike footage_root, the
    directory itself is NOT pre-created here: the endpoint is responsible for
    creating the export root on demand, and a test asserting that behavior
    needs the directory to not already exist."""
    root = tmp_path / "export_root"
    monkeypatch.setenv("BROLL_EXPORT_DIR", str(root))
    return root


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """Point BROLL_CACHE at a tmp dir, so endpoints that write into the
    disposable cache (face crops; thumbs and previews if ever exercised)
    never touch the real ~/.sentrysearch/webui_cache, and no cache entry
    survives from one test into the next (a face_crop cached by an earlier
    test must not satisfy a later one). Depended on by app_module (below)
    for the same reload-time reason as footage_root."""
    root = tmp_path / "cache_root"
    monkeypatch.setenv("BROLL_CACHE", str(root))
    return root


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """Point BROLL_CONF at a tmp brolly.conf, so tests that save a footage root
    (a save mirrors the first root into brolly.conf's BROLL_FOOTAGE for the shell
    launcher) never rewrite the developer's real repo brolly.conf. Depended on by
    app_module for the same reload-time reason as footage_root: CONFIG_FILE is a
    module-level constant computed at import time, so BROLL_CONF must be set
    before the reload regardless of whether the requesting test cares about it.
    Regression guard: the suite used to clobber the real brolly.conf with a
    pytest tmp path, silently repointing the whole library at an empty folder."""
    conf = tmp_path / "brolly.conf"
    monkeypatch.setenv("BROLL_CONF", str(conf))
    return conf


@pytest.fixture
def app_module(isolated_data_dir, footage_root, export_root, cache_root, config_file):
    """Reload webui.app after sidecar is reloaded, so app's own `from webui
    import sidecar` binding points at the same reloaded module instance.
    Also depends on footage_root, export_root, cache_root, and config_file so
    FOOTAGE_ROOT/EXPORT_ROOT/CACHE_DIR/CONFIG_FILE (module-level constants
    computed at import time) always resolve to tmp dirs, never the real BRolls/
    folder, the real ~/broll-exports, the real webui cache, or the real repo
    brolly.conf."""
    from webui import app as app_module

    importlib.reload(app_module)
    return app_module


@pytest.fixture
def client(app_module):
    """A TestClient that never runs FastAPI's lifespan (see module docstring),
    so state.embedder / state.store are only ever the fakes a test installs."""
    return TestClient(app_module.app)


def _install_fakes(
    app_module, monkeypatch, hits: list[dict], chunk_embeddings: dict | None = None,
) -> None:
    monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
    monkeypatch.setattr(app_module.state, "store", FakeStore(hits, chunk_embeddings))


def _tiny_png_bytes() -> bytes:
    """Build a minimal, valid 1x1 RGB PNG from scratch (stdlib zlib/struct
    only, no Pillow dependency), for /api/search_image tests that need real
    image bytes rather than an arbitrary byte string."""
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    raw_scanline = b"\x00" + b"\xff\x00\x00"  # filter byte + one red RGB pixel
    idat = _chunk(b"IDAT", zlib.compress(raw_scanline, 9))
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


# ---------------------------------------------------------------------------
# Idle-unload: drop the resident model after a quiet spell, reload on demand
# ---------------------------------------------------------------------------


class TestIdleUnloadDecisionLogic:
    """The idle monitor unloads only when the setting is on, the model is
    loaded, no re-index is running, and the idle timeout has elapsed."""

    @staticmethod
    def _s(enabled=True, timeout_s=600):
        return {"enabled": enabled, "timeout_s": timeout_s}

    def test_unloads_once_timeout_elapses(self, app_module):
        assert app_module._should_idle_unload(
            now=1000.0, last_activity=1000.0 - 601, settings=self._s(),
            model_loaded=True, reindexing=False,
        ) is True

    def test_holds_before_timeout(self, app_module):
        assert app_module._should_idle_unload(
            now=1000.0, last_activity=1000.0 - 59, settings=self._s(),
            model_loaded=True, reindexing=False,
        ) is False

    def test_disabled_never_unloads(self, app_module):
        assert app_module._should_idle_unload(
            now=1000.0, last_activity=0.0, settings=self._s(enabled=False, timeout_s=1),
            model_loaded=True, reindexing=False,
        ) is False

    def test_already_unloaded_is_noop(self, app_module):
        assert app_module._should_idle_unload(
            now=1000.0, last_activity=0.0, settings=self._s(timeout_s=1),
            model_loaded=False, reindexing=False,
        ) is False

    def test_never_unloads_during_reindex(self, app_module):
        assert app_module._should_idle_unload(
            now=1000.0, last_activity=0.0, settings=self._s(timeout_s=1),
            model_loaded=True, reindexing=True,
        ) is False

    def test_seconds_until_sleep_counts_down(self, app_module):
        assert app_module._seconds_until_idle_unload(
            now=1000.0, last_activity=1000.0 - 100, settings=self._s(timeout_s=600),
            model_loaded=True, reindexing=False,
        ) == 500

    def test_seconds_until_sleep_floors_at_zero(self, app_module):
        assert app_module._seconds_until_idle_unload(
            now=1000.0, last_activity=0.0, settings=self._s(timeout_s=600),
            model_loaded=True, reindexing=False,
        ) == 0

    def test_seconds_until_sleep_none_when_disabled(self, app_module):
        assert app_module._seconds_until_idle_unload(
            now=1000.0, last_activity=1000.0, settings=self._s(enabled=False),
            model_loaded=True, reindexing=False,
        ) is None

    def test_seconds_until_sleep_none_when_unloaded(self, app_module):
        assert app_module._seconds_until_idle_unload(
            now=1000.0, last_activity=1000.0, settings=self._s(),
            model_loaded=False, reindexing=False,
        ) is None


class TestIdleUnloadSettingsApi:
    """The idle-unload setting rides in /api/status and is toggled/tuned via
    POST /api/settings/idle_unload, taking effect at runtime and persisting."""

    def test_status_exposes_default_idle_block(self, app_module, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        idle = client.get("/api/status").json()["idle_unload"]
        assert idle["enabled"] is True
        assert idle["timeout_s"] == 600
        assert idle["model_loaded"] is True
        assert isinstance(idle["seconds_until_sleep"], int)

    def test_toggle_off_persists_and_stops_the_countdown(self, app_module, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        resp = client.post("/api/settings/idle_unload", json={"enabled": False})
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False
        idle = client.get("/api/status").json()["idle_unload"]
        assert idle["enabled"] is False
        assert idle["seconds_until_sleep"] is None
        assert app_module._idle_settings_file().exists()

    def test_set_timeout_choice(self, app_module, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        resp = client.post(
            "/api/settings/idle_unload", json={"enabled": True, "timeout_s": 1800}
        )
        assert resp.status_code == 200
        assert resp.json()["timeout_s"] == 1800

    def test_rejects_timeout_outside_the_allowed_choices(self, app_module, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        resp = client.post(
            "/api/settings/idle_unload", json={"enabled": True, "timeout_s": 7}
        )
        assert resp.status_code == 400

    def test_status_reports_model_unloaded(self, app_module, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        app_module.state.embedder.unload()
        idle = client.get("/api/status").json()["idle_unload"]
        assert idle["model_loaded"] is False
        assert idle["seconds_until_sleep"] is None

    def test_search_refreshes_last_activity(self, app_module, isolated_data_dir, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [_hit("/videos/a.mp4", 0.0, 3.0, 0.9)])
        monkeypatch.setattr(app_module, "_now", lambda: 10_000.0)
        app_module.state.last_activity = 10_000.0 - 599  # nearly asleep
        client.get("/api/search", params={"q": "hi"})
        assert app_module.state.last_activity == 10_000.0


class TestIdleUnloadSettingsLoader:
    """Settings load from a JSON file next to the tracked-folders file, and
    fall back to the default (on, 10 min) when it is absent or unreadable."""

    def test_loads_saved_file(self, isolated_data_dir, footage_root, export_root, cache_root, config_file):
        from webui import app as app_module
        importlib.reload(app_module)
        app_module._idle_settings_file().write_text('{"enabled": false, "timeout_s": 900}')
        assert app_module._load_idle_settings() == {"enabled": False, "timeout_s": 900}

    def test_falls_back_to_default_when_absent(self, isolated_data_dir, footage_root, export_root, cache_root, config_file):
        from webui import app as app_module
        importlib.reload(app_module)
        idle_path = app_module._idle_settings_file()
        if idle_path.exists():
            idle_path.unlink()
        assert app_module._load_idle_settings() == {"enabled": True, "timeout_s": 600}


class TestConfigFileIsolation:
    """BROLL_CONF redirects CONFIG_FILE so a footage-root save under test writes a
    tmp brolly.conf, never the developer's real repo one. Regression: the suite
    used to rewrite the real brolly.conf with a pytest fixture path (via the
    folder add/remove tests, which persist the first root into BROLL_FOOTAGE),
    silently repointing the whole library at an empty tmp folder so every
    thumbnail 403'd on the next launch."""

    def test_config_file_honors_broll_conf_env(self, app_module, config_file):
        assert app_module.CONFIG_FILE == config_file

    def test_persisting_a_root_writes_the_redirected_conf_not_the_repo(
        self, app_module, config_file, tmp_path
    ):
        new_root = tmp_path / "footage" / "DaNang"
        new_root.mkdir(parents=True)

        app_module._persist_footage_root(new_root)

        assert config_file.exists()
        assert f'BROLL_FOOTAGE="{new_root}"' in config_file.read_text()


# ---------------------------------------------------------------------------
# /api/folders
# ---------------------------------------------------------------------------


class TestApiFolders:
    def test_returns_distinct_sorted_folders(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/root.mp4", folder=".")
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/day1/a2.mp4", folder="shoot-a/day1")

        resp = client.get("/api/folders")

        assert resp.status_code == 200
        assert resp.json() == {"folders": [".", "shoot-a", "shoot-a/day1"]}

    def test_empty_when_no_clips_indexed(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/folders")

        assert resp.status_code == 200
        assert resp.json() == {"folders": []}


# ---------------------------------------------------------------------------
# /api/browse: the Settings folder picker
# ---------------------------------------------------------------------------


class TestApiBrowse:
    """First coverage for /api/browse, added with the `covered` flag: the
    picker uses it to offer "check for new clips" on folders that are already
    inside a tracked root, instead of letting Add dead-end on "already"."""

    def test_untracked_folder_is_not_covered(self, app_module, tmp_path, client):
        outside = tmp_path / "somewhere_else"
        outside.mkdir()

        resp = client.get("/api/browse", params={"path": str(outside)})

        assert resp.status_code == 200
        assert resp.json()["covered"] is False

    def test_tracked_root_itself_is_covered(self, app_module, footage_root, client):
        resp = client.get("/api/browse", params={"path": str(footage_root)})

        assert resp.status_code == 200
        assert resp.json()["covered"] is True

    def test_subfolder_of_tracked_root_is_covered(self, app_module, footage_root, client):
        """The bug report: a brand-new shoot-day folder dropped inside an
        indexed drive must browse as covered, so the picker offers a scan for
        its new clips rather than a dead-end Add."""
        day4 = footage_root / "day 4"
        day4.mkdir()

        resp = client.get("/api/browse", params={"path": str(day4)})

        assert resp.status_code == 200
        assert resp.json()["covered"] is True

    def test_sibling_sharing_a_name_prefix_is_not_covered(
        self, app_module, footage_root, tmp_path, client
    ):
        """Coverage is judged per path component, never by string prefix: a
        sibling whose name merely starts with the tracked root's name is a
        different folder and must still offer a genuine Add."""
        sibling = tmp_path / (footage_root.name + "2")
        sibling.mkdir()

        resp = client.get("/api/browse", params={"path": str(sibling)})

        assert resp.status_code == 200
        assert resp.json()["covered"] is False

    def test_covered_under_any_tracked_root_not_just_the_first(
        self, app_module, footage_root, tmp_path, client
    ):
        second = tmp_path / "second_drive"
        second.mkdir()
        added = client.post("/api/footage", json={"path": str(second)})
        assert added.status_code == 200
        inside = second / "day 1"
        inside.mkdir()

        resp = client.get("/api/browse", params={"path": str(inside)})

        assert resp.status_code == 200
        assert resp.json()["covered"] is True

    def test_drives_screen_reports_not_covered(self, app_module, client):
        """The no-path starting screen has no browsed folder to judge, and the
        Add button is disabled there anyway."""
        resp = client.get("/api/browse")

        assert resp.status_code == 200
        data = resp.json()
        assert data["path"] is None
        assert data["covered"] is False


# ---------------------------------------------------------------------------
# /api/footage: the tracked footage folder set (GET)
# ---------------------------------------------------------------------------


class TestApiFootageGet:
    def test_returns_single_tracked_root(
        self, app_module, footage_root, client
    ):
        """GET /api/footage reports the tracked folders. With the fixture's
        single BROLL_FOOTAGE root, `roots` has exactly that one folder, and
        the legacy `path`/`exists` fields mirror it."""
        resp = client.get("/api/footage")

        assert resp.status_code == 200
        data = resp.json()
        assert data["path"] == str(footage_root)
        assert data["exists"] is True
        assert data["roots"] == [{"path": str(footage_root), "exists": True}]

    def test_root_exists_false_when_folder_is_gone(
        self, app_module, footage_root, client
    ):
        """A tracked folder whose drive is unplugged (here: the folder is
        removed after import) is reported with exists=False, so the Settings
        panel can flag an offline drive."""
        footage_root.rmdir()

        resp = client.get("/api/footage")

        assert resp.status_code == 200
        data = resp.json()
        assert data["exists"] is False
        assert data["roots"] == [{"path": str(footage_root), "exists": False}]


# ---------------------------------------------------------------------------
# /api/footage: adding a folder (POST, "add" semantics, no wipe)
# ---------------------------------------------------------------------------


class TestApiFootageAdd:
    def test_adding_a_new_sibling_stacks_onto_the_library(
        self, app_module, footage_root, tmp_path, client
    ):
        """Adding a disjoint sibling folder keeps the folder already tracked
        and appends the new one, rather than replacing it: both come back in
        `roots`, and the response reports added (not already)."""
        second = tmp_path / "second_root"
        second.mkdir()

        resp = client.post("/api/footage", json={"path": str(second)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["added"] is True
        assert data["already"] is False
        assert data["path"] == str(second)
        root_paths = [r["path"] for r in data["roots"]]
        assert str(footage_root) in root_paths
        assert str(second) in root_paths
        assert len(root_paths) == 2

    def test_adding_does_not_wipe_the_index(
        self, app_module, isolated_data_dir, footage_root, tmp_path, client, monkeypatch
    ):
        """Add must not clear the index: the store's reset and the sidecar's
        clear_footage_data are never called, so existing clips survive an add
        (the old replace-on-switch behavior is gone)."""
        second = tmp_path / "second_root"
        second.mkdir()

        store = FakeStore([])

        def _boom(*args, **kwargs):
            raise AssertionError("add must not reset/clear the index")

        # If either the store reset or the sidecar wipe is ever called, fail.
        store.reset = _boom  # type: ignore[attr-defined]
        monkeypatch.setattr(app_module.state, "store", store)
        monkeypatch.setattr(isolated_data_dir, "clear_footage_data", _boom)

        resp = client.post("/api/footage", json={"path": str(second)})

        assert resp.status_code == 200
        assert resp.json()["added"] is True

    def test_persisted_flag_true_after_add(
        self, app_module, footage_root, tmp_path, client
    ):
        """Adding a folder writes the roots list to ROOTS_FILE, so the choice
        survives a restart; the response reflects that with persisted=true."""
        second = tmp_path / "second_root"
        second.mkdir()

        resp = client.post("/api/footage", json={"path": str(second)})

        assert resp.status_code == 200
        assert resp.json()["persisted"] is True
        assert app_module._roots_file().exists()

    def test_persisted_flag_false_when_the_save_fails(
        self, app_module, footage_root, tmp_path, client, monkeypatch
    ):
        """If writing the roots list to disk fails, the add still takes effect
        for this session but the response reports persisted=false, instead of
        falsely claiming success (an old ROOTS_FILE existing on disk must not be
        mistaken for the new list having been written)."""
        second = tmp_path / "second_root"
        second.mkdir()
        monkeypatch.setattr(app_module, "_save_footage_roots", lambda roots: False)

        resp = client.post("/api/footage", json={"path": str(second)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["added"] is True
        assert data["persisted"] is False
        # The change is still live for this session even though it was not saved.
        assert str(second) in [r["path"] for r in data["roots"]]

    def test_adding_the_tracked_root_itself_is_a_noop(
        self, app_module, footage_root, client
    ):
        """Adding the folder that is already tracked returns already=true and
        leaves the set unchanged."""
        resp = client.post("/api/footage", json={"path": str(footage_root)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["already"] is True
        assert data["added"] is False
        assert [r["path"] for r in data["roots"]] == [str(footage_root)]

    def test_adding_a_subfolder_of_a_tracked_root_is_a_noop(
        self, app_module, footage_root, client
    ):
        """A folder nested inside a tracked root is already indexed by that
        parent, so adding it changes nothing (already=true)."""
        child = footage_root / "shoot-a"
        child.mkdir()

        resp = client.post("/api/footage", json={"path": str(child)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["already"] is True
        assert data["added"] is False
        assert [r["path"] for r in data["roots"]] == [str(footage_root)]

    def test_adding_a_parent_collapses_the_tracked_child(
        self, app_module, footage_root, tmp_path, client
    ):
        """Adding a folder that contains a tracked folder collapses to just
        the parent: the child root is dropped so the library never walks the
        same clips under two overlapping roots. The fixture root
        (tmp_path/footage_root) is nested under tmp_path, so adding tmp_path
        subsumes it."""
        parent = tmp_path

        resp = client.post("/api/footage", json={"path": str(parent)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["added"] is True
        root_paths = [r["path"] for r in data["roots"]]
        assert str(parent) in root_paths
        assert str(footage_root) not in root_paths
        assert root_paths == [str(parent)]

    def test_adding_a_parent_reroots_stale_child_clip_labels(
        self, app_module, isolated_data_dir, footage_root, tmp_path, client
    ):
        """A clip indexed under the child root carries a folder label relative
        to that old, narrower root. Adding the parent re-labels it relative to
        the new parent (a file directly under the child becomes "footage_root",
        the child's name under the parent), so folder-scope stays meaningful."""
        sidecar = isolated_data_dir
        # A real clip on disk directly under the child (fixture) root, with a
        # stale "." folder label from when the child was the tracked root.
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=3.0)

        resp = client.post("/api/footage", json={"path": str(tmp_path)})

        assert resp.status_code == 200
        assert resp.json()["added"] is True
        # Relative to the new parent (tmp_path), the clip's folder is the
        # child directory's name.
        meta = sidecar.get_file(str(clip))
        assert meta["folder"] == footage_root.name

    def test_missing_path_returns_404(self, app_module, footage_root, tmp_path, client):
        missing = tmp_path / "does_not_exist"

        resp = client.post("/api/footage", json={"path": str(missing)})

        assert resp.status_code == 404

    def test_empty_path_returns_400(self, app_module, footage_root, client):
        resp = client.post("/api/footage", json={"path": "   "})

        assert resp.status_code == 400

    def test_path_to_a_file_returns_400(
        self, app_module, footage_root, tmp_path, client
    ):
        a_file = tmp_path / "not_a_folder.txt"
        a_file.write_text("i am a file")

        resp = client.post("/api/footage", json={"path": str(a_file)})

        assert resp.status_code == 400

    def test_add_refused_while_reindex_running(
        self, app_module, footage_root, tmp_path, client
    ):
        """Changing the tracked set mid-index is refused with 409, since a
        running pass still targets the current set."""
        second = tmp_path / "second_root"
        second.mkdir()

        app_module.state.reindex_status["running"] = True
        try:
            resp = client.post("/api/footage", json={"path": str(second)})
        finally:
            app_module.state.reindex_status["running"] = False

        assert resp.status_code == 409
        # The set was not changed by the refused request.
        assert [r["path"] for r in app_module._roots_payload()] == [str(footage_root)]


# ---------------------------------------------------------------------------
# /api/footage/remove: stop indexing a folder (POST)
# ---------------------------------------------------------------------------


class TestApiFootageRemove:
    def test_removing_a_tracked_folder_drops_its_clips_and_root(
        self, app_module, isolated_data_dir, footage_root, tmp_path, client, monkeypatch
    ):
        """Removing a tracked folder deletes its clips from the sidecar and
        the vector store, reports how many were removed, and drops the folder
        from `roots`, while leaving other folders' clips intact."""
        sidecar = isolated_data_dir
        # Add a second tracked root so removal leaves at least one behind.
        second = tmp_path / "second_root"
        second.mkdir()
        assert client.post("/api/footage", json={"path": str(second)}).status_code == 200

        # Seed two real clips under the folder we will remove and one under the
        # folder we keep, so we can assert only the removed folder's rows go.
        gone1 = footage_root / "gone1.mp4"
        gone2 = footage_root / "gone2.mp4"
        kept = second / "kept.mp4"
        for p in (gone1, gone2, kept):
            p.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(gone1), folder=".", duration=3.0)
        sidecar.upsert_file(str(gone2), folder=".", duration=3.0)
        sidecar.upsert_file(str(kept), folder=".", duration=3.0)

        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        resp = client.post("/api/footage/remove", json={"path": str(footage_root)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["path"] == str(footage_root)
        assert data["removed_clips"] == 2
        root_paths = [r["path"] for r in data["roots"]]
        assert str(footage_root) not in root_paths
        assert str(second) in root_paths
        # The removed folder's sidecar rows are gone; the kept folder's remain.
        assert sidecar.get_file(str(gone1)) is None
        assert sidecar.get_file(str(gone2)) is None
        assert sidecar.get_file(str(kept)) is not None
        # The store was asked to drop exactly the removed folder's vectors.
        assert set(store.removed_files) == {str(gone1), str(gone2)}

    def test_remove_returns_zero_when_folder_has_no_clips(
        self, app_module, isolated_data_dir, footage_root, tmp_path, client, monkeypatch
    ):
        """Removing a tracked but empty (un-indexed) folder still succeeds and
        drops it from the set, just with removed_clips=0."""
        second = tmp_path / "second_root"
        second.mkdir()
        assert client.post("/api/footage", json={"path": str(second)}).status_code == 200
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post("/api/footage/remove", json={"path": str(second)})

        assert resp.status_code == 200
        data = resp.json()
        assert data["removed_clips"] == 0
        assert str(second) not in [r["path"] for r in data["roots"]]

    def test_removing_untracked_folder_returns_404(
        self, app_module, footage_root, tmp_path, client, monkeypatch
    ):
        other = tmp_path / "never_tracked"
        other.mkdir()
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post("/api/footage/remove", json={"path": str(other)})

        assert resp.status_code == 404

    def test_removing_the_only_tracked_folder_is_refused(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """Brolly always keeps at least one folder. Removing the only tracked
        folder is refused (400), so search never falls back to 'outside the
        footage folder' for every clip and the default folder cannot quietly
        reappear on the next restart. To switch folders, add the new one first,
        then remove the old one."""
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        assert [r["path"] for r in app_module._roots_payload()] == [str(footage_root)]

        resp = client.post("/api/footage/remove", json={"path": str(footage_root)})

        assert resp.status_code == 400
        # The only folder is left tracked, untouched.
        assert [r["path"] for r in app_module._roots_payload()] == [str(footage_root)]

    def test_remove_empty_path_returns_400(
        self, app_module, footage_root, client, monkeypatch
    ):
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post("/api/footage/remove", json={"path": ""})

        assert resp.status_code == 400

    def test_remove_refused_while_reindex_running(
        self, app_module, footage_root, client, monkeypatch
    ):
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        app_module.state.reindex_status["running"] = True
        try:
            resp = client.post("/api/footage/remove", json={"path": str(footage_root)})
        finally:
            app_module.state.reindex_status["running"] = False

        assert resp.status_code == 409
        # The still-tracked folder was not removed by the refused request.
        assert [r["path"] for r in app_module._roots_payload()] == [str(footage_root)]


# ---------------------------------------------------------------------------
# /api/status: reports the tracked footage folders
# ---------------------------------------------------------------------------


class TestApiStatusFootageRoots:
    def test_status_includes_footage_roots(
        self, app_module, footage_root, client, monkeypatch
    ):
        """GET /api/status carries the tracked footage folders (path + exists),
        so the UI can show and health-check the whole set, not just the first
        folder in footage_root."""
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/status")

        assert resp.status_code == 200
        data = resp.json()
        assert "footage_roots" in data
        assert data["footage_roots"] == [{"path": str(footage_root), "exists": True}]


# ---------------------------------------------------------------------------
# /api/search: the `available` flag reflects whether the clip is on disk
# ---------------------------------------------------------------------------


class TestApiSearchAvailability:
    def test_available_true_for_a_real_file_on_disk(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """A hit whose file actually exists on disk is flagged available, so
        the UI leaves the card playable/exportable."""
        sidecar = isolated_data_dir
        real_clip = footage_root / "real.mp4"
        real_clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(real_clip), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [_hit(str(real_clip), 0.0, 3.0, 0.9)])

        resp = client.get("/api/search", params={"q": "q"})

        result = resp.json()["results"][0]
        assert result["file"] == str(real_clip)
        assert result["available"] is True

    def test_available_false_for_a_missing_file(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """A hit whose file is not reachable right now (drive unplugged;
        modeled here by a path with no file on disk) is flagged unavailable,
        so the UI can grey it out and block play/export."""
        sidecar = isolated_data_dir
        missing = footage_root / "missing.mp4"  # never created on disk
        sidecar.upsert_file(str(missing), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [_hit(str(missing), 0.0, 3.0, 0.9)])

        resp = client.get("/api/search", params={"q": "q"})

        result = resp.json()["results"][0]
        assert result["file"] == str(missing)
        assert result["available"] is False

    def test_missing_reason_moved_when_root_connected(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """A missing file whose footage folder is still connected is flagged
        `missing == "moved"`: the drive is fine, the file just isn't there
        anymore, so the UI says "file moved" not "drive not connected"."""
        sidecar = isolated_data_dir
        gone = footage_root / "gone.mp4"  # under a connected root, never created
        sidecar.upsert_file(str(gone), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [_hit(str(gone), 0.0, 3.0, 0.9)])

        result = client.get("/api/search", params={"q": "q"}).json()["results"][0]

        assert result["available"] is False
        assert result["missing"] == "moved"

    def test_missing_reason_offline_when_root_disconnected(
        self, app_module, isolated_data_dir, tmp_path, client, monkeypatch
    ):
        """A missing file under a footage folder whose drive is unplugged is
        flagged `missing == "offline"`, so the UI keeps saying "drive not
        connected" and the clip is never pruned."""
        sidecar = isolated_data_dir
        offline_root = tmp_path / "unplugged_drive"  # never created on disk
        monkeypatch.setattr(app_module, "FOOTAGE_ROOTS", [offline_root])
        clip = offline_root / "clip.mp4"
        sidecar.upsert_file(str(clip), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [_hit(str(clip), 0.0, 3.0, 0.9)])

        result = client.get("/api/search", params={"q": "q"}).json()["results"][0]

        assert result["available"] is False
        assert result["missing"] == "offline"


class TestPruneMissingFiles:
    def test_prunes_moved_clip_under_connected_root(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        """A clip whose file is gone while its folder is connected is dropped
        from both the vector store and the sidecar; a clip that still exists is
        left alone."""
        from webui.tests.test_app import FakeStore  # local FakeStore

        sidecar = isolated_data_dir
        real = footage_root / "here.mp4"
        real.write_bytes(b"bytes")
        ghost = footage_root / "moved_away.mp4"  # never created
        sidecar.upsert_file(str(real), folder=".", duration=3.0)
        sidecar.upsert_file(str(ghost), folder=".", duration=3.0)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        pruned = app_module._prune_missing_files()

        assert pruned == 1
        assert store.removed_files == [str(ghost)]
        remaining = set(sidecar.list_paths())
        assert str(real) in remaining
        assert str(ghost) not in remaining

    def test_keeps_clips_on_a_disconnected_drive(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        """When the only footage folder's drive is unplugged, nothing is
        pruned even though every file is unreachable: an offline clip must come
        back when the drive returns."""
        from webui.tests.test_app import FakeStore

        sidecar = isolated_data_dir
        offline_root = tmp_path / "unplugged"  # never created
        monkeypatch.setattr(app_module, "FOOTAGE_ROOTS", [offline_root])
        clip = offline_root / "clip.mp4"
        sidecar.upsert_file(str(clip), folder=".", duration=3.0)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        pruned = app_module._prune_missing_files()

        assert pruned == 0
        assert store.removed_files == []
        assert str(clip) in set(sidecar.list_paths())

    def test_refuses_to_prune_when_most_of_a_root_vanishes(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        """The safety valve: if most of a connected root's clips read as
        missing at once, that looks like an unreadable drive (mounted but not
        yet listable / Full Disk Access not granted), not a batch of hand-moved
        files -- so nothing is pruned rather than wiping the whole library."""
        from webui.tests.test_app import FakeStore

        sidecar = isolated_data_dir
        real = footage_root / "still_here.mp4"
        real.write_bytes(b"bytes")
        # Three of four clips are gone -> 75% > the 50% ceiling -> refuse.
        ghosts = [footage_root / f"gone{i}.mp4" for i in range(3)]
        sidecar.upsert_file(str(real), folder=".", duration=3.0)
        for g in ghosts:
            sidecar.upsert_file(str(g), folder=".", duration=3.0)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        pruned = app_module._prune_missing_files()

        assert pruned == 0
        assert store.removed_files == []
        assert len(set(sidecar.list_paths())) == 4  # nothing dropped

    def test_keeps_clips_when_root_present_but_unreadable(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        """A root that exists (is_dir True) but can't be listed -- a drive that
        mounted without read access yet -- must never have its clips pruned,
        even a single missing one."""
        from webui.tests.test_app import FakeStore

        sidecar = isolated_data_dir
        ghost = footage_root / "gone.mp4"  # never created
        sidecar.upsert_file(str(ghost), folder=".", duration=3.0)
        # Simulate an unreadable-but-present root.
        monkeypatch.setattr(app_module, "_root_readable", lambda r: False)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        pruned = app_module._prune_missing_files()

        assert pruned == 0
        assert store.removed_files == []
        assert str(ghost) in set(sidecar.list_paths())

    def test_keeps_a_broken_symlink_whose_target_drive_is_offline(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        """A clip that is a symlink under a connected root, pointing at a target
        on an unplugged drive, is offline (comes back with the drive), not
        moved -- lexists sees the link, so it is never pruned as a ghost."""
        from webui.tests.test_app import FakeStore

        sidecar = isolated_data_dir
        link = footage_root / "link.mp4"
        link.symlink_to(footage_root / "nonexistent_target_on_other_drive.mp4")
        sidecar.upsert_file(str(link), folder=".", duration=3.0)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)

        pruned = app_module._prune_missing_files()

        assert pruned == 0
        assert store.removed_files == []
        assert str(link) in set(sidecar.list_paths())


# ---------------------------------------------------------------------------
# /api/search: min_score (hide low-confidence matches) filter
# ---------------------------------------------------------------------------


class TestApiSearchMinScore:
    def test_min_score_hides_weak_matches(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """With min_score set, clips whose best chunk scores below it are
        dropped, so the grid shows only confident matches."""
        sidecar = isolated_data_dir
        strong = footage_root / "strong.mp4"
        weak = footage_root / "weak.mp4"
        for f in (strong, weak):
            f.write_bytes(b"bytes")
        sidecar.upsert_file(str(strong), folder=".", duration=3.0)
        sidecar.upsert_file(str(weak), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [
            _hit(str(strong), 0.0, 3.0, 0.72),
            _hit(str(weak), 0.0, 3.0, 0.31),
        ])

        resp = client.get("/api/search", params={"q": "q", "min_score": "0.4"})

        files = [r["file"] for r in resp.json()["results"]]
        assert str(strong) in files
        assert str(weak) not in files

    def test_no_min_score_keeps_every_match(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """Without min_score the weak match is still returned, so the filter is
        strictly opt-in and default behavior is unchanged."""
        sidecar = isolated_data_dir
        weak = footage_root / "weak.mp4"
        weak.write_bytes(b"bytes")
        sidecar.upsert_file(str(weak), folder=".", duration=3.0)
        _install_fakes(app_module, monkeypatch, [_hit(str(weak), 0.0, 3.0, 0.31)])

        resp = client.get("/api/search", params={"q": "q"})

        assert [r["file"] for r in resp.json()["results"]] == [str(weak)]


# ---------------------------------------------------------------------------
# /api/search: a degenerate chunk embedding must not poison a result
# ---------------------------------------------------------------------------


class TestApiSearchDropsNonFiniteScores:
    """A degenerate chunk embedding yields a NaN cosine distance, so
    store.search returns a hit whose score (1.0 - distance) is NaN. Grouping
    must drop that hit instead of letting it ride into a result's `ranges`,
    where it serialized to a JSON null and crashed the grid (the UI calls
    `score.toFixed(2)` on it). Every score the endpoint emits must be finite."""

    def test_hit_with_nan_score_is_dropped(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        # Same clip, two chunks: one real match and one poisoned by a
        # degenerate embedding. The poisoned chunk was the secondary range
        # reaching the UI as {"score": null}.
        hits = [
            _hit("/videos/a.mp4", 25.0, 37.5, 0.316),
            _hit("/videos/a.mp4", 0.0, 30.0, float("nan")),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "food"})

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        result = results[0]
        assert result["score"] is not None and math.isfinite(result["score"])
        for rng in result["ranges"]:
            assert rng["score"] is not None and math.isfinite(rng["score"]), rng
        # The real match survives; the poisoned chunk is gone.
        assert result["ranges"] == [{"start": 25.0, "end": 37.5, "score": 0.316}]


# ---------------------------------------------------------------------------
# /api/search: default (unfiltered, unscoped) behavior must not change
# ---------------------------------------------------------------------------


class TestApiSearchDefaultBehaviorUnchanged:
    def test_unfiltered_unscoped_search_response_shape(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """The default /api/search?q=... response keeps the documented
        per-hit fields from before this change ({file, filename, start, end,
        duration, score, thumb, preview}) plus the `ranges` list added by
        per-file grouping and the `available` flag added for offline-drive
        clips: {query, results: [{..., ranges, available}]}."""
        sidecar = isolated_data_dir
        sidecar.upsert_file(
            "/videos/a.mp4", folder=".", duration=6.0,
            captured_at="2026-01-01", width=1920, height=1080,
        )
        hits = [_hit("/videos/a.mp4", 1.0, 4.0, 0.87)]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "a dog running", "n": 24})

        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"query", "results"}
        assert data["query"] == "a dog running"
        assert len(data["results"]) == 1
        result = data["results"][0]
        assert set(result.keys()) == {
            "file", "filename", "start", "end", "duration", "score", "thumb", "preview",
            "ranges", "available", "missing", "media_type",
        }
        assert result["file"] == "/videos/a.mp4"
        assert result["filename"] == "a.mp4"
        assert result["start"] == 1.0
        assert result["end"] == 4.0
        assert result["duration"] == 3.0
        assert result["score"] == 0.87
        assert result["ranges"] == [{"start": 1.0, "end": 4.0, "score": 0.87}]
        # The seeded path has no real file on disk, so the card is flagged
        # unavailable (its drive/clip is not reachable right now).
        assert result["available"] is False

    def test_empty_query_returns_empty_results(self, app_module, isolated_data_dir, client, monkeypatch):
        _install_fakes(app_module, monkeypatch, [])
        resp = client.get("/api/search", params={"q": ""})
        assert resp.status_code == 200
        assert resp.json() == {"query": "", "results": []}

    def test_omitting_folder_and_filters_returns_full_candidate_set(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/a.mp4", folder=".", duration=3.0)
        sidecar.upsert_file("/videos/shoot-a/b.mp4", folder="shoot-a", duration=8.0)
        hits = [
            _hit("/videos/a.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/shoot-a/b.mp4", 0.0, 8.0, 0.8),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "anything"})

        assert resp.status_code == 200
        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/a.mp4", "/videos/shoot-a/b.mp4"]

    def test_hit_with_no_sidecar_row_still_returned_for_plain_query(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A clip never touched by the M1 metadata pass has no sidecar row.
        It must still come back for a plain, unfiltered query."""
        hits = [_hit("/videos/unindexed.mp4", 0.0, 2.0, 0.75)]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "anything"})

        assert resp.status_code == 200
        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/unindexed.mp4"]


class TestPhotoSearchIsolation:
    def test_scene_search_media_param_selects_store(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/clip.mp4", folder=".", media_type="video")
        sidecar.upsert_file("/photos/still.jpg", folder=".", media_type="photo")
        monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([_hit("/videos/clip.mp4", 0.0, 4.0, 0.9)]),
        )
        monkeypatch.setattr(
            app_module.state, "photo_store",
            FakeStore([_hit("/photos/still.jpg", 0.0, 0.0, 0.8)]),
        )

        video = client.get("/api/search", params={"q": "boat"})
        photo = client.get("/api/search", params={"q": "boat", "media": "photo"})

        assert [r["file"] for r in video.json()["results"]] == ["/videos/clip.mp4"]
        assert video.json()["results"][0]["media_type"] == "video"
        assert [r["file"] for r in photo.json()["results"]] == ["/photos/still.jpg"]
        assert photo.json()["results"][0]["media_type"] == "photo"
        assert photo.json()["results"][0]["preview"].startswith("/api/file?")

    def test_face_search_respects_media_type(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Alex")
        sidecar.add_person_photo(person_id, _emb_bytes(1.0))
        sidecar.set_person_reference(person_id, embedding=_emb_bytes(1.0), crop=b"c")
        sidecar.upsert_file("/videos/a.mp4", media_type="video")
        sidecar.upsert_file("/photos/a.jpg", media_type="photo")
        _seed_face(sidecar, "/videos/a.mp4", 1.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/photos/a.jpg", 0.0, _emb_bytes(1.0))

        video = client.get("/api/search_face", params={"person_id": person_id})
        photo = client.get(
            "/api/search_face", params={"person_id": person_id, "media": "photo"}
        )
        assert [r["file"] for r in video.json()["results"]] == ["/videos/a.mp4"]
        assert [r["file"] for r in photo.json()["results"]] == ["/photos/a.jpg"]

    def test_folders_endpoint_filters_by_media(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/lib/a.mp4", folder="clips", media_type="video")
        sidecar.upsert_file("/lib/b.jpg", folder="stills", media_type="photo")
        photos = client.get("/api/folders", params={"media": "photo"})
        videos = client.get("/api/folders", params={"media": "video"})
        assert photos.json()["folders"] == ["stills"]
        assert videos.json()["folders"] == ["clips"]


# ---------------------------------------------------------------------------
# /api/search: folder scope
# ---------------------------------------------------------------------------


class TestApiSearchFolderScope:
    def _seed(self, sidecar):
        sidecar.upsert_file("/videos/root.mp4", folder=".", duration=3.0)
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a", duration=3.0)
        sidecar.upsert_file("/videos/shoot-a/day1/a2.mp4", folder="shoot-a/day1", duration=3.0)
        sidecar.upsert_file("/videos/shoot-b/b1.mp4", folder="shoot-b", duration=3.0)

    def _hits(self):
        return [
            _hit("/videos/root.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/shoot-a/a1.mp4", 0.0, 3.0, 0.85),
            _hit("/videos/shoot-a/day1/a2.mp4", 0.0, 3.0, 0.8),
            _hit("/videos/shoot-b/b1.mp4", 0.0, 3.0, 0.75),
        ]

    def test_folder_scope_includes_nested_subfolder(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "folder": "shoot-a"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/a1.mp4", "/videos/shoot-a/day1/a2.mp4"]

    def test_folder_scope_excludes_sibling_and_root(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "folder": "shoot-a"})

        files = {r["file"] for r in resp.json()["results"]}
        assert "/videos/root.mp4" not in files
        assert "/videos/shoot-b/b1.mp4" not in files

    def test_omitting_folder_returns_all(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q"})

        files = {r["file"] for r in resp.json()["results"]}
        assert files == {
            "/videos/root.mp4",
            "/videos/shoot-a/a1.mp4",
            "/videos/shoot-a/day1/a2.mp4",
            "/videos/shoot-b/b1.mp4",
        }

    def test_empty_folder_param_treated_as_whole_library(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "folder": ""})

        assert len(resp.json()["results"]) == 4

    def test_folder_with_no_matches_in_scope_returns_empty(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "folder": "shoot-c-nonexistent"})

        assert resp.status_code == 200
        assert resp.json()["results"] == []

    def test_folder_scope_does_not_exact_prefix_match_similar_names(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """folder="shoot-a" must not accidentally match a sibling folder
        named "shoot-ab" via a naive startswith("shoot-a") string check."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a", duration=3.0)
        sidecar.upsert_file("/videos/shoot-ab/x.mp4", folder="shoot-ab", duration=3.0)
        hits = [
            _hit("/videos/shoot-a/a1.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/shoot-ab/x.mp4", 0.0, 3.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "folder": "shoot-a"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/a1.mp4"]


# ---------------------------------------------------------------------------
# /api/search: duration filter
# ---------------------------------------------------------------------------


class TestApiSearchDurationFilter:
    def _seed_and_hits(self, sidecar):
        sidecar.upsert_file("/videos/short.mp4", folder=".", duration=2.0)
        sidecar.upsert_file("/videos/medium.mp4", folder=".", duration=10.0)
        sidecar.upsert_file("/videos/long.mp4", folder=".", duration=30.0)
        return [
            _hit("/videos/short.mp4", 0.0, 2.0, 0.9),
            _hit("/videos/medium.mp4", 0.0, 10.0, 0.85),
            _hit("/videos/long.mp4", 0.0, 30.0, 0.8),
        ]

    def test_min_dur_excludes_shorter_clips(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_dur": 5.0})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/medium.mp4", "/videos/long.mp4"]

    def test_max_dur_excludes_longer_clips(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "max_dur": 15.0})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/short.mp4", "/videos/medium.mp4"]

    def test_min_and_max_dur_together_bound_a_range(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_dur": 5.0, "max_dur": 15.0})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/medium.mp4"]

    def test_clip_with_no_sidecar_row_dropped_when_duration_filter_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/known.mp4", folder=".", duration=10.0)
        hits = [
            _hit("/videos/known.mp4", 0.0, 10.0, 0.9),
            _hit("/videos/unindexed.mp4", 0.0, 10.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_dur": 1.0})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/known.mp4"]


# ---------------------------------------------------------------------------
# /api/search: shoot-date filter
# ---------------------------------------------------------------------------


class TestApiSearchDateFilter:
    def _seed_and_hits(self, sidecar):
        sidecar.upsert_file("/videos/jan.mp4", folder=".", duration=3.0, captured_at="2026-01-05")
        sidecar.upsert_file("/videos/mar.mp4", folder=".", duration=3.0, captured_at="2026-03-15")
        sidecar.upsert_file("/videos/jun.mp4", folder=".", duration=3.0, captured_at="2026-06-20")
        return [
            _hit("/videos/jan.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/mar.mp4", 0.0, 3.0, 0.85),
            _hit("/videos/jun.mp4", 0.0, 3.0, 0.8),
        ]

    def test_after_excludes_earlier_clips(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "after": "2026-02-01"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/mar.mp4", "/videos/jun.mp4"]

    def test_before_excludes_later_clips(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "before": "2026-04-01"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/jan.mp4", "/videos/mar.mp4"]

    def test_after_and_before_together_bound_a_range(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get(
            "/api/search", params={"q": "q", "after": "2026-02-01", "before": "2026-04-01"}
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/mar.mp4"]

    def test_date_boundaries_are_inclusive(self, app_module, isolated_data_dir, client, monkeypatch):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get(
            "/api/search", params={"q": "q", "after": "2026-01-05", "before": "2026-01-05"}
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/jan.mp4"]

    def test_clip_with_no_captured_at_dropped_when_date_filter_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/dated.mp4", folder=".", duration=3.0, captured_at="2026-03-15")
        sidecar.upsert_file("/videos/undated.mp4", folder=".", duration=3.0, captured_at=None)
        hits = [
            _hit("/videos/dated.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/undated.mp4", 0.0, 3.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "after": "2026-01-01"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/dated.mp4"]

    def test_clip_with_no_captured_at_kept_when_no_date_filter_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/undated.mp4", folder=".", duration=3.0, captured_at=None)
        hits = [_hit("/videos/undated.mp4", 0.0, 3.0, 0.9)]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/undated.mp4"]


# ---------------------------------------------------------------------------
# /api/search: resolution filter
# ---------------------------------------------------------------------------


class TestApiSearchResolutionFilter:
    def _seed_and_hits(self, sidecar):
        sidecar.upsert_file("/videos/sd.mp4", folder=".", duration=3.0, width=854, height=480)
        sidecar.upsert_file("/videos/hd.mp4", folder=".", duration=3.0, width=1920, height=1080)
        sidecar.upsert_file("/videos/uhd.mp4", folder=".", duration=3.0, width=3840, height=2160)
        return [
            _hit("/videos/sd.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/hd.mp4", 0.0, 3.0, 0.85),
            _hit("/videos/uhd.mp4", 0.0, 3.0, 0.8),
        ]

    def test_min_res_excludes_lower_resolution_clips(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_res": 1080})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/hd.mp4", "/videos/uhd.mp4"]

    def test_min_res_is_inclusive_at_exact_height(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        hits = self._seed_and_hits(sidecar)
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_res": 2160})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/uhd.mp4"]

    def test_clip_with_no_height_dropped_when_resolution_filter_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/known.mp4", folder=".", duration=3.0, height=1080)
        sidecar.upsert_file("/videos/unknown_res.mp4", folder=".", duration=3.0, height=None)
        hits = [
            _hit("/videos/known.mp4", 0.0, 3.0, 0.9),
            _hit("/videos/unknown_res.mp4", 0.0, 3.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_res": 720})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/known.mp4"]


# ---------------------------------------------------------------------------
# /api/search: combining folder scope with filters
# ---------------------------------------------------------------------------


class TestApiSearchCombinedFolderAndFilters:
    def test_folder_scope_and_duration_filter_both_apply(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/short.mp4", folder="shoot-a", duration=2.0)
        sidecar.upsert_file("/videos/shoot-a/long.mp4", folder="shoot-a", duration=20.0)
        sidecar.upsert_file("/videos/shoot-b/long.mp4", folder="shoot-b", duration=20.0)
        hits = [
            _hit("/videos/shoot-a/short.mp4", 0.0, 2.0, 0.9),
            _hit("/videos/shoot-a/long.mp4", 0.0, 20.0, 0.85),
            _hit("/videos/shoot-b/long.mp4", 0.0, 20.0, 0.8),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get(
            "/api/search", params={"q": "q", "folder": "shoot-a", "min_dur": 5.0}
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/long.mp4"]

    def test_folder_scope_with_resolution_and_date_filter_all_apply(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        # Matches everything.
        sidecar.upsert_file(
            "/videos/shoot-a/match.mp4", folder="shoot-a", duration=5.0,
            captured_at="2026-05-01", height=1080,
        )
        # Wrong folder.
        sidecar.upsert_file(
            "/videos/shoot-b/wrong_folder.mp4", folder="shoot-b", duration=5.0,
            captured_at="2026-05-01", height=1080,
        )
        # Right folder, resolution too low.
        sidecar.upsert_file(
            "/videos/shoot-a/low_res.mp4", folder="shoot-a", duration=5.0,
            captured_at="2026-05-01", height=480,
        )
        # Right folder, wrong date.
        sidecar.upsert_file(
            "/videos/shoot-a/wrong_date.mp4", folder="shoot-a", duration=5.0,
            captured_at="2020-01-01", height=1080,
        )
        hits = [
            _hit("/videos/shoot-a/match.mp4", 0.0, 5.0, 0.95),
            _hit("/videos/shoot-b/wrong_folder.mp4", 0.0, 5.0, 0.9),
            _hit("/videos/shoot-a/low_res.mp4", 0.0, 5.0, 0.85),
            _hit("/videos/shoot-a/wrong_date.mp4", 0.0, 5.0, 0.8),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get(
            "/api/search",
            params={
                "q": "q",
                "folder": "shoot-a",
                "min_res": 1080,
                "after": "2026-01-01",
            },
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/match.mp4"]

    def test_clearing_all_filters_returns_full_candidate_set(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file(
            "/videos/a.mp4", folder="shoot-a", duration=2.0,
            captured_at="2020-01-01", height=480,
        )
        sidecar.upsert_file(
            "/videos/b.mp4", folder="shoot-b", duration=30.0,
            captured_at="2026-06-01", height=2160,
        )
        hits = [
            _hit("/videos/a.mp4", 0.0, 2.0, 0.9),
            _hit("/videos/b.mp4", 0.0, 30.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        # No folder, no filters: the full candidate set comes back.
        resp = client.get("/api/search", params={"q": "q"})

        files = {r["file"] for r in resp.json()["results"]}
        assert files == {"/videos/a.mp4", "/videos/b.mp4"}


# ---------------------------------------------------------------------------
# /api/search: over-fetch so post-filtering still returns up to n
# ---------------------------------------------------------------------------


class TestApiSearchOverfetchTrimsToN:
    def test_filtered_results_still_trimmed_to_n(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Seed far more matching candidates than n, with a filter active
        that all of them pass, and confirm the endpoint still returns
        exactly n results, not the whole over-fetched candidate set."""
        sidecar = isolated_data_dir
        hits = []
        for i in range(50):
            path = f"/videos/clip{i:03d}.mp4"
            sidecar.upsert_file(path, folder=".", duration=10.0)
            hits.append(_hit(path, 0.0, 10.0, 0.9 - i * 0.001))
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "n": 5, "min_dur": 1.0})

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 5
        # Trimming keeps the highest-scoring candidates, in score order.
        assert [r["file"] for r in results] == [
            f"/videos/clip{i:03d}.mp4" for i in range(5)
        ]

    def test_store_search_is_called_with_more_than_n_when_a_filter_is_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """The store must be asked for more than n candidates when a filter
        is active, so post-filter trimming can still fill up to n."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/a.mp4", folder=".", duration=10.0)

        captured_n_results = {}

        class RecordingStore(FakeStore):
            def search(self, query_embedding, n_results=5):
                captured_n_results["value"] = n_results
                return super().search(query_embedding, n_results)

        monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
        monkeypatch.setattr(
            app_module.state, "store", RecordingStore([_hit("/videos/a.mp4", 0.0, 10.0, 0.9)])
        )

        client.get("/api/search", params={"q": "q", "n": 5, "min_dur": 1.0})

        assert captured_n_results["value"] > 5

    def test_store_search_overfetches_even_with_no_filter_or_folder_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Per-file grouping runs unconditionally (M2.2), and it can drop
        candidates down to fewer than n file results all on its own, e.g.
        several of the top n chunks sharing one clip. So even the default,
        unscoped, unfiltered path must still over-fetch, the same as an
        active filter would, rather than asking the store for exactly n."""
        captured_n_results = {}

        class RecordingStore(FakeStore):
            def search(self, query_embedding, n_results=5):
                captured_n_results["value"] = n_results
                return super().search(query_embedding, n_results)

        monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
        monkeypatch.setattr(app_module.state, "store", RecordingStore([]))

        client.get("/api/search", params={"q": "q", "n": 5})

        assert captured_n_results["value"] > 5


# ---------------------------------------------------------------------------
# /api/search: per-file grouping (M2.2)
# ---------------------------------------------------------------------------


class TestApiSearchPerFileGrouping:
    def test_multiple_chunk_hits_for_same_file_collapse_to_one_result(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A file that matched at three different moments must appear once,
        with `ranges` holding every matched chunk sorted best score first,
        and the primary start/end/score taken from the best-scoring chunk."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/multi.mp4", folder=".", duration=30.0)
        hits = [
            _hit("/videos/multi.mp4", 10.0, 13.0, 0.7),
            _hit("/videos/multi.mp4", 1.0, 4.0, 0.92),
            _hit("/videos/multi.mp4", 20.0, 22.0, 0.81),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q"})

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        result = results[0]
        assert result["file"] == "/videos/multi.mp4"
        assert result["start"] == 1.0
        assert result["end"] == 4.0
        assert result["score"] == 0.92
        assert result["duration"] == 3.0
        assert result["ranges"] == [
            {"start": 1.0, "end": 4.0, "score": 0.92},
            {"start": 20.0, "end": 22.0, "score": 0.81},
            {"start": 10.0, "end": 13.0, "score": 0.7},
        ]

    def test_single_chunk_file_has_a_single_entry_ranges_list(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/one.mp4", folder=".", duration=5.0)
        hits = [_hit("/videos/one.mp4", 0.0, 5.0, 0.6)]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q"})

        result = resp.json()["results"][0]
        assert result["ranges"] == [{"start": 0.0, "end": 5.0, "score": 0.6}]

    def test_thumb_uses_best_ranges_midpoint(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """thumb keeps using the best matched range's midpoint, same as a
        single-chunk result before this change, just computed from the best
        of several ranges instead of the file's only chunk."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/multi.mp4", folder=".", duration=30.0)
        hits = [
            _hit("/videos/multi.mp4", 10.0, 13.0, 0.7),
            _hit("/videos/multi.mp4", 2.0, 6.0, 0.95),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q"})

        result = resp.json()["results"][0]
        # Best range is 2.0-6.0, midpoint 4.0.
        assert "t=4.00" in result["thumb"]

    def test_per_file_ranking_and_trim_to_n_files_not_n_chunks(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Seed more distinct files than n, each with multiple chunk hits, and
        confirm the endpoint returns exactly n FILE results (not n chunks),
        ordered by each file's best score, descending."""
        sidecar = isolated_data_dir
        hits = []
        for i in range(8):
            path = f"/videos/clip{i:03d}.mp4"
            sidecar.upsert_file(path, folder=".", duration=10.0)
            best_score = 0.9 - i * 0.05
            # Two chunks per file so grouping is exercised, not just single-hit passthrough.
            hits.append(_hit(path, 0.0, 3.0, best_score))
            hits.append(_hit(path, 5.0, 7.0, best_score - 0.1))

        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "n": 3})

        results = resp.json()["results"]
        assert len(results) == 3
        assert [r["file"] for r in results] == [
            "/videos/clip000.mp4", "/videos/clip001.mp4", "/videos/clip002.mp4",
        ]

    def test_folder_scope_composes_with_per_file_grouping(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A folder scope must still drop out-of-scope files after grouping,
        and an in-scope file's multiple chunk hits must still collapse."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/in.mp4", folder="shoot-a", duration=10.0)
        sidecar.upsert_file("/videos/shoot-b/out.mp4", folder="shoot-b", duration=10.0)
        hits = [
            _hit("/videos/shoot-a/in.mp4", 0.0, 2.0, 0.7),
            _hit("/videos/shoot-a/in.mp4", 5.0, 7.0, 0.9),
            _hit("/videos/shoot-b/out.mp4", 0.0, 2.0, 0.95),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "folder": "shoot-a"})

        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0]["file"] == "/videos/shoot-a/in.mp4"
        assert results[0]["score"] == 0.9
        assert len(results[0]["ranges"]) == 2

    def test_duration_filter_composes_with_per_file_grouping(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/short.mp4", folder=".", duration=2.0)
        sidecar.upsert_file("/videos/long.mp4", folder=".", duration=20.0)
        hits = [
            _hit("/videos/short.mp4", 0.0, 1.0, 0.95),
            _hit("/videos/long.mp4", 0.0, 3.0, 0.8),
            _hit("/videos/long.mp4", 8.0, 10.0, 0.6),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "min_dur": 5.0})

        results = resp.json()["results"]
        assert [r["file"] for r in results] == ["/videos/long.mp4"]
        assert len(results[0]["ranges"]) == 2


# ---------------------------------------------------------------------------
# _hamming: bit distance between two dHash hex strings
# ---------------------------------------------------------------------------


class TestHamming:
    def test_identical_strings_have_zero_distance(self, app_module):
        assert app_module._hamming("ffffffffffffffff", "ffffffffffffffff") == 0

    def test_one_bit_difference(self, app_module):
        assert app_module._hamming("ffffffffffffffff", "fffffffffffffffe") == 1

    def test_completely_opposite_bits(self, app_module):
        assert app_module._hamming("ffffffffffffffff", "0000000000000000") == 64

    def test_known_partial_distance(self, app_module):
        assert app_module._hamming("00000000000000ff", "ff00000000000000") == 16

    def test_missing_phash_is_not_groupable(self, app_module):
        """A None phash never matches anything, including another None,
        since there is nothing to compare; callers must treat this as
        'not groupable' rather than a valid zero-distance comparison."""
        assert app_module._hamming(None, "ffffffffffffffff") is None
        assert app_module._hamming("ffffffffffffffff", None) is None
        assert app_module._hamming(None, None) is None

    def test_empty_phash_is_not_groupable(self, app_module):
        assert app_module._hamming("", "ffffffffffffffff") is None
        assert app_module._hamming("ffffffffffffffff", "") is None


# ---------------------------------------------------------------------------
# /api/search: group=true duplicate/best-take clustering (M2.2)
# ---------------------------------------------------------------------------


class TestApiSearchDuplicateGrouping:
    # near_a and near_b differ by 3 bits (within DUP_HAMMING_THRESHOLD=10);
    # far differs from both by roughly 53-54 bits (well outside it).
    NEAR_A = "a1b2c3d4e5f60718"
    NEAR_B = "a1b2c3d4e5f6071f"
    FAR = "5e4d3c2b1a0f9e8d"

    def _seed(self, sidecar):
        sidecar.upsert_file("/videos/take1.mp4", folder=".", duration=5.0, phash=self.NEAR_A)
        sidecar.upsert_file("/videos/take2.mp4", folder=".", duration=5.0, phash=self.NEAR_B)
        sidecar.upsert_file("/videos/different.mp4", folder=".", duration=5.0, phash=self.FAR)

    def _hits(self):
        return [
            _hit("/videos/take1.mp4", 0.0, 5.0, 0.95),
            _hit("/videos/take2.mp4", 0.0, 5.0, 0.9),
            _hit("/videos/different.mp4", 0.0, 5.0, 0.85),
        ]

    def test_group_false_returns_every_file_uncollapsed(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "group": "false"})

        results = resp.json()["results"]
        assert len(results) == 3
        for r in results:
            assert "takes" not in r

    def test_group_true_collapses_near_duplicate_takes(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "group": "true"})

        results = resp.json()["results"]
        assert len(results) == 2

        representative = next(r for r in results if r["file"] == "/videos/take1.mp4")
        assert representative["take_count"] == 2
        assert representative["score"] == 0.95
        take_files = [t["file"] for t in representative["takes"]]
        assert take_files == ["/videos/take2.mp4"]

        far_result = next(r for r in results if r["file"] == "/videos/different.mp4")
        assert far_result.get("take_count", 1) == 1
        assert "takes" not in far_result or far_result["takes"] == []

    def test_group_true_representative_is_the_highest_scoring_take(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """The representative is whichever take scores highest for the
        CURRENT query, not a fixed file. Swap the scores of take1/take2 and
        confirm take2 becomes the representative."""
        sidecar = isolated_data_dir
        self._seed(sidecar)
        hits = [
            _hit("/videos/take1.mp4", 0.0, 5.0, 0.7),
            _hit("/videos/take2.mp4", 0.0, 5.0, 0.99),
            _hit("/videos/different.mp4", 0.0, 5.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "group": "true"})

        results = resp.json()["results"]
        representative = next(r for r in results if r["take_count"] == 2)
        assert representative["file"] == "/videos/take2.mp4"
        assert [t["file"] for t in representative["takes"]] == ["/videos/take1.mp4"]

    def test_group_true_takes_entries_have_compact_shape(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        self._seed(sidecar)
        _install_fakes(app_module, monkeypatch, self._hits())

        resp = client.get("/api/search", params={"q": "q", "group": "true"})

        representative = next(
            r for r in resp.json()["results"] if r["file"] == "/videos/take1.mp4"
        )
        take = representative["takes"][0]
        assert {"file", "filename", "score", "thumb", "preview"} <= set(take.keys())
        assert take["file"] == "/videos/take2.mp4"
        assert take["filename"] == "take2.mp4"
        # A take carries its own availability so the UI can gate play/drag on
        # each take's drive, not just the representative clip's.
        assert "available" in take

    def test_group_true_missing_phash_never_clusters(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Two files with no phash at all must never collapse together, even
        though a naive comparison of two Nones (or two empty strings) could
        be mistaken for a zero Hamming distance."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/nohash1.mp4", folder=".", duration=5.0, phash=None)
        sidecar.upsert_file("/videos/nohash2.mp4", folder=".", duration=5.0, phash=None)
        hits = [
            _hit("/videos/nohash1.mp4", 0.0, 5.0, 0.9),
            _hit("/videos/nohash2.mp4", 0.0, 5.0, 0.85),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get("/api/search", params={"q": "q", "group": "true"})

        results = resp.json()["results"]
        assert len(results) == 2
        for r in results:
            assert r.get("take_count", 1) == 1

    def test_group_true_composes_with_folder_scope(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Duplicate clustering runs on the already-filtered, already-scoped
        result set: a file outside the folder scope must never appear in
        another in-scope file's `takes`, even if their phashes are near."""
        sidecar = isolated_data_dir
        sidecar.upsert_file(
            "/videos/shoot-a/take1.mp4", folder="shoot-a", duration=5.0, phash=self.NEAR_A,
        )
        sidecar.upsert_file(
            "/videos/shoot-b/take2.mp4", folder="shoot-b", duration=5.0, phash=self.NEAR_B,
        )
        hits = [
            _hit("/videos/shoot-a/take1.mp4", 0.0, 5.0, 0.95),
            _hit("/videos/shoot-b/take2.mp4", 0.0, 5.0, 0.9),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.get(
            "/api/search", params={"q": "q", "folder": "shoot-a", "group": "true"}
        )

        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0]["file"] == "/videos/shoot-a/take1.mp4"
        assert results[0].get("take_count", 1) == 1


# ---------------------------------------------------------------------------
# /api/search_image: search by reference image (M2.3)
# ---------------------------------------------------------------------------


class TestApiSearchImage:
    def test_valid_image_returns_grouped_results(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A supported image upload is embedded locally and routed through
        the same grouped-result pipeline as /api/search, so the response
        shape matches text search exactly."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/a.mp4", folder=".", duration=6.0)
        hits = [_hit("/videos/a.mp4", 1.0, 4.0, 0.77)]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.post(
            "/api/search_image",
            files={"file": ("reference.png", _tiny_png_bytes(), "image/png")},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"query", "results"}
        assert len(data["results"]) == 1
        result = data["results"][0]
        assert set(result.keys()) == {
            "file", "filename", "start", "end", "duration", "score", "thumb", "preview",
            "ranges", "available", "missing", "media_type",
        }
        assert result["file"] == "/videos/a.mp4"
        assert result["score"] == 0.77

    def test_query_field_reflects_uploaded_filename(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fakes(app_module, monkeypatch, [])

        resp = client.post(
            "/api/search_image",
            files={"file": ("my-reference.png", _tiny_png_bytes(), "image/png")},
        )

        assert resp.status_code == 200
        assert "my-reference.png" in resp.json()["query"]

    def test_embed_image_receives_a_real_temp_file_then_it_is_removed(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """embed_image must be called with a path to a real file on disk (so
        the model can actually load it), and that temp file must be deleted
        afterward so no upload lingers on disk once the request completes."""
        import os

        seen_paths = []

        class RecordingEmbedder(FakeEmbedder):
            def embed_image(self, image_path: str, verbose: bool = False) -> list[float]:
                assert os.path.exists(image_path)
                seen_paths.append(image_path)
                return [0.4, 0.5, 0.6]

        monkeypatch.setattr(app_module.state, "embedder", RecordingEmbedder())
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post(
            "/api/search_image",
            files={"file": ("reference.png", _tiny_png_bytes(), "image/png")},
        )

        assert resp.status_code == 200
        assert len(seen_paths) == 1
        assert not os.path.exists(seen_paths[0])

    def test_unsupported_upload_rejected_with_400_and_runs_no_search(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A non-image upload (a .txt payload here) must be rejected before
        any embedding or search happens."""
        called = {"embed_image": False}

        class TrackingEmbedder(FakeEmbedder):
            def embed_image(self, image_path: str, verbose: bool = False) -> list[float]:
                called["embed_image"] = True
                return super().embed_image(image_path)

        monkeypatch.setattr(app_module.state, "embedder", TrackingEmbedder())
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post(
            "/api/search_image",
            files={"file": ("notes.txt", b"just some plain text", "text/plain")},
        )

        assert resp.status_code == 400
        assert called["embed_image"] is False

    def test_unsupported_extension_with_missing_content_type_still_rejected(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Validation also falls back to the filename suffix, so an upload
        with no usable content type is still correctly rejected."""
        called = {"embed_image": False}

        class TrackingEmbedder(FakeEmbedder):
            def embed_image(self, image_path: str, verbose: bool = False) -> list[float]:
                called["embed_image"] = True
                return super().embed_image(image_path)

        monkeypatch.setattr(app_module.state, "embedder", TrackingEmbedder())
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.post(
            "/api/search_image",
            files={"file": ("archive.zip", b"PK\x03\x04fake zip bytes", "application/octet-stream")},
        )

        assert resp.status_code == 400
        assert called["embed_image"] is False

    def test_supported_extension_accepted_even_with_generic_content_type(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A supported file extension (.jpg here) is accepted even when the
        browser/client sends a generic content type, since validation checks
        content type OR extension, not both."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/a.mp4", folder=".", duration=6.0)
        _install_fakes(app_module, monkeypatch, [_hit("/videos/a.mp4", 0.0, 3.0, 0.5)])

        resp = client.post(
            "/api/search_image",
            files={
                "file": ("reference.jpg", _tiny_png_bytes(), "application/octet-stream"),
            },
        )

        assert resp.status_code == 200

    def test_folder_and_filter_params_apply_to_image_search(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """/api/search_image accepts the same optional folder/filter/group
        params as /api/search and routes them through the same helpers."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/in.mp4", folder="shoot-a", duration=5.0)
        sidecar.upsert_file("/videos/shoot-b/out.mp4", folder="shoot-b", duration=5.0)
        hits = [
            _hit("/videos/shoot-a/in.mp4", 0.0, 5.0, 0.9),
            _hit("/videos/shoot-b/out.mp4", 0.0, 5.0, 0.95),
        ]
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.post(
            "/api/search_image",
            data={"folder": "shoot-a"},
            files={"file": ("reference.png", _tiny_png_bytes(), "image/png")},
        )

        assert resp.status_code == 200
        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/in.mp4"]

    def test_n_param_trims_grouped_results(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        hits = []
        for i in range(5):
            path = f"/videos/clip{i:03d}.mp4"
            sidecar.upsert_file(path, folder=".", duration=5.0)
            hits.append(_hit(path, 0.0, 5.0, 0.9 - i * 0.01))
        _install_fakes(app_module, monkeypatch, hits)

        resp = client.post(
            "/api/search_image",
            data={"n": "2"},
            files={"file": ("reference.png", _tiny_png_bytes(), "image/png")},
        )

        assert resp.status_code == 200
        assert len(resp.json()["results"]) == 2


# ---------------------------------------------------------------------------
# /api/similar: find similar clips to an existing result (M2.3)
# ---------------------------------------------------------------------------


class TestApiSimilar:
    def test_seeded_chunk_returns_grouped_results_excluding_own_file(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """The query clip's own file must never appear in its own find
        similar results, since it would otherwise be the trivial top hit."""
        sidecar = isolated_data_dir
        query_file = footage_root / "query.mp4"
        query_file.write_bytes(b"fake video bytes")
        other_file = footage_root / "other.mp4"
        other_file.write_bytes(b"fake video bytes")

        sidecar.upsert_file(str(query_file), folder=".", duration=6.0)
        sidecar.upsert_file(str(other_file), folder=".", duration=6.0)

        seeded_embedding = [0.9, 0.1, 0.0]
        hits = [
            _hit(str(query_file), 2.0, 5.0, 1.0),
            _hit(str(other_file), 0.0, 3.0, 0.82),
        ]
        _install_fakes(
            app_module, monkeypatch, hits,
            chunk_embeddings={(str(query_file), 2.0): seeded_embedding},
        )

        resp = client.get(
            "/api/similar", params={"file": str(query_file), "start": 2.0},
        )

        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"query", "results"}
        files = [r["file"] for r in data["results"]]
        assert files == [str(other_file)]
        assert str(query_file) not in files

    def test_result_shape_matches_standard_grouped_results(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        query_file = footage_root / "query.mp4"
        query_file.write_bytes(b"fake video bytes")
        other_file = footage_root / "other.mp4"
        other_file.write_bytes(b"fake video bytes")

        sidecar.upsert_file(str(query_file), folder=".", duration=6.0)
        sidecar.upsert_file(str(other_file), folder=".", duration=6.0)

        hits = [_hit(str(other_file), 1.0, 4.0, 0.7)]
        _install_fakes(
            app_module, monkeypatch, hits,
            chunk_embeddings={(str(query_file), 0.0): [0.5, 0.5, 0.5]},
        )

        resp = client.get("/api/similar", params={"file": str(query_file), "start": 0.0})

        assert resp.status_code == 200
        result = resp.json()["results"][0]
        assert set(result.keys()) == {
            "file", "filename", "start", "end", "duration", "score", "thumb", "preview",
            "ranges", "available", "missing", "media_type",
        }

    def test_query_field_notes_it_is_a_similarity_search(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        query_file = footage_root / "reference-clip.mp4"
        query_file.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(query_file), folder=".", duration=6.0)

        _install_fakes(
            app_module, monkeypatch, [],
            chunk_embeddings={(str(query_file), 0.0): [0.5, 0.5, 0.5]},
        )

        resp = client.get("/api/similar", params={"file": str(query_file), "start": 0.0})

        assert resp.status_code == 200
        query_text = resp.json()["query"]
        assert "reference-clip.mp4" in query_text
        assert "-" * 3 not in query_text  # no em dash / triple-hyphen stand-in

    def test_folder_and_filter_params_apply(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        query_file = footage_root / "query.mp4"
        query_file.write_bytes(b"fake video bytes")
        in_scope = footage_root / "in.mp4"
        in_scope.write_bytes(b"fake video bytes")
        out_of_scope = footage_root / "out.mp4"
        out_of_scope.write_bytes(b"fake video bytes")

        sidecar.upsert_file(str(query_file), folder="shoot-a", duration=6.0)
        sidecar.upsert_file(str(in_scope), folder="shoot-a", duration=6.0)
        sidecar.upsert_file(str(out_of_scope), folder="shoot-b", duration=6.0)

        hits = [
            _hit(str(in_scope), 0.0, 3.0, 0.9),
            _hit(str(out_of_scope), 0.0, 3.0, 0.95),
        ]
        _install_fakes(
            app_module, monkeypatch, hits,
            chunk_embeddings={(str(query_file), 0.0): [0.5, 0.5, 0.5]},
        )

        resp = client.get(
            "/api/similar",
            params={"file": str(query_file), "start": 0.0, "folder": "shoot-a"},
        )

        assert resp.status_code == 200
        files = [r["file"] for r in resp.json()["results"]]
        assert files == [str(in_scope)]

    def test_unknown_chunk_returns_404(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        query_file = footage_root / "query.mp4"
        query_file.write_bytes(b"fake video bytes")
        isolated_data_dir.upsert_file(str(query_file), folder=".", duration=6.0)
        _install_fakes(app_module, monkeypatch, [])  # no chunk_embeddings seeded

        resp = client.get(
            "/api/similar", params={"file": str(query_file), "start": 123.0},
        )

        assert resp.status_code == 404

    def test_file_outside_footage_root_returns_403(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fakes(app_module, monkeypatch, [])

        resp = client.get(
            "/api/similar", params={"file": "/etc/passwd", "start": 0.0},
        )

        assert resp.status_code == 403


# ---------------------------------------------------------------------------
# /api/highlights: query-less distinctive-clip surfacing (M2.4)
# ---------------------------------------------------------------------------


def _highlight(source_file: str, start: float, end: float, score: float) -> dict:
    """A canned rank_highlights() result dict, in the shape that function
    actually returns: source_file/start_time/end_time/similarity_score."""
    return {
        "source_file": source_file,
        "start_time": start,
        "end_time": end,
        "similarity_score": score,
    }


class RecordingRankHighlights:
    """A fake standing in for rank_highlights: returns a canned result list
    and records every kwarg it was called with (particularly source_files),
    so a test can assert on what the endpoint passed through."""

    def __init__(self, results: list[dict]):
        self._results = results
        self.calls: list[dict] = []

    def __call__(self, store, **kwargs) -> list[dict]:
        self.calls.append(kwargs)
        return self._results


class TestApiHighlights:
    def test_maps_canned_results_to_standard_card_shape(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Each rank_highlights dict (source_file/start_time/end_time/
        similarity_score) must map onto the same card shape /api/search
        returns, with similarity_score becoming score."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/a.mp4", folder=".", duration=6.0)
        fake_rank = RecordingRankHighlights([_highlight("/videos/a.mp4", 1.0, 4.0, 0.83)])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights")

        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"results"}
        assert len(data["results"]) == 1
        result = data["results"][0]
        assert set(result.keys()) == {
            "file", "filename", "start", "end", "duration", "score", "thumb", "preview",
            "ranges", "available", "missing", "media_type",
        }
        assert result["file"] == "/videos/a.mp4"
        assert result["filename"] == "a.mp4"
        assert result["start"] == 1.0
        assert result["end"] == 4.0
        assert result["duration"] == 3.0
        assert result["score"] == 0.83

    def test_no_query_field_in_response(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Highlights is query-less: unlike /api/search, the response has no
        `query` field."""
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights")

        assert resp.status_code == 200
        assert "query" not in resp.json()

    def test_empty_results_returns_empty_list_not_error(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """When rank_highlights returns [] (empty index, or folder too small
        to rank), the endpoint must return {"results": []}, not error."""
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights")

        assert resp.status_code == 200
        assert resp.json() == {"results": []}

    def test_n_and_method_params_are_forwarded(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights", params={"n": 10, "method": "lof"})

        assert resp.status_code == 200
        assert fake_rank.calls[0]["count"] == 10
        assert fake_rank.calls[0]["method"] == "lof"

    def test_default_params_used_when_omitted(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights")

        assert resp.status_code == 200
        assert fake_rank.calls[0]["count"] == 24
        assert fake_rank.calls[0]["method"] == "knn"

    def test_no_folder_passes_source_files_none(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Whole-library highlights: no folder scope means source_files=None
        is passed through to rank_highlights, unrestricted."""
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([], source_files=["/videos/a.mp4", "/videos/b.mp4"]),
        )

        resp = client.get("/api/highlights")

        assert resp.status_code == 200
        assert fake_rank.calls[0]["source_files"] is None

    def test_empty_folder_param_treated_as_whole_library(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([], source_files=["/videos/a.mp4"]),
        )

        resp = client.get("/api/highlights", params={"folder": ""})

        assert resp.status_code == 200
        assert fake_rank.calls[0]["source_files"] is None

    def test_folder_scope_restricts_source_files_to_in_scope_clips(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """Seed sidecar rows across folders and a store whose get_stats()
        reports all indexed source files; the endpoint must resolve that
        down to exactly the in-scope subset and pass it as source_files."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/root.mp4", folder=".")
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/day1/a2.mp4", folder="shoot-a/day1")
        sidecar.upsert_file("/videos/shoot-b/b1.mp4", folder="shoot-b")

        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([], source_files=[
                "/videos/root.mp4", "/videos/shoot-a/a1.mp4",
                "/videos/shoot-a/day1/a2.mp4", "/videos/shoot-b/b1.mp4",
            ]),
        )

        resp = client.get("/api/highlights", params={"folder": "shoot-a"})

        assert resp.status_code == 200
        passed = fake_rank.calls[0]["source_files"]
        assert passed == {"/videos/shoot-a/a1.mp4", "/videos/shoot-a/day1/a2.mp4"}

    def test_folder_scope_ignores_source_file_missing_sidecar_row(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """A source_file the store knows about but the sidecar has no row
        for (e.g. indexed before the M1 metadata pass reached it) must be
        skipped rather than crashing the folder-scope lookup."""
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/known.mp4", folder="shoot-a")
        # "/videos/shoot-a/unknown.mp4" is in the store's source_files but
        # deliberately has no sidecar row.

        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([], source_files=[
                "/videos/shoot-a/known.mp4", "/videos/shoot-a/unknown.mp4",
            ]),
        )

        resp = client.get("/api/highlights", params={"folder": "shoot-a"})

        assert resp.status_code == 200
        assert fake_rank.calls[0]["source_files"] == {"/videos/shoot-a/known.mp4"}

    def test_folder_with_no_matches_returns_empty(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")

        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(
            app_module.state, "store",
            FakeStore([], source_files=["/videos/shoot-a/a1.mp4"]),
        )

        resp = client.get("/api/highlights", params={"folder": "shoot-c-nonexistent"})

        assert resp.status_code == 200
        assert resp.json() == {"results": []}
        assert fake_rank.calls[0]["source_files"] == set()

    def test_invalid_method_returns_422_and_does_not_call_rank_highlights(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """An invalid method param must be rejected with HTTP 422 before
        rank_highlights is called, so the endpoint returns a clean client error
        instead of an unhandled 500."""
        fake_rank = RecordingRankHighlights([])
        monkeypatch.setattr(app_module, "rank_highlights", fake_rank)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))

        resp = client.get("/api/highlights", params={"method": "bogus"})

        assert resp.status_code == 422
        assert "method must be one of" in resp.json()["detail"]
        assert len(fake_rank.calls) == 0


# ---------------------------------------------------------------------------
# /api/search_text: lexical search over OCR and transcript segments (M3.3)
# ---------------------------------------------------------------------------


class TestApiSearchTextBasicMatching:
    def test_ocr_source_returns_clip_with_matching_segment(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="Booth 12 Acme Corp"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "booth"
        assert data["source"] == "ocr"
        assert len(data["results"]) == 1
        result = data["results"][0]
        assert result["file"] == "/videos/booth.mp4"
        assert result["start"] == 2.0
        assert result["end"] == 4.0

    def test_clip_matching_at_two_moments_surfaces_both_in_ranges_and_matched(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=20.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="Booth 12"
        )
        sidecar.add_segment(
            "/videos/booth.mp4", start=15.0, end=17.0, source="ocr", text="Booth exit sign"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        result = results[0]
        assert len(result["ranges"]) == 2
        starts_in_ranges = {r["start"] for r in result["ranges"]}
        assert starts_in_ranges == {2.0, 15.0}
        assert len(result["matched"]) == 2
        starts_in_matched = {m["start"] for m in result["matched"]}
        assert starts_in_matched == {2.0, 15.0}
        for m in result["matched"]:
            assert m["source"] == "ocr"
            assert "text" in m

    def test_primary_start_end_is_earliest_matching_segment(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=20.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=15.0, end=17.0, source="ocr", text="Booth exit sign"
        )
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="Booth 12"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        result = resp.json()["results"][0]
        assert result["start"] == 2.0
        assert result["end"] == 4.0

    def test_speech_source_searches_only_transcript_segments(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/talk.mp4", folder=".", duration=10.0)
        sidecar.upsert_file("/videos/sign.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/talk.mp4", start=1.0, end=3.0, source="speech", text="welcome to the booth"
        )
        sidecar.add_segment(
            "/videos/sign.mp4", start=1.0, end=3.0, source="ocr", text="Booth 7"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "speech"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/talk.mp4"]

    def test_omitting_source_searches_both_ocr_and_speech(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/talk.mp4", folder=".", duration=10.0)
        sidecar.upsert_file("/videos/sign.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/talk.mp4", start=1.0, end=3.0, source="speech", text="welcome to the booth"
        )
        sidecar.add_segment(
            "/videos/sign.mp4", start=1.0, end=3.0, source="ocr", text="Booth 7"
        )

        resp = client.get("/api/search_text", params={"q": "booth"})

        assert resp.json()["source"] is None
        files = {r["file"] for r in resp.json()["results"]}
        assert files == {"/videos/talk.mp4", "/videos/sign.mp4"}

    def test_no_matches_returns_empty_results(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="nothing relevant here"
        )

        resp = client.get("/api/search_text", params={"q": "zzznomatch", "source": "ocr"})

        assert resp.status_code == 200
        assert resp.json()["results"] == []


class TestApiSearchTextEmptyAndValidation:
    def test_empty_q_returns_empty_results_without_calling_search_segments(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        calls = []
        monkeypatch.setattr(
            app_module.sidecar, "search_segments",
            lambda *a, **k: calls.append((a, k)) or [],
        )

        resp = client.get("/api/search_text", params={"q": ""})

        assert resp.status_code == 200
        # `passes` rides along on every return (including this early one) so
        # the UI never has to guard for the key when deciding between "no
        # match" and "that pass has never run".
        assert resp.json() == {
            "query": "",
            "source": None,
            "results": [],
            "passes": {
                "ocr": {"enabled": False, "indexed": False},
                "speech": {"enabled": False, "indexed": False},
            },
        }
        assert calls == []

    def test_blank_q_returns_empty_results(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/search_text", params={"q": "   "})

        assert resp.status_code == 200
        assert resp.json()["results"] == []

    def test_invalid_source_returns_422(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/search_text", params={"q": "booth", "source": "bogus"})

        assert resp.status_code == 422

    def test_valid_sources_accepted(self, app_module, isolated_data_dir, client):
        for source in ("ocr", "speech"):
            resp = client.get("/api/search_text", params={"q": "booth", "source": source})
            assert resp.status_code == 200


class TestApiSearchTextRanking:
    def test_clip_with_more_matches_ranks_above_fewer_matches(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/one-match.mp4", folder=".", duration=10.0)
        sidecar.upsert_file("/videos/two-match.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/one-match.mp4", start=1.0, end=2.0, source="ocr", text="booth"
        )
        sidecar.add_segment(
            "/videos/two-match.mp4", start=1.0, end=2.0, source="ocr", text="booth one"
        )
        sidecar.add_segment(
            "/videos/two-match.mp4", start=5.0, end=6.0, source="ocr", text="booth two"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/two-match.mp4", "/videos/one-match.mp4"]

    def test_ties_break_by_filename(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/zeta.mp4", folder=".", duration=10.0)
        sidecar.upsert_file("/videos/alpha.mp4", folder=".", duration=10.0)
        sidecar.add_segment("/videos/zeta.mp4", start=1.0, end=2.0, source="ocr", text="booth")
        sidecar.add_segment("/videos/alpha.mp4", start=1.0, end=2.0, source="ocr", text="booth")

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/alpha.mp4", "/videos/zeta.mp4"]

    def test_results_trimmed_to_n(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        for i in range(5):
            path = f"/videos/clip-{i}.mp4"
            sidecar.upsert_file(path, folder=".", duration=10.0)
            sidecar.add_segment(path, start=1.0, end=2.0, source="ocr", text="booth")

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr", "n": 2})

        assert len(resp.json()["results"]) == 2


class TestApiSearchTextFilters:
    def test_folder_scope_composes_with_text_search(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a", duration=10.0)
        sidecar.upsert_file("/videos/shoot-b/b1.mp4", folder="shoot-b", duration=10.0)
        sidecar.add_segment("/videos/shoot-a/a1.mp4", start=1.0, end=2.0, source="ocr", text="booth")
        sidecar.add_segment("/videos/shoot-b/b1.mp4", start=1.0, end=2.0, source="ocr", text="booth")

        resp = client.get(
            "/api/search_text",
            params={"q": "booth", "source": "ocr", "folder": "shoot-a"},
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/a1.mp4"]

    def test_duration_filter_composes_with_text_search(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/short.mp4", folder=".", duration=2.0)
        sidecar.upsert_file("/videos/long.mp4", folder=".", duration=30.0)
        sidecar.add_segment("/videos/short.mp4", start=0.5, end=1.0, source="ocr", text="booth")
        sidecar.add_segment("/videos/long.mp4", start=0.5, end=1.0, source="ocr", text="booth")

        resp = client.get(
            "/api/search_text",
            params={"q": "booth", "source": "ocr", "min_dur": 5.0},
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/long.mp4"]

    def test_clip_with_no_sidecar_row_dropped_when_filter_active(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/known.mp4", folder=".", duration=10.0)
        sidecar.add_segment("/videos/known.mp4", start=0.5, end=1.0, source="ocr", text="booth")
        # "/videos/unindexed.mp4" has segments but no files row.
        sidecar.add_segment("/videos/unindexed.mp4", start=0.5, end=1.0, source="ocr", text="booth")

        resp = client.get(
            "/api/search_text",
            params={"q": "booth", "source": "ocr", "min_dur": 1.0},
        )

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/known.mp4"]

    def test_no_filters_active_does_not_require_sidecar_row(
        self, app_module, isolated_data_dir, client
    ):
        """Matching /api/search's own no-filters-active behavior: a clip with
        segments but no files row is still returned when no folder/duration/
        date/resolution filter is active."""
        sidecar = isolated_data_dir
        sidecar.add_segment("/videos/unindexed.mp4", start=0.5, end=1.0, source="ocr", text="booth")

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/unindexed.mp4"]


class TestApiSearchTextCardShape:
    def test_result_shape_is_card_compatible_with_search_plus_text_fields(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="Booth 12"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        result = resp.json()["results"][0]
        core_keys = {"file", "filename", "start", "end", "duration", "score", "thumb", "preview", "ranges"}
        assert core_keys.issubset(result.keys())
        assert result["filename"] == "booth.mp4"
        assert result["duration"] == 2.0
        assert result["thumb"].startswith("/api/thumb?file=")
        assert result["preview"].startswith("/api/preview?file=")
        # Text-specific fields on top of the shared card shape.
        assert "matched" in result
        assert "source" in result

    def test_ranges_have_start_end_score(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/booth.mp4", folder=".", duration=10.0)
        sidecar.add_segment(
            "/videos/booth.mp4", start=2.0, end=4.0, source="ocr", text="Booth 12"
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        range_entry = resp.json()["results"][0]["ranges"][0]
        assert set(range_entry.keys()) == {"start", "end", "score"}
        assert range_entry["start"] == 2.0
        assert range_entry["end"] == 4.0


# ---------------------------------------------------------------------------
# /api/reveal: open Finder at a file, scoped to FOOTAGE_ROOT (original
# behavior) or EXPORT_ROOT (M4.2, so the export tray's reveal action has
# somewhere valid to point at a just-written destination).
# ---------------------------------------------------------------------------


class TestApiReveal:
    def test_reveals_a_file_under_footage_root(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        called = {}

        def fake_run(cmd, **kwargs):
            called["cmd"] = cmd

        monkeypatch.setattr(app_module.subprocess, "run", fake_run)

        resp = client.post("/api/reveal", json={"file": str(clip)})

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert called["cmd"] == ["open", "-R", str(clip.resolve())]

    def test_reveals_a_path_under_export_root(
        self, app_module, export_root, client, monkeypatch
    ):
        """The export tray's reveal action targets an /api/export
        destination, which lives under EXPORT_ROOT, not FOOTAGE_ROOT."""
        export_root.mkdir(parents=True, exist_ok=True)
        dest = export_root / "my-edit"
        dest.mkdir()
        called = {}

        def fake_run(cmd, **kwargs):
            called["cmd"] = cmd

        monkeypatch.setattr(app_module.subprocess, "run", fake_run)

        resp = client.post("/api/reveal", json={"file": str(dest)})

        assert resp.status_code == 200
        assert called["cmd"] == ["open", "-R", str(dest.resolve())]

    def test_path_outside_both_roots_returns_403(self, app_module, client):
        resp = client.post("/api/reveal", json={"file": "/etc/passwd"})
        assert resp.status_code == 403

    def test_missing_path_under_footage_root_returns_404(
        self, app_module, footage_root, client
    ):
        missing = footage_root / "does-not-exist.mp4"
        resp = client.post("/api/reveal", json={"file": str(missing)})
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /api/shelf: spawn the native drag hand-off chip at the point where the
# user released a card drag off the Brolly page (webui/shelf.py). The OS
# cursor position is authoritative; the body's x/y are only a fallback.
# ---------------------------------------------------------------------------


class _FakeShelfProc:
    """Stands in for the spawned shelf subprocess: alive until terminated."""

    def __init__(self):
        self.pid = 4242
        self.terminated = False
        self.waited = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.waited = True
        return 0

    def kill(self):
        self.terminated = True


class TestApiShelf:
    @pytest.fixture(autouse=True)
    def _no_native_lookups(self, app_module, monkeypatch):
        """The endpoint consults the host Mac (real cursor position, real
        window under it); neutralize both so results don't depend on where
        the developer's mouse happens to hover during a test run. Individual
        tests re-patch these to exercise the real behaviors."""
        monkeypatch.setattr(app_module, "_pointer_location", lambda: None)
        monkeypatch.setattr(app_module, "_owner_under_point", lambda x, y: None)

    def _capture_popen(self, app_module, monkeypatch, spawned):
        def fake_popen(cmd, **kwargs):
            proc = _FakeShelfProc()
            spawned.append({"cmd": cmd, "env": kwargs.get("env", {}), "proc": proc})
            return proc

        monkeypatch.setattr(app_module.subprocess, "Popen", fake_popen)

    def test_spawns_shelf_with_file_and_release_point(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf", json={"file": str(clip), "x": 812.5, "y": 431.0}
        )

        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert len(spawned) == 1
        cmd, env = spawned[0]["cmd"], spawned[0]["env"]
        assert cmd[-1].endswith("shelf.py")
        assert env["SHELF_FILE"] == str(clip.resolve())
        assert env["SHELF_X"] == "812.5"
        assert env["SHELF_Y"] == "431.0"
        assert env["SHELF_LABEL"] == "clip.mp4"

    def test_new_shelf_replaces_a_live_previous_one(
        self, app_module, footage_root, client, monkeypatch
    ):
        """One chip at a time: dragging a second card must terminate the
        first card's still-running chip, not stack a second chip on it."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})
        client.post("/api/shelf", json={"file": str(clip), "x": 3.0, "y": 4.0})

        assert len(spawned) == 2
        assert spawned[0]["proc"].terminated is True
        assert spawned[1]["proc"].terminated is False

    def test_path_outside_footage_root_returns_403_and_spawns_nothing(
        self, app_module, client, monkeypatch
    ):
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        resp = client.post(
            "/api/shelf", json={"file": "/etc/passwd", "x": 0.0, "y": 0.0}
        )
        assert resp.status_code == 403
        assert spawned == []

    def test_missing_file_returns_404_and_spawns_nothing(
        self, app_module, footage_root, client, monkeypatch
    ):
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        missing = footage_root / "gone.mp4"
        resp = client.post(
            "/api/shelf", json={"file": str(missing), "x": 0.0, "y": 0.0}
        )
        assert resp.status_code == 404
        assert spawned == []

    def test_replaced_proc_is_reaped_not_left_zombie(
        self, app_module, footage_root, client, monkeypatch
    ):
        """Replacing a live card must terminate AND wait() on the old proc so
        it can't linger as a zombie."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})
        client.post("/api/shelf", json={"file": str(clip), "x": 3.0, "y": 4.0})

        assert spawned[0]["proc"].terminated is True
        assert spawned[0]["proc"].waited is True

    def test_cross_origin_request_is_refused(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A foreign Origin on this mouse-moving endpoint is rejected before
        any process spawns, defence-in-depth over FastAPI's implicit
        preflight protection."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        resp = client.post(
            "/api/shelf",
            json={"file": str(clip), "x": 1.0, "y": 2.0},
            headers={"Origin": "https://evil.example"},
        )
        assert resp.status_code == 403
        assert spawned == []

    def test_same_origin_request_is_allowed(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        resp = client.post(
            "/api/shelf",
            json={"file": str(clip), "x": 1.0, "y": 2.0},
            headers={"Origin": "http://127.0.0.1:8756"},
        )
        assert resp.status_code == 200
        assert len(spawned) == 1

    def test_nonfinite_coordinates_are_rejected(
        self, app_module, footage_root, client, monkeypatch
    ):
        """NaN/Infinity must not reach the synthetic-mouse layer."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        # The bare `Infinity` token is accepted by the server's json.loads and
        # kept by pydantic as float('inf'); the endpoint's finiteness check
        # rejects it with a plain-string 400 (before any spawn).
        body = '{"file": "%s", "x": Infinity, "y": 0.0}' % str(clip)
        resp = client.post(
            "/api/shelf",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        assert spawned == []

    def test_release_on_a_browser_window_spawns_card_only(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A release on a browser window still hands off, but card-only.

        This used to be a silent ignore, which read as "drag does nothing,
        zero evidence" for anyone whose browser window covers the screen
        (a maximized window means nearly every reachable release point is
        browser-owned, e.g. with CapCut full-screen on its own Space). The
        chip must spawn so the drag is never lost, with the automatic
        finish forced off (SHELF_AUTO=0): a synthetic mouse must never act
        on a web page, only the user's own hand moves the card from there."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        monkeypatch.setattr(
            app_module, "_owner_under_point", lambda x, y: "Google Chrome"
        )

        resp = client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert len(spawned) == 1
        assert spawned[0]["env"]["SHELF_AUTO"] == "0"
        assert spawned[0]["env"]["SHELF_FILE"] == str(clip.resolve())

    def test_release_off_a_browser_window_leaves_auto_enabled(
        self, app_module, footage_root, client, monkeypatch
    ):
        """The card-only downgrade is scoped to browser-owned releases: a
        release anywhere else must leave SHELF_AUTO unset so the chip's own
        trust check decides whether to finish the drop automatically."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        monkeypatch.setattr(app_module, "_owner_under_point", lambda x, y: "Telegram")

        resp = client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})

        assert resp.status_code == 200
        assert "SHELF_AUTO" not in spawned[0]["env"]

    def test_release_on_an_editor_window_still_spawns(
        self, app_module, footage_root, client, monkeypatch
    ):
        """The negative space of the browser filter: a release on a real
        target (CapCut) must spawn exactly as before."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        monkeypatch.setattr(app_module, "_owner_under_point", lambda x, y: "CapCut")

        resp = client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert len(spawned) == 1

    def test_owner_check_receives_the_cursor_point_not_the_body_point(
        self, app_module, footage_root, client, monkeypatch
    ):
        """The browser filter must judge the point the chip would actually
        use (the OS cursor), not the browser's unreliable numbers."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        monkeypatch.setattr(app_module, "_pointer_location", lambda: (996.0, -704.5))
        seen = []
        monkeypatch.setattr(
            app_module, "_owner_under_point", lambda x, y: seen.append((x, y))
        )

        client.post("/api/shelf", json={"file": str(clip), "x": 1.0, "y": 2.0})

        assert seen == [(996.0, -704.5)]

    def test_browser_name_matching_is_word_based(self, app_module):
        """"Arc" is a browser; "Archive Utility" merely starts with the same
        letters, a substring match would silently swallow a real hand-off."""
        assert app_module._is_browser("Arc")
        assert app_module._is_browser("Google Chrome")
        assert app_module._is_browser("Safari Technology Preview")
        assert app_module._is_browser("Microsoft Edge")
        assert not app_module._is_browser("Archive Utility")
        assert not app_module._is_browser("CapCut")
        assert not app_module._is_browser("Final Cut Pro")

    def test_native_cursor_position_overrides_browser_release_point(
        self, app_module, footage_root, client, monkeypatch
    ):
        """Chrome's dragend coordinates go wrong across displays with
        different pixel densities; when the OS cursor position is available
        it wins, including negative coordinates, which are simply a display
        arranged above/left of the primary one."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        monkeypatch.setattr(app_module, "_pointer_location", lambda: (996.0, -704.5))

        resp = client.post(
            "/api/shelf", json={"file": str(clip), "x": 812.5, "y": 431.0}
        )

        assert resp.status_code == 200
        assert spawned[0]["env"]["SHELF_X"] == "996.0"
        assert spawned[0]["env"]["SHELF_Y"] == "-704.5"

    def test_non_json_content_type_is_rejected(
        self, app_module, footage_root, client, monkeypatch
    ):
        """Locks the cross-origin invariant: only application/json reaches the
        handler, and that content type forces a CORS preflight a foreign page
        can't pass. A future permissive-CORS change would fail this test."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)
        resp = client.post(
            "/api/shelf",
            content='{"file": "%s", "x": 1.0, "y": 2.0}' % str(clip),
            headers={"Content-Type": "text/plain"},
        )
        assert resp.status_code == 422
        assert spawned == []

    # -- batch hand-off: a `files` list drags several selected cards at once --

    def test_files_list_carries_exactly_the_validated_list(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A batch drag sends SHELF_FILES (a JSON array of the resolved, footage-
        validated paths) and no SHELF_FILE, so shelf.py hands off the whole set
        on one dragging session."""
        c1 = footage_root / "a.mp4"
        c2 = footage_root / "b.mp4"
        for c in (c1, c2):
            c.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"files": [str(c1), str(c2)], "x": 10.0, "y": 20.0},
        )

        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert len(spawned) == 1
        env = spawned[0]["env"]
        assert json.loads(env["SHELF_FILES"]) == [str(c1.resolve()), str(c2.resolve())]
        # The single-file env vars are absent: the batch path is chosen wholesale.
        assert "SHELF_FILE" not in env
        assert env["SHELF_X"] == "10.0"
        assert env["SHELF_Y"] == "20.0"

    def test_files_wins_over_file_when_both_present(
        self, app_module, footage_root, client, monkeypatch
    ):
        """When a body carries both `file` and a non-empty `files`, `files`
        wins (shelf.py's SHELF_FILES-over-SHELF_FILE precedence), so the legacy
        field is ignored rather than sent alongside."""
        legacy = footage_root / "legacy.mp4"
        batch = footage_root / "batch.mp4"
        for c in (legacy, batch):
            c.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"file": str(legacy), "files": [str(batch)], "x": 1.0, "y": 2.0},
        )

        assert resp.status_code == 200
        env = spawned[0]["env"]
        assert json.loads(env["SHELF_FILES"]) == [str(batch.resolve())]
        assert "SHELF_FILE" not in env

    def test_empty_files_falls_back_to_the_single_file(
        self, app_module, footage_root, client, monkeypatch
    ):
        """An empty (or all-blank) `files` list is not a batch, so the handler
        falls back to the legacy single `file` and sends SHELF_FILE as before."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"file": str(clip), "files": [], "x": 1.0, "y": 2.0},
        )

        assert resp.status_code == 200
        env = spawned[0]["env"]
        assert env["SHELF_FILE"] == str(clip.resolve())
        assert env["SHELF_LABEL"] == "clip.mp4"
        assert "SHELF_FILES" not in env

    def test_neither_file_nor_files_returns_400_and_spawns_nothing(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A body with no usable path in either field is a bad request, refused
        before any process spawns."""
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post("/api/shelf", json={"x": 1.0, "y": 2.0})

        assert resp.status_code == 400
        assert spawned == []

    def test_mixed_valid_and_outside_root_files_rejected_wholesale(
        self, app_module, footage_root, client, monkeypatch
    ):
        """One clip outside the footage folder fails the WHOLE batch (403),
        exactly as the single-file guard does, and nothing spawns: a batch is
        all-or-nothing, never a partial hand-off."""
        good = footage_root / "good.mp4"
        good.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"files": [str(good), "/etc/passwd"], "x": 1.0, "y": 2.0},
        )

        assert resp.status_code == 403
        assert spawned == []

    def test_mixed_valid_and_missing_files_rejected_wholesale(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A missing clip under the footage root fails the whole batch (404),
        the same 404 the single-file drag returned, and nothing spawns."""
        good = footage_root / "good.mp4"
        good.write_bytes(b"fake video bytes")
        missing = footage_root / "gone.mp4"  # never created
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"files": [str(good), str(missing)], "x": 1.0, "y": 2.0},
        )

        assert resp.status_code == 404
        assert spawned == []

    def test_batch_cross_origin_request_is_refused(
        self, app_module, footage_root, client, monkeypatch
    ):
        """The cross-origin guard runs before the file-set is even chosen, so a
        batch drag from a foreign Origin is refused just like a single one."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        spawned = []
        self._capture_popen(app_module, monkeypatch, spawned)

        resp = client.post(
            "/api/shelf",
            json={"files": [str(clip)], "x": 1.0, "y": 2.0},
            headers={"Origin": "https://evil.example"},
        )

        assert resp.status_code == 403
        assert spawned == []


# ---------------------------------------------------------------------------
# /api/capcut: hand an explicit clip selection to a closed CapCut project's
# media panel (webui/capcut.py). The engine is unit-tested in test_capcut.py;
# here we cover only the HTTP wiring: draft/path validation, error mapping, and
# the cross-origin guard. capcut.list_projects / send_clips / restore_last_backup
# are monkeypatched so no real CapCut library on the machine is ever touched.
# ---------------------------------------------------------------------------


def _fake_capcut_projects(*paths):
    """A capcut.list_projects() return value for the given draft paths, shaped
    like the real one (name, path, open, modified)."""
    return [
        {"name": Path(p).name, "path": p, "open": False, "modified": 0.0}
        for p in paths
    ]


class TestApiCapcutProjects:
    def test_lists_projects(self, app_module, client, monkeypatch):
        projects = _fake_capcut_projects("/drafts/One", "/drafts/Two")
        monkeypatch.setattr(app_module.capcut, "list_projects", lambda: projects)

        resp = client.get("/api/capcut/projects")

        assert resp.status_code == 200
        assert resp.json() == {"projects": projects}

    def test_capcut_error_becomes_500(self, app_module, client, monkeypatch):
        """A missing/unreadable CapCut library (CapCutError) surfaces as a 500
        whose detail the UI shows verbatim."""
        def boom():
            raise app_module.capcut.CapCutError("CapCut is not installed")
        monkeypatch.setattr(app_module.capcut, "list_projects", boom)

        resp = client.get("/api/capcut/projects")

        assert resp.status_code == 500
        assert "not installed" in resp.json()["detail"]

    def test_cross_origin_refused(self, app_module, client, monkeypatch):
        monkeypatch.setattr(app_module.capcut, "list_projects", lambda: [])

        resp = client.get(
            "/api/capcut/projects", headers={"Origin": "https://evil.example"}
        )

        assert resp.status_code == 403


class TestApiCapcutSend:
    def _clip(self, footage_root, name="clip.mp4"):
        clip = footage_root / name
        clip.write_bytes(b"fake video bytes")
        return clip

    def _guard_send(self, app_module, monkeypatch):
        """Install a send_clips that fails if called, for the tests that must
        reject before anything is written."""
        called = []
        def must_not_send(*a, **k):
            called.append((a, k))
            raise AssertionError("send_clips must not be called")
        monkeypatch.setattr(app_module.capcut, "send_clips", must_not_send)
        return called

    def test_success_returns_send_clips_result_verbatim(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = self._clip(footage_root)
        draft = "/drafts/My Project"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        result = {
            "added": [str(clip.resolve())], "skipped": [],
            "backup": "/data/capcut_backups/My Project/x", "panel_count": 3,
        }
        seen = {}
        def fake_send(d, files):
            seen["draft"], seen["files"] = d, files
            return result
        monkeypatch.setattr(app_module.capcut, "send_clips", fake_send)

        resp = client.post(
            "/api/capcut/send", json={"draft": draft, "files": [str(clip)]}
        )

        assert resp.status_code == 200
        assert resp.json() == result
        # The engine is handed the validated draft and the resolved footage path.
        assert seen["draft"] == draft
        assert seen["files"] == [str(clip.resolve())]

    def test_draft_not_in_list_returns_404(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A draft path CapCut does not list is refused with 404 (this also
        blocks a hand-crafted path from steering a write), and nothing is
        sent."""
        clip = self._clip(footage_root)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/Other"),
        )
        called = self._guard_send(app_module, monkeypatch)

        resp = client.post(
            "/api/capcut/send", json={"draft": "/drafts/Nope", "files": [str(clip)]}
        )

        assert resp.status_code == 404
        assert "not there" in resp.json()["detail"]
        assert called == []

    def test_open_draft_returns_409(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = self._clip(footage_root)
        draft = "/drafts/Open One"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        def boom(d, files):
            raise app_module.capcut.DraftOpenError("open in the editor")
        monkeypatch.setattr(app_module.capcut, "send_clips", boom)

        resp = client.post(
            "/api/capcut/send", json={"draft": draft, "files": [str(clip)]}
        )

        assert resp.status_code == 409
        assert "open in CapCut" in resp.json()["detail"]

    def test_value_error_returns_400(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = self._clip(footage_root)
        draft = "/drafts/One"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        def boom(d, files):
            raise ValueError("Clip file does not exist: whatever.mp4")
        monkeypatch.setattr(app_module.capcut, "send_clips", boom)

        resp = client.post(
            "/api/capcut/send", json={"draft": draft, "files": [str(clip)]}
        )

        assert resp.status_code == 400
        assert "does not exist" in resp.json()["detail"]

    def test_capcut_error_returns_500(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = self._clip(footage_root)
        draft = "/drafts/One"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        def boom(d, files):
            raise app_module.capcut.CapCutError("This CapCut version stores projects differently")
        monkeypatch.setattr(app_module.capcut, "send_clips", boom)

        resp = client.post(
            "/api/capcut/send", json={"draft": draft, "files": [str(clip)]}
        )

        assert resp.status_code == 500
        assert "differently" in resp.json()["detail"]

    def test_empty_files_returns_400(
        self, app_module, footage_root, client, monkeypatch
    ):
        called = self._guard_send(app_module, monkeypatch)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )

        resp = client.post(
            "/api/capcut/send", json={"draft": "/drafts/One", "files": []}
        )

        assert resp.status_code == 400
        assert called == []

    def test_file_outside_footage_returns_403(
        self, app_module, footage_root, client, monkeypatch
    ):
        """Every clip path goes through _safe_media_path first; one outside the
        footage folder fails the request (403) before the draft is resolved or
        anything is sent."""
        called = self._guard_send(app_module, monkeypatch)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )

        resp = client.post(
            "/api/capcut/send", json={"draft": "/drafts/One", "files": ["/etc/passwd"]}
        )

        assert resp.status_code == 403
        assert called == []

    def test_missing_file_under_root_returns_404(
        self, app_module, footage_root, client, monkeypatch
    ):
        called = self._guard_send(app_module, monkeypatch)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )
        missing = footage_root / "gone.mp4"  # never created

        resp = client.post(
            "/api/capcut/send", json={"draft": "/drafts/One", "files": [str(missing)]}
        )

        assert resp.status_code == 404
        assert called == []

    def test_mixed_valid_and_invalid_files_rejected_wholesale(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A batch with one bad path fails entirely (403), never a partial
        send, mirroring /api/export."""
        good = self._clip(footage_root, "good.mp4")
        called = self._guard_send(app_module, monkeypatch)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )

        resp = client.post(
            "/api/capcut/send",
            json={"draft": "/drafts/One", "files": [str(good), "/etc/passwd"]},
        )

        assert resp.status_code == 403
        assert called == []

    def test_cross_origin_refused(
        self, app_module, footage_root, client, monkeypatch
    ):
        clip = self._clip(footage_root)
        called = self._guard_send(app_module, monkeypatch)
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )

        resp = client.post(
            "/api/capcut/send",
            json={"draft": "/drafts/One", "files": [str(clip)]},
            headers={"Origin": "https://evil.example"},
        )

        assert resp.status_code == 403
        assert called == []


class TestApiCapcutUndo:
    def test_success_returns_restore_result_verbatim(
        self, app_module, client, monkeypatch
    ):
        draft = "/drafts/One"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        result = {"restored": True, "backup": "/b/x", "restored_files": ["draft_meta_info.json"]}
        seen = {}
        def fake_restore(d):
            seen["draft"] = d
            return result
        monkeypatch.setattr(app_module.capcut, "restore_last_backup", fake_restore)

        resp = client.post("/api/capcut/undo", json={"draft": draft})

        assert resp.status_code == 200
        assert resp.json() == result
        assert seen["draft"] == draft

    def test_draft_not_in_list_returns_404(self, app_module, client, monkeypatch):
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/Other"),
        )
        called = []
        monkeypatch.setattr(
            app_module.capcut, "restore_last_backup",
            lambda *a, **k: called.append(1),
        )

        resp = client.post("/api/capcut/undo", json={"draft": "/drafts/Nope"})

        assert resp.status_code == 404
        assert called == []

    def test_open_draft_returns_409(self, app_module, client, monkeypatch):
        draft = "/drafts/Open"
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects(draft),
        )
        def boom(d):
            raise app_module.capcut.DraftOpenError("open in the editor")
        monkeypatch.setattr(app_module.capcut, "restore_last_backup", boom)

        resp = client.post("/api/capcut/undo", json={"draft": draft})

        assert resp.status_code == 409
        assert "open in CapCut" in resp.json()["detail"]

    def test_cross_origin_refused(self, app_module, client, monkeypatch):
        monkeypatch.setattr(
            app_module.capcut, "list_projects",
            lambda: _fake_capcut_projects("/drafts/One"),
        )
        called = []
        monkeypatch.setattr(
            app_module.capcut, "restore_last_backup",
            lambda *a, **k: called.append(1),
        )

        resp = client.post(
            "/api/capcut/undo",
            json={"draft": "/drafts/One"},
            headers={"Origin": "https://evil.example"},
        )

        assert resp.status_code == 403
        assert called == []


# ---------------------------------------------------------------------------
# /api/collections: create, list, delete (M4.1)
# ---------------------------------------------------------------------------


class TestApiCollectionsCreateAndList:
    def test_get_collections_empty_when_none_created(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/collections")
        assert resp.status_code == 200
        assert resp.json() == {"collections": []}

    def test_post_creates_a_collection(self, app_module, isolated_data_dir, client):
        resp = client.post("/api/collections", json={"name": "My Picks"})
        assert resp.status_code == 200
        assert "id" in resp.json()["collection"]
        assert resp.json()["collection"]["name"] == "My Picks"

    def test_created_collection_appears_in_list(self, app_module, isolated_data_dir, client):
        client.post("/api/collections", json={"name": "My Picks"})
        resp = client.get("/api/collections")
        assert resp.status_code == 200
        names = [c["name"] for c in resp.json()["collections"]]
        assert names == ["My Picks"]

    def test_list_includes_member_count(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")

        resp = client.get("/api/collections")

        assert resp.json()["collections"][0]["member_count"] == 1

    def test_post_same_name_twice_reuses_existing_collection(
        self, app_module, isolated_data_dir, client
    ):
        first = client.post("/api/collections", json={"name": "My Picks"})
        second = client.post("/api/collections", json={"name": "My Picks"})
        assert first.json()["collection"]["id"] == second.json()["collection"]["id"]
        assert len(client.get("/api/collections").json()["collections"]) == 1


class TestApiCollectionsDelete:
    def test_delete_removes_collection(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")

        resp = client.delete(f"/api/collections/{collection_id}")

        assert resp.status_code == 200
        assert client.get("/api/collections").json()["collections"] == []

    def test_delete_removes_its_members(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")

        client.delete(f"/api/collections/{collection_id}")

        assert sidecar.get_collection_members(collection_id) == []

    def test_delete_unknown_collection_does_not_error(self, app_module, isolated_data_dir, client):
        resp = client.delete("/api/collections/9999")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# /api/collections/{id}: fetch one collection with members as result cards
# /api/collections/{id}/members: add/remove a member (M4.1)
# ---------------------------------------------------------------------------


class TestApiCollectionMembers:
    def test_get_unknown_collection_returns_404(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/collections/9999")
        assert resp.status_code == 404

    def test_get_collection_with_no_members_returns_empty_results(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")

        resp = client.get(f"/api/collections/{collection_id}")

        assert resp.status_code == 200
        data = resp.json()
        assert data["collection"]["name"] == "My Picks"
        assert data["results"] == []

    def test_post_member_then_get_returns_it_as_a_card(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        collection_id = sidecar.create_collection("My Picks")

        add_resp = client.post(
            f"/api/collections/{collection_id}/members",
            json={"file": str(clip), "timecode": 3.5},
        )
        assert add_resp.status_code == 200

        resp = client.get(f"/api/collections/{collection_id}")
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        card = results[0]
        # Card shape matches search results (built via _build_result).
        assert {"file", "filename", "start", "end", "duration", "score", "thumb", "preview", "ranges"} <= set(card.keys())
        assert card["file"] == str(clip)
        # The member's stored timecode becomes the card's primary start.
        assert card["start"] == 3.5

    def test_member_without_timecode_defaults_start_to_zero(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        collection_id = sidecar.create_collection("My Picks")

        client.post(
            f"/api/collections/{collection_id}/members", json={"file": str(clip)},
        )

        card = client.get(f"/api/collections/{collection_id}").json()["results"][0]
        assert card["start"] == 0.0

    def test_post_member_outside_footage_root_returns_403(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")

        resp = client.post(
            f"/api/collections/{collection_id}/members",
            json={"file": "/etc/passwd", "timecode": 0.0},
        )

        assert resp.status_code == 403

    def test_post_member_is_idempotent(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        collection_id = sidecar.create_collection("My Picks")

        client.post(f"/api/collections/{collection_id}/members", json={"file": str(clip)})
        client.post(f"/api/collections/{collection_id}/members", json={"file": str(clip)})

        results = client.get(f"/api/collections/{collection_id}").json()["results"]
        assert len(results) == 1

    def test_delete_member_removes_it(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        collection_id = sidecar.create_collection("My Picks")
        client.post(f"/api/collections/{collection_id}/members", json={"file": str(clip)})

        del_resp = client.request(
            "DELETE",
            f"/api/collections/{collection_id}/members",
            json={"file": str(clip)},
        )

        assert del_resp.status_code == 200
        results = client.get(f"/api/collections/{collection_id}").json()["results"]
        assert results == []

    def test_delete_member_outside_footage_root_returns_403(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        collection_id = sidecar.create_collection("My Picks")

        resp = client.request(
            "DELETE",
            f"/api/collections/{collection_id}/members",
            json={"file": "/etc/passwd"},
        )

        assert resp.status_code == 403

    def test_multiple_members_all_render_as_cards(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip_a = footage_root / "a.mp4"
        clip_a.write_bytes(b"fake video bytes")
        clip_b = footage_root / "b.mp4"
        clip_b.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip_a), folder=".", duration=5.0)
        sidecar.upsert_file(str(clip_b), folder=".", duration=5.0)
        collection_id = sidecar.create_collection("My Picks")
        client.post(f"/api/collections/{collection_id}/members", json={"file": str(clip_a)})
        client.post(f"/api/collections/{collection_id}/members", json={"file": str(clip_b)})

        results = client.get(f"/api/collections/{collection_id}").json()["results"]

        files = {r["file"] for r in results}
        assert files == {str(clip_a), str(clip_b)}


# ---------------------------------------------------------------------------
# /api/favorites: favorite/unfavorite and list favorited cards (M4.1)
# ---------------------------------------------------------------------------


class TestApiFavorites:
    def test_get_favorites_empty_when_none_favorited(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.get("/api/favorites")
        assert resp.status_code == 200
        assert resp.json() == {"results": []}

    def test_post_favorites_a_clip(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)

        resp = client.post("/api/favorites", json={"file": str(clip)})

        assert resp.status_code == 200
        assert sidecar.is_favorite(str(clip)) is True

    def test_favorited_clip_appears_in_get_favorites_as_a_card(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        client.post("/api/favorites", json={"file": str(clip)})

        resp = client.get("/api/favorites")

        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        card = results[0]
        assert {"file", "filename", "start", "end", "duration", "score", "thumb", "preview", "ranges"} <= set(card.keys())
        assert card["file"] == str(clip)

    def test_delete_unfavorites_a_clip(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)
        client.post("/api/favorites", json={"file": str(clip)})

        resp = client.request("DELETE", "/api/favorites", json={"file": str(clip)})

        assert resp.status_code == 200
        assert sidecar.is_favorite(str(clip)) is False
        assert client.get("/api/favorites").json()["results"] == []

    def test_post_favorite_outside_footage_root_returns_403(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.post("/api/favorites", json={"file": "/etc/passwd"})
        assert resp.status_code == 403

    def test_delete_favorite_outside_footage_root_returns_403(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.request("DELETE", "/api/favorites", json={"file": "/etc/passwd"})
        assert resp.status_code == 403

    def test_favoriting_twice_does_not_duplicate_in_list(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        sidecar.upsert_file(str(clip), folder=".", duration=10.0)

        client.post("/api/favorites", json={"file": str(clip)})
        client.post("/api/favorites", json={"file": str(clip)})

        assert len(client.get("/api/favorites").json()["results"]) == 1


# ---------------------------------------------------------------------------
# /api/export: send a selection to a video editor, as a symlinked folder or
# a best-effort FCPXML import list (M4.2)
# ---------------------------------------------------------------------------


class TestApiExportFolder:
    def test_creates_destination_subfolder_with_one_entry_per_clip(
        self, app_module, footage_root, export_root, client
    ):
        clip_a = footage_root / "a.mp4"
        clip_a.write_bytes(b"fake video bytes a")
        clip_b = footage_root / "b.mp4"
        clip_b.write_bytes(b"fake video bytes b")

        resp = client.post(
            "/api/export",
            json={
                "items": [{"file": str(clip_a), "start": 1.0}, {"file": str(clip_b), "start": None}],
                "name": "my-edit",
            },
        )

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["count"] == 2
        dest = Path(data["path"])
        assert dest == export_root / "my-edit"
        assert dest.is_dir()
        entries = sorted(p.name for p in dest.iterdir())
        assert entries == ["a.mp4", "b.mp4"]

    def test_entries_resolve_to_the_original_source_files(
        self, app_module, footage_root, export_root, client
    ):
        """Folder export links to (does not copy) the source files by
        default: each entry, once resolved, must point back at the real
        clip on disk."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out"},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        linked = dest / "clip.mp4"
        assert linked.resolve() == clip.resolve()
        # A real symlink, not a copy: readable content matches, and it is
        # reported as a link rather than an independent regular file.
        assert linked.is_symlink()

    def test_response_reports_path_count_and_copied(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out"},
        )

        data = resp.json()
        assert set(data.keys()) == {"ok", "path", "count", "copied"}
        assert data["count"] == 1
        assert data["copied"] is False

    def test_export_root_is_created_if_missing(
        self, app_module, footage_root, export_root, client
    ):
        assert not export_root.exists()
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out"},
        )

        assert resp.status_code == 200
        assert export_root.exists()

    def test_missing_name_uses_a_stable_default(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}]},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        assert dest.parent == export_root
        assert dest.name  # some non-empty default folder name
        assert dest.is_dir()

    def test_repeated_export_with_same_name_disambiguates_rather_than_overwrites(
        self, app_module, footage_root, export_root, client
    ):
        """Two clips with the same basename in one selection (or two exports
        into the same destination name) must not silently clobber one
        another's symlink."""
        folder_a = footage_root / "shoot-a"
        folder_a.mkdir()
        folder_b = footage_root / "shoot-b"
        folder_b.mkdir()
        clip_a = folder_a / "clip.mp4"
        clip_a.write_bytes(b"from shoot a")
        clip_b = folder_b / "clip.mp4"
        clip_b.write_bytes(b"from shoot b")

        resp = client.post(
            "/api/export",
            json={
                "items": [{"file": str(clip_a), "start": 0.0}, {"file": str(clip_b), "start": 0.0}],
                "name": "collision",
            },
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        entries = list(dest.iterdir())
        assert len(entries) == 2
        # Both original files must still be reachable, resolved back to two
        # distinct sources, not one entry overwriting the other.
        resolved = {p.resolve() for p in entries}
        assert resolved == {clip_a.resolve(), clip_b.resolve()}

    def test_does_not_modify_or_move_the_source_file(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"original bytes")

        client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out"},
        )

        assert clip.exists()
        assert clip.read_bytes() == b"original bytes"


class TestApiExportCopyMode:
    def test_copy_true_writes_real_files_not_symlinks(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out", "copy": True},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        copied = dest / "clip.mp4"
        assert copied.exists()
        assert not copied.is_symlink()

    def test_copy_true_bytes_match_the_source(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"exact source bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out", "copy": True},
        )

        dest = Path(resp.json()["path"])
        copied = dest / "clip.mp4"
        assert copied.read_bytes() == b"exact source bytes"

    def test_copy_true_survives_source_removal(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"portable bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out", "copy": True},
        )

        dest = Path(resp.json()["path"])
        copied = dest / "clip.mp4"
        clip.unlink()

        assert copied.exists()
        assert copied.read_bytes() == b"portable bytes"

    def test_copy_true_response_reports_copied_true(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out", "copy": True},
        )

        assert resp.json()["copied"] is True

    def test_copy_false_still_writes_symlinks(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out", "copy": False},
        )

        dest = Path(resp.json()["path"])
        linked = dest / "clip.mp4"
        assert linked.is_symlink()
        assert resp.json()["copied"] is False

    def test_copy_defaults_to_false_when_omitted(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "out"},
        )

        dest = Path(resp.json()["path"])
        linked = dest / "clip.mp4"
        assert linked.is_symlink()
        assert resp.json()["copied"] is False

    def test_copy_true_disambiguates_same_basename_collisions(
        self, app_module, footage_root, export_root, client
    ):
        folder_a = footage_root / "shoot-a"
        folder_a.mkdir()
        folder_b = footage_root / "shoot-b"
        folder_b.mkdir()
        clip_a = folder_a / "clip.mp4"
        clip_a.write_bytes(b"from shoot a")
        clip_b = folder_b / "clip.mp4"
        clip_b.write_bytes(b"from shoot b")

        resp = client.post(
            "/api/export",
            json={
                "items": [{"file": str(clip_a), "start": 0.0}, {"file": str(clip_b), "start": 0.0}],
                "name": "collision",
                "copy": True,
            },
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        entries = list(dest.iterdir())
        assert len(entries) == 2
        contents = {p.read_bytes() for p in entries}
        assert contents == {b"from shoot a", b"from shoot b"}


class TestApiExportEmptySelection:
    def test_empty_items_returns_400_with_prompt_message(
        self, app_module, export_root, client
    ):
        resp = client.post(
            "/api/export", json={"items": [], "name": "out"},
        )

        assert resp.status_code == 400
        assert "select" in resp.json()["detail"].lower()

    def test_empty_selection_writes_nothing(self, app_module, export_root, client):
        client.post("/api/export", json={"items": [], "name": "out"})

        assert not export_root.exists() or not any(export_root.iterdir())

    def test_empty_selection_returns_400_in_copy_mode_too(
        self, app_module, export_root, client
    ):
        resp = client.post(
            "/api/export", json={"items": [], "name": "out", "copy": True},
        )

        assert resp.status_code == 400


class TestApiExportNameSanitization:
    def test_path_traversal_name_does_not_escape_export_root(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "../etc"},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        # However sanitized, the destination must resolve inside export_root.
        dest.resolve().relative_to(export_root.resolve())
        assert not (export_root.parent / "etc").exists()

    def test_absolute_path_name_does_not_escape_export_root(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "/etc/passwd"},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        dest.resolve().relative_to(export_root.resolve())

    def test_name_with_slashes_does_not_create_nested_directories_outside_root(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "a/b/c"},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        dest.resolve().relative_to(export_root.resolve())
        # Sanitized to a single path segment directly under export_root, not
        # an escaping or arbitrarily nested path.
        assert dest.parent == export_root

    def test_symlinked_name_pointing_outside_root_returns_400_not_500(
        self, app_module, footage_root, export_root, client, tmp_path
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        # A safe-looking name ("link") whose entry under the export root is a
        # symlink to a directory outside it. resolve() follows the symlink, so
        # the relative_to guard must reject it with a clean 400, not let the
        # ValueError surface as an unhandled 500.
        outside = tmp_path / "outside"
        outside.mkdir()
        export_root.mkdir(parents=True, exist_ok=True)
        (export_root / "link").symlink_to(outside)

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "link"},
        )

        assert resp.status_code == 400
        # Nothing was written into the outside directory.
        assert not any(outside.iterdir())

    def test_multiple_traversal_segments_still_contained(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={
                "items": [{"file": str(clip), "start": 0.0}],
                "name": "../../../../etc",
            },
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        dest.resolve().relative_to(export_root.resolve())

    def test_bare_dot_dot_name_falls_back_to_default_rather_than_climbing_a_directory(
        self, app_module, footage_root, export_root, client
    ):
        """A name of exactly ".." is the one case Path(...).name does NOT
        strip down to a safe leftover: Path("..").name is literally "..",
        the traversal token itself, not "" or ".". Regression test for that
        specific gap: it must still resolve inside export_root, not one
        level above it."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": ".."},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        dest.resolve().relative_to(export_root.resolve())
        assert not (export_root.parent / "clip.mp4").exists()

    def test_dot_name_falls_back_to_default(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "."},
        )

        assert resp.status_code == 200
        dest = Path(resp.json()["path"])
        dest.resolve().relative_to(export_root.resolve())


class TestApiExportOutsideFootageRoot:
    def test_file_outside_footage_root_returns_403(
        self, app_module, footage_root, export_root, client
    ):
        resp = client.post(
            "/api/export",
            json={"items": [{"file": "/etc/passwd", "start": 0.0}], "name": "out"},
        )

        assert resp.status_code == 403

    def test_one_bad_item_rejects_the_whole_export_and_writes_nothing(
        self, app_module, footage_root, export_root, client
    ):
        """A mixed selection (one valid clip, one outside FOOTAGE_ROOT) must
        fail the whole request rather than partially exporting, so the user
        never gets a silently incomplete export folder."""
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post(
            "/api/export",
            json={
                "items": [
                    {"file": str(clip), "start": 0.0},
                    {"file": "/etc/passwd", "start": 0.0},
                ],
                "name": "out",
            },
        )

        assert resp.status_code == 403
        assert not export_root.exists() or not any(export_root.iterdir())

    def test_missing_file_under_footage_root_returns_404(
        self, app_module, footage_root, export_root, client
    ):
        missing = footage_root / "does-not-exist.mp4"

        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(missing), "start": 0.0}], "name": "out"},
        )

        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Person library (/api/persons): enroll from photos, list, extend, delete
# ---------------------------------------------------------------------------
#
# The photo-embedding seam (_embed_photo_faces) is always monkeypatched here:
# these tests exercise enrollment semantics (largest-face selection, per-photo
# skip reporting, mean recomputation, same-name merging, cascade delete),
# never real InsightFace output, so the suite needs no model download. Real
# enrollment quality is verified on the actual reference photos, per the
# change tasks.


def _ref_face(det_score: float = 0.9, axis: int = 0, crop: bytes | None = b"jpeg-crop"):
    """One fake per-face dict in _embed_photo_faces' return shape. The
    embedding is a unit vector along *axis*, so tests can compute expected
    normalized means exactly."""
    import numpy as np

    embedding = np.zeros(512, dtype=np.float32)
    embedding[axis] = 1.0
    return {"det_score": det_score, "embedding": embedding, "crop": crop}


def _install_fake_face_engine(app_module, monkeypatch, faces_by_call: dict[int, list]):
    """Replace the app's photo-embedding seam. *faces_by_call* maps a 0-based
    call index (one call per accepted upload, in request order) to the face
    dicts that photo should yield, largest face first; any other call yields
    no faces."""
    calls = {"n": 0}

    def _fake(data: bytes) -> list[dict]:
        faces = faces_by_call.get(calls["n"], [])
        calls["n"] += 1
        return faces

    monkeypatch.setattr(app_module, "_embed_photo_faces", _fake)


def _png_upload(name: str = "photo.png") -> tuple:
    return ("files", (name, _tiny_png_bytes(), "image/png"))


class TestApiPersonsEnroll:
    def test_enroll_creates_person_with_normalized_mean_and_crop(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        _install_fake_face_engine(
            app_module, monkeypatch,
            {0: [_ref_face(axis=0, crop=b"first-crop")], 1: [_ref_face(axis=1)]},
        )

        resp = client.post(
            "/api/persons",
            data={"name": "Cordillia Tan"},
            files=[_png_upload("a.png"), _png_upload("b.png")],
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["person"]["name"] == "Cordillia Tan"
        assert body["person"]["photo_count"] == 2
        assert body["photos_used"] == 2
        assert body["photos_skipped"] == []

        person = sidecar.get_person(body["person"]["id"])
        stored = np.frombuffer(person["embedding"], dtype=np.float32)
        expected = np.zeros(512, dtype=np.float32)
        expected[0] = expected[1] = 1.0 / np.sqrt(2.0)  # normalized mean of two axes
        assert np.allclose(stored, expected, atol=1e-6)
        assert person["crop"] == b"first-crop"

    def test_enroll_reports_skipped_photos_and_still_succeeds(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(
            app_module, monkeypatch, {0: [_ref_face()]},  # call 1 yields no face
        )

        resp = client.post(
            "/api/persons",
            data={"name": "Cordillia Tan"},
            files=[_png_upload("good.png"), _png_upload("empty.png")],
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["photos_used"] == 1
        assert body["photos_skipped"] == ["empty.png"]
        assert body["person"]["photo_count"] == 1

    def test_enroll_rejects_when_no_photo_has_a_usable_face(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _install_fake_face_engine(app_module, monkeypatch, {})

        resp = client.post(
            "/api/persons",
            data={"name": "Cordillia Tan"},
            files=[_png_upload("a.png")],
        )

        assert resp.status_code == 400
        assert sidecar.list_persons() == []  # no half-created person

    def test_enroll_rejects_blank_name(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})

        resp = client.post(
            "/api/persons", data={"name": "   "}, files=[_png_upload()],
        )

        assert resp.status_code == 400

    def test_enroll_same_name_adds_photos_to_existing_person(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        _install_fake_face_engine(
            app_module, monkeypatch,
            {0: [_ref_face(axis=0)], 1: [_ref_face(axis=1)]},
        )

        first = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload("a.png")],
        )
        second = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload("b.png")],
        )

        assert first.status_code == second.status_code == 200
        assert second.json()["person"]["id"] == first.json()["person"]["id"]
        persons = sidecar.list_persons()
        assert len(persons) == 1
        assert persons[0]["photo_count"] == 2
        person = sidecar.get_person(persons[0]["id"])
        stored = np.frombuffer(person["embedding"], dtype=np.float32)
        assert stored[0] == pytest.approx(stored[1])  # mean covers both photos

    def test_enroll_drops_faces_below_detection_floor(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        weak = _ref_face(det_score=0.2)
        _install_fake_face_engine(app_module, monkeypatch, {0: [weak]})

        resp = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload("blurry.png")],
        )

        assert resp.status_code == 400  # the only photo had no usable face

    def test_enroll_skips_unsupported_upload_types_without_failing(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        # The seam is only consulted for accepted image uploads, so call 0 is
        # the png; the txt upload must be skipped before embedding.
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})

        resp = client.post(
            "/api/persons",
            data={"name": "Cordillia Tan"},
            files=[
                ("files", ("notes.txt", b"not an image", "text/plain")),
                _png_upload("real.png"),
            ],
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["photos_used"] == 1
        assert body["photos_skipped"] == ["notes.txt"]

    def test_enroll_uses_the_most_prominent_face_per_photo(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        # The seam contract returns faces largest-first; enrollment must use
        # exactly the first and ignore the background face.
        _install_fake_face_engine(
            app_module, monkeypatch,
            {0: [_ref_face(axis=3), _ref_face(axis=7)]},
        )

        resp = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        )

        assert resp.status_code == 200
        person = sidecar.get_person(resp.json()["person"]["id"])
        stored = np.frombuffer(person["embedding"], dtype=np.float32)
        assert stored[3] == pytest.approx(1.0)
        assert stored[7] == pytest.approx(0.0)


class TestApiPersonsList:
    def test_list_empty_initially(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/persons")

        assert resp.status_code == 200
        assert resp.json() == {"persons": []}

    def test_list_returns_enrolled_persons_with_photo_counts(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})
        client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        )

        resp = client.get("/api/persons")

        assert resp.status_code == 200
        persons = resp.json()["persons"]
        assert len(persons) == 1
        assert persons[0]["name"] == "Cordillia Tan"
        assert persons[0]["photo_count"] == 1
        assert "embedding" not in persons[0]
        assert "crop" not in persons[0]


class TestApiPersonAddPhotos:
    def test_add_photos_extends_person_and_recomputes_mean(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        _install_fake_face_engine(
            app_module, monkeypatch,
            {0: [_ref_face(axis=0)], 1: [_ref_face(axis=1)]},
        )
        person_id = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload("a.png")],
        ).json()["person"]["id"]

        resp = client.post(
            f"/api/persons/{person_id}/photos", files=[_png_upload("b.png")],
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["person"]["photo_count"] == 2
        assert body["photos_used"] == 1
        person = sidecar.get_person(person_id)
        stored = np.frombuffer(person["embedding"], dtype=np.float32)
        assert stored[0] == pytest.approx(stored[1])

    def test_add_photos_unknown_person_returns_404(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})

        resp = client.post("/api/persons/9999/photos", files=[_png_upload()])

        assert resp.status_code == 404


class TestApiPersonDelete:
    def test_delete_removes_person_photos_and_crop(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})
        person_id = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        ).json()["person"]["id"]

        resp = client.delete(f"/api/persons/{person_id}")

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        assert sidecar.list_persons() == []
        assert sidecar.person_photo_embeddings(person_id) == []
        assert client.get(f"/api/persons/{person_id}/crop").status_code == 404

    def test_delete_unknown_person_is_ok(self, app_module, isolated_data_dir, client):
        # Mirrors DELETE /api/collections/{id}: deleting something already
        # gone is success, not an error the client must special-case.
        resp = client.delete("/api/persons/9999")

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}


class TestApiPersonCrop:
    def test_crop_serves_stored_jpeg_bytes(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(
            app_module, monkeypatch, {0: [_ref_face(crop=b"jpeg-crop-bytes")]},
        )
        person_id = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        ).json()["person"]["id"]

        resp = client.get(f"/api/persons/{person_id}/crop")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        assert resp.content == b"jpeg-crop-bytes"

    def test_crop_404_for_unknown_person(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/persons/9999/crop")

        assert resp.status_code == 404

    def test_crop_404_when_person_has_no_stored_crop(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(
            app_module, monkeypatch, {0: [_ref_face(crop=None)]},
        )
        person_id = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        ).json()["person"]["id"]

        resp = client.get(f"/api/persons/{person_id}/crop")

        assert resp.status_code == 404


class TestApiPersonsEnrollGuards:
    """The failure-path guards around existing persons: a failed re-enroll or
    add-photos must never delete or degrade a person the user already has."""

    def test_failed_same_name_reenroll_preserves_existing_person(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})
        first = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        )
        assert first.status_code == 200

        # Second enrollment under the same name: every photo unusable (the
        # fake engine yields nothing for call 1), so it fails with 400...
        second = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        )

        assert second.status_code == 400
        # ...and the existing person, photos, and reference all survive.
        persons = sidecar.list_persons()
        assert len(persons) == 1
        assert persons[0]["photo_count"] == 1
        assert sidecar.get_person(persons[0]["id"])["embedding"] is not None

    def test_failed_add_photos_leaves_person_untouched(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})
        person_id = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload()],
        ).json()["person"]["id"]
        before = sidecar.get_person(person_id)

        resp = client.post(
            f"/api/persons/{person_id}/photos", files=[_png_upload("unusable.png")],
        )

        assert resp.status_code == 400
        after = sidecar.get_person(person_id)
        assert after["photo_count"] == before["photo_count"] == 1
        assert after["embedding"] == before["embedding"]

    def test_enroll_trims_name_and_merges_with_existing(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _install_fake_face_engine(
            app_module, monkeypatch, {0: [_ref_face(axis=0)], 1: [_ref_face(axis=1)]},
        )
        first = client.post(
            "/api/persons", data={"name": "Cordillia Tan"}, files=[_png_upload("a.png")],
        )
        second = client.post(
            "/api/persons", data={"name": "  Cordillia Tan  "}, files=[_png_upload("b.png")],
        )

        assert second.json()["person"]["id"] == first.json()["person"]["id"]
        persons = sidecar.list_persons()
        assert len(persons) == 1
        assert persons[0]["photo_count"] == 2


class TestEmbedPhotoFaces:
    """Direct coverage for the real photo-embedding seam (the M1 review's
    _detect_faces lesson applied here): everything monkeypatched away in the
    endpoint tests (decode, largest-first ordering, crop production, the
    empty-buffer guard) runs for real against a stub analyzer, so the suite
    never needs models but the only nontrivial math is still pinned."""

    class _StubFace:
        def __init__(self, bbox, det_score=0.9):
            import numpy as np

            self.bbox = bbox
            self.det_score = det_score
            self.normed_embedding = np.full(512, 0.1, dtype=np.float32)

    def _stub_analyzer(self, app_module, monkeypatch, faces):
        class _Stub:
            def get(self, img):
                return list(faces)

        monkeypatch.setattr(app_module, "_face_analyzer", lambda: _Stub())

    def _rgba_png_bytes(self) -> bytes:
        """A real 160x90 RGBA PNG (the provided reference photos' shape),
        encoded with cv2 so imdecode exercises its real 4-channel path."""
        import cv2
        import numpy as np

        img = np.zeros((90, 160, 4), dtype=np.uint8)
        img[:, :, 3] = 255
        ok, encoded = cv2.imencode(".png", img)
        assert ok
        return encoded.tobytes()

    def test_decodes_rgba_and_orders_faces_largest_first(
        self, app_module, isolated_data_dir, monkeypatch
    ):
        small = self._StubFace(bbox=(0.0, 0.0, 20.0, 20.0), det_score=0.95)
        large = self._StubFace(bbox=(40.0, 10.0, 120.0, 80.0), det_score=0.7)
        self._stub_analyzer(app_module, monkeypatch, [small, large])

        faces = app_module._embed_photo_faces(self._rgba_png_bytes())

        assert len(faces) == 2
        assert faces[0]["det_score"] == 0.7  # the larger face leads
        assert faces[1]["det_score"] == 0.95
        assert faces[0]["embedding"].dtype.name == "float32"
        assert faces[0]["crop"]  # a real JPEG crop was produced
        assert faces[0]["crop"][:2] == b"\xff\xd8"  # JPEG magic

    def test_empty_upload_bytes_yield_no_faces(
        self, app_module, isolated_data_dir, monkeypatch
    ):
        # Regression: cv2.imdecode RAISES on an empty buffer (it does not
        # return None), which used to 500 the enrollment endpoint and leave
        # a half-created person behind.
        self._stub_analyzer(
            app_module, monkeypatch, [self._StubFace(bbox=(0.0, 0.0, 10.0, 10.0))]
        )

        assert app_module._embed_photo_faces(b"") == []

    def test_undecodable_bytes_yield_no_faces(
        self, app_module, isolated_data_dir, monkeypatch
    ):
        self._stub_analyzer(
            app_module, monkeypatch, [self._StubFace(bbox=(0.0, 0.0, 10.0, 10.0))]
        )

        assert app_module._embed_photo_faces(b"definitely not an image") == []


# ---------------------------------------------------------------------------
# Face search (/api/search_face, /api/search_face_photo)
# ---------------------------------------------------------------------------
#
# Matching is pure numpy over sidecar-seeded rows, so these tests seed the
# faces table and the person library directly (embeddings are unit vectors,
# making expected cosine similarities exact) and never touch real models.
# Real-footage recognition quality is verified separately, per the change
# tasks.


def _emb_bytes(*components) -> bytes:
    """A 512-float32 embedding as bytes with the given leading components
    (must already be unit-norm, e.g. (1.0,) or (0.8, 0.6))."""
    import numpy as np

    v = np.zeros(512, dtype=np.float32)
    v[: len(components)] = components
    return v.tobytes()


def _seed_face(sidecar, file: str, t: float, emb: bytes, det: float = 0.9) -> None:
    sidecar.add_face(file, t=t, x=0.1, y=0.1, w=0.2, h=0.3, det_score=det, embedding=emb)


def _seed_person(sidecar, name: str = "Cordillia Tan", emb: bytes | None = None) -> int:
    person_id = sidecar.create_person(name)
    reference = emb if emb is not None else _emb_bytes(1.0)
    sidecar.add_person_photo(person_id, reference)
    sidecar.set_person_reference(person_id, embedding=reference, crop=b"crop")
    return person_id


class TestApiSearchFaceByPerson:
    def test_returns_matching_clips_ranked_with_timestamps(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)  # reference along axis 0
        _seed_face(sidecar, "/videos/strong.mp4", 4.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/weaker.mp4", 6.0, _emb_bytes(0.8, 0.6))
        _seed_face(sidecar, "/videos/other-person.mp4", 2.0, _emb_bytes(0.0, 1.0))

        resp = client.get(f"/api/search_face?person_id={person_id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["query"] == "Cordillia Tan"
        assert body["source"] == "face"
        files = [r["file"] for r in body["results"]]
        assert files == ["/videos/strong.mp4", "/videos/weaker.mp4"]
        strong = body["results"][0]
        assert strong["start"] == 4.0
        assert strong["score"] == pytest.approx(1.0)
        assert strong["source"] == "face"
        assert "thumb" in strong and "preview" in strong
        weaker = body["results"][1]
        assert weaker["score"] == pytest.approx(0.8)

    def test_detection_scores_as_max_over_reference_photos(
        self, app_module, isolated_data_dir, client
    ):
        """A person enrolled from several photos matches via the CLOSEST
        reference photo, not the diluted normalized mean: a detection
        identical to photo B must score 1.0 even though the mean of photos
        A and B would only give ~0.707 (see design D5's calibration
        amendment)."""
        import numpy as np

        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, _emb_bytes(1.0))  # photo A: axis 0
        photo_b = np.zeros(512, dtype=np.float32)
        photo_b[1] = 1.0
        sidecar.add_person_photo(person_id, photo_b.tobytes())  # photo B: axis 1
        mean = np.zeros(512, dtype=np.float32)
        mean[0] = mean[1] = 1.0 / np.sqrt(2.0)
        sidecar.set_person_reference(person_id, embedding=mean.tobytes(), crop=b"crop")
        _seed_face(sidecar, "/videos/hard-pose.mp4", 3.0, photo_b.tobytes())

        resp = client.get(f"/api/search_face?person_id={person_id}")

        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0]["score"] == pytest.approx(1.0)

    def test_person_search_falls_back_to_stored_mean_without_photo_rows(
        self, app_module, isolated_data_dir, client
    ):
        """A person row holding a reference embedding but no per-photo rows
        must still search via the stored mean (design D5's fallback) rather
        than 404 or crash."""
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Legacy Person")
        sidecar.set_person_reference(person_id, embedding=_emb_bytes(1.0), crop=b"crop")
        _seed_face(sidecar, "/videos/hit.mp4", 2.0, _emb_bytes(1.0))

        resp = client.get(f"/api/search_face?person_id={person_id}")

        assert resp.status_code == 200
        assert [r["file"] for r in resp.json()["results"]] == ["/videos/hit.mp4"]

    def test_min_sim_narrows_results(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        _seed_face(sidecar, "/videos/strong.mp4", 0.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/weaker.mp4", 0.0, _emb_bytes(0.8, 0.6))

        resp = client.get(f"/api/search_face?person_id={person_id}&min_sim=0.9")

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/strong.mp4"]

    def test_empty_when_nothing_clears_threshold(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        _seed_face(sidecar, "/videos/other.mp4", 0.0, _emb_bytes(0.0, 1.0))

        resp = client.get(f"/api/search_face?person_id={person_id}")

        assert resp.status_code == 200
        assert resp.json()["results"] == []

    def test_consecutive_detections_merge_into_presence_spans(
        self, app_module, isolated_data_dir, client
    ):
        """Detections 2s apart are one continuous appearance; a detection
        half a minute later is its own visit. The merged span carries its
        best detection's score and spans first-to-last timestamp."""
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        # Seeded deliberately out of chronological order: span merging must
        # sort by time itself, not rely on insertion/id order.
        _seed_face(sidecar, "/videos/a.mp4", 30.0, _emb_bytes(0.8, 0.6))
        _seed_face(sidecar, "/videos/a.mp4", 2.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(0.9, 0.4358899))
        _seed_face(sidecar, "/videos/a.mp4", 4.0, _emb_bytes(0.9, 0.4358899))

        resp = client.get(f"/api/search_face?person_id={person_id}")

        results = resp.json()["results"]
        assert len(results) == 1
        ranges = results[0]["ranges"]
        assert len(ranges) == 2
        assert ranges[0]["start"] == 0.0
        assert ranges[0]["end"] == 4.0
        assert ranges[0]["score"] == pytest.approx(1.0)
        assert ranges[1]["start"] == 30.0
        assert ranges[1]["end"] == 30.0
        # The primary start/end come from the best-scoring span.
        assert results[0]["start"] == 0.0
        assert results[0]["end"] == 4.0
        # Face results carry spans as ranges, never the text-search matched
        # array (whose renderer expects text snippets): the exact renderer
        # distinction the amended design D5 establishes.
        assert "matched" not in results[0]

    def test_unknown_person_returns_404(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/search_face?person_id=9999")

        assert resp.status_code == 404

    def test_standard_filters_apply(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        sidecar.upsert_file("/videos/shoot-a/a.mp4", folder="shoot-a", duration=10.0)
        sidecar.upsert_file("/videos/shoot-b/b.mp4", folder="shoot-b", duration=22.0)
        _seed_face(sidecar, "/videos/shoot-a/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/shoot-b/b.mp4", 0.0, _emb_bytes(1.0))

        by_folder = client.get(f"/api/search_face?person_id={person_id}&folder=shoot-a")
        by_duration = client.get(f"/api/search_face?person_id={person_id}&min_dur=15")

        assert [r["file"] for r in by_folder.json()["results"]] == ["/videos/shoot-a/a.mp4"]
        assert [r["file"] for r in by_duration.json()["results"]] == ["/videos/shoot-b/b.mp4"]

    def test_empty_faces_table_returns_empty_results(
        self, app_module, isolated_data_dir, client
    ):
        """No detections indexed at all (fresh library): the matcher must
        return empty rather than np.stack-ing an empty list."""
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)

        resp = client.get(f"/api/search_face?person_id={person_id}")

        assert resp.status_code == 200
        assert resp.json()["results"] == []

    def test_person_without_reference_embedding_returns_404(
        self, app_module, isolated_data_dir, client
    ):
        """create_person commits before photos embed, so a crash mid-enroll
        can leave a person with a NULL reference; searching them must 404,
        not np.frombuffer(None) into a 500."""
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Half Enrolled")

        resp = client.get(f"/api/search_face?person_id={person_id}")

        assert resp.status_code == 404

    def test_n_trims_to_n_files(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        for i in range(5):
            _seed_face(sidecar, f"/videos/clip{i}.mp4", 0.0, _emb_bytes(1.0))

        resp = client.get(f"/api/search_face?person_id={person_id}&n=3")

        assert len(resp.json()["results"]) == 3


class TestApiSearchFacePhoto:
    def test_photo_search_matches_like_person_search(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _seed_face(sidecar, "/videos/strong.mp4", 4.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/other.mp4", 2.0, _emb_bytes(0.0, 1.0))
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face(axis=0)]})

        resp = client.post("/api/search_face_photo", files=[
            ("file", ("cordi.png", _tiny_png_bytes(), "image/png")),
        ])

        assert resp.status_code == 200
        body = resp.json()
        assert body["query"] == "cordi.png"
        assert body["source"] == "face"
        assert [r["file"] for r in body["results"]] == ["/videos/strong.mp4"]

    def test_photo_without_face_returns_400(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(app_module, monkeypatch, {})

        resp = client.post("/api/search_face_photo", files=[
            ("file", ("empty.png", _tiny_png_bytes(), "image/png")),
        ])

        assert resp.status_code == 400

    def test_unsupported_upload_type_returns_400(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face()]})

        resp = client.post("/api/search_face_photo", files=[
            ("file", ("notes.txt", b"not an image", "text/plain")),
        ])

        assert resp.status_code == 400

    def test_min_sim_form_param_applies(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        _seed_face(sidecar, "/videos/weaker.mp4", 0.0, _emb_bytes(0.8, 0.6))
        _install_fake_face_engine(
            app_module, monkeypatch,
            {0: [_ref_face(axis=0)], 1: [_ref_face(axis=0)]},  # one per POST
        )

        loose = client.post(
            "/api/search_face_photo", data={"min_sim": "0.5"},
            files=[("file", ("c.png", _tiny_png_bytes(), "image/png"))],
        )
        strict = client.post(
            "/api/search_face_photo", data={"min_sim": "0.9"},
            files=[("file", ("c.png", _tiny_png_bytes(), "image/png"))],
        )

        assert len(loose.json()["results"]) == 1
        assert strict.json()["results"] == []


# ---------------------------------------------------------------------------
# Faces overview, face crops, enroll-from-faces, rename, merge, face_id search
# (face browser)
# ---------------------------------------------------------------------------
#
# The overview clusters stored detections on demand (design D1/D2): clusters
# are ephemeral, carry stable faces.id values, and nothing persists until a
# cluster is named. Known persons are labeled, never hidden (D3). Crops are
# cut on demand into the disposable cache (D9). These tests drive the
# endpoints with crafted unit-vector embeddings so every cosine is exact.


def _seed_face_at(sidecar, file, t, emb, det=0.9, x=0.25, y=0.1, w=0.2, h=0.3):
    sidecar.add_face(file, t=t, x=x, y=y, w=w, h=h, det_score=det, embedding=emb)


def _emb_pair_cos(cosine):
    """Two embeddings whose mutual cosine is exactly *cosine*."""
    import math
    a = _emb_bytes(1.0)
    b = _emb_bytes(cosine, math.sqrt(1 - cosine * cosine))
    return a, b


class TestApiFacesOverview:
    def test_clusters_sorted_by_clip_count_with_payload_shape(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        # Person A appears in two files, person B (orthogonal) in one.
        _seed_face_at(sidecar, "/videos/a1.mp4", 2.0, _emb_bytes(1.0), det=0.95)
        _seed_face_at(sidecar, "/videos/a2.mp4", 4.0, _emb_bytes(1.0), det=0.9)
        _seed_face_at(sidecar, "/videos/b.mp4", 0.0, _emb_bytes(0.0, 1.0), det=0.8)

        resp = client.get("/api/faces_overview")

        assert resp.status_code == 200
        clusters = resp.json()["clusters"]
        assert len(clusters) == 2
        first, second = clusters
        assert first["count"] == 2
        assert set(first["files"]) == {"/videos/a1.mp4", "/videos/a2.mp4"}
        assert second["count"] == 1
        # Payload shape per design D2.
        assert first["cluster_index"] == 0
        assert second["cluster_index"] == 1
        best = first["best"]
        assert best["file"] == "/videos/a1.mp4"  # det 0.95 seeds the cluster
        assert best["t"] == 2.0
        assert best["det_score"] == 0.95
        assert best["bbox"] == {"x": 0.25, "y": 0.1, "w": 0.2, "h": 0.3}
        assert isinstance(best["face_id"], int)
        assert first["person"] is None

    def test_sample_face_ids_are_stable_ids_capped_at_five_by_det_score(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        for i in range(7):
            _seed_face_at(
                sidecar, f"/videos/clip{i}.mp4", 0.0, _emb_bytes(1.0), det=0.9 - i * 0.05
            )
        all_ids = [f["id"] for f in sidecar.all_faces()]

        resp = client.get("/api/faces_overview")

        cluster = resp.json()["clusters"][0]
        assert cluster["sample_face_ids"] == all_ids[:5]  # seeded det-descending
        assert cluster["best"]["face_id"] == all_ids[0]

    def test_folder_param_scopes_detections(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-b/b.mp4", folder="shoot-b")
        _seed_face_at(sidecar, "/videos/shoot-a/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face_at(sidecar, "/videos/shoot-b/b.mp4", 0.0, _emb_bytes(0.0, 1.0))

        resp = client.get("/api/faces_overview?folder=shoot-a")

        clusters = resp.json()["clusters"]
        assert len(clusters) == 1
        assert clusters[0]["files"] == ["/videos/shoot-a/a.mp4"]

    def test_no_folder_covers_whole_library(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a.mp4", folder="shoot-a")
        _seed_face_at(sidecar, "/videos/shoot-a/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face_at(sidecar, "/videos/no-meta.mp4", 0.0, _emb_bytes(0.0, 1.0))

        resp = client.get("/api/faces_overview")

        assert len(resp.json()["clusters"]) == 2

    def test_known_person_labeled_above_match_threshold(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Cordillia Tan", _emb_bytes(1.0))
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face_at(sidecar, "/videos/b.mp4", 0.0, _emb_bytes(0.0, 1.0))

        resp = client.get("/api/faces_overview")

        clusters = resp.json()["clusters"]
        labeled = [c for c in clusters if c["person"] is not None]
        assert len(labeled) == 1
        assert labeled[0]["person"] == {"id": person_id, "name": "Cordillia Tan"}

    def test_labeling_is_scope_blind(self, app_module, isolated_data_dir, client):
        """Scope only controls listing, never matching (design D6): a person
        scoped to another folder still labels a matching cluster here."""
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Scoped Sam", _emb_bytes(1.0))
        sidecar.set_person_folder(person_id, "somewhere-else")
        sidecar.upsert_file("/videos/shoot-a/a.mp4", folder="shoot-a")
        _seed_face_at(sidecar, "/videos/shoot-a/a.mp4", 0.0, _emb_bytes(1.0))

        resp = client.get("/api/faces_overview?folder=shoot-a")

        assert resp.json()["clusters"][0]["person"]["id"] == person_id

    def test_strictness_maps_to_calibrated_thresholds(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        a, b = _emb_pair_cos(0.5)  # between loose (0.48) and normal (0.55)
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, a, det=0.9)
        _seed_face_at(sidecar, "/videos/b.mp4", 0.0, b, det=0.8)

        normal = client.get("/api/faces_overview").json()["clusters"]
        loose = client.get("/api/faces_overview?strictness=loose").json()["clusters"]

        assert len(normal) == 2
        assert len(loose) == 1

    def test_strict_splits_what_normal_merges(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        a, b = _emb_pair_cos(0.58)  # between normal (0.55) and strict (0.62)
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, a, det=0.9)
        _seed_face_at(sidecar, "/videos/b.mp4", 0.0, b, det=0.8)

        normal = client.get("/api/faces_overview?strictness=normal").json()["clusters"]
        strict = client.get("/api/faces_overview?strictness=strict").json()["clusters"]

        assert len(normal) == 1
        assert len(strict) == 2

    def test_unknown_strictness_rejected(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/faces_overview?strictness=extreme")
        assert resp.status_code == 422

    def test_empty_index_returns_empty_clusters(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/faces_overview")
        assert resp.status_code == 200
        assert resp.json()["clusters"] == []

    def test_browsing_persists_nothing(self, app_module, isolated_data_dir, client):
        """Spec: nothing persisted by browsing; the sidecar gains no rows."""
        sidecar = isolated_data_dir
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(1.0))

        client.get("/api/faces_overview")

        assert sidecar.counts()["files"] == 0
        assert sidecar.face_counts() == {"faces": 1, "persons": 0}


class TestApiFaceCrop:
    def _seed_one_face(self, sidecar, footage_root, emb=None):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 2.0, emb or _emb_bytes(1.0))
        return sidecar.all_faces()[0]["id"]

    def test_unknown_face_id_404(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/face_crop?face_id=9999")
        assert resp.status_code == 404

    def test_returns_jpeg_from_the_detections_frame(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        face_id = self._seed_one_face(isolated_data_dir, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: b"jpeg!")

        resp = client.get(f"/api/face_crop?face_id={face_id}")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        assert resp.content == b"jpeg!"

    def test_crop_is_cached_after_first_cut(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        face_id = self._seed_one_face(isolated_data_dir, footage_root)
        calls = {"n": 0}

        def _fake(row):
            calls["n"] += 1
            return b"jpeg!"

        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", _fake)

        first = client.get(f"/api/face_crop?face_id={face_id}")
        second = client.get(f"/api/face_crop?face_id={face_id}")

        assert first.content == second.content == b"jpeg!"
        assert calls["n"] == 1

    def test_detection_file_outside_footage_root_is_rejected(
        self, app_module, isolated_data_dir, tmp_path, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        outside = tmp_path / "outside.mp4"
        outside.write_bytes(b"fake")
        _seed_face_at(sidecar, str(outside), 0.0, _emb_bytes(1.0))
        face_id = sidecar.all_faces()[0]["id"]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: b"jpeg!")

        resp = client.get(f"/api/face_crop?face_id={face_id}")

        assert resp.status_code == 403

    def test_failed_cut_is_500_not_crash(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        face_id = self._seed_one_face(isolated_data_dir, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.get(f"/api/face_crop?face_id={face_id}")

        assert resp.status_code == 500


class TestApiPersonsFromFaces:
    def _seed_cluster(self, sidecar, footage_root, n=3):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        for i in range(n):
            _seed_face_at(sidecar, str(clip), float(i * 2), _emb_bytes(1.0), det=0.9 - i * 0.1)
        return [f["id"] for f in sidecar.all_faces()]

    def test_enrolls_person_from_detection_embeddings(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        ids = self._seed_cluster(sidecar, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: b"face-crop")

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "Cordillia Tan", "face_ids": ids},
        )

        assert resp.status_code == 200
        person = resp.json()["person"]
        assert person["name"] == "Cordillia Tan"
        assert person["photo_count"] == 3
        assert person["folder"] is None
        stored = sidecar.get_person(person["id"])
        mean = np.frombuffer(stored["embedding"], dtype=np.float32)
        assert mean[0] == pytest.approx(1.0)
        assert stored["crop"] == b"face-crop"

    def test_crop_cut_from_best_detection(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        ids = self._seed_cluster(sidecar, footage_root)
        seen = []

        def _fake(row):
            seen.append(row["id"])
            return b"face-crop"

        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", _fake)

        client.post("/api/persons/from_faces", json={"name": "C", "face_ids": ids})

        assert seen == [ids[0]]  # det 0.9 is the best detection

    def test_scope_stored_when_folder_given(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        ids = self._seed_cluster(sidecar, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "Scoped Sam", "face_ids": ids, "folder": "shoot-a"},
        )

        assert resp.json()["person"]["folder"] == "shoot-a"

    def test_same_name_extends_existing_person(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Cordillia Tan", _emb_bytes(0.0, 1.0))
        ids = self._seed_cluster(sidecar, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: b"new-crop")

        resp = client.post(
            "/api/persons/from_faces", json={"name": "Cordillia Tan", "face_ids": ids},
        )

        assert resp.json()["person"]["id"] == person_id
        stored = sidecar.get_person(person_id)
        assert stored["photo_count"] == 4  # 1 photo + 3 detections
        assert stored["crop"] == b"crop"  # existing crop kept

    def test_unknown_face_ids_rejected_and_nothing_created(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        ids = self._seed_cluster(sidecar, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "Ghost", "face_ids": ids + [9999]},
        )

        assert resp.status_code == 400
        assert sidecar.list_persons() == []

    def test_blank_name_rejected(self, app_module, isolated_data_dir, footage_root, client):
        resp = client.post("/api/persons/from_faces", json={"name": "  ", "face_ids": [1]})
        assert resp.status_code == 400

    def test_empty_face_ids_rejected(self, app_module, isolated_data_dir, client):
        resp = client.post("/api/persons/from_faces", json={"name": "C", "face_ids": []})
        assert resp.status_code == 400

    def test_enrollment_survives_uncuttable_crop(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """A missing or unreadable source frame must not block enrollment:
        the references are already in the index; the person is just
        faceless in the rail (same tolerance as _person_crop_jpeg)."""
        sidecar = isolated_data_dir
        ids = self._seed_cluster(sidecar, footage_root)
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces", json={"name": "C", "face_ids": ids},
        )

        assert resp.status_code == 200
        assert sidecar.get_person(resp.json()["person"]["id"])["crop"] is None


class TestApiPersonPatch:
    def test_rename_updates_person(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Cordi")

        resp = client.patch(f"/api/persons/{person_id}", json={"name": "Cordillia Tan"})

        assert resp.status_code == 200
        assert resp.json()["person"]["name"] == "Cordillia Tan"
        stored = sidecar.get_person(person_id)
        assert stored["name"] == "Cordillia Tan"
        assert stored["crop"] == b"crop"
        assert stored["photo_count"] == 1

    def test_rename_collision_409_with_both_ids(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        cordi_id = _seed_person(sidecar, "Cordi")
        alex_id = _seed_person(sidecar, "Alex")

        resp = client.patch(f"/api/persons/{alex_id}", json={"name": "Cordi"})

        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert detail["person_id"] == alex_id
        assert detail["existing_id"] == cordi_id
        assert detail["name"] == "Cordi"
        assert sidecar.get_person(alex_id)["name"] == "Alex"

    def test_rename_to_own_name_is_noop_success(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Cordi")
        resp = client.patch(f"/api/persons/{person_id}", json={"name": "Cordi"})
        assert resp.status_code == 200

    def test_blank_name_rejected(self, app_module, isolated_data_dir, client):
        person_id = _seed_person(isolated_data_dir, "Cordi")
        resp = client.patch(f"/api/persons/{person_id}", json={"name": "   "})
        assert resp.status_code == 400

    def test_unknown_person_404(self, app_module, isolated_data_dir, client):
        resp = client.patch("/api/persons/9999", json={"name": "Nobody"})
        assert resp.status_code == 404

    def test_promote_to_global_via_folder_null(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")

        resp = client.patch(f"/api/persons/{person_id}", json={"folder": None})

        assert resp.status_code == 200
        assert resp.json()["person"]["folder"] is None
        assert sidecar.get_person(person_id)["folder"] is None

    def test_set_folder_value(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar, "Cordi")
        resp = client.patch(f"/api/persons/{person_id}", json={"folder": "shoot-a"})
        assert resp.json()["person"]["folder"] == "shoot-a"

    def test_patch_with_no_fields_rejected(self, app_module, isolated_data_dir, client):
        person_id = _seed_person(isolated_data_dir, "Cordi")
        resp = client.patch(f"/api/persons/{person_id}", json={})
        assert resp.status_code == 400

    def test_rename_and_promote_together(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")
        resp = client.patch(
            f"/api/persons/{person_id}", json={"name": "Global Sam", "folder": None}
        )
        stored = sidecar.get_person(person_id)
        assert stored["name"] == "Global Sam"
        assert stored["folder"] is None


class TestApiPersonMerge:
    def _two_enrolled(self, sidecar):
        target = _seed_person(sidecar, "Cordillia Tan", _emb_bytes(1.0))
        source = _seed_person(sidecar, "Cordi Duplicate", _emb_bytes(0.0, 1.0))
        return target, source

    def test_merge_moves_references_and_deletes_source(
        self, app_module, isolated_data_dir, client
    ):
        import numpy as np

        sidecar = isolated_data_dir
        target, source = self._two_enrolled(sidecar)

        resp = client.post(f"/api/persons/{source}/merge", json={"into_id": target})

        assert resp.status_code == 200
        assert resp.json()["person"]["id"] == target
        assert resp.json()["person"]["photo_count"] == 2
        assert sidecar.get_person(source) is None
        # Mean recomputed over the union of references.
        mean = np.frombuffer(sidecar.get_person(target)["embedding"], dtype=np.float32)
        assert mean[0] == pytest.approx(mean[1])
        assert mean[0] > 0

    def test_search_matches_union_after_merge(self, app_module, isolated_data_dir, client):
        """Spec: searching the merged person returns the union of what
        either matched before (max-over-references matching)."""
        sidecar = isolated_data_dir
        target, source = self._two_enrolled(sidecar)
        _seed_face(sidecar, "/videos/target-clip.mp4", 0.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/source-clip.mp4", 0.0, _emb_bytes(0.0, 1.0))

        client.post(f"/api/persons/{source}/merge", json={"into_id": target})
        resp = client.get(f"/api/search_face?person_id={target}")

        files = {r["file"] for r in resp.json()["results"]}
        assert files == {"/videos/target-clip.mp4", "/videos/source-clip.mp4"}

    def test_target_keeps_crop(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        target, source = self._two_enrolled(sidecar)
        client.post(f"/api/persons/{source}/merge", json={"into_id": target})
        assert sidecar.get_person(target)["crop"] == b"crop"

    def test_cropless_target_backfilled(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        target = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(target, _emb_bytes(1.0))
        sidecar.set_person_reference(target, embedding=_emb_bytes(1.0), crop=None)
        source = _seed_person(sidecar, "Cordi Duplicate", _emb_bytes(0.0, 1.0))

        client.post(f"/api/persons/{source}/merge", json={"into_id": target})

        assert sidecar.get_person(target)["crop"] == b"crop"

    def test_unknown_source_404(self, app_module, isolated_data_dir, client):
        target = _seed_person(isolated_data_dir, "Cordillia Tan")
        resp = client.post("/api/persons/9999/merge", json={"into_id": target})
        assert resp.status_code == 404

    def test_unknown_target_404(self, app_module, isolated_data_dir, client):
        source = _seed_person(isolated_data_dir, "Cordi Duplicate")
        resp = client.post(f"/api/persons/{source}/merge", json={"into_id": 9999})
        assert resp.status_code == 404

    def test_self_merge_rejected(self, app_module, isolated_data_dir, client):
        person = _seed_person(isolated_data_dir, "Cordillia Tan")
        resp = client.post(f"/api/persons/{person}/merge", json={"into_id": person})
        assert resp.status_code == 400

    def test_faces_table_untouched(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        _seed_face(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(1.0))
        target, source = self._two_enrolled(sidecar)
        client.post(f"/api/persons/{source}/merge", json={"into_id": target})
        assert len(sidecar.all_faces()) == 1


class TestApiSearchFaceByFaceId:
    def test_finds_clips_matching_the_stored_detection(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        _seed_face(sidecar, "/videos/query.mp4", 2.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/same-person.mp4", 4.0, _emb_bytes(0.9, 0.435889894))
        _seed_face(sidecar, "/videos/other.mp4", 0.0, _emb_bytes(0.0, 1.0))
        query_id = sidecar.all_faces()[0]["id"]

        resp = client.get(f"/api/search_face?face_id={query_id}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["source"] == "face"
        files = [r["file"] for r in body["results"]]
        assert files == ["/videos/query.mp4", "/videos/same-person.mp4"]

    def test_no_reembedding_happens(self, app_module, isolated_data_dir, client, monkeypatch):
        """Search by face_id reads the stored embedding; the photo/analyzer
        path must never be touched."""
        sidecar = isolated_data_dir

        def _boom(*args, **kwargs):
            raise AssertionError("analyzer must not be loaded for face_id search")

        monkeypatch.setattr(app_module, "_face_analyzer", _boom)
        monkeypatch.setattr(app_module, "_embed_photo_faces", _boom)
        _seed_face(sidecar, "/videos/query.mp4", 2.0, _emb_bytes(1.0))
        query_id = sidecar.all_faces()[0]["id"]

        resp = client.get(f"/api/search_face?face_id={query_id}")

        assert resp.status_code == 200

    def test_unknown_face_id_404(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/search_face?face_id=9999")
        assert resp.status_code == 404

    def test_neither_param_422(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/search_face")
        assert resp.status_code == 422

    def test_both_params_422(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        person_id = _seed_person(sidecar)
        _seed_face(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(1.0))
        face_id = sidecar.all_faces()[0]["id"]
        resp = client.get(f"/api/search_face?person_id={person_id}&face_id={face_id}")
        assert resp.status_code == 422

    def test_folder_filter_applies(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.upsert_file("/videos/shoot-a/a.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-b/b.mp4", folder="shoot-b")
        _seed_face(sidecar, "/videos/shoot-a/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face(sidecar, "/videos/shoot-b/b.mp4", 0.0, _emb_bytes(1.0))
        query_id = sidecar.all_faces()[0]["id"]

        resp = client.get(f"/api/search_face?face_id={query_id}&folder=shoot-a")

        files = [r["file"] for r in resp.json()["results"]]
        assert files == ["/videos/shoot-a/a.mp4"]


class TestApiPersonsListFolderAware:
    def test_folder_param_lists_global_plus_scoped(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.create_person("Global Greta")
        sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.create_person("Other Olly", folder="shoot-b")

        resp = client.get("/api/persons?folder=shoot-a")

        names = {p["name"] for p in resp.json()["persons"]}
        assert names == {"Global Greta", "Scoped Sam"}

    def test_no_folder_lists_global_only(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.create_person("Global Greta")
        sidecar.create_person("Scoped Sam", folder="shoot-a")

        resp = client.get("/api/persons")

        names = [p["name"] for p in resp.json()["persons"]]
        assert names == ["Global Greta"]

    def test_rows_carry_folder(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        sidecar.create_person("Scoped Sam", folder="shoot-a")
        resp = client.get("/api/persons?folder=shoot-a")
        assert resp.json()["persons"][0]["folder"] == "shoot-a"


class TestApiPersonsEnrollScopedNameRegression:
    """Photo enrollment probes existing names; that probe must be
    scope-blind now that /api/persons listing is folder-filtered. A name
    held by a folder-scoped person means add-to-that-person: their crop is
    kept, and a failed enrollment must never delete them."""

    def test_photo_enroll_extends_folder_scoped_person(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.add_person_photo(person_id, _emb_bytes(1.0))
        sidecar.set_person_reference(person_id, embedding=_emb_bytes(1.0), crop=b"old-crop")
        _install_fake_face_engine(app_module, monkeypatch, {0: [_ref_face(axis=1)]})

        resp = client.post(
            "/api/persons", data={"name": "Scoped Sam"}, files=[_png_upload()],
        )

        assert resp.status_code == 200
        assert resp.json()["person"]["id"] == person_id
        stored = sidecar.get_person(person_id)
        assert stored["photo_count"] == 2
        assert stored["crop"] == b"old-crop"  # existing crop kept
        assert stored["folder"] == "shoot-a"  # scope untouched

    def test_failed_enroll_never_deletes_existing_scoped_person(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.add_person_photo(person_id, _emb_bytes(1.0))
        _install_fake_face_engine(app_module, monkeypatch, {})  # no usable face

        resp = client.post(
            "/api/persons", data={"name": "Scoped Sam"}, files=[_png_upload()],
        )

        assert resp.status_code == 400
        assert sidecar.get_person(person_id) is not None


class TestM2ReviewFindings:
    """Behaviors pinned by the M2 review: the crop seam never raises (a
    wiped cache dir must degrade to a faceless enrollment, not roll back a
    valid one), the reference cap is enforced server-side, and a cluster
    below the match threshold stays unlabeled."""

    def test_face_crop_seam_never_raises_when_cache_dir_missing(
        self, app_module, isolated_data_dir, footage_root
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"not really a video")
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(1.0))
        row = sidecar.all_faces()[0]
        assert not app_module.FACE_CROP_DIR.exists()
        # Must swallow every failure (here: ffmpeg cannot decode the fake
        # clip) and recreate the missing cache dir rather than raising.
        assert app_module._face_crop_jpeg_for_row(row) is None

    def test_from_faces_caps_references_at_top_five_by_det_score(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        import numpy as np

        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        # Seven detections; the two sharpest carry a distinct axis so the
        # stored references are provably the det_score top five.
        for i in range(7):
            axis = 1 if i < 2 else 0
            emb = np.zeros(512, dtype=np.float32)
            emb[axis] = 1.0
            _seed_face_at(sidecar, str(clip), float(i * 2), emb.tobytes(), det=0.95 - i * 0.05)
        ids = [f["id"] for f in sidecar.all_faces()]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post("/api/persons/from_faces", json={"name": "C", "face_ids": ids})

        assert resp.status_code == 200
        assert resp.json()["person"]["photo_count"] == 5
        assert resp.json()["references_added"] == 5
        stored = sidecar.person_photo_embeddings(resp.json()["person"]["id"])
        on_axis_1 = sum(
            1 for raw in stored if np.frombuffer(raw, dtype=np.float32)[1] == 1.0
        )
        assert on_axis_1 == 2  # the sharpest two made the cut

    def test_cluster_below_match_threshold_stays_unlabeled(
        self, app_module, isolated_data_dir, client
    ):
        import math

        sidecar = isolated_data_dir
        _seed_person(sidecar, "Cordillia Tan", _emb_bytes(1.0))
        # Cosine 0.3 to the reference: below FACE_MATCH_THRESHOLD (0.4).
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(0.3, math.sqrt(1 - 0.09)))

        resp = client.get("/api/faces_overview")

        assert resp.json()["clusters"][0]["person"] is None


class TestFacesOverviewEnvelopeContract:
    """Response-envelope details the faces view renders from: the strictness
    echo (so the UI select can reflect what the server actually used) and
    the per-cluster detections count shown alongside the clip count."""

    def test_envelope_echoes_strictness_and_clusters_key(
        self, app_module, isolated_data_dir, client
    ):
        body = client.get("/api/faces_overview?strictness=loose").json()
        assert set(body.keys()) == {"clusters", "strictness"}
        assert body["strictness"] == "loose"

    def test_cluster_carries_detection_count(self, app_module, isolated_data_dir, client):
        sidecar = isolated_data_dir
        _seed_face_at(sidecar, "/videos/a.mp4", 0.0, _emb_bytes(1.0))
        _seed_face_at(sidecar, "/videos/a.mp4", 2.0, _emb_bytes(1.0))
        cluster = client.get("/api/faces_overview").json()["clusters"][0]
        assert cluster["count"] == 1  # one clip
        assert cluster["detections"] == 2  # two detections in it


# ---------------------------------------------------------------------------
# Clip faces (player highlighter) and strengthen-from-index enrollment
# ---------------------------------------------------------------------------
#
# The highlighter draws stored detections over the paused player: the
# endpoint returns the sampled moment nearest the playhead (within one
# sampling interval, else nothing) plus its detections, each labeled with
# the enrolled person it matches so a known face is identified in place.


class TestApiClipFaces:
    def _clip(self, footage_root, name="clip.mp4"):
        clip = footage_root / name
        clip.write_bytes(b"fake video")
        return str(clip)

    def test_returns_nearest_sample_detections_and_timestamp(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = self._clip(footage_root)
        _seed_face_at(sidecar, clip, 4.0, _emb_bytes(1.0), det=0.9)
        _seed_face_at(sidecar, clip, 6.0, _emb_bytes(1.0), det=0.8, x=0.5)
        _seed_face_at(sidecar, clip, 6.0, _emb_bytes(0.0, 1.0), det=0.7, x=0.1)

        resp = client.get(f"/api/clip_faces?file={clip}&t=5.4")

        assert resp.status_code == 200
        body = resp.json()
        assert body["t"] == 6.0  # nearest sample to 5.4
        assert len(body["faces"]) == 2  # both detections of that frame
        face = body["faces"][0]
        assert isinstance(face["face_id"], int)
        assert set(face["bbox"].keys()) == {"x", "y", "w", "h"}
        assert "det_score" in face

    def test_beyond_one_interval_returns_empty(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        """A playhead more than one sampling interval from any sampled
        moment has no honest boxes to show; stale boxes from far away
        would sit on the wrong content."""
        sidecar = isolated_data_dir
        clip = self._clip(footage_root)
        _seed_face_at(sidecar, clip, 4.0, _emb_bytes(1.0))

        resp = client.get(f"/api/clip_faces?file={clip}&t=9.0")

        body = resp.json()
        assert body["t"] is None
        assert body["faces"] == []

    def test_exact_sample_time_hits_that_sample(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = self._clip(footage_root)
        _seed_face_at(sidecar, clip, 4.0, _emb_bytes(1.0))
        body = client.get(f"/api/clip_faces?file={clip}&t=4.0").json()
        assert body["t"] == 4.0
        assert len(body["faces"]) == 1

    def test_faceless_clip_returns_empty(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        clip = self._clip(footage_root)
        body = client.get(f"/api/clip_faces?file={clip}&t=1.0").json()
        assert body["t"] is None
        assert body["faces"] == []

    def test_file_outside_footage_root_rejected(
        self, app_module, isolated_data_dir, tmp_path, client
    ):
        outside = tmp_path / "outside.mp4"
        outside.write_bytes(b"fake")
        resp = client.get(f"/api/clip_faces?file={outside}&t=1.0")
        assert resp.status_code == 403

    def test_missing_file_404(self, app_module, isolated_data_dir, footage_root, client):
        resp = client.get(f"/api/clip_faces?file={footage_root / 'gone.mp4'}&t=1.0")
        assert resp.status_code == 404

    def test_known_person_labeled_per_face(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = self._clip(footage_root)
        person_id = _seed_person(sidecar, "Cordillia Tan", _emb_bytes(1.0))
        _seed_face_at(sidecar, clip, 4.0, _emb_bytes(1.0), det=0.9, x=0.5)
        _seed_face_at(sidecar, clip, 4.0, _emb_bytes(0.0, 1.0), det=0.8, x=0.1)

        faces = client.get(f"/api/clip_faces?file={clip}&t=4.0").json()["faces"]

        by_x = {f["bbox"]["x"]: f for f in faces}
        assert by_x[0.5]["person"] == {"id": person_id, "name": "Cordillia Tan"}
        assert by_x[0.1]["person"] is None


class TestApiPersonsFromFacesStrengthen:
    """The highlighter names a person from ONE clicked detection; with
    strengthen=true the server adds the closest matching detections the
    index already holds (at the calibrated same-person threshold), so a
    single-box enrollment still gets multi-angle references."""

    def test_strengthen_adds_matching_index_detections(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        import math

        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        # The clicked detection, two near-identical detections elsewhere
        # (cos ~0.995 and 0.98), and one unrelated face.
        _seed_face_at(sidecar, str(clip), 0.0, _emb_bytes(1.0), det=0.9)
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(0.995, math.sqrt(1 - 0.995**2)), det=0.8)
        _seed_face_at(sidecar, str(clip), 4.0, _emb_bytes(0.98, math.sqrt(1 - 0.98**2)), det=0.7)
        _seed_face_at(sidecar, str(clip), 6.0, _emb_bytes(0.0, 1.0), det=0.95)
        clicked = sidecar.all_faces()[0]["id"]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "C", "face_ids": [clicked], "strengthen": True},
        )

        assert resp.status_code == 200
        assert resp.json()["person"]["photo_count"] == 3  # clicked + 2 matches
        assert resp.json()["references_added"] == 3

    def test_strengthen_never_exceeds_the_reference_cap(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        for i in range(8):
            _seed_face_at(sidecar, str(clip), float(i * 2), _emb_bytes(1.0), det=0.9 - i * 0.02)
        clicked = sidecar.all_faces()[0]["id"]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "C", "face_ids": [clicked], "strengthen": True},
        )

        assert resp.json()["person"]["photo_count"] == 5  # FACE_ENROLL_REFERENCES

    def test_strengthen_ignores_below_cluster_threshold(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        import math

        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 0.0, _emb_bytes(1.0), det=0.9)
        # cos 0.5: same person by search standards maybe, but below the
        # 0.55 same-footage cluster threshold, so not auto-added.
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(0.5, math.sqrt(0.75)), det=0.8)
        clicked = sidecar.all_faces()[0]["id"]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "C", "face_ids": [clicked], "strengthen": True},
        )

        assert resp.json()["person"]["photo_count"] == 1

    def test_default_remains_exactly_the_given_ids(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 0.0, _emb_bytes(1.0), det=0.9)
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(1.0), det=0.8)
        clicked = sidecar.all_faces()[0]["id"]
        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", lambda row: None)

        resp = client.post(
            "/api/persons/from_faces", json={"name": "C", "face_ids": [clicked]},
        )

        assert resp.json()["person"]["photo_count"] == 1


class TestM4ReviewFindings:
    """Behaviors pinned by the M4 review: the interval cutoff is inclusive
    at its exact boundary, an equidistant playhead resolves to the earlier
    sample deterministically, and a strengthened one-box enrollment still
    cuts its chip from the face the user actually clicked."""

    def test_interval_boundary_is_inclusive(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 4.0, _emb_bytes(1.0))
        # Exactly one sampling interval away from the only sample.
        t = 4.0 + app_module.indexer_extra.FACE_FRAME_INTERVAL_SEC
        body = client.get(f"/api/clip_faces?file={clip}&t={t}").json()
        assert body["t"] == 4.0
        assert len(body["faces"]) == 1

    def test_equidistant_playhead_takes_earlier_sample(
        self, app_module, isolated_data_dir, footage_root, client
    ):
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(1.0))
        _seed_face_at(sidecar, str(clip), 6.0, _emb_bytes(1.0))
        body = client.get(f"/api/clip_faces?file={clip}&t=4.0").json()
        assert body["t"] == 2.0

    def test_strengthened_enrollment_crops_the_clicked_face(
        self, app_module, isolated_data_dir, footage_root, client, monkeypatch
    ):
        """A highlighter click is a pointing gesture: even when strengthen
        pulls in sharper same-person frames as references, the chip must be
        cut from the detection that was clicked."""
        sidecar = isolated_data_dir
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video")
        _seed_face_at(sidecar, str(clip), 0.0, _emb_bytes(1.0), det=0.3)  # clicked, soft
        _seed_face_at(sidecar, str(clip), 2.0, _emb_bytes(1.0), det=0.99)  # sharper extra
        clicked = sidecar.all_faces()[0]["id"]
        cropped = []

        def _fake(row):
            cropped.append(row["id"])
            return b"chip"

        monkeypatch.setattr(app_module, "_face_crop_jpeg_for_row", _fake)

        resp = client.post(
            "/api/persons/from_faces",
            json={"name": "C", "face_ids": [clicked], "strengthen": True},
        )

        assert resp.status_code == 200
        assert resp.json()["person"]["photo_count"] == 2  # reference set widened
        assert cropped == [clicked]  # chip from the clicked face only


class TestNullByteRejection:
    """A client-supplied path/name with an embedded null byte must be
    rejected with a clean 4xx by the shared guards, never crash
    Path.resolve() (which raises ValueError on a null byte) into an
    unhandled 500. Ported from the pre-rename broll-search line of work;
    main had no such guard. Covers the three guard seams: _safe_media_path
    (favorites/collections/thumb/preview/similar), _safe_reveal_path
    (reveal), and _safe_export_name (export name)."""

    def test_media_path_null_byte_returns_400_not_500(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.post("/api/favorites", json={"file": "a\x00b"})
        assert resp.status_code == 400

    def test_reveal_path_null_byte_returns_400_not_500(self, app_module, client):
        resp = client.post("/api/reveal", json={"file": "a\x00b"})
        assert resp.status_code == 400

    def test_export_name_null_byte_returns_400_not_500(
        self, app_module, footage_root, export_root, client
    ):
        clip = footage_root / "clip.mp4"
        clip.write_bytes(b"fake video bytes")
        resp = client.post(
            "/api/export",
            json={"items": [{"file": str(clip), "start": 0.0}], "name": "a\x00b"},
        )
        assert resp.status_code == 400

    def test_helper_accepts_clean_string(self, app_module):
        # A string without a null byte passes through untouched (no raise).
        app_module._reject_null_byte("perfectly/ordinary/name.mp4")


# ---------------------------------------------------------------------------
# _run_reindex: the background re-index worker. The heal stage (re-linking
# moved clips) runs BEFORE the vector pass; the tests below that aren't about
# heal stub it via _stub_heal_moves so they stay hermetic, and the dedicated
# heal tests further down exercise the stage itself.
# ---------------------------------------------------------------------------


def _stub_heal_moves(*args, **kwargs):
    """An empty heal_moves result (nothing moved), matching heal.heal_moves's
    return shape, so a reindex test that is not about heal can stand in for the
    stage without scanning footage or reading the sidecar."""
    return {
        "healed": [],
        "ambiguous": [],
        "vanished_unmatched": [],
        "scanned_candidates": 0,
        "errors": [],
    }


def test_run_reindex_unloads_resident_model_before_indexing(monkeypatch, tmp_path):
    """The web server's resident search model is idle during a re-index (which
    spawns its own indexer process), so _run_reindex drops it first to avoid
    holding an 8B model in memory twice."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    # Isolate the sidecar the relocate/relink/prune passes read and point the
    # footage list at an empty tmp root, so the whole moved-clip pipeline is a
    # no-op on a throwaway library instead of touching the real ~/.sentrysearch.
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"; root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])

    fake_embedder = MagicMock()
    monkeypatch.setattr(webui_app.state, "embedder", fake_embedder)
    # No store to heal/relink/prune against, and a stubbed store reopen so the
    # finally never builds a real one: this test is only about the unload.
    monkeypatch.setattr(webui_app.state, "store", None)
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    # The heal stage is covered by its own tests below; stub it so this reindex
    # test never scans the real footage roots or reads the real sidecar.
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)

    # A subprocess that exits nonzero so the metadata/ocr/speech/faces stages
    # are skipped, keeping the test fast and offline.
    fake_proc = MagicMock()
    fake_proc.stdout = iter([])
    fake_proc.returncode = 1
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)

    webui_app._run_reindex()

    fake_embedder.unload.assert_called_once()


def test_run_reindex_reopens_store_so_new_vectors_are_visible(monkeypatch, tmp_path):
    """The index is written by a separate `sentrysearch` process, which leaves
    the server's chromadb client stale: count() sees the new rows but
    get()/query() raise 'Error finding id'. _run_reindex must re-open
    state.store, or search and highlights stay broken until a server restart."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    # Isolate the sidecar the relocate/relink/prune passes read and point the
    # footage list at an empty tmp root, so the moved-clip pipeline is a no-op
    # on a throwaway library instead of touching the real ~/.sentrysearch.
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"; root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])

    old_store = MagicMock()
    new_store = MagicMock()
    monkeypatch.setattr(webui_app.state, "store", old_store)
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    # The heal stage is covered by its own tests below; stub it (state.store is
    # a live mock here, so the real heal would otherwise run) to keep this test
    # hermetic.
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)

    fake_proc = MagicMock()
    fake_proc.stdout = iter([])
    fake_proc.returncode = 0
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: new_store)
    for stage in ("_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage"):
        monkeypatch.setattr(webui_app, stage, lambda: None)

    webui_app._run_reindex()

    assert webui_app.state.store is new_store


def test_run_reindex_runs_enrichment_when_one_folder_fails(monkeypatch, tmp_path):
    """One folder failing the scene index must not skip the metadata, OCR,
    speech, and faces passes for the folders that succeeded. Before, a single
    nonzero return from any folder set one shared flag that suppressed every
    enrichment pass for the whole library."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    # _run_reindex now reads the sidecar (skip-long bookkeeping), so isolate
    # BROLL_DATA to a tmp dir; without it the run would touch the real library.
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    good = tmp_path / "good"; good.mkdir()
    bad = tmp_path / "bad"; bad.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [good, bad])
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    # Heal has its own tests below; stub it so this one only exercises the
    # enrichment-gating behavior it is about.
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)
    # OCR and speech are optional and default to off; this test is about the
    # partial-failure gate, not the pass gate, so turn both on to exercise
    # the full four-pass sequence.
    monkeypatch.setattr(
        webui_app, "INDEX_SETTINGS",
        {"skip_long": False, "max_minutes": 3.0, "ocr": True, "speech": True},
    )

    # First folder succeeds, second fails.
    returncodes = iter([0, 1])

    def fake_popen(*a, **k):
        proc = MagicMock()
        proc.stdout = iter([])
        proc.returncode = next(returncodes)
        return proc

    monkeypatch.setattr(webui_app.subprocess, "Popen", fake_popen)

    called = []
    for stage in ("_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage"):
        monkeypatch.setattr(webui_app, stage, lambda s=stage: called.append(s))

    webui_app._run_reindex()

    assert called == [
        "_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage",
    ]
    # A partial success is still a success (the good folder is up to date), so
    # it uses the "partial:" prefix (a calm heads-up), not the "error:" prefix
    # that trips the red banner.
    msg = webui_app.state.reindex_status["message"]
    assert msg.startswith("partial:")
    assert not msg.startswith("error")
    # The notice reports how many folders updated (1 of 2 here).
    assert "1 of 2 folders updated" in msg


def test_run_reindex_reports_error_when_no_folder_connected(monkeypatch, tmp_path):
    """Every tracked folder on an unplugged drive: the re-index has nothing to
    do and never launches the indexer, and it surfaces a stop (not a silent
    clean finish) so the user knows to reconnect a drive."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    missing = tmp_path / "unplugged"   # never created, so not a directory
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [missing])
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    # Heal has its own tests below; stub it here (it is not what this test is
    # about, and with no connected folders it would no-op anyway).
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)

    def boom(*a, **k):
        raise AssertionError("the indexer must not run with no connected folders")

    monkeypatch.setattr(webui_app.subprocess, "Popen", boom)

    webui_app._run_reindex()

    assert webui_app.state.reindex_status["message"].startswith("error")


def _reindex_heal_harness(monkeypatch, webui_app, tmp_path, *, store):
    """Wire a hermetic _run_reindex for the heal tests: an isolated BROLL_DATA
    (so the relocate, relink, and prune passes read an empty tmp sidecar, never
    the real ~/.sentrysearch), one connected footage root, a mock embedder, a
    *store* the caller chooses (a mock to run heal, or None to skip it), a
    subprocess that "indexes" one folder cleanly, and no-op enrichment stages.
    The caller installs its own heal.heal_moves and subprocess.Popen where it
    needs to observe them."""
    from unittest.mock import MagicMock

    # The relocate/relink/prune passes that run before heal read the sidecar; an
    # empty tmp library stands in for ~/.sentrysearch so they stay no-ops here.
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"; root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    monkeypatch.setattr(webui_app.state, "store", store)
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    for stage in ("_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage"):
        monkeypatch.setattr(webui_app, stage, lambda: None)


def test_run_reindex_heals_moves_before_the_vector_stage(monkeypatch, tmp_path):
    """The heal stage runs BEFORE the vector pass, so a moved clip is re-keyed
    in place instead of re-embedded as new; its summary counts land in
    reindex_status["heal"] in the agreed shape for /api/status to carry."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    _reindex_heal_harness(monkeypatch, webui_app, tmp_path, store=MagicMock())

    order = []

    def fake_heal(store, sidecar, roots, progress_cb=None):
        order.append("heal")
        return {
            "healed": [{"old": "/a.mp4", "new": "/b.mp4"}, {"old": "/c.mp4", "new": "/d.mp4"}],
            "ambiguous": [{"old": "/e.mp4", "candidates": ["/f.mp4", "/g.mp4"]}],
            "vanished_unmatched": ["/h.mp4"],
            "scanned_candidates": 7,
            "errors": [],
        }
    monkeypatch.setattr(webui_app.heal, "heal_moves", fake_heal)

    def fake_popen(*a, **k):
        order.append("vectors")
        proc = MagicMock()
        proc.stdout = iter([])
        proc.returncode = 0
        return proc
    monkeypatch.setattr(webui_app.subprocess, "Popen", fake_popen)

    try:
        webui_app._run_reindex()

        # Heal ran first, then the vector pass (the whole point of the ordering).
        assert order and order[0] == "heal"
        assert "vectors" in order
        assert order.index("heal") < order.index("vectors")
        # Counts are stored in the agreed shape (list lengths, not the lists).
        assert webui_app.state.reindex_status["heal"] == {
            "healed": 2, "ambiguous": 1, "vanished_unmatched": 1, "errors": 0,
        }
    finally:
        webui_app.state.reindex_status.pop("heal", None)


def test_run_reindex_survives_a_heal_failure(monkeypatch, tmp_path):
    """A heal exception must not abort the reindex: the vector and enrichment
    passes still run, the run finishes "done", and no heal summary is left."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    # Isolate the sidecar the relocate/relink/prune passes read, so an empty tmp
    # library stands in for ~/.sentrysearch and those passes stay no-ops.
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"; root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    monkeypatch.setattr(webui_app.state, "store", MagicMock())
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    # Both optional passes on, so this test still exercises the full four-pass
    # sequence surviving a heal failure (see the pass-gating tests below).
    monkeypatch.setattr(
        webui_app, "INDEX_SETTINGS",
        {"skip_long": False, "max_minutes": 3.0, "ocr": True, "speech": True},
    )
    ran = []
    for stage in ("_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage"):
        monkeypatch.setattr(webui_app, stage, lambda s=stage: ran.append(s))

    def boom_heal(*a, **k):
        raise RuntimeError("heal blew up")
    monkeypatch.setattr(webui_app.heal, "heal_moves", boom_heal)

    fake_proc = MagicMock(); fake_proc.stdout = iter([]); fake_proc.returncode = 0
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)

    try:
        webui_app._run_reindex()

        assert webui_app.state.reindex_status["message"] == "done"
        assert ran == [
            "_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage",
        ]
        # A failed heal records no summary (the key was cleared at start).
        assert "heal" not in webui_app.state.reindex_status
    finally:
        webui_app.state.reindex_status.pop("heal", None)


def test_run_reindex_clears_a_stale_heal_summary_at_start(monkeypatch, tmp_path):
    """A heal summary from a previous run must not linger. Reindex clears it at
    the start, so this run's (empty) heal replaces the stale count rather than
    /api/status showing yesterday's numbers."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    _reindex_heal_harness(monkeypatch, webui_app, tmp_path, store=MagicMock())
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)

    fake_proc = MagicMock(); fake_proc.stdout = iter([]); fake_proc.returncode = 0
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)

    # Seed a stale summary as if a previous run had healed 99 moves.
    webui_app.state.reindex_status["heal"] = {
        "healed": 99, "ambiguous": 5, "vanished_unmatched": 3, "errors": 1,
    }

    try:
        webui_app._run_reindex()

        assert webui_app.state.reindex_status["heal"] == {
            "healed": 0, "ambiguous": 0, "vanished_unmatched": 0, "errors": 0,
        }
    finally:
        webui_app.state.reindex_status.pop("heal", None)


def test_run_reindex_skips_heal_when_store_is_none(monkeypatch, tmp_path):
    """With no open store there is nothing to re-key against, so the heal stage
    is skipped silently: heal_moves is never called and no summary is recorded,
    while the rest of the reindex proceeds."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    _reindex_heal_harness(monkeypatch, webui_app, tmp_path, store=None)

    called = []
    monkeypatch.setattr(webui_app.heal, "heal_moves", lambda *a, **k: called.append(1))

    fake_proc = MagicMock(); fake_proc.stdout = iter([]); fake_proc.returncode = 0
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)

    try:
        webui_app._run_reindex()

        assert called == []  # skipped: no store to heal against
        assert "heal" not in webui_app.state.reindex_status
    finally:
        webui_app.state.reindex_status.pop("heal", None)


def test_reindex_endpoint_refuses_a_second_concurrent_run(app_module, client, monkeypatch):
    """Two near-simultaneous Re-index presses must not both launch a worker.
    The endpoint claims the running flag before spawning the thread, so the
    second press is told a run is already going instead of starting a duplicate
    indexing process."""
    # Replace the worker with a no-op so the thread does nothing (and, crucially,
    # never clears the running flag): the endpoint itself sets running=True, so
    # the second call must observe it regardless of thread timing.
    monkeypatch.setattr(app_module, "_run_reindex", lambda: None)

    first = client.post("/api/reindex")
    assert first.status_code == 200
    assert first.json()["ok"] is True
    assert app_module.state.reindex_status["running"] is True

    second = client.post("/api/reindex")
    assert second.status_code == 200
    assert second.json()["ok"] is False

    # Don't leak the running flag into other tests sharing the reloaded module.
    app_module.state.reindex_status["running"] = False


# ---------------------------------------------------------------------------
# webui.indexer_extra._length_blocked: pure unit test, no FastAPI involved.
# Importing indexer_extra pulls in heavy optional deps (insightface, etc.), so
# this is guarded with importorskip rather than a bare import, matching how
# test_shelf.py skips when an optional dependency is unavailable.
# ---------------------------------------------------------------------------


def test_length_blocked():
    indexer_extra = pytest.importorskip("webui.indexer_extra")

    # Over the limit, not force-listed: blocked.
    assert indexer_extra._length_blocked(400, "/x", 180, None) is True
    # Under the limit: never blocked.
    assert indexer_extra._length_blocked(100, "/x", 180, None) is False
    # No limit set (max_seconds falsy): never blocked.
    assert indexer_extra._length_blocked(400, "/x", 0, None) is False
    # Duration unknown (0, probe failed): never blocked.
    assert indexer_extra._length_blocked(0, "/x", 180, None) is False
    # Over the limit but the user force-added this exact path: not blocked.
    assert indexer_extra._length_blocked(400, "/x", 180, {"/x"}) is False


# ---------------------------------------------------------------------------
# /api/index_settings: skip-long-videos settings (GET default, POST + clamp)
# ---------------------------------------------------------------------------


class TestApiIndexSettings:
    def test_get_returns_default_on_fresh_data_dir(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/index_settings")

        assert resp.status_code == 200
        # Both optional passes default to off: a fresh install indexes scene,
        # metadata and faces only, and never pays for OCR or transcription
        # until the user asks for it.
        assert resp.json() == {
            "skip_long": True, "max_minutes": 3.0, "ocr": False, "speech": False,
        }

    def test_post_then_get_round_trips_a_value(self, app_module, isolated_data_dir, client):
        post_resp = client.post(
            "/api/index_settings", json={"skip_long": False, "max_minutes": 10}
        )

        assert post_resp.status_code == 200
        post_data = post_resp.json()
        assert post_data["skip_long"] is False
        assert post_data["max_minutes"] == 10.0
        assert post_data["persisted"] is True

        get_resp = client.get("/api/index_settings")

        assert get_resp.status_code == 200
        assert get_resp.json() == {
            "skip_long": False, "max_minutes": 10.0, "ocr": False, "speech": False,
        }

    def test_post_round_trips_the_optional_passes(
        self, app_module, isolated_data_dir, client
    ):
        post_resp = client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": True, "speech": True},
        )

        assert post_resp.status_code == 200
        assert post_resp.json()["ocr"] is True
        assert post_resp.json()["speech"] is True

        get_resp = client.get("/api/index_settings")

        assert get_resp.json()["ocr"] is True
        assert get_resp.json()["speech"] is True

    def test_post_omitting_a_pass_leaves_it_unchanged(
        self, app_module, isolated_data_dir, client
    ):
        """A partial update must never switch an expensive pass off by
        accident: a caller changing only the length limit does not have to
        restate the passes it does not care about."""
        client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": True, "speech": True},
        )

        resp = client.post(
            "/api/index_settings", json={"skip_long": False, "max_minutes": 9}
        )

        assert resp.status_code == 200
        assert resp.json()["ocr"] is True
        assert resp.json()["speech"] is True
        assert resp.json()["skip_long"] is False

    def test_post_can_turn_a_pass_back_off(self, app_module, isolated_data_dir, client):
        client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": True, "speech": True},
        )

        resp = client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": False, "speech": False},
        )

        assert resp.json()["ocr"] is False
        assert resp.json()["speech"] is False

    def test_post_clamps_max_minutes_below_floor_to_half_a_minute(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.post(
            "/api/index_settings", json={"skip_long": True, "max_minutes": 0}
        )

        assert resp.status_code == 200
        assert resp.json()["max_minutes"] == 0.5

    def test_post_clamps_negative_max_minutes_to_half_a_minute(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.post(
            "/api/index_settings", json={"skip_long": True, "max_minutes": -3}
        )

        assert resp.status_code == 200
        assert resp.json()["max_minutes"] == 0.5


# ---------------------------------------------------------------------------
# /api/skipped: videos discovered but not indexed for exceeding the length
# limit
# ---------------------------------------------------------------------------


class TestApiSkipped:
    def test_empty_when_nothing_skipped(self, app_module, isolated_data_dir, client):
        resp = client.get("/api/skipped")

        assert resp.status_code == 200
        assert resp.json() == {"skipped": []}

    def test_skipped_row_appears_with_basename_as_name(
        self, app_module, isolated_data_dir, client
    ):
        sidecar = isolated_data_dir
        sidecar.record_skipped("/videos/shoot-a/long_interview.mp4", "shoot-a", 900.0)

        resp = client.get("/api/skipped")

        assert resp.status_code == 200
        assert resp.json() == {
            "skipped": [
                {
                    "path": "/videos/shoot-a/long_interview.mp4",
                    "name": "long_interview.mp4",
                    "folder": "shoot-a",
                    "duration": 900.0,
                }
            ]
        }


# ---------------------------------------------------------------------------
# /api/index_one: force-add a single over-length clip from the skipped list
# ---------------------------------------------------------------------------


class TestApiIndexOne:
    def test_empty_path_returns_400(self, app_module, footage_root, client):
        resp = client.post("/api/index_one", json={"path": ""})

        assert resp.status_code == 400

    def test_path_outside_footage_root_returns_403(
        self, app_module, footage_root, tmp_path, client
    ):
        outside = tmp_path / "not_tracked"
        outside.mkdir()
        a_file = outside / "clip.mp4"
        a_file.write_bytes(b"fake video bytes")

        resp = client.post("/api/index_one", json={"path": str(a_file)})

        assert resp.status_code == 403

    def test_bogus_nonexistent_path_returns_404(self, app_module, footage_root, client):
        missing = footage_root / "does_not_exist.mp4"

        resp = client.post("/api/index_one", json={"path": str(missing)})

        assert resp.status_code == 404

    def test_valid_path_inside_tracked_root_force_indexes(
        self, app_module, footage_root, client, monkeypatch
    ):
        """A real file inside a tracked footage root is force-indexed and a
        re-index is kicked off. _run_reindex is stubbed to a no-op (an
        allowed test technique used elsewhere in this file, e.g.
        test_reindex_endpoint_refuses_a_second_concurrent_run) so the test
        never runs the real heavy indexer thread."""
        monkeypatch.setattr(app_module, "_run_reindex", lambda: None)
        clip = footage_root / "long_clip.mp4"
        clip.write_bytes(b"fake video bytes")

        resp = client.post("/api/index_one", json={"path": str(clip)})

        assert resp.status_code == 200
        assert resp.json() == {"ok": True}

        # Don't leak the running flag into other tests sharing the reloaded
        # module (same precaution as test_reindex_endpoint_refuses_a_second_concurrent_run).
        app_module.state.reindex_status["running"] = False

    def test_returns_ok_false_when_a_reindex_is_already_running(
        self, app_module, footage_root, client, monkeypatch
    ):
        monkeypatch.setattr(app_module, "_run_reindex", lambda: None)
        clip = footage_root / "another_clip.mp4"
        clip.write_bytes(b"fake video bytes")
        app_module.state.reindex_status["running"] = True

        try:
            resp = client.post("/api/index_one", json={"path": str(clip)})
        finally:
            app_module.state.reindex_status["running"] = False

        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is False
        assert "message" in data


# ---------------------------------------------------------------------------
# Rename recovery: following renamed roots, holding back probable renames
# ---------------------------------------------------------------------------


def _fake_probe_ok(monkeypatch, app_module, fingerprint=None):
    """Make every content probe report the fingerprint the tests seed rows
    with, standing in for ffprobe/ffmpeg on files that are empty stubs."""
    meta = {"duration": 12.0, "width": 1920, "height": 1080,
            "captured_at": "2026-07-01T10:00:00", "captured_approx": 0,
            "phash": "aaaa111122223333"}
    meta.update(fingerprint or {})
    monkeypatch.setattr(
        app_module.indexer_extra, "probe_metadata", lambda path: dict(meta)
    )


def _seed_indexed(sidecar, path, folder):
    sidecar.upsert_file(
        str(path), folder=folder, duration=12.0,
        captured_at="2026-07-01T10:00:00", width=1920, height=1080,
        phash="aaaa111122223333",
    )


class TestRelocateMissingRoots:
    def _second_root(self, app_module, tmp_path, isolated_data_dir):
        """Add a second tracked root with two indexed clips on disk."""
        shoot = tmp_path / "shootA"
        (shoot / "day1").mkdir(parents=True)
        (shoot / "day1" / "C1.MP4").write_bytes(b"")
        (shoot / "C2.MP4").write_bytes(b"")
        assert app_module._add_footage_root(shoot)[0] == "added"
        _seed_indexed(isolated_data_dir, shoot / "day1" / "C1.MP4", "day1")
        _seed_indexed(isolated_data_dir, shoot / "C2.MP4", ".")
        return shoot

    def test_renamed_root_is_followed_whole(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        shoot = self._second_root(app_module, tmp_path, isolated_data_dir)
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)
        _fake_probe_ok(monkeypatch, app_module)
        new = tmp_path / "shootB"
        os.rename(shoot, new)

        followed = app_module._relocate_missing_roots()

        assert followed == [(str(shoot), str(new))]
        assert new in app_module.FOOTAGE_ROOTS
        assert shoot not in app_module.FOOTAGE_ROOTS
        # Every stored record moved; folder labels stayed relative.
        assert isolated_data_dir.has_file(str(new / "day1" / "C1.MP4"))
        assert not isolated_data_dir.has_file(str(shoot / "day1" / "C1.MP4"))
        assert isolated_data_dir.get_file(str(new / "day1" / "C1.MP4"))["folder"] == "day1"
        assert sorted(store.renamed_files) == [
            (str(shoot / "C2.MP4"), str(new / "C2.MP4")),
            (str(shoot / "day1" / "C1.MP4"), str(new / "day1" / "C1.MP4")),
        ]
        # The follow is persisted and reported for the one-time page notice.
        assert app_module.RENAMED_ROOTS[-1] == {"from": str(shoot), "to": str(new)}
        saved = json.loads(app_module._roots_file().read_text())
        assert str(new) in saved and str(shoot) not in saved

    def test_status_reports_followed_renames(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch, client
    ):
        shoot = self._second_root(app_module, tmp_path, isolated_data_dir)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        _fake_probe_ok(monkeypatch, app_module)
        new = tmp_path / "shootB"
        os.rename(shoot, new)
        app_module._relocate_missing_roots()

        resp = client.get("/api/status")

        assert resp.status_code == 200
        assert {"from": str(shoot), "to": str(new)} in resp.json()["renamed_roots"]

    def test_unplugged_drive_is_left_alone(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        """A root whose parent folder is gone too is an unplugged drive, not
        a rename: nothing moves, nothing is dropped."""
        gone_parent = tmp_path / "drive" / "shootA"
        gone_parent.mkdir(parents=True)
        assert app_module._add_footage_root(gone_parent)[0] == "added"
        _seed_indexed(isolated_data_dir, gone_parent / "C1.MP4", ".")
        import shutil as _sh
        _sh.rmtree(tmp_path / "drive")

        assert app_module._relocate_missing_roots() == []
        assert gone_parent in app_module.FOOTAGE_ROOTS
        assert isolated_data_dir.has_file(str(gone_parent / "C1.MP4"))

    def test_volume_roots_never_auto_follow(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        """A tracked folder directly under /Volumes IS a drive: unplugged and
        renamed look identical there, and a mounted backup clone could pass
        validation -- so it is deliberately left for the user."""
        volumes = tmp_path / "Volumes"
        drive = volumes / "ShootDrive"
        drive.mkdir(parents=True)
        (drive / "C1.MP4").write_bytes(b"")
        assert app_module._add_footage_root(drive)[0] == "added"
        _seed_indexed(isolated_data_dir, drive / "C1.MP4", ".")
        monkeypatch.setattr(app_module, "_VOLUMES_DIR", volumes)
        _fake_probe_ok(monkeypatch, app_module)
        os.rename(drive, volumes / "RenamedDrive")

        assert app_module._relocate_missing_roots() == []
        assert drive in app_module.FOOTAGE_ROOTS

    def test_two_matching_siblings_are_ambiguous(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        shoot = self._second_root(app_module, tmp_path, isolated_data_dir)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        _fake_probe_ok(monkeypatch, app_module)
        new = tmp_path / "shootB"
        os.rename(shoot, new)
        # A second sibling with the same relative layout (a hand copy).
        twin = tmp_path / "shootC"
        (twin / "day1").mkdir(parents=True)
        (twin / "day1" / "C1.MP4").write_bytes(b"")
        (twin / "C2.MP4").write_bytes(b"")

        assert app_module._relocate_missing_roots() == []
        assert shoot in app_module.FOOTAGE_ROOTS

    def test_follow_dedupes_when_user_already_added_new_path(
        self, app_module, isolated_data_dir, tmp_path, monkeypatch
    ):
        shoot = self._second_root(app_module, tmp_path, isolated_data_dir)
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        _fake_probe_ok(monkeypatch, app_module)
        new = tmp_path / "shootB"
        os.rename(shoot, new)
        assert app_module._add_footage_root(new)[0] == "added"

        app_module._relocate_missing_roots()

        assert app_module.FOOTAGE_ROOTS.count(new) == 1
        assert shoot not in app_module.FOOTAGE_ROOTS


class TestPruneHoldsProbableRenames:
    def test_startup_prune_spares_renamed_looking_clips(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        old = footage_root / "day 4" / "C1.MP4"
        _seed_indexed(isolated_data_dir, old, "day 4")
        moved = footage_root / "day4 final" / "C1.MP4"
        moved.parent.mkdir(parents=True)
        moved.write_bytes(b"")

        assert app_module._prune_missing_files(hold_probable_renames=True) == 0
        assert isolated_data_dir.has_file(str(old))

    def test_reindex_prune_still_clears_them(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        """The re-index runs the reconnect first, so its prune pass (the
        default, no hold) may clear what the reconnect chose not to touch."""
        store = FakeStore([])
        monkeypatch.setattr(app_module.state, "store", store)
        old = footage_root / "day 4" / "C1.MP4"
        _seed_indexed(isolated_data_dir, old, "day 4")
        moved = footage_root / "day4 final" / "C1.MP4"
        moved.parent.mkdir(parents=True)
        moved.write_bytes(b"")

        assert app_module._prune_missing_files() == 1
        assert not isolated_data_dir.has_file(str(old))
        assert store.removed_files == [str(old)]

    def test_truly_deleted_clips_still_prune_at_startup(
        self, app_module, isolated_data_dir, footage_root, monkeypatch
    ):
        monkeypatch.setattr(app_module.state, "store", FakeStore([]))
        gone = footage_root / "day 4" / "C1.MP4"
        _seed_indexed(isolated_data_dir, gone, "day 4")

        assert app_module._prune_missing_files(hold_probable_renames=True) == 1
        assert not isolated_data_dir.has_file(str(gone))


# ---------------------------------------------------------------------------
# Optional index passes: OCR and speech are opt-in and off by default, so a
# re-index runs metadata and faces only unless the preference says otherwise.
# ---------------------------------------------------------------------------


def _pass_gate_harness(monkeypatch, webui_app, tmp_path, *, ocr, speech):
    """Stub a re-index down to just its stage sequence and return the recorder.

    Everything the run touches outside the stages (footage roots, the resident
    model, the store reopen, heal, and the indexer subprocess) is stubbed, so
    what remains under test is only which stages the preference lets run.
    """
    from unittest.mock import MagicMock

    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"
    root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])
    monkeypatch.setattr(webui_app.state, "embedder", MagicMock())
    monkeypatch.setattr(webui_app.state, "store", MagicMock())
    monkeypatch.setattr(webui_app, "SentryStore", lambda *a, **k: MagicMock())
    monkeypatch.setattr(webui_app.heal, "heal_moves", _stub_heal_moves)
    monkeypatch.setattr(
        webui_app, "INDEX_SETTINGS",
        {"skip_long": False, "max_minutes": 3.0, "ocr": ocr, "speech": speech},
    )

    fake_proc = MagicMock()
    fake_proc.stdout = iter([])
    fake_proc.returncode = 0
    monkeypatch.setattr(webui_app.subprocess, "Popen", lambda *a, **k: fake_proc)

    ran = []
    for stage in (
        "_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage",
    ):
        monkeypatch.setattr(webui_app, stage, lambda s=stage: ran.append(s))
    return ran


def test_run_reindex_skips_both_optional_passes_by_default(monkeypatch, tmp_path):
    """The whole point of the change: the default re-index does not pay for
    OCR or transcription. Metadata and faces are mandatory and still run."""
    from webui import app as webui_app

    ran = _pass_gate_harness(monkeypatch, webui_app, tmp_path, ocr=False, speech=False)

    webui_app._run_reindex()

    assert ran == ["_run_metadata_stage", "_run_faces_stage"]
    assert webui_app.state.reindex_status["message"] == "done"


def test_run_reindex_runs_only_ocr_when_only_ocr_is_enabled(monkeypatch, tmp_path):
    from webui import app as webui_app

    ran = _pass_gate_harness(monkeypatch, webui_app, tmp_path, ocr=True, speech=False)

    webui_app._run_reindex()

    assert ran == ["_run_metadata_stage", "_run_ocr_stage", "_run_faces_stage"]


def test_run_reindex_runs_only_speech_when_only_speech_is_enabled(monkeypatch, tmp_path):
    from webui import app as webui_app

    ran = _pass_gate_harness(monkeypatch, webui_app, tmp_path, ocr=False, speech=True)

    webui_app._run_reindex()

    assert ran == ["_run_metadata_stage", "_run_speech_stage", "_run_faces_stage"]


def test_run_reindex_runs_every_pass_when_both_are_enabled(monkeypatch, tmp_path):
    from webui import app as webui_app

    ran = _pass_gate_harness(monkeypatch, webui_app, tmp_path, ocr=True, speech=True)

    webui_app._run_reindex()

    assert ran == [
        "_run_metadata_stage", "_run_ocr_stage", "_run_speech_stage", "_run_faces_stage",
    ]


def test_run_reindex_fixes_its_passes_at_start_so_a_mid_run_toggle_is_ignored(
    monkeypatch, tmp_path
):
    """A preference flipped while an index is running must not change that
    run's stage list, since the progress stepper was already sized from it.
    The change applies to the next run instead."""
    from webui import app as webui_app

    ran = _pass_gate_harness(monkeypatch, webui_app, tmp_path, ocr=False, speech=False)

    # The metadata stage stands in for "the run is now in flight": it flips
    # both passes on partway through, after the run read the preference.
    def _flip_then_record():
        ran.append("_run_metadata_stage")
        webui_app.INDEX_SETTINGS = {
            "skip_long": False, "max_minutes": 3.0, "ocr": True, "speech": True,
        }

    monkeypatch.setattr(webui_app, "_run_metadata_stage", _flip_then_record)

    webui_app._run_reindex()

    assert ran == ["_run_metadata_stage", "_run_faces_stage"]


def test_ocr_stage_survives_a_missing_recognizer(monkeypatch, tmp_path):
    """A missing ocrmac is one broken dependency, not a failed re-index: the
    stage reports it and the run carries on."""
    from unittest.mock import MagicMock
    from webui import app as webui_app

    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"
    root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])
    monkeypatch.setattr(webui_app.state, "store", MagicMock())

    def _boom(*a, **k):
        raise ImportError("No module named 'ocrmac'")

    monkeypatch.setattr(webui_app.indexer_extra, "run_ocr", _boom)

    # Must not raise: the caller runs the remaining stages after this.
    webui_app._run_ocr_stage()


def test_speech_stage_survives_a_missing_whisper_binding(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from webui import app as webui_app

    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "data"))
    root = tmp_path / "footage"
    root.mkdir()
    monkeypatch.setattr(webui_app, "FOOTAGE_ROOTS", [root])
    monkeypatch.setattr(webui_app.state, "store", MagicMock())

    def _boom(*a, **k):
        raise ImportError("No module named 'pywhispercpp'")

    monkeypatch.setattr(webui_app.indexer_extra, "run_speech", _boom)

    webui_app._run_speech_stage()


class TestStatusReportsEnabledPasses:
    """/api/status carries the enabled passes so the progress stepper can size
    itself to the stages a run will actually execute."""

    def test_defaults_report_both_passes_off(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fakes(app_module, monkeypatch, [])

        resp = client.get("/api/status")

        assert resp.status_code == 200
        assert resp.json()["index_passes"] == {"ocr": False, "speech": False}

    def test_enabling_a_pass_shows_up_in_status(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        _install_fakes(app_module, monkeypatch, [])
        client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": True, "speech": False},
        )

        resp = client.get("/api/status")

        assert resp.json()["index_passes"] == {"ocr": True, "speech": False}


class TestSearchTextReportsPassState:
    """An empty text-search result is ambiguous on its own now that the passes
    are optional: no match, or the pass never ran? /api/search_text answers it."""

    def test_pass_off_and_nothing_indexed(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["results"] == []
        assert data["passes"]["ocr"] == {"enabled": False, "indexed": False}

    def test_pass_off_but_segments_exist_from_an_earlier_run(
        self, app_module, isolated_data_dir, client
    ):
        """Turning a pass off keeps what it already indexed searchable, so the
        UI must not claim the feature is unindexed."""
        isolated_data_dir.add_segment(
            "/videos/booth.mp4", start=1.0, end=2.0, source="ocr", text="Booth 12"
        )

        resp = client.get("/api/search_text", params={"q": "zzznomatch", "source": "ocr"})

        data = resp.json()
        assert data["results"] == []
        assert data["passes"]["ocr"] == {"enabled": False, "indexed": True}

    def test_pass_on_is_reported(self, app_module, isolated_data_dir, client):
        client.post(
            "/api/index_settings",
            json={"skip_long": True, "max_minutes": 3, "ocr": True, "speech": True},
        )

        resp = client.get("/api/search_text", params={"q": "booth", "source": "speech"})

        assert resp.json()["passes"]["speech"] == {"enabled": True, "indexed": False}

    def test_only_the_queried_source_is_reported(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.get("/api/search_text", params={"q": "booth", "source": "ocr"})

        assert set(resp.json()["passes"]) == {"ocr"}

    def test_both_sources_reported_when_the_caller_does_not_narrow(
        self, app_module, isolated_data_dir, client
    ):
        resp = client.get("/api/search_text", params={"q": "booth"})

        assert set(resp.json()["passes"]) == {"ocr", "speech"}

    def test_indexed_is_per_source_not_shared(
        self, app_module, isolated_data_dir, client
    ):
        """OCR data must not make spoken search look indexed."""
        isolated_data_dir.add_segment(
            "/videos/sign.mp4", start=1.0, end=2.0, source="ocr", text="Booth 7"
        )

        resp = client.get("/api/search_text", params={"q": "booth"})

        passes = resp.json()["passes"]
        assert passes["ocr"]["indexed"] is True
        assert passes["speech"]["indexed"] is False
