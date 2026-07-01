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

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Fakes for the resident model/store, so tests never load Qwen or ChromaDB.
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Stands in for LocalEmbedder: embed_query returns a fixed dummy vector."""

    def embed_query(self, query_text: str, verbose: bool = False) -> list[float]:
        return [0.1, 0.2, 0.3]


class FakeStore:
    """Stands in for SentryStore: search() returns a pre-seeded hit list,
    trimmed to n_results the same way the real store trims to n."""

    def __init__(self, hits: list[dict]):
        self._hits = hits

    def search(self, query_embedding: list[float], n_results: int = 5) -> list[dict]:
        return self._hits[:n_results]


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
def app_module(isolated_data_dir):
    """Reload webui.app after sidecar is reloaded, so app's own `from webui
    import sidecar` binding points at the same reloaded module instance."""
    from webui import app as app_module

    importlib.reload(app_module)
    return app_module


@pytest.fixture
def client(app_module):
    """A TestClient that never runs FastAPI's lifespan (see module docstring),
    so state.embedder / state.store are only ever the fakes a test installs."""
    return TestClient(app_module.app)


def _install_fakes(app_module, monkeypatch, hits: list[dict]) -> None:
    monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
    monkeypatch.setattr(app_module.state, "store", FakeStore(hits))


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
# /api/search: default (unfiltered, unscoped) behavior must not change
# ---------------------------------------------------------------------------


class TestApiSearchDefaultBehaviorUnchanged:
    def test_unfiltered_unscoped_search_response_shape(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """The default /api/search?q=... response must be byte-for-byte the
        same shape as before this change: {query, results: [{file, filename,
        start, end, duration, score, thumb, preview}]}."""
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
        }
        assert result["file"] == "/videos/a.mp4"
        assert result["filename"] == "a.mp4"
        assert result["start"] == 1.0
        assert result["end"] == 4.0
        assert result["duration"] == 3.0
        assert result["score"] == 0.87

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

    def test_store_search_uses_plain_n_when_no_filter_or_folder_is_active(
        self, app_module, isolated_data_dir, client, monkeypatch
    ):
        """No point over-fetching when nothing will be dropped: the default,
        unscoped, unfiltered path asks the store for exactly n."""
        captured_n_results = {}

        class RecordingStore(FakeStore):
            def search(self, query_embedding, n_results=5):
                captured_n_results["value"] = n_results
                return super().search(query_embedding, n_results)

        monkeypatch.setattr(app_module.state, "embedder", FakeEmbedder())
        monkeypatch.setattr(app_module.state, "store", RecordingStore([]))

        client.get("/api/search", params={"q": "q", "n": 5})

        assert captured_n_results["value"] == 5
