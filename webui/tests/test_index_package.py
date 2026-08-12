"""Portable index export/import and BROLL_DATA location helpers.

Isolated under a tmp BROLL_DATA so nothing touches ~/.sentrysearch.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sentrysearch.store import SentryStore, default_db_path
from webui import index_package, sidecar
from webui.index_package import IndexPackageError


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    data = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(data))
    monkeypatch.delenv("BROLL_DB", raising=False)
    data.mkdir()
    sidecar.init_db()
    return data


def _seed_sidecar(path: str = "/Volumes/Drive/clip.mp4") -> None:
    sidecar.upsert_file(
        path,
        folder="Drive",
        duration=3.0,
        captured_at=None,
        captured_approx=0,
        width=1920,
        height=1080,
        phash="abc",
    )


def test_default_db_path_nests_under_broll_data(isolated, monkeypatch):
    monkeypatch.setenv("BROLL_DATA", str(isolated))
    assert default_db_path() == isolated / "db"


def test_export_requires_sqlite(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("BROLL_DATA", str(empty))
    with pytest.raises(IndexPackageError, match="Nothing to export"):
        index_package.export_index(tmp_path / "out")


def test_export_and_import_roundtrip(isolated, tmp_path, monkeypatch):
    _seed_sidecar("/Volumes/T7/a.mp4")
    store = SentryStore(backend="local", model="qwen2b")
    store.add_chunk(
        chunk_id="chunk-a",
        embedding=[0.1] * 8,
        metadata={
            "source_file": "/Volumes/T7/a.mp4",
            "start_time": 0.0,
            "end_time": 2.0,
            "folder": "T7",
        },
    )

    export_dir = tmp_path / "export"
    result = index_package.export_index(export_dir, model="qwen2b")
    assert result["ok"] is True
    assert (export_dir / "broll.sqlite3").is_file()
    assert (export_dir / "db").is_dir()
    assert (export_dir / "brolly-index-manifest.json").is_file()
    manifest = json.loads((export_dir / "brolly-index-manifest.json").read_text())
    assert manifest["file_count"] == 1
    assert manifest["model"] == "qwen2b"

    other = tmp_path / "other_index"
    other.mkdir()
    imported = index_package.import_index(export_dir, destination=other, model="qwen2b")
    assert imported["ok"] is True
    assert (other / "broll.sqlite3").is_file()
    assert (other / "db").is_dir()
    con = sqlite3.connect(str(other / "broll.sqlite3"))
    try:
        n = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    finally:
        con.close()
    assert n == 1


def test_import_in_place(isolated, tmp_path, monkeypatch):
    _seed_sidecar()
    export_dir = tmp_path / "export"
    index_package.export_index(export_dir, model="qwen2b")
    result = index_package.import_index(
        export_dir, destination=export_dir, model="qwen2b", in_place=True
    )
    assert result["in_place"] is True
    assert result["ok"] is True


def test_import_rejects_non_index_folder(tmp_path):
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "readme.txt").write_text("nope")
    with pytest.raises(IndexPackageError, match="does not look like"):
        index_package.import_index(junk, destination=tmp_path / "dest")


def test_summarize_location(isolated):
    _seed_sidecar()
    summary = index_package.summarize_location(isolated, model="qwen8b")
    assert summary["exists"] is True
    assert summary["manifest"]["file_count"] == 1
    assert "path" in summary


def test_api_index_location_export_import(
    tmp_path, monkeypatch
):
    """End-to-end through FastAPI TestClient with isolated BROLL_DATA."""
    import importlib

    from fastapi.testclient import TestClient

    data = tmp_path / "live_index"
    data.mkdir()
    footage = tmp_path / "footage"
    footage.mkdir()
    conf = tmp_path / "brolly.conf"
    monkeypatch.setenv("BROLL_DATA", str(data))
    monkeypatch.delenv("BROLL_DB", raising=False)
    monkeypatch.setenv("BROLL_FOOTAGE", str(footage))
    monkeypatch.setenv("BROLL_CONF", str(conf))
    monkeypatch.setenv("BROLL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("BROLL_EXPORT_DIR", str(tmp_path / "exports"))

    from webui import sidecar as sidecar_mod
    importlib.reload(sidecar_mod)
    from webui import app as app_module
    importlib.reload(app_module)

    app_module.state.store = SentryStore(backend="local", model="qwen2b")
    app_module.state.embedder = None
    app_module.sidecar.init_db()
    app_module.sidecar.upsert_file(
        str(footage / "clip.mp4"),
        folder="f",
        duration=1.0,
        captured_at=None,
        captured_approx=0,
        width=640,
        height=360,
        phash="x",
    )

    client = TestClient(app_module.app)

    loc = client.get("/api/index_location")
    assert loc.status_code == 200
    assert Path(loc.json()["path"]).resolve() == data.resolve()

    export_dest = tmp_path / "exported"
    export_dest.mkdir()
    exp = client.post("/api/index/export", json={"destination": str(export_dest)})
    assert exp.status_code == 200, exp.text
    assert (export_dest / "broll.sqlite3").is_file()

    other = tmp_path / "imported_live"
    other.mkdir()
    imp = client.post(
        "/api/index/import",
        json={
            "source": str(export_dest),
            "destination": str(other),
            "use_as_location": True,
        },
    )
    assert imp.status_code == 200, imp.text
    body = imp.json()
    assert body["ok"] is True
    assert body["switched"] is True
    loc2 = client.get("/api/index_location")
    assert Path(loc2.json()["path"]).resolve() == other.resolve()
    conf_text = conf.read_text()
    assert "BROLL_DATA=" in conf_text
    assert str(other) in conf_text
