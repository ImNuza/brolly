"""Real SQLite + Chroma integration, no model or user's footage involved."""
import importlib
import shutil

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    root = tmp_path / "footage"
    root.mkdir()
    for key, value in {
        "BROLL_DATA": tmp_path / "data", "BROLL_FOOTAGE": root,
        "BROLL_CACHE": tmp_path / "cache", "BROLL_CONF": tmp_path / "brolly.conf",
        "BROLL_EXPORT_DIR": tmp_path / "exports", "BROLL_DB": tmp_path / "vectors",
    }.items():
        monkeypatch.setenv(key, str(value))
    from webui import app, sidecar
    from sentrysearch.store import SentryStore
    importlib.reload(sidecar)
    sidecar.init_db()
    importlib.reload(app)
    app.THUMB_DIR.mkdir(parents=True)
    app.PREVIEW_DIR.mkdir(parents=True)
    store = SentryStore(db_path=tmp_path / "vectors", backend="local", model="qwen2b", resolver=app._resolve_asset_path)
    monkeypatch.setattr(app.state, "store", store)
    class Embedder:
        def embed_query(self, *args, **kw): return [1., 0., 0.]
        def embed_image(self, *args, **kw): return [1., 0., 0.]
    monkeypatch.setattr(app.state, "embedder", Embedder())
    source = root / "before.mp4"
    source.write_bytes(b"test-video" * 8000)
    asset = sidecar.ensure_asset(str(source), root=root)
    sidecar.upsert_file(str(source), folder=".", duration=8., width=1280, height=720)
    sidecar.add_segment(str(source), start=1., end=3., source="speech", text="Welcome to the studio")
    sidecar.add_favorite_asset(asset)
    collection = sidecar.create_collection("Trove test")
    sidecar.add_to_collection(collection, str(source))
    store.add_chunks([{"asset_id": asset, "start_time": 1., "end_time": 3., "embedding": [1., 0., 0.]}])
    yield app, sidecar, store, TestClient(app.app), root, source, asset


def test_stable_reference_follows_rename_and_keeps_analysis(bridge):
    app, sidecar, store, client, root, source, asset = bridge
    before = store.get_stats()["total_chunks"]
    moved = root / "new folder" / "renamed.mp4"
    moved.parent.mkdir()
    source.rename(moved)
    # Missing media is a recoverable conflict, never an implicit deletion.
    assert client.get(f"/api/assets/{asset}/file").status_code == 409
    assert sidecar.get_asset(asset) is not None
    response = client.post("/api/reconcile")
    assert response.status_code == 200
    assert len(response.json()["rediscovered"]) == 1
    detail = client.get(f"/api/assets/{asset}").json()
    assert detail["file"] == str(moved)
    assert detail["transcript"] == "Welcome to the studio"
    assert detail["available"] is True
    media = client.get(f"/api/assets/{asset}/file", headers={"Range": "bytes=0-9"})
    assert media.status_code == 206
    assert media.content == b"test-video"
    assert store.get_stats()["total_chunks"] == before
    scene = client.get("/api/search", params={"q": "studio"}).json()["results"]
    assert scene[0]["asset_id"] == asset
    assert scene[0]["file"] == str(moved)
    text = client.get("/api/search_text", params={"q": "Welcome", "source": "speech"}).json()["results"]
    assert text[0]["asset_id"] == asset
    assert client.get("/api/favorites").status_code == 200
    assert asset in {row["asset_id"] for row in sidecar.list_favorites()}


def test_copy_reuses_asset_and_remains_playable_when_original_moves(bridge):
    app, sidecar, store, client, root, source, asset = bridge
    copy = root / "copy.mp4"
    shutil.copyfile(source, copy)
    assert client.post("/api/reconcile").status_code == 200
    assert sidecar.asset_for_path(str(copy)) == asset
    source.rename(root.parent / "outside.mp4")
    response = client.get(f"/api/assets/{asset}/file")
    assert response.status_code == 200
    assert response.content == copy.read_bytes()
    assert store.get_stats()["total_chunks"] == 1


def test_offline_reconnect_never_deletes_asset(bridge):
    app, sidecar, store, client, root, source, asset = bridge
    disconnected = root.with_name("offline")
    root.rename(disconnected)
    # Do not use root relocation for this test: stat reconciliation models an
    # unplugged mount and must retain every analysis row.
    app._reconcile_library(discover=False)
    assert client.get(f"/api/assets/{asset}").json()["available"] is False
    assert client.get(f"/api/assets/{asset}/preview").status_code == 409
    assert store.get_stats()["total_chunks"] == 1
    disconnected.rename(root)
    assert client.get(f"/api/assets/{asset}/file").status_code == 200


def test_bridge_rejects_unknown_ids_untracked_paths_and_cross_origin(bridge):
    app, sidecar, store, client, root, source, asset = bridge
    assert client.get("/api/assets/unknown").status_code == 404
    assert client.get(f"/api/assets/{asset}/invalid").status_code == 404
    assert client.post("/api/reconcile", headers={"Origin": "https://evil.example"}).status_code == 403
    app.state.reconcile_lock.acquire()
    try:
        assert client.post("/api/reconcile").status_code == 409
    finally:
        app.state.reconcile_lock.release()
    outside = root.parent / "private.mp4"
    outside.write_bytes(b"private" * 10000)
    foreign = sidecar.ensure_asset(str(outside))
    assert client.get(f"/api/assets/{foreign}/file").status_code in (403, 409)
