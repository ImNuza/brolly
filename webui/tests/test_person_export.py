"""Person batch export helpers and API (isolated BROLL_DATA)."""

from __future__ import annotations

import importlib
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from webui import person_export


def test_human_bytes():
    assert person_export.human_bytes(500) == "500 B"
    assert "KB" in person_export.human_bytes(2048)
    assert "MB" in person_export.human_bytes(3 * 1024 * 1024)


def test_export_copy_and_hardlink(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    a = src_dir / "a.mp4"
    b = src_dir / "b.mp4"
    a.write_bytes(b"video-a")
    b.write_bytes(b"video-b")
    dest = tmp_path / "out"
    result = person_export.export_files([a, b], dest, mode="copy")
    assert result["count"] == 2
    assert (dest / "a.mp4").read_bytes() == b"video-a"
    assert result["total_bytes"] == 14

    dest2 = tmp_path / "links"
    result2 = person_export.export_files([a], dest2, mode="hardlink")
    assert result2["count"] == 1
    assert (dest2 / "a.mp4").exists()


def test_export_zip(tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"zzzz")
    dest = tmp_path / "zout"
    result = person_export.export_files(
        [src], dest, mode="zip", zip_name="person.zip"
    )
    assert result["mode"] == "zip"
    zpath = Path(result["path"])
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        assert "clip.mp4" in zf.namelist()


def test_model_and_person_clips_api(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    footage = tmp_path / "footage"
    footage.mkdir()
    conf = tmp_path / "brolly.conf"
    conf.write_text('BROLL_MODEL="qwen2b"\n')
    monkeypatch.setenv("BROLL_DATA", str(data))
    monkeypatch.setenv("BROLL_FOOTAGE", str(footage))
    monkeypatch.setenv("BROLL_CONF", str(conf))
    monkeypatch.setenv("BROLL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("BROLL_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("BROLL_MODEL", "qwen2b")

    from webui import sidecar as sidecar_mod
    importlib.reload(sidecar_mod)
    from webui import app as app_module
    importlib.reload(app_module)

    from sentrysearch.store import SentryStore

    app_module.state.store = SentryStore(backend="local", model="qwen2b")
    app_module.state.embedder = None
    app_module.sidecar.init_db()

    client = TestClient(app_module.app)

    m = client.get("/api/model")
    assert m.status_code == 200
    assert m.json()["model"] in ("qwen2b", "qwen8b")
    assert len(m.json()["options"]) == 2

    # Switch model (no real weights load needed for LocalEmbedder init).
    sw = client.post("/api/model", json={"model": "qwen8b"})
    assert sw.status_code == 200, sw.text
    assert sw.json()["model"] == "qwen8b"
    assert 'BROLL_MODEL="qwen8b"' in conf.read_text()

    # Person with no faces → empty inventory
    pid = app_module.sidecar.create_person("Alex")
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    emb = emb / np.linalg.norm(emb)
    app_module.sidecar.set_person_reference(pid, embedding=emb.astype(np.float32).tobytes())

    inv = client.get("/api/person_clips", params={"person_id": pid})
    assert inv.status_code == 200
    assert inv.json()["count"] == 0

    # Seed a face row matching the person embedding on a real file.
    clip = footage / "alex.mp4"
    clip.write_bytes(b"fake-video-bytes-here")
    clip_path = str(clip.resolve())
    app_module.sidecar.upsert_file(
        clip_path, folder="footage", duration=2.0,
        captured_at=None, captured_approx=0, width=640, height=360, phash="x",
    )
    app_module.sidecar.add_face(
        file=clip_path,
        t=0.5,
        x=0.1, y=0.1, w=0.3, h=0.3,
        det_score=0.99,
        embedding=emb.astype(np.float32).tobytes(),
    )

    inv2 = client.get("/api/person_clips", params={"person_id": pid})
    assert inv2.status_code == 200, inv2.text
    body = inv2.json()
    assert body["count"] == 1
    assert body["total_bytes"] == len(b"fake-video-bytes-here")

    out = tmp_path / "handed-off"
    exp = client.post(
        "/api/person_clips/export",
        json={
            "person_id": pid,
            "destination": str(out),
            "mode": "copy",
        },
    )
    assert exp.status_code == 200, exp.text
    assert exp.json()["count"] == 1
    assert (out / "alex.mp4").is_file()
