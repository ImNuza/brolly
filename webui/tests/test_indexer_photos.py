"""Tests for the photo metadata walk (no Qwen, no InsightFace)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(data_dir))
    from webui import sidecar

    importlib.reload(sidecar)
    sidecar.init_db()
    from webui import indexer_photos

    importlib.reload(indexer_photos)
    return sidecar, indexer_photos


def _write_jpeg(path: Path, size=(64, 48), color=(20, 80, 180)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")


def test_run_metadata_indexes_jpg_and_skips_heic(isolated_data_dir, tmp_path):
    sidecar, indexer_photos = isolated_data_dir
    root = tmp_path / "stills"
    keep = root / "jpg" / "shot.JPG"
    _write_jpeg(keep)
    (root / "jpg" / "ignored.heic").write_bytes(b"not-decoded")

    result = indexer_photos.run_metadata(root)
    assert result["total"] == 1
    assert result["failed"] == 0
    row = sidecar.get_file(str(keep.resolve()))
    assert row is not None
    assert row["media_type"] == "photo"
    assert row["width"] == 64
    assert row["height"] == 48
    assert row["folder"] == "jpg"
    assert row["phash"]


def test_run_metadata_is_incremental(isolated_data_dir, tmp_path):
    sidecar, indexer_photos = isolated_data_dir
    root = tmp_path / "stills"
    path = root / "a.jpg"
    _write_jpeg(path)
    indexer_photos.run_metadata(root)
    first = sidecar.get_file(str(path.resolve()))["indexed_at"]
    indexer_photos.run_metadata(root)
    second = sidecar.get_file(str(path.resolve()))["indexed_at"]
    assert first == second
