"""Tests for photo/video discovery helpers."""

from __future__ import annotations

from pathlib import Path

from webui import media


def test_supported_photo_extensions_are_case_insensitive():
    assert media.is_supported_photo_file("shot.JPG")
    assert media.is_supported_photo_file("shot.jpeg")
    assert media.is_supported_photo_file("shot.PNG")
    assert not media.is_supported_photo_file("shot.heic")
    assert not media.is_supported_photo_file("shot.ARW")
    assert not media.is_supported_photo_file("shot.mp4")
    assert not media.is_supported_photo_file("._hidden.JPG")


def test_iter_photo_files_skips_heic_arw_and_hidden(tmp_path):
    (tmp_path / "jpg").mkdir()
    keep = tmp_path / "jpg" / "a.JPG"
    keep.write_bytes(b"not-a-real-jpeg")
    (tmp_path / "jpg" / "b.png").write_bytes(b"png")
    (tmp_path / "jpg" / "c.heic").write_bytes(b"heic")
    (tmp_path / "jpg" / "d.arw").write_bytes(b"arw")
    (tmp_path / "jpg" / "._sidecar.JPG").write_bytes(b"appledouble")
    (tmp_path / "jpg" / "clip.mp4").write_bytes(b"video")

    found = media.iter_photo_files(tmp_path)
    names = {p.name for p in found}
    assert names == {"a.JPG", "b.png"}


def test_describe_folder_photos_only(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert media.describe_folder(tmp_path) == "photos"


def test_describe_folder_videos_only(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    assert media.describe_folder(tmp_path) == "videos"


def test_describe_folder_both(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    assert media.describe_folder(tmp_path) == "both"


def test_parse_media_kind_rejects_unknown():
    assert media.parse_media_kind(None) == "video"
    assert media.parse_media_kind("photo") == "photo"
    try:
        media.parse_media_kind("all")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
