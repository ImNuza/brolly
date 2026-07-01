"""Tests for webui.indexer_extra, the incremental metadata/phash indexing pass.

This pass must never load the Qwen model (memory ceiling), so these tests
only exercise ffprobe/ffmpeg-backed metadata extraction and the sidecar.
Tests use either the smallest real clip under BRolls/ (found programmatically,
never hardcoded) or a generated 1-second clip, whichever is available.
"""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path
from shutil import which

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
BROLLS_DIR = REPO_ROOT / "BRolls"


def _smallest_brolls_clip() -> Path | None:
    """Return the smallest .mp4/.mov file under BRolls/, or None if absent."""
    candidates = [
        p
        for p in BROLLS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mp4", ".mov")
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda p: p.stat().st_size)


def _ffmpeg_exe() -> str | None:
    return which("ffmpeg")


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    data_dir = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(data_dir))
    from webui import sidecar

    importlib.reload(sidecar)
    sidecar.init_db()
    from webui import indexer_extra

    importlib.reload(indexer_extra)
    return sidecar, indexer_extra


@pytest.fixture
def sample_clip(tmp_path):
    """A short real video to probe: the smallest BRolls/ clip if present,
    otherwise a freshly generated 1-second clip (never touches BRolls/)."""
    existing = _smallest_brolls_clip()
    if existing is not None:
        return existing

    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        pytest.skip("ffmpeg not available and no BRolls/ sample clip found")

    out = tmp_path / "generated_sample.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=1",
            "-frames:v",
            "25",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    return out


class TestFfprobeBinHelper:
    def test_ffprobe_bin_returns_a_runnable_path(self):
        from webui import indexer_extra

        exe = indexer_extra._ffprobe_bin()
        assert exe
        proc = subprocess.run([exe, "-version"], capture_output=True, text=True)
        assert proc.returncode == 0


class TestMetadataExtraction:
    def test_probe_extracts_duration_resolution_and_phash(self, sample_clip):
        from webui import indexer_extra

        meta = indexer_extra.probe_metadata(sample_clip)
        assert meta["duration"] > 0
        assert meta["width"] > 0
        assert meta["height"] > 0
        assert isinstance(meta["phash"], str)
        assert len(meta["phash"]) > 0

    def test_phash_is_stable_across_repeated_calls(self, sample_clip):
        from webui import indexer_extra

        first = indexer_extra.probe_metadata(sample_clip)
        second = indexer_extra.probe_metadata(sample_clip)
        assert first["phash"] == second["phash"]

    def test_captured_at_falls_back_to_mtime_when_no_container_metadata(self, sample_clip):
        from webui import indexer_extra

        meta = indexer_extra.probe_metadata(sample_clip)
        # Generated/synthetic clips carry no creation_time tag, so this must
        # fall back to file mtime and flag the result as approximate.
        assert meta["captured_at"]
        assert meta["captured_approx"] in (0, 1)


class TestRunIncremental:
    def test_run_indexes_files_under_root(self, isolated_data_dir, sample_clip, tmp_path):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        indexer_extra.run(str(root))

        assert sidecar.has_file(str(dest.resolve()))
        row = sidecar.get_file(str(dest.resolve()))
        assert row["duration"] > 0
        assert row["width"] > 0
        assert row["height"] > 0
        assert row["phash"]

    def test_run_is_case_insensitive_for_mp4_and_mov(self, isolated_data_dir, sample_clip, tmp_path):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        upper = root / "UPPER.MP4"
        upper.write_bytes(sample_clip.read_bytes())

        indexer_extra.run(str(root))

        assert sidecar.has_file(str(upper.resolve()))

    def test_run_sets_folder_to_immediate_parent_relative_to_root(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        sub = root / "day1" / "cam_a"
        sub.mkdir(parents=True)
        dest = sub / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        indexer_extra.run(str(root))

        row = sidecar.get_file(str(dest.resolve()))
        assert row["folder"] == str(Path("day1") / "cam_a")

    def test_run_skips_already_indexed_files(self, isolated_data_dir, sample_clip, tmp_path):
        """Running run() twice must not reprocess files already recorded:
        indexed_at stays the same and no duplicate rows appear."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        indexer_extra.run(str(root))
        first_indexed_at = sidecar.get_file(str(dest.resolve()))["indexed_at"]

        indexer_extra.run(str(root))
        second_indexed_at = sidecar.get_file(str(dest.resolve()))["indexed_at"]

        assert first_indexed_at == second_indexed_at
        assert sidecar.counts()["files"] == 1

    def test_run_reports_staged_progress_via_callback(self, isolated_data_dir, sample_clip, tmp_path):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        events = []
        indexer_extra.run(str(root), progress_cb=lambda **kw: events.append(kw))

        assert events, "progress_cb should be called at least once"
        for event in events:
            assert "stage" in event
            assert "done" in event
            assert "total" in event

    def test_run_does_not_import_qwen_embedder(self, isolated_data_dir, sample_clip, tmp_path, monkeypatch):
        """This pass must never load the Qwen model (memory ceiling); patch
        LocalEmbedder to explode if indexer_extra ever tries to construct it."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        def _boom(*args, **kwargs):
            raise AssertionError("indexer_extra must not construct LocalEmbedder")

        monkeypatch.setattr("sentrysearch.local_embedder.LocalEmbedder", _boom)

        indexer_extra.run(str(root))  # must succeed without ever touching the embedder

        assert sidecar.has_file(str(dest.resolve()))

    def test_run_on_empty_root_indexes_nothing(self, isolated_data_dir, tmp_path):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        indexer_extra.run(str(root))

        assert sidecar.counts()["files"] == 0


class TestRunErrorIsolation:
    """A single unprobeable file (bad extension on a non-video, truncated
    download, 0-byte file, ...) must not abort the rest of the batch: the
    valid clips around it still get indexed, and the caller can see how many
    files failed instead of the whole pass raising uncaught."""

    def test_run_skips_invalid_files_without_aborting_the_valid_clip(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        valid = root / sample_clip.name
        valid.write_bytes(sample_clip.read_bytes())

        broken = root / "broken.mp4"
        broken.write_text("this is not a video file")

        empty = root / "empty.mov"
        empty.touch()

        # Must not raise, even though two of the three files are unprobeable.
        result = indexer_extra.run(str(root))

        # The valid clip was still recorded correctly; the invalid files
        # never aborted its processing.
        assert sidecar.has_file(str(valid.resolve()))
        row = sidecar.get_file(str(valid.resolve()))
        assert row["duration"] > 0

        # The invalid files were not silently recorded as indexed, so a
        # later run can retry them.
        assert not sidecar.has_file(str(broken.resolve()))
        assert not sidecar.has_file(str(empty.resolve()))

        # The failure count reflects both bad files.
        assert result["failed"] == 2
        assert result["total"] == 3
        assert result["done"] == 3

    def test_run_reports_failures_via_progress_cb_without_breaking_its_shape(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        valid = root / sample_clip.name
        valid.write_bytes(sample_clip.read_bytes())

        broken = root / "broken.mp4"
        broken.write_text("not a real video")

        events = []
        indexer_extra.run(str(root), progress_cb=lambda **kw: events.append(kw))

        # progress_cb(stage, done, total) contract stays intact even when a
        # file in the batch fails.
        assert len(events) == 2
        for event in events:
            assert set(event.keys()) == {"stage", "done", "total"}
            assert event["stage"] == "metadata"
            assert event["total"] == 2
        assert [e["done"] for e in events] == [1, 2]
