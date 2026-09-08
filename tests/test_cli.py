"""Tests for sentrysearch.cli (Click CLI)."""

import os
import sys
import types
from unittest.mock import ANY, MagicMock, patch

import pytest
from click.testing import CliRunner

from sentrysearch.cli import _fmt_time, _overlay_output_path, cli

import importlib.metadata


@pytest.fixture
def runner():
    return CliRunner()


class TestFmtTime:
    def test_zero(self):
        assert _fmt_time(0) == "00:00"

    def test_minutes(self):
        assert _fmt_time(125) == "02:05"


class TestOverlayOutputPath:
    def test_mov_input_outputs_mp4(self):
        assert _overlay_output_path("/tmp/iphone.mov") == "/tmp/iphone_overlay.mp4"


class TestCliGroup:
    def test_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Search dashcam footage" in result.output or "search" in result.output.lower()

    def test_version(self, runner):
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        expected_version = importlib.metadata.version("sentrysearch")
        assert expected_version in result.output


class TestModelDashscopeFlagConflict:
    def test_index_rejects_both_model_flags(self, runner, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        result = runner.invoke(cli, [
            "index", str(d),
            "--model", "qwen2b",
            "--dashscope-model", "qwen3-vl-embedding",
        ])
        assert result.exit_code == 2
        out = (result.output or "") + (result.stderr or "")
        assert "not both" in out.lower() or "only one of" in out.lower()

    def test_search_rejects_both_model_flags(self, runner):
        result = runner.invoke(cli, [
            "search", "query",
            "--model", "qwen2b",
            "--dashscope-model", "qwen3-vl-embedding",
        ])
        assert result.exit_code == 2


class TestStatsCommand:
    def test_stats_empty(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=(None, None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 0, "unique_source_files": 0, "source_files": [],
            }
            MockStore.return_value = inst
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "empty" in result.output.lower() or "0" in result.output

    def test_stats_with_data(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen2b")):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 10,
                "unique_source_files": 2,
                "source_files": ["/a/video1.mp4", "/b/video2.mp4"],
            }
            inst.get_backend.return_value = "local"
            MockStore.return_value = inst
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "10" in result.output
            assert "qwen2b" in result.output


class TestSearchCommand:
    def test_search_empty_index(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=(None, None)):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 0}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "red car"])
            assert result.exit_code == 0
            assert "No indexed footage" in result.output


class TestIndexCommand:
    def test_index_no_supported_videos(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()):
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, ["index", str(empty_dir)])
            assert result.exit_code == 0
            assert "No supported video files found" in result.output

    def test_index_accepts_backend_option(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()):
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, ["index", str(empty_dir), "--backend", "local"])
            assert result.exit_code == 0

    def test_index_scans_mov_files(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "iphone.MOV"
        source.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.return_value = "abc123"
        mock_store.get_stats.return_value = {
            "total_chunks": 1,
            "unique_source_files": 1,
        }
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", return_value=[{
                 "chunk_path": str(chunk_path),
                 "source_file": str(source.resolve()),
                 "start_time": 0.0,
                 "end_time": 1.0,
             }]), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0
        mock_store.add_chunk.assert_called_once()

    def test_index_resumes_skipping_already_indexed_chunks(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunks = []
        for i in range(3):
            p = chunk_dir / f"chunk_{i:03d}.mp4"
            p.write_bytes(b"chunk")
            chunks.append({
                "chunk_path": str(p),
                "source_file": str(source.resolve()),
                "start_time": float(i * 30),
                "end_time": float(i * 30 + 30),
            })

        mock_store = MagicMock()
        # First two chunks already indexed, third one is new
        mock_store.has_chunk.side_effect = [True, True, False]
        mock_store.make_chunk_id.side_effect = ["id0", "id1", "id2"]
        mock_store.get_stats.return_value = {
            "total_chunks": 3, "unique_source_files": 1,
        }
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", return_value=chunks), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0
        # Only the third chunk should have been embedded/stored
        assert mock_embedder.embed_video_chunk.call_count == 1
        mock_store.add_chunk.assert_called_once()
        args, _ = mock_store.add_chunk.call_args
        assert args[0] == "id2"


    def test_index_records_failed_chunk_to_dlq(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.return_value = "failing_id"
        mock_store.get_stats.return_value = {
            "total_chunks": 0, "unique_source_files": 0,
        }
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.side_effect = RuntimeError(
            "CUDA out of memory"
        )

        from sentrysearch.dlq import DeadLetterQueue
        dlq_instance = DeadLetterQueue(tmp_path / "dlq.json")

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.dlq.DeadLetterQueue", return_value=dlq_instance), \
             patch("sentrysearch.chunker.chunk_video", return_value=[{
                 "chunk_path": str(chunk_path),
                 "source_file": str(source.resolve()),
                 "start_time": 0.0,
                 "end_time": 30.0,
             }]), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0, result.output
        # OOM is permanent — should DLQ on first attempt without retries
        assert mock_embedder.embed_video_chunk.call_count == 1
        mock_store.add_chunk.assert_not_called()
        assert dlq_instance.contains("failing_id")
        entry = dlq_instance.entries()["failing_id"]
        assert "out of memory" in entry["error"].lower()

    def test_index_one_unreadable_file_does_not_abort_the_rest(self, runner, tmp_path):
        # A file that cannot be chunked at all (a corrupt/truncated download, a
        # 0-byte .mp4, a non-video that slipped past the scan) must not sink the
        # whole run: the good clips around it still get indexed. The bad name
        # sorts first, so the failure happens before the good file is reached.
        import subprocess as sp
        d = tmp_path / "vids"
        d.mkdir()
        (d / "a_bad.mp4").write_bytes(b"not a real video")
        good = d / "b_good.mp4"
        good.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        def fake_chunk_video(path, *args, **kwargs):
            if path.endswith("a_bad.mp4"):
                raise sp.CalledProcessError(1, ["ffprobe", path])
            return [{
                "chunk_path": str(chunk_path),
                "source_file": str(good.resolve()),
                "start_time": 0.0,
                "end_time": 1.0,
            }]

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.return_value = "abc123"
        mock_store.get_stats.return_value = {
            "total_chunks": 1, "unique_source_files": 1,
        }
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", side_effect=fake_chunk_video), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0, result.output
        # The good clip after the failing one was still indexed.
        mock_store.add_chunk.assert_called_once()

    def test_index_skips_dlq_chunks_by_default(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.return_value = "dlq_id"
        mock_store.get_stats.return_value = {
            "total_chunks": 0, "unique_source_files": 0,
        }
        mock_embedder = MagicMock()

        from sentrysearch.dlq import DeadLetterQueue
        dlq_instance = DeadLetterQueue(tmp_path / "dlq.json")
        dlq_instance.record(
            "dlq_id", source_file=str(source.resolve()),
            start_time=0.0, end_time=30.0, error="prior OOM", attempts=1,
        )

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.dlq.DeadLetterQueue", return_value=dlq_instance), \
             patch("sentrysearch.chunker.chunk_video", return_value=[{
                 "chunk_path": str(chunk_path),
                 "source_file": str(source.resolve()),
                 "start_time": 0.0,
                 "end_time": 30.0,
             }]), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0
        mock_embedder.embed_video_chunk.assert_not_called()
        mock_store.add_chunk.assert_not_called()


    def test_index_skips_fully_indexed_file_without_chunking(self, runner, tmp_path):
        """When every expected chunk is already stored, chunk_video must not run."""
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = True  # every chunk present
        mock_store.make_chunk_id.side_effect = lambda p, s: f"{p}:{s}"
        mock_store.get_stats.return_value = {
            "total_chunks": 3, "unique_source_files": 1,
        }

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.chunker._get_video_duration", return_value=90.0), \
             patch("sentrysearch.chunker.chunk_video") as mock_chunk_video:
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0, result.output
        mock_chunk_video.assert_not_called()
        assert "already indexed" in result.output

    def test_index_retry_failed_reattempts_dlq_chunks(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")

        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.return_value = "retry_id"
        mock_store.get_stats.return_value = {
            "total_chunks": 1, "unique_source_files": 1,
        }
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        from sentrysearch.dlq import DeadLetterQueue
        dlq_instance = DeadLetterQueue(tmp_path / "dlq.json")
        dlq_instance.record(
            "retry_id", source_file=str(source.resolve()),
            start_time=0.0, end_time=30.0, error="prior failure", attempts=1,
        )

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.dlq.DeadLetterQueue", return_value=dlq_instance), \
             patch("sentrysearch.chunker.chunk_video", return_value=[{
                 "chunk_path": str(chunk_path),
                 "source_file": str(source.resolve()),
                 "start_time": 0.0,
                 "end_time": 30.0,
             }]), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, [
                "index", str(d), "--no-preprocess", "--retry-failed",
            ])

        assert result.exit_code == 0, result.output
        mock_embedder.embed_video_chunk.assert_called_once()
        mock_store.add_chunk.assert_called_once()
        # Successful retry should remove the entry from the DLQ
        assert not dlq_instance.contains("retry_id")


    def test_index_overlap_equal_chunk_duration_errors(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        (d / "test.mp4").write_bytes(b"fake")
        result = runner.invoke(cli, [
            "index", str(d), "--chunk-duration", "5", "--overlap", "5",
        ])
        assert result.exit_code != 0
        assert "overlap" in result.output.lower()

    def test_index_overlap_greater_than_chunk_duration_errors(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        (d / "test.mp4").write_bytes(b"fake")
        result = runner.invoke(cli, [
            "index", str(d), "--chunk-duration", "5", "--overlap", "10",
        ])
        assert result.exit_code != 0
        assert "overlap" in result.output.lower()


class TestShellCommand:
    @pytest.fixture(autouse=True)
    def _isolate_history(self, tmp_path):
        """Redirect shell history to tmp_path so tests don't touch real home."""
        with patch("sentrysearch.cli._HISTORY_PATH",
                   str(tmp_path / "history")):
            yield

    def _setup_mocks(self, runner, input_lines, total_chunks=5, search_results=None):
        mock_store = MagicMock()
        mock_store.get_stats.return_value = {
            "total_chunks": total_chunks, "unique_source_files": 1,
        }
        mock_embedder = MagicMock()
        results_side_effect = search_results if search_results is not None else [[]]
        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.store.detect_index", return_value=(None, None)), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder) as mock_get, \
             patch("sentrysearch.search.search_footage", side_effect=results_side_effect) as mock_search:
            result = runner.invoke(cli, ["shell"], input=input_lines)
        return result, mock_get, mock_search, mock_store

    def test_shell_empty_index(self, runner):
        mock_store = MagicMock()
        mock_store.get_stats.return_value = {
            "total_chunks": 0, "unique_source_files": 0,
        }
        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.store.detect_index", return_value=(None, None)), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()):
            result = runner.invoke(cli, ["shell"])
        assert result.exit_code == 0
        assert "No indexed footage" in result.output

    def test_shell_loads_embedder_once(self, runner):
        fake_results = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0,
             "similarity_score": 0.8},
        ]
        result, mock_get, mock_search, _ = self._setup_mocks(
            runner,
            input_lines="car\nperson\n:quit\n",
            search_results=[fake_results, fake_results],
        )
        assert result.exit_code == 0, result.output
        # Model loaded exactly once despite multiple queries
        assert mock_get.call_count == 1
        assert mock_search.call_count == 2
        assert "#1 [0.80]" in result.output

    def test_shell_quit_command(self, runner):
        result, _, mock_search, _ = self._setup_mocks(
            runner, input_lines=":quit\n",
        )
        assert result.exit_code == 0
        mock_search.assert_not_called()

    def test_shell_n_command_updates_result_count(self, runner):
        result, _, mock_search, _ = self._setup_mocks(
            runner,
            input_lines=":n 10\ncar\n:quit\n",
            search_results=[[]],
        )
        assert result.exit_code == 0
        assert "n_results = 10" in result.output
        # The one actual query should have used n_results=10
        assert mock_search.call_args.kwargs["n_results"] == 10

    def test_shell_n_command_rejects_bad_input(self, runner):
        result, _, _, _ = self._setup_mocks(
            runner, input_lines=":n abc\n:quit\n",
        )
        assert result.exit_code == 0
        assert "usage: :n" in result.output

    def test_shell_unknown_command(self, runner):
        result, _, mock_search, _ = self._setup_mocks(
            runner, input_lines=":bogus\n:quit\n",
        )
        assert result.exit_code == 0
        assert "unknown command" in result.output
        mock_search.assert_not_called()

    def test_shell_eof_exits_cleanly(self, runner):
        result, _, _, _ = self._setup_mocks(
            runner, input_lines="",  # no input -> immediate EOF
        )
        assert result.exit_code == 0

    def test_shell_empty_results(self, runner):
        result, _, _, _ = self._setup_mocks(
            runner,
            input_lines="ghost\n:quit\n",
            search_results=[[]],
        )
        assert result.exit_code == 0
        assert "(no results)" in result.output

    def test_shell_low_confidence_warning(self, runner):
        low_conf = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0,
             "similarity_score": 0.10},
        ]
        result, _, _, _ = self._setup_mocks(
            runner,
            input_lines="obscure query\n:quit\n",
            search_results=[low_conf],
        )
        assert result.exit_code == 0
        assert "low confidence" in result.output

    def test_shell_search_error_kept_alive(self, runner):
        """A query failure should print the error but not kill the REPL."""
        mock_store = MagicMock()
        mock_store.get_stats.return_value = {
            "total_chunks": 5, "unique_source_files": 1,
        }
        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.store.detect_index", return_value=(None, None)), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.search.search_footage",
                   side_effect=[RuntimeError("boom"), []]) as mock_search:
            result = runner.invoke(cli, ["shell"], input="a\nb\n:quit\n")
        assert result.exit_code == 0
        assert "Error: boom" in result.output
        assert mock_search.call_count == 2  # REPL survived first failure


class TestDlqCommand:
    def test_dlq_list_empty(self, runner, tmp_path):
        from sentrysearch.dlq import DeadLetterQueue
        empty = DeadLetterQueue(tmp_path / "dlq.json")
        with patch("sentrysearch.dlq.DeadLetterQueue", return_value=empty):
            result = runner.invoke(cli, ["dlq", "list"])
        assert result.exit_code == 0
        assert "empty" in result.output.lower()

    def test_dlq_list_shows_entries(self, runner, tmp_path):
        from sentrysearch.dlq import DeadLetterQueue
        q = DeadLetterQueue(tmp_path / "dlq.json")
        q.record(
            "id1", source_file="/tmp/clip.mp4",
            start_time=60.0, end_time=90.0,
            error="cuda out of memory", attempts=2,
        )
        with patch("sentrysearch.dlq.DeadLetterQueue", return_value=q):
            result = runner.invoke(cli, ["dlq", "list"])
        assert result.exit_code == 0
        assert "id1" in result.output
        assert "clip.mp4" in result.output
        assert "out of memory" in result.output
        assert "01:00" in result.output and "01:30" in result.output

    def test_dlq_clear(self, runner, tmp_path):
        from sentrysearch.dlq import DeadLetterQueue
        q = DeadLetterQueue(tmp_path / "dlq.json")
        q.record(
            "id1", source_file="/tmp/clip.mp4",
            start_time=0.0, end_time=30.0,
            error="oom", attempts=1,
        )
        with patch("sentrysearch.dlq.DeadLetterQueue", return_value=q):
            result = runner.invoke(cli, ["dlq", "clear"], input="y\n")
        assert result.exit_code == 0
        assert "Cleared 1" in result.output
        assert len(q) == 0


class TestIndexLocalFlags:
    def test_index_passes_model_to_embedder(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get:
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, [
                "index", str(empty_dir), "--backend", "local", "--model", "qwen2b",
            ])
            assert result.exit_code == 0
            mock_get.assert_called_once()
            assert mock_get.call_args[1]["model"] == "qwen2b"

    def test_index_passes_quantize_to_embedder(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get:
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, [
                "index", str(empty_dir), "--backend", "local", "--quantize",
            ])
            assert result.exit_code == 0
            mock_get.assert_called_once()
            assert mock_get.call_args[1]["quantize"] is True

    def test_index_passes_no_quantize_to_embedder(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get:
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, [
                "index", str(empty_dir), "--backend", "local", "--no-quantize",
            ])
            assert result.exit_code == 0
            mock_get.assert_called_once()
            assert mock_get.call_args[1]["quantize"] is False

    def test_index_auto_detects_model(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.local_embedder.detect_default_model", return_value="qwen2b"):
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, [
                "index", str(empty_dir), "--backend", "local",
            ])
            assert result.exit_code == 0
            assert mock_get.call_args[1]["model"] == "qwen2b"

    def test_index_model_implies_local_backend(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get:
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, [
                "index", str(empty_dir), "--model", "qwen2b",
            ])
            assert result.exit_code == 0
            # Should have inferred backend="local" from --model
            mock_get.assert_called_once_with("local", model="qwen2b", quantize=None)

    def test_index_passes_backend_and_model_to_store(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        (d / "test.mp4").write_bytes(b"fake")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.local_embedder.detect_default_model", return_value="qwen8b"):
            mock_inst = MagicMock()
            mock_inst.is_indexed.return_value = True
            MockStore.return_value = mock_inst
            runner.invoke(cli, ["index", str(d), "--backend", "local"])
            MockStore.assert_called_once_with(backend="local", model="qwen8b", resolver=ANY)


class TestSearchShellTip:
    def test_tip_shown_for_local_backend(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "search", "test", "--backend", "local", "--model", "qwen2b",
            ])
        assert result.exit_code == 0
        assert "shell" in result.output and "keeps the model loaded" in result.output

    def test_tip_not_shown_for_gemini_backend(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test"])
        assert result.exit_code == 0
        assert "keeps the model loaded" not in result.output


class TestSearchLocalFlags:
    def test_search_passes_model_to_embedder(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "search", "test query", "--backend", "local", "--model", "qwen2b",
            ])
            assert result.exit_code == 0
            mock_get.assert_called_with("local", model="qwen2b", quantize=None)

    def test_search_passes_quantize_to_embedder(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen8b")), \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "search", "test query", "--backend", "local", "--quantize",
            ])
            assert result.exit_code == 0
            mock_get.assert_called_with("local", model="qwen8b", quantize=True)

    def test_search_model_implies_local_backend(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "search", "test query", "--model", "qwen2b",
            ])
            assert result.exit_code == 0
            # --model qwen2b should imply --backend local
            mock_get.assert_called_with("local", model="qwen2b", quantize=None)

    def test_search_auto_detects_backend_and_model(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen2b")), \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            # No --backend or --model flags
            result = runner.invoke(cli, ["search", "test query"])
            assert result.exit_code == 0
            mock_get.assert_called_with("local", model="qwen2b", quantize=None)
            MockStore.assert_called_once_with(backend="local", model="qwen2b", resolver=ANY)

    def test_search_wrong_model_shows_suggestion(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen2b")):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 0}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "search", "red car", "--model", "qwen8b",
            ])
            assert result.exit_code == 0
            assert "qwen2b" in result.output
            assert "qwen8b" in result.output

    def test_search_save_top_calls_trim_top_results(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=[
                 {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0, "similarity_score": 0.9},
                 {"source_file": "/a.mp4", "start_time": 30.0, "end_time": 60.0, "similarity_score": 0.8},
                 {"source_file": "/a.mp4", "start_time": 60.0, "end_time": 90.0, "similarity_score": 0.7},
             ]), \
             patch("sentrysearch.trimmer.trim_top_results", return_value=["/clip1.mp4", "/clip2.mp4", "/clip3.mp4"]) as mock_trim:
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test", "--save-top", "3", "--no-trim"])
            assert result.exit_code == 0
            mock_trim.assert_called_once()
            assert mock_trim.call_args[1]["count"] == 3

    def test_search_save_top_rejects_zero(self, runner):
        result = runner.invoke(cli, ["search", "test", "--save-top", "0"])
        assert result.exit_code != 0


class TestLastClipCache:
    @pytest.fixture(autouse=True)
    def _isolated_cache(self, tmp_path, monkeypatch):
        cache_file = tmp_path / "cache" / "last_clip.json"
        monkeypatch.setattr(
            "sentrysearch._toolkit_cache._cache_path", lambda: cache_file,
        )
        return cache_file

    def _read_cache(self, cache_file):
        import json
        return json.loads(cache_file.read_text())

    def test_search_save_top_1_writes_cache(self, runner, _isolated_cache):
        results = [
            {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0,
             "similarity_score": 0.9},
        ]
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=results), \
             patch("sentrysearch.trimmer.trim_top_results",
                   return_value=["/tmp/clip1.mp4"]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test", "--save-top", "1"])

        assert result.exit_code == 0, result.output
        assert _isolated_cache.is_file()
        data = self._read_cache(_isolated_cache)
        assert data["path"] == os.path.abspath("/tmp/clip1.mp4")
        assert data["saved_by"] == "sentrysearch"
        assert "Saved clip path cached for sentryblur" in result.output

    def test_search_save_top_3_caches_rank_1(self, runner, _isolated_cache):
        results = [
            {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0, "similarity_score": 0.9},
            {"source_file": "/a.mp4", "start_time": 30.0, "end_time": 60.0, "similarity_score": 0.8},
            {"source_file": "/a.mp4", "start_time": 60.0, "end_time": 90.0, "similarity_score": 0.7},
        ]
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=results), \
             patch("sentrysearch.trimmer.trim_top_results",
                   return_value=["/tmp/rank1.mp4", "/tmp/rank2.mp4", "/tmp/rank3.mp4"]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test", "--save-top", "3"])

        assert result.exit_code == 0, result.output
        data = self._read_cache(_isolated_cache)
        assert data["path"] == os.path.abspath("/tmp/rank1.mp4")

    def test_img_save_top_writes_cache(self, runner, tmp_path, _isolated_cache):
        img_path = tmp_path / "q.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0")
        results = [
            {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0,
             "similarity_score": 0.9},
        ]
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.search.search_footage_by_image", return_value=results), \
             patch("sentrysearch.trimmer.trim_top_results",
                   return_value=["/tmp/img_clip.mp4"]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["img", str(img_path), "--save-top", "1"])

        assert result.exit_code == 0, result.output
        data = self._read_cache(_isolated_cache)
        assert data["path"] == os.path.abspath("/tmp/img_clip.mp4")

    def test_overlay_writes_cache(self, runner, tmp_path, _isolated_cache):
        video = tmp_path / "in.mp4"
        video.write_bytes(b"fake")
        out = tmp_path / "out.mp4"

        with patch("sentrysearch.chunker._get_video_duration", return_value=10.0), \
             patch("sentrysearch.cli._apply_overlay_to_clip", return_value=True), \
             patch("sentrysearch.cli._open_file"):
            # _apply_overlay_to_clip is mocked to True; overlay() then renames
            # the per-source default to `output`, which won't exist. Patch
            # os.path.isfile to skip that branch.
            with patch("sentrysearch.cli.os.path.isfile", return_value=False):
                result = runner.invoke(cli, [
                    "overlay", str(video), "-o", str(out),
                ])

        assert result.exit_code == 0, result.output
        data = self._read_cache(_isolated_cache)
        assert data["path"] == str(out)
        assert data["saved_by"] == "sentrysearch"

    def test_cache_failure_does_not_fail_command(self, runner, monkeypatch, _isolated_cache):
        results = [
            {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0,
             "similarity_score": 0.9},
        ]

        def boom(*a, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(
            "sentrysearch._toolkit_cache.write_last_clip", boom,
        )

        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=results), \
             patch("sentrysearch.trimmer.trim_top_results",
                   return_value=["/tmp/clip.mp4"]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test", "--save-top", "1"])

        assert result.exit_code == 0
        assert "warning" in result.output.lower()
        assert "disk full" in result.output


class TestImgCommand:
    def test_img_empty_index(self, runner, tmp_path):
        img_path = tmp_path / "q.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=(None, None)):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 0}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["img", str(img_path)])
        assert result.exit_code == 0
        assert "No indexed footage" in result.output

    def test_img_calls_search_by_image(self, runner, tmp_path):
        img_path = tmp_path / "q.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.search.search_footage_by_image", return_value=[
                 {"source_file": "/a.mp4", "start_time": 0.0, "end_time": 30.0,
                  "similarity_score": 0.85},
             ]) as mock_search:
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["img", str(img_path), "--no-trim"])
        assert result.exit_code == 0, result.output
        mock_search.assert_called_once()
        assert "0.85" in result.output
        assert "a.mp4" in result.output

    def test_img_passes_model_to_embedder(self, runner, tmp_path):
        img_path = tmp_path / "q.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()) as mock_get, \
             patch("sentrysearch.search.search_footage_by_image", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, [
                "img", str(img_path), "--backend", "local", "--model", "qwen2b",
                "--no-trim",
            ])
        assert result.exit_code == 0, result.output
        mock_get.assert_called_with("local", model="qwen2b", quantize=None)

    def test_img_missing_file_errors(self, runner):
        result = runner.invoke(cli, ["img", "/nonexistent/x.jpg"])
        assert result.exit_code != 0


class TestHandleError:
    def test_local_model_error(self, runner):
        from sentrysearch.local_embedder import LocalModelError

        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen8b")):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst

            with patch(
                "sentrysearch.embedder.get_embedder",
                side_effect=LocalModelError("no torch"),
            ):
                result = runner.invoke(cli, ["search", "test query", "--backend", "local"])
                assert result.exit_code == 1
                assert "no torch" in result.output

    def test_backend_mismatch_error(self, runner):
        from sentrysearch.store import BackendMismatchError

        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen8b")):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst

            with patch(
                "sentrysearch.embedder.get_embedder",
                side_effect=BackendMismatchError("built with gemini"),
            ):
                result = runner.invoke(cli, ["search", "test", "--backend", "local"])
                assert result.exit_code == 1
                assert "gemini" in result.output


class TestResetCommand:
    def test_reset_empty_index(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 0, "unique_source_files": 0, "source_files": [],
            }
            MockStore.return_value = inst
            result = runner.invoke(cli, ["reset", "--yes"])
            assert result.exit_code == 0
            assert "already empty" in result.output.lower()

    def test_reset_removes_all(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 10, "unique_assets": 2,
                "assets": ["/a/v1.mp4", "/b/v2.mp4"],
                "unique_source_files": 2,
                "source_files": ["/a/v1.mp4", "/b/v2.mp4"],
            }
            inst.remove_asset.return_value = 5
            MockStore.return_value = inst
            result = runner.invoke(cli, ["reset", "--yes"])
            assert result.exit_code == 0
            assert "10" in result.output
            assert inst.remove_asset.call_count == 2


class TestRemoveCommand:
    def test_remove_matching_file(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 10, "unique_assets": 2,
                "assets": ["/a/video1.mp4", "/b/video2.mp4"],
                "unique_source_files": 2,
                "source_files": ["/a/video1.mp4", "/b/video2.mp4"],
            }
            inst.resolve.side_effect = lambda asset_id: asset_id
            inst.remove_asset.return_value = 5
            MockStore.return_value = inst
            result = runner.invoke(cli, ["remove", "video1"])
            assert result.exit_code == 0
            assert "Removed 5 chunks from /a/video1.mp4" in result.output
            inst.remove_asset.assert_called_once_with("/a/video1.mp4")

    def test_remove_no_match(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 10, "unique_assets": 1, "assets": ["/a/video1.mp4"],
                "unique_source_files": 1, "source_files": ["/a/video1.mp4"],
            }
            inst.resolve.side_effect = lambda asset_id: asset_id
            MockStore.return_value = inst
            result = runner.invoke(cli, ["remove", "nonexistent"])
            assert result.exit_code == 0
            assert "No indexed files matching" in result.output

    def test_remove_empty_index(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 0, "unique_source_files": 0, "source_files": [],
            }
            MockStore.return_value = inst
            result = runner.invoke(cli, ["remove", "anything"])
            assert result.exit_code == 0
            assert "empty" in result.output.lower()


class _FakeSidecar(types.ModuleType):
    """Stand-in for webui.sidecar: hands out sequential asset ids per path and
    remembers them, so tests can check what the CLI registered and resolve
    ids back to paths without the real SQLite sidecar."""

    def __init__(self):
        super().__init__("webui.sidecar")
        self.assets: dict[str, str] = {}
        self.roots: dict[str, str | None] = {}
        self.init_calls = 0

    def init_db(self):
        self.init_calls += 1

    def ensure_asset(self, path, *, root=None):
        self.roots[path] = root
        return self.assets.setdefault(path, f"asset-{len(self.assets)}")

    def primary_path(self, asset_id):
        for path, aid in self.assets.items():
            if aid == asset_id:
                return path
        return None


@pytest.fixture
def fake_sidecar(monkeypatch):
    """Inject a fake webui.sidecar so --identity sidecar never touches the
    real ~/.sentrysearch data and the tests do not need the webui extra."""
    fake = _FakeSidecar()
    monkeypatch.setitem(sys.modules, "webui.sidecar", fake)
    return fake


class TestIdentityFlag:
    def _chunked_source(self, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")
        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")
        chunks = [{
            "chunk_path": str(chunk_path),
            "source_file": str(source.resolve()),
            "start_time": 0.0,
            "end_time": 30.0,
        }]
        return d, source, chunks

    def test_index_rejects_unknown_identity(self, runner, tmp_path):
        d = tmp_path / "vids"
        d.mkdir()
        result = runner.invoke(cli, ["index", str(d), "--identity", "bogus"])
        assert result.exit_code == 2

    def test_index_default_identity_keys_chunks_by_path(self, runner, tmp_path):
        """Without the flag the CLI behaves as before assets existed: the
        absolute path is the asset id, and nothing sidecar-related runs."""
        d, source, chunks = self._chunked_source(tmp_path)
        abs_path = os.path.abspath(str(source))

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.side_effect = lambda key, start: f"{key}:{start}"
        mock_store.get_stats.return_value = {"total_chunks": 1, "unique_source_files": 1}
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", return_value=chunks), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, ["index", str(d), "--no-preprocess"])

        assert result.exit_code == 0, result.output
        mock_store.migrate_legacy_chunks.assert_not_called()
        chunk_id, _embedding, metadata = mock_store.add_chunk.call_args.args
        assert chunk_id == f"{abs_path}:0.0"
        assert metadata["asset_id"] == abs_path
        assert "source_file" not in metadata

    def test_index_sidecar_identity_keys_chunks_by_asset_id(self, runner, tmp_path, fake_sidecar):
        d, source, chunks = self._chunked_source(tmp_path)
        abs_path = os.path.abspath(str(source))

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.side_effect = lambda key, start: f"{key}:{start}"
        mock_store.migrate_legacy_chunks.return_value = 0
        mock_store.get_stats.return_value = {"total_chunks": 1, "unique_source_files": 1}
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store) as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", return_value=chunks), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, [
                "index", str(d), "--no-preprocess", "--identity", "sidecar",
            ])

        assert result.exit_code == 0, result.output
        # The sidecar was initialised and legacy chunks migrated before the loop.
        assert fake_sidecar.init_calls == 1
        mock_store.migrate_legacy_chunks.assert_called_once()
        # The clip was registered under the indexed root, and its chunk is
        # keyed by the asset id the sidecar issued, with no path in metadata.
        assert fake_sidecar.assets == {abs_path: "asset-0"}
        assert fake_sidecar.roots[abs_path] == os.path.abspath(str(d))
        chunk_id, _embedding, metadata = mock_store.add_chunk.call_args.args
        assert chunk_id == "asset-0:0.0"
        assert metadata == {"asset_id": "asset-0", "start_time": 0.0, "end_time": 30.0}
        # The store resolves ids back through the sidecar.
        resolver = MockStore.call_args.kwargs["resolver"]
        assert resolver("asset-0") == abs_path
        assert resolver("unknown") is None

    def test_index_sidecar_reports_migrated_chunks(self, runner, tmp_path, fake_sidecar):
        d = tmp_path / "vids"
        d.mkdir()
        (d / "video.mp4").write_bytes(b"fake")
        mock_store = MagicMock()
        mock_store.has_chunk.return_value = True
        mock_store.make_chunk_id.side_effect = lambda key, start: f"{key}:{start}"
        mock_store.migrate_legacy_chunks.return_value = 7
        mock_store.get_stats.return_value = {"total_chunks": 7, "unique_source_files": 1}

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.chunker._get_video_duration", return_value=30.0):
            result = runner.invoke(cli, ["index", str(d), "--identity", "sidecar"])

        assert result.exit_code == 0, result.output
        assert "Migrated 7 legacy chunks" in result.output
        # migrate_legacy_chunks received the identity's key function: feeding
        # it a path must register that path with the sidecar.
        key_for = mock_store.migrate_legacy_chunks.call_args.args[0]
        assert key_for("/elsewhere/old.mp4") == fake_sidecar.assets["/elsewhere/old.mp4"]

    def test_index_sidecar_fast_path_uses_asset_key(self, runner, tmp_path, fake_sidecar):
        """The already-indexed skip check must derive ids from the asset id,
        not the path, or every clip would be re-embedded after migration."""
        d = tmp_path / "vids"
        d.mkdir()
        source = d / "video.mp4"
        source.write_bytes(b"fake")
        abs_path = os.path.abspath(str(source))

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = True
        mock_store.make_chunk_id.side_effect = lambda key, start: f"{key}:{start}"
        mock_store.migrate_legacy_chunks.return_value = 0
        mock_store.get_stats.return_value = {"total_chunks": 3, "unique_source_files": 1}

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.chunker._get_video_duration", return_value=90.0), \
             patch("sentrysearch.chunker.chunk_video") as mock_chunk_video:
            result = runner.invoke(cli, ["index", str(d), "--identity", "sidecar"])

        assert result.exit_code == 0, result.output
        mock_chunk_video.assert_not_called()
        assert "already indexed" in result.output
        keys = {call.args[0] for call in mock_store.make_chunk_id.call_args_list}
        assert keys == {fake_sidecar.assets[abs_path]}

    def test_index_sidecar_registration_failure_skips_only_that_clip(self, runner, tmp_path, fake_sidecar):
        d = tmp_path / "vids"
        d.mkdir()
        bad = d / "a_bad.mp4"
        bad.write_bytes(b"fake")
        good = d / "b_good.mp4"
        good.write_bytes(b"fake")
        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        chunk_path = chunk_dir / "chunk_000.mp4"
        chunk_path.write_bytes(b"chunk")

        real_ensure = fake_sidecar.ensure_asset

        def flaky_ensure(path, *, root=None):
            if path.endswith("a_bad.mp4"):
                raise OSError("cannot fingerprint")
            return real_ensure(path, root=root)

        fake_sidecar.ensure_asset = flaky_ensure

        mock_store = MagicMock()
        mock_store.has_chunk.return_value = False
        mock_store.make_chunk_id.side_effect = lambda key, start: f"{key}:{start}"
        mock_store.migrate_legacy_chunks.return_value = 0
        mock_store.get_stats.return_value = {"total_chunks": 1, "unique_source_files": 1}
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = [0.1] * 768

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video", return_value=[{
                 "chunk_path": str(chunk_path),
                 "source_file": str(good.resolve()),
                 "start_time": 0.0,
                 "end_time": 30.0,
             }]), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, [
                "index", str(d), "--no-preprocess", "--identity", "sidecar",
            ])

        assert result.exit_code == 0, result.output
        assert "could not register" in result.output
        assert "1 unreadable file skipped" in result.output
        mock_store.add_chunk.assert_called_once()
        assert mock_store.add_chunk.call_args.args[2]["asset_id"] == "asset-0"

    def test_index_too_long_clip_is_not_registered(self, runner, tmp_path, fake_sidecar):
        """A clip skipped for exceeding --max-duration must not be handed to
        the sidecar: registering it would surface a clip that was never
        indexed."""
        d = tmp_path / "vids"
        d.mkdir()
        (d / "long.mp4").write_bytes(b"fake")
        mock_store = MagicMock()
        mock_store.migrate_legacy_chunks.return_value = 0
        mock_store.get_stats.return_value = {"total_chunks": 0, "unique_source_files": 0}

        with patch("sentrysearch.store.SentryStore", return_value=mock_store), \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.chunker._get_video_duration", return_value=600.0):
            result = runner.invoke(cli, [
                "index", str(d), "--identity", "sidecar", "--max-duration", "60",
            ])

        assert result.exit_code == 0, result.output
        assert fake_sidecar.assets == {}

    @pytest.mark.parametrize("command", ["search", "img", "highlights", "shell", "stats", "reset", "remove"])
    def test_read_commands_accept_identity_flag(self, runner, command):
        result = runner.invoke(cli, [command, "--help"])
        assert result.exit_code == 0
        assert "--identity" in result.output
        assert "sidecar" in result.output

    def test_search_sidecar_identity_resolves_hits_to_paths(self, runner, fake_sidecar):
        fake_sidecar.ensure_asset("/vids/clip.mp4")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.embedder.get_embedder", return_value=MagicMock()), \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)), \
             patch("sentrysearch.search.search_footage", return_value=[]):
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 5}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "test", "--identity", "sidecar"])
        assert result.exit_code == 0, result.output
        resolver = MockStore.call_args.kwargs["resolver"]
        assert resolver("asset-0") == "/vids/clip.mp4"
        assert resolver("nope") is None

    def test_stats_sidecar_identity_prints_resolved_paths(self, runner, fake_sidecar):
        """stats reads the store's resolved source_files, so with sidecar
        identity the human sees paths, never opaque ids."""
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("local", "qwen2b")):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 4, "unique_assets": 1, "assets": ["asset-0"],
                "unique_source_files": 1, "source_files": ["/vids/clip.mp4"],
            }
            inst.get_backend.return_value = "local"
            MockStore.return_value = inst
            result = runner.invoke(cli, ["stats", "--identity", "sidecar"])
        assert result.exit_code == 0, result.output
        assert "/vids/clip.mp4" in result.output
        assert "asset-0" not in result.output

    def test_remove_sidecar_identity_matches_path_and_removes_asset(self, runner, fake_sidecar):
        fake_sidecar.ensure_asset("/vids/keep.mp4")
        fake_sidecar.ensure_asset("/vids/drop.mp4")
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 4, "unique_assets": 2, "assets": ["asset-0", "asset-1"],
                "unique_source_files": 2,
                "source_files": ["/vids/drop.mp4", "/vids/keep.mp4"],
            }
            inst.resolve.side_effect = fake_sidecar.primary_path
            inst.remove_asset.return_value = 2
            MockStore.return_value = inst
            result = runner.invoke(cli, ["remove", "drop", "--identity", "sidecar"])
        assert result.exit_code == 0, result.output
        inst.remove_asset.assert_called_once_with("asset-1")
        assert "Removed 2 chunks from /vids/drop.mp4" in result.output

    def test_remove_matches_bare_asset_id_when_unresolvable(self, runner, fake_sidecar):
        """An asset the sidecar cannot place (every location gone) has no
        path to match on; its id must still be accepted so it can be cleared."""
        with patch("sentrysearch.store.SentryStore") as MockStore, \
             patch("sentrysearch.store.detect_index", return_value=("gemini", None)):
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 2, "unique_assets": 1, "assets": ["deadbeef"],
                "unique_source_files": 1, "source_files": [],
            }
            inst.resolve.return_value = None
            inst.remove_asset.return_value = 2
            MockStore.return_value = inst
            result = runner.invoke(cli, ["remove", "deadbeef", "--identity", "sidecar"])
        assert result.exit_code == 0, result.output
        inst.remove_asset.assert_called_once_with("deadbeef")
        assert "Removed 2 chunks from deadbeef" in result.output


class TestIndexRoundTripRealStore:
    """Drive index -> stats -> search through a REAL Chroma store in a temp
    dir. Every other CLI test mocks the store, so only this one proves the
    CLI writes the chunk shape the store expects (asset_id, no path) and that
    the store's resolver hands a path back to the printer."""

    def test_index_stats_search_with_path_identity(self, runner, tmp_path, tiny_video,
                                                   monkeypatch):
        from sentrysearch import store as store_mod

        # Keep the real ~/.sentrysearch index out of reach.
        monkeypatch.setattr(store_mod, "DEFAULT_DB_PATH", tmp_path / "db")
        fake_vec = [0.1] * 768
        mock_embedder = MagicMock()
        mock_embedder.embed_video_chunk.return_value = fake_vec
        abs_path = os.path.abspath(tiny_video)

        with patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.is_still_frame_chunk", return_value=False):
            result = runner.invoke(cli, [
                "index", tiny_video, "--no-preprocess", "--backend", "local",
                "--model", "qwen2b",
            ])
        assert result.exit_code == 0, result.output
        assert "Indexed 1 new chunks from 1 files" in result.output

        real = store_mod.SentryStore(db_path=tmp_path / "db", backend="local", model="qwen2b")
        metas = real.collection.get(include=["metadatas"])["metadatas"]
        assert len(metas) == 1
        assert metas[0]["asset_id"] == abs_path
        assert "source_file" not in metas[0]
        assert real.has_chunk(real.make_chunk_id(abs_path, 0.0))

        # Second run: the fast path recognises the clip under the same key.
        with patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.chunker.chunk_video") as mock_chunk_video:
            result = runner.invoke(cli, [
                "index", tiny_video, "--no-preprocess", "--backend", "local",
                "--model", "qwen2b",
            ])
        assert result.exit_code == 0, result.output
        mock_chunk_video.assert_not_called()
        assert "already indexed" in result.output

        result = runner.invoke(cli, ["stats"])
        assert result.exit_code == 0, result.output
        assert abs_path in result.output
        assert "[missing]" not in result.output

        with patch("sentrysearch.embedder.get_embedder", return_value=mock_embedder), \
             patch("sentrysearch.search.embed_query", return_value=fake_vec):
            result = runner.invoke(cli, ["search", "anything", "--no-trim"])
        assert result.exit_code == 0, result.output
        assert os.path.basename(tiny_video) in result.output
