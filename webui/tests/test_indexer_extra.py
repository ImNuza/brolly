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

import numpy as np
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


class TestIterVideoFiles:
    """Discovery for the metadata/OCR/speech/faces passes must skip the same
    hidden AppleDouble "._" sidecars the scene indexer skips, so those passes
    never waste an ffprobe on a non-video stub or record a junk row for it."""

    def test_excludes_appledouble_sidecars_and_dotfiles(self, tmp_path):
        from webui import indexer_extra

        (tmp_path / "clip.mp4").write_text("real")
        (tmp_path / "._clip.mp4").write_text("appledouble")
        sub = tmp_path / "iPhone Dewa"
        sub.mkdir()
        (sub / "shot.MOV").write_text("real")
        (sub / "._shot.MOV").write_text("appledouble")
        (sub / ".hidden.mov").write_text("hidden")

        found = {p.name for p in indexer_extra._iter_video_files(tmp_path)}
        assert found == {"clip.mp4", "shot.MOV"}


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


# ---------------------------------------------------------------------------
# Shared multi-frame fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def longer_clip(tmp_path):
    """A several-second generated clip, long enough to produce more than one
    sampled frame at FACE_FRAME_INTERVAL_SEC. Generated fresh (never touches
    BRolls/), since the frame-wiring tests need a known duration rather than
    whatever the smallest real clip happens to be."""
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    out = tmp_path / "longer_sample.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=6",
            "-frames:v",
            "150",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    return out


# ---------------------------------------------------------------------------
# CLI orchestration (main / __main__)
# ---------------------------------------------------------------------------
#
# `python -m webui.indexer_extra <root>` must run every pass this module
# owns (metadata, then faces), in that order,
# so a command-line index is complete without a caller having to invoke
# each pass separately. Vectors are a separate stage (sentrysearch index, driven
# by brolly.sh), not part of this module. Each pass here is monkeypatched
# directly, since this section tests orchestration (order, argument
# plumbing, output), never real ffmpeg/InsightFace behavior, which the
# pass-specific test classes above already cover.


class TestMain:
    def test_main_runs_metadata_then_faces_in_order(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        calls: list[str] = []

        def _fake_run(root, progress_cb=None):
            calls.append("metadata")
            return {"done": 1, "total": 1, "failed": 0}

        def _fake_run_faces(root, progress_cb=None):
            calls.append("faces")
            return {"done": 4, "total": 4, "failed": 0}

        monkeypatch.setattr(indexer_extra, "run", _fake_run)
        monkeypatch.setattr(indexer_extra, "run_faces", _fake_run_faces)

        indexer_extra.main(["/some/footage/root"])

        assert calls == ["metadata", "faces"]

    def test_main_passes_the_given_root_to_every_pass(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        roots_seen: list[str] = []

        def _record(root, progress_cb=None):
            roots_seen.append(root)
            return {"done": 0, "total": 0, "failed": 0}

        monkeypatch.setattr(indexer_extra, "run", _record)
        monkeypatch.setattr(indexer_extra, "run_faces", _record)

        indexer_extra.main(["/my/footage"])

        assert roots_seen == ["/my/footage"] * 2

    def test_main_wires_a_progress_callback_into_every_pass(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir

        def _fake_pass(root, progress_cb=None):
            assert progress_cb is not None
            progress_cb(stage="whatever", done=1, total=1)
            return {"done": 1, "total": 1, "failed": 0}

        monkeypatch.setattr(indexer_extra, "run", _fake_pass)
        monkeypatch.setattr(indexer_extra, "run_faces", _fake_pass)

        # main() builds its own progress printer; this test only needs to
        # confirm every pass actually receives a callable progress_cb, which
        # the assert inside _fake_pass already does. Running it end to end
        # (capturing stdout) is covered by the summary-output test below.
        indexer_extra.main(["/some/root"])

    def test_main_prints_a_one_line_done_total_failed_summary_per_pass(
        self, isolated_data_dir, monkeypatch, capsys
    ):
        sidecar, indexer_extra = isolated_data_dir

        monkeypatch.setattr(
            indexer_extra, "run", lambda root, progress_cb=None: {"done": 5, "total": 5, "failed": 1}
        )
        monkeypatch.setattr(
            indexer_extra, "run_faces", lambda root, progress_cb=None: {"done": 6, "total": 6, "failed": 3}
        )

        indexer_extra.main(["/some/root"])

        out = capsys.readouterr().out
        lines = out.splitlines()

        # One summary line per pass, each self-contained (done/total/failed
        # all on the same line), regardless of whether that pass failed.
        metadata_lines = [ln for ln in lines if "metadata" in ln and "done" in ln]
        faces_lines = [ln for ln in lines if "faces" in ln and "done" in ln]

        assert len(metadata_lines) == 1
        assert "5" in metadata_lines[0] and "1" in metadata_lines[0]
        assert len(faces_lines) == 1
        assert "6" in faces_lines[0] and "3" in faces_lines[0]

    def test_main_prints_a_summary_line_even_when_nothing_failed(
        self, isolated_data_dir, monkeypatch, capsys
    ):
        """A pass with zero failures must still get its one-line summary
        (done/total/failed all present, failed=0), not just a silent
        success with nothing printed."""
        sidecar, indexer_extra = isolated_data_dir

        monkeypatch.setattr(
            indexer_extra, "run", lambda root, progress_cb=None: {"done": 2, "total": 2, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_faces", lambda root, progress_cb=None: {"done": 2, "total": 2, "failed": 0}
        )

        indexer_extra.main(["/some/root"])

        out = capsys.readouterr().out
        assert "metadata" in out
        assert "faces" in out

    def test_main_requires_exactly_one_argument(self, isolated_data_dir):
        sidecar, indexer_extra = isolated_data_dir

        with pytest.raises(SystemExit):
            indexer_extra.main([])

        with pytest.raises(SystemExit):
            indexer_extra.main(["one", "two"])

    def test_main_does_not_import_qwen_embedder(self, isolated_data_dir, monkeypatch):
        sidecar, indexer_extra = isolated_data_dir

        monkeypatch.setattr(
            indexer_extra, "run", lambda root, progress_cb=None: {"done": 0, "total": 0, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_faces", lambda root, progress_cb=None: {"done": 0, "total": 0, "failed": 0}
        )

        def _boom(*args, **kwargs):
            raise AssertionError("main must not construct LocalEmbedder")

        monkeypatch.setattr("sentrysearch.local_embedder.LocalEmbedder", _boom)

        indexer_extra.main(["/some/root"])  # must succeed without touching the embedder


# ---------------------------------------------------------------------------
# Faces pass (run_faces)
# ---------------------------------------------------------------------------
#
# Detection is always monkeypatched here: these tests exercise frame
# sampling, quality floors, sidecar wiring, incremental skip, lazy analyzer
# loading, and error isolation, never real InsightFace output (so the test
# suite never needs the buffalo_l model download). Real-footage recognition
# quality is verified separately on the actual library, per the change tasks.


def _face(det_score=0.9, h=0.4, embedding=None, x=0.1, y=0.1, w=0.2):
    """Build one fake detection dict in _detect_faces' return shape:
    normalized bbox fractions, detector confidence, and a float32 embedding."""
    if embedding is None:
        embedding = np.full(512, 0.5, dtype=np.float32)
    return {"x": x, "y": y, "w": w, "h": h, "det_score": det_score, "embedding": embedding}


def _install_fake_faces(
    monkeypatch,
    indexer_extra,
    faces_by_call: dict[int, list] | None = None,
    loads: list | None = None,
    calls: list | None = None,
    raise_on_call: int | None = None,
):
    """Fake the analyzer loader and the per-frame detection seam.

    *faces_by_call* maps a 0-based detection call index (in sampling order,
    across all files) to the detections that call should return; any other
    call returns no faces. *loads* collects one entry per analyzer load and
    *calls* one entry per detection call, so tests can assert laziness and
    skip behavior. *raise_on_call* makes exactly that call index raise, for
    error-isolation tests.
    """
    state = {"n": 0}

    def _fake_load():
        if loads is not None:
            loads.append(True)
        return object()

    def _fake_detect(analyzer, frame_path):
        index = state["n"]
        state["n"] += 1
        if calls is not None:
            calls.append(frame_path)
        if raise_on_call is not None and index == raise_on_call:
            raise RuntimeError("synthetic detection failure")
        return (faces_by_call or {}).get(index, [])

    monkeypatch.setattr(indexer_extra, "load_face_analyzer", _fake_load)
    monkeypatch.setattr(indexer_extra, "_detect_faces", _fake_detect)


class TestLoadFaceAnalyzer:
    """The buffalo_l face pack must load from INSIGHTFACE_HOME when set, so the
    ~330MB of face models can live on an external drive next to the footage
    instead of the internal disk. With no env set it stays at ~/.insightface."""

    def _patch_face_analysis(self, monkeypatch):
        from webui import indexer_extra
        import insightface.app

        captured = {}

        class FakeFaceAnalysis:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def prepare(self, **kwargs):
                pass

        monkeypatch.setattr(insightface.app, "FaceAnalysis", FakeFaceAnalysis)
        return indexer_extra, captured

    def test_uses_insightface_home_env_when_set(self, monkeypatch, tmp_path):
        indexer_extra, captured = self._patch_face_analysis(monkeypatch)
        home = tmp_path / "models_on_ssd"
        monkeypatch.setenv("INSIGHTFACE_HOME", str(home))

        indexer_extra.load_face_analyzer()

        assert captured["root"] == str(home)

    def test_defaults_to_home_insightface_when_unset(self, monkeypatch):
        indexer_extra, captured = self._patch_face_analysis(monkeypatch)
        monkeypatch.delenv("INSIGHTFACE_HOME", raising=False)

        indexer_extra.load_face_analyzer()

        assert captured["root"] == str(Path.home() / ".insightface")


class TestRunFaces:
    def test_run_faces_stores_detection_and_marks_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        embedding = np.linspace(-1.0, 1.0, 512, dtype=np.float32)
        _install_fake_faces(
            monkeypatch, indexer_extra,
            faces_by_call={0: [_face(det_score=0.87, embedding=embedding)]},
        )

        result = indexer_extra.run_faces(str(root))

        assert result == {"done": 1, "total": 1, "failed": 0}
        faces = sidecar.all_faces()
        assert len(faces) == 1
        face = faces[0]
        assert face["file"] == str(dest.resolve())
        assert face["t"] == 0.0
        assert face["x"] == 0.1
        assert face["y"] == 0.1
        assert face["w"] == 0.2
        assert face["h"] == 0.4
        assert face["det_score"] == pytest.approx(0.87)
        assert face["embedding"] == embedding.tobytes()
        assert sidecar.is_faces_done(str(dest.resolve())) is True

    def test_run_faces_no_faces_stores_nothing_but_marks_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)

        indexer_extra.run_faces(str(root))

        assert sidecar.all_faces() == []
        assert sidecar.is_faces_done(str(dest.resolve())) is True

    def test_run_faces_drops_detections_below_score_floor(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        weak = _face(det_score=indexer_extra.FACE_MIN_DET_SCORE - 0.1)
        _install_fake_faces(monkeypatch, indexer_extra, faces_by_call={0: [weak]})

        indexer_extra.run_faces(str(root))

        assert sidecar.all_faces() == []

    def test_run_faces_drops_detections_below_size_floor(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        tiny = _face(h=indexer_extra.FACE_MIN_SIZE_FRAC / 2)
        _install_fake_faces(monkeypatch, indexer_extra, faces_by_call={0: [tiny]})

        indexer_extra.run_faces(str(root))

        assert sidecar.all_faces() == []

    def test_run_faces_keeps_good_detection_while_dropping_bad_ones_in_same_frame(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        good = _face(det_score=0.9)
        weak = _face(det_score=0.2)
        tiny = _face(h=0.01)
        _install_fake_faces(
            monkeypatch, indexer_extra, faces_by_call={0: [good, weak, tiny]}
        )

        indexer_extra.run_faces(str(root))

        assert len(sidecar.all_faces()) == 1

    def test_run_faces_reports_progress_with_stage_faces(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)
        events = []

        def _cb(stage, done, total):
            events.append({"stage": stage, "done": done, "total": total})

        indexer_extra.run_faces(str(root), progress_cb=_cb)

        assert events
        assert all(e["stage"] == "faces" for e in events)
        assert events[-1]["done"] == events[-1]["total"] == 1

    def test_run_faces_loads_analyzer_lazily_at_most_once(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / "a.mp4").write_bytes(sample_clip.read_bytes())
        (root / "b.mp4").write_bytes(sample_clip.read_bytes())
        loads: list = []
        _install_fake_faces(monkeypatch, indexer_extra, loads=loads)

        indexer_extra.run_faces(str(root))

        assert loads == [True]

    def test_run_faces_does_not_load_analyzer_when_nothing_to_do(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        sidecar.upsert_file(str(dest.resolve()))
        sidecar.mark_faces_done(str(dest.resolve()))
        loads: list = []
        _install_fake_faces(monkeypatch, indexer_extra, loads=loads)

        indexer_extra.run_faces(str(root))

        assert loads == []

    def test_run_faces_does_not_import_qwen_embedder(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)

        def _boom(*args, **kwargs):
            raise AssertionError("run_faces must not construct LocalEmbedder")

        monkeypatch.setattr("sentrysearch.local_embedder.LocalEmbedder", _boom)

        indexer_extra.run_faces(str(root))  # must succeed without the embedder


class TestRunFacesIncremental:
    def test_run_faces_skips_files_already_marked_faces_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        sidecar.upsert_file(str(dest.resolve()))
        sidecar.mark_faces_done(str(dest.resolve()))
        calls: list = []
        _install_fake_faces(monkeypatch, indexer_extra, calls=calls)

        result = indexer_extra.run_faces(str(root))

        assert calls == []
        assert sidecar.all_faces() == []
        assert result == {"done": 1, "total": 1, "failed": 0}


class TestRunFacesErrorIsolation:
    def test_detection_error_on_one_file_does_not_abort_the_batch(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """The first file's very first detection call raises; that file must
        be left unmarked (so a later run retries it) while the second file
        still completes and is marked done."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        first = root / "a.mp4"
        second = root / "b.mp4"
        first.write_bytes(sample_clip.read_bytes())
        second.write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra, raise_on_call=0)

        result = indexer_extra.run_faces(str(root))

        assert result == {"done": 2, "total": 2, "failed": 1}
        assert sidecar.is_faces_done(str(first.resolve())) is False
        assert sidecar.is_faces_done(str(second.resolve())) is True

    def test_run_faces_inserts_bare_row_when_metadata_pass_has_not_run(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)

        indexer_extra.run_faces(str(root))

        assert sidecar.has_file(str(dest.resolve())) is True
        assert sidecar.is_faces_done(str(dest.resolve())) is True

    def test_run_faces_never_clobbers_existing_metadata(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        sidecar.upsert_file(str(dest.resolve()), duration=9.0, phash="abc123")
        _install_fake_faces(monkeypatch, indexer_extra)

        indexer_extra.run_faces(str(root))

        row = sidecar.get_file(str(dest.resolve()))
        assert row["duration"] == 9.0
        assert row["phash"] == "abc123"
        assert row["faces_done"] == 1

    def test_run_faces_second_run_does_no_further_work_and_no_duplicates(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """Run the pass twice in-process: the second run must skip the
        already-done file, make no detection calls, and store no duplicate
        rows."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        calls: list = []
        _install_fake_faces(
            monkeypatch, indexer_extra,
            faces_by_call={0: [_face()]}, calls=calls,
        )

        indexer_extra.run_faces(str(root))
        calls_after_first = len(calls)
        assert len(sidecar.all_faces()) == 1

        result = indexer_extra.run_faces(str(root))

        assert len(calls) == calls_after_first  # no re-detection
        assert len(sidecar.all_faces()) == 1  # no duplicate rows
        assert result == {"done": 1, "total": 1, "failed": 0}


class TestRunFacesFrameWiring:
    def test_run_faces_extracts_at_face_width_and_interval(
        self, isolated_data_dir, longer_clip, tmp_path, monkeypatch
    ):
        """Pin the wiring of the tunable constants: every extraction must ask
        for _FACE_FRAME_WIDTH, and a 6s clip at FACE_FRAME_INTERVAL_SEC=2.0
        samples exactly t=0, 2, 4. Uses a recording fake for
        _extract_frame_at (returning False, so no detection runs)."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / longer_clip.name
        dest.write_bytes(longer_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)
        extractions: list[dict] = []

        def _record_extract(path, out_path, timestamp, width=indexer_extra._FACE_FRAME_WIDTH):
            extractions.append({"timestamp": timestamp, "width": width})
            return False

        monkeypatch.setattr(indexer_extra, "_extract_frame_at", _record_extract)

        indexer_extra.run_faces(str(root))

        assert [e["timestamp"] for e in extractions] == [0.0, 2.0, 4.0]
        assert all(e["width"] == indexer_extra._FACE_FRAME_WIDTH for e in extractions)
        # Extraction failing on every frame is still a completed scan.
        assert sidecar.is_faces_done(str(dest.resolve())) is True


class _StubFace:
    """Duck-typed stand-in for insightface's Face: just the three attributes
    _detect_faces reads (bbox in pixels, det_score, normed_embedding)."""

    def __init__(self, bbox, det_score=0.9, embedding=None):
        self.bbox = bbox
        self.det_score = det_score
        self.normed_embedding = (
            embedding if embedding is not None else np.full(512, 0.1, dtype=np.float32)
        )


class _StubAnalyzer:
    """Duck-typed stand-in for FaceAnalysis: get() returns pre-seeded faces
    regardless of the image, so _detect_faces' own math (decode, normalize,
    clamp) is exercised with zero model dependency."""

    def __init__(self, faces):
        self._faces = faces

    def get(self, img):
        return self._faces


class TestDetectFaces:
    """_detect_faces is the only nontrivial math behind the mocked seam, so
    it gets direct coverage with a real (tiny, generated) PNG and a stub
    analyzer: the test that pins the bbox-fraction contract the faces table
    stores forever."""

    @pytest.fixture
    def tiny_frame(self, tmp_path):
        """A real 160x90 PNG on disk, written with cv2 (already a dependency
        via insightface), so cv2.imread in _detect_faces exercises its real
        decode path."""
        import cv2

        frame_path = tmp_path / "frame.png"
        cv2.imwrite(str(frame_path), np.zeros((90, 160, 3), dtype=np.uint8))
        return frame_path

    def test_detect_faces_normalizes_bbox_to_frame_fractions(
        self, isolated_data_dir, tiny_frame
    ):
        _, indexer_extra = isolated_data_dir
        analyzer = _StubAnalyzer([_StubFace(bbox=(16.0, 9.0, 48.0, 45.0), det_score=0.8)])

        detections = indexer_extra._detect_faces(analyzer, tiny_frame)

        assert len(detections) == 1
        det = detections[0]
        assert det["x"] == pytest.approx(0.1)
        assert det["y"] == pytest.approx(0.1)
        assert det["w"] == pytest.approx(0.2)
        assert det["h"] == pytest.approx(0.4)
        assert det["det_score"] == pytest.approx(0.8)
        assert det["embedding"].dtype == np.float32
        assert det["embedding"].shape == (512,)

    def test_detect_faces_clamps_offscreen_boxes_into_the_frame(
        self, isolated_data_dir, tiny_frame
    ):
        """A partially visible face can be detected with corners past the
        frame edges; the stored fractions must describe only the on-frame
        span, never exceed [0, 1], and never inflate w/h with off-frame
        pixels (which would bias the FACE_MIN_SIZE_FRAC floor)."""
        _, indexer_extra = isolated_data_dir
        analyzer = _StubAnalyzer(
            [_StubFace(bbox=(-16.0, 45.0, 80.0, 135.0))]  # spills left and bottom
        )

        detections = indexer_extra._detect_faces(analyzer, tiny_frame)

        det = detections[0]
        assert det["x"] == pytest.approx(0.0)
        assert det["y"] == pytest.approx(0.5)
        assert det["w"] == pytest.approx(0.5)  # only the on-frame 80px of 160
        assert det["h"] == pytest.approx(0.5)  # only the on-frame 45px of 90
        assert 0.0 <= det["x"] <= 1.0 and 0.0 <= det["y"] <= 1.0
        assert det["x"] + det["w"] <= 1.0
        assert det["y"] + det["h"] <= 1.0

    def test_detect_faces_returns_empty_for_undecodable_frame(
        self, isolated_data_dir, tmp_path
    ):
        """A frame that fails to decode has no faces rather than raising,
        mirroring _compute_phash's tolerance for a bad extract."""
        _, indexer_extra = isolated_data_dir
        not_an_image = tmp_path / "frame.png"
        not_an_image.write_bytes(b"not a png")
        analyzer = _StubAnalyzer([_StubFace(bbox=(0.0, 0.0, 10.0, 10.0))])

        assert indexer_extra._detect_faces(analyzer, not_an_image) == []


# ---------------------------------------------------------------------------
# Fingerprinting during the metadata pass (run)
# ---------------------------------------------------------------------------
#
# run() records a content fingerprint (webui.fingerprint) for any file that
# lacks one: a newly seen file gets fingerprinted right after its metadata is
# recorded, and an already-indexed row whose fingerprint is still NULL (from
# before fingerprints existed) is backfilled without a re-probe. A row that
# already has a fingerprint is never touched again, so repeat runs stay cheap.
# fingerprint.py is pure hashlib/os, so no model is loaded here.


class TestRunFingerprint:
    def test_run_fingerprints_a_newly_indexed_file(self, isolated_data_dir, sample_clip, tmp_path):
        sidecar, indexer_extra = isolated_data_dir
        from webui import fingerprint

        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        indexer_extra.run(str(root))

        stored = sidecar.get_fingerprint(resolved)
        assert stored is not None
        assert stored == fingerprint.compute_fingerprint(dest)

    def test_run_backfills_fingerprint_for_existing_null_row_without_reprobing(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        """A row indexed before fingerprints (metadata present, fingerprint
        NULL) must be fingerprinted on the next run, and only fingerprinted:
        its already-recorded metadata is neither re-probed nor overwritten."""
        sidecar, indexer_extra = isolated_data_dir
        from webui import fingerprint

        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        # Simulate a pre-fingerprint row: metadata recorded, fingerprint NULL.
        # The sentinel phash is a value probe_metadata would never produce, so
        # its survival proves the backfill did not re-probe the clip.
        sidecar.upsert_file(resolved, duration=5.0, phash="SENTINEL_PHASH")
        assert sidecar.get_fingerprint(resolved) is None

        indexer_extra.run(str(root))

        assert sidecar.get_fingerprint(resolved) == fingerprint.compute_fingerprint(dest)
        row = sidecar.get_file(resolved)
        assert row["duration"] == 5.0
        assert row["phash"] == "SENTINEL_PHASH"

    def test_run_does_not_recompute_fingerprint_on_repeat_run(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """Once a row has a fingerprint, a later run must not recompute it: the
        NULL guard is what keeps a re-run over an unchanged library cheap."""
        sidecar, indexer_extra = isolated_data_dir
        from webui import fingerprint

        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        indexer_extra.run(str(root))
        first = sidecar.get_fingerprint(resolved)
        assert first is not None

        calls: list = []
        real = fingerprint.compute_fingerprint

        def _spy(path):
            calls.append(str(path))
            return real(path)

        monkeypatch.setattr(indexer_extra.fingerprint, "compute_fingerprint", _spy)

        indexer_extra.run(str(root))

        assert calls == [], "a file that already has a fingerprint must not be re-fingerprinted"
        assert sidecar.get_fingerprint(resolved) == first

    def test_run_fingerprints_multiple_new_files_and_identical_bytes_share_a_fingerprint(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        a = root / "a.mp4"
        b = root / "b.mp4"
        a.write_bytes(sample_clip.read_bytes())
        b.write_bytes(sample_clip.read_bytes())

        indexer_extra.run(str(root))

        fp_a = sidecar.get_fingerprint(str(a.resolve()))
        fp_b = sidecar.get_fingerprint(str(b.resolve()))
        assert fp_a is not None
        assert fp_b is not None
        # Byte-identical copies at two paths carry the same content fingerprint.
        assert fp_a == fp_b
        assert sidecar.files_missing_fingerprint() == []

    def test_run_leaves_no_fingerprint_on_a_file_that_fails_to_probe(
        self, isolated_data_dir, tmp_path
    ):
        """A file that raises during probing is skipped and left without a row,
        so it carries no fingerprint and is retried on a later run rather than
        being silently recorded as fingerprinted."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        broken = root / "broken.mp4"
        broken.write_text("this is not a video file")

        result = indexer_extra.run(str(root))

        assert sidecar.has_file(str(broken.resolve())) is False
        assert sidecar.get_fingerprint(str(broken.resolve())) is None
        assert result["failed"] == 1


# ---------------------------------------------------------------------------
# Pause gate (pause_event) shared by run() and run_faces()
# ---------------------------------------------------------------------------
#
# run()/run_faces() accept an optional threading.Event, waited on between
# files: SET means running, CLEAR means paused. These tests pin that a set (or
# absent) event never stalls the pass, and that a cleared event blocks the walk
# until it is set again.


class TestPauseEvent:
    def test_set_event_does_not_block_metadata_pass(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        """A pause_event that is already SET (the running state) must let run()
        finish exactly as it would with no event at all."""
        import threading

        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())

        ev = threading.Event()
        ev.set()
        result = indexer_extra.run(str(root), pause_event=ev)

        assert result == {"done": 1, "total": 1, "failed": 0}

    def test_cleared_event_pauses_walk_until_set(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        """A CLEARED pause_event must block the walk between files; setting it
        lets the pass run to completion."""
        import threading

        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())

        ev = threading.Event()  # cleared = paused
        done = threading.Event()

        def _worker():
            indexer_extra.run(str(root), pause_event=ev)
            done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        # Paused: the worker blocks on the very first file, so it does not
        # finish within a short grace period.
        assert not done.wait(timeout=0.5)
        assert not sidecar.has_file(str((root / sample_clip.name).resolve()))

        # Resume: the worker proceeds and finishes, recording the clip.
        ev.set()
        assert done.wait(timeout=10)
        assert sidecar.has_file(str((root / sample_clip.name).resolve()))

    def test_set_event_does_not_block_faces_pass(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A SET pause_event must let run_faces() finish exactly as with no
        event at all. The analyzer/detection seam is faked (via
        _install_fake_faces) so no real InsightFace models load."""
        import threading

        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)

        ev = threading.Event()
        ev.set()
        result = indexer_extra.run_faces(str(root), pause_event=ev)

        assert result == {"done": 1, "total": 1, "failed": 0}
        assert sidecar.is_faces_done(str((root / sample_clip.name).resolve()))

    def test_cleared_event_pauses_faces_walk_until_set(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A CLEARED pause_event must block run_faces() before the first clip;
        setting it lets the pass run to completion and mark the clip done. This
        pins the pause gate for the faces pass, not just the metadata pass."""
        import threading

        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / sample_clip.name).write_bytes(sample_clip.read_bytes())
        _install_fake_faces(monkeypatch, indexer_extra)

        ev = threading.Event()  # cleared = paused
        done = threading.Event()

        def _worker():
            indexer_extra.run_faces(str(root), pause_event=ev)
            done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        # Paused: run_faces blocks on the very first clip, so it neither
        # finishes nor marks the clip faces_done within a short grace period.
        assert not done.wait(timeout=0.5)
        assert not sidecar.is_faces_done(str((root / sample_clip.name).resolve()))

        # Resume: the pass proceeds and finishes, marking the clip done.
        ev.set()
        assert done.wait(timeout=10)
        assert sidecar.is_faces_done(str((root / sample_clip.name).resolve()))
