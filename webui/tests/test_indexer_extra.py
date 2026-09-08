"""Tests for webui.indexer_extra, the incremental metadata/phash indexing pass.

This pass must never load the Qwen model (memory ceiling), so these tests
only exercise ffprobe/ffmpeg-backed metadata extraction and the sidecar.
Tests use either the smallest real clip under BRolls/ (found programmatically,
never hardcoded) or a generated 1-second clip, whichever is available.

The sidecar never registers a file under its MIN_FINGERPRINT_SIZE floor (D6),
and a generated 320x240 clip is only a few KB, so every clip a test wants
indexed is padded past the floor (see _pad_mp4); a file a test wants to FAIL
probing is written as garbage that is also past the floor (see _write_garbage),
because a tiny file is skipped silently, never failed. Two files that must be
two assets get distinct bytes (see _write_distinct_copy): byte-identical
copies are one asset in this model, sharing metadata and done flags.
"""

from __future__ import annotations

import importlib
import random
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


# Comfortably above sidecar.MIN_FINGERPRINT_SIZE (65536), not exactly at it,
# so a clip built here is unambiguously registrable.
_CLIP_TARGET_BYTES = 70000


def _pad_mp4(path: Path, target: int = _CLIP_TARGET_BYTES) -> Path:
    """Grow *path* to *target* bytes by appending one MP4 `free` atom.

    A `free` atom (4-byte big-endian size, the tag, then filler) is a legal
    top-level box that ffprobe and ffmpeg skip over, so the clip still probes,
    decodes and extracts exactly as before; only its size and fingerprint
    change. This is what lifts the few-KB generated fixtures over the
    sidecar's size floor without making them longer or noisier to encode.
    """
    pad = target - path.stat().st_size
    if pad < 8:
        return path
    with open(path, "ab") as handle:
        handle.write(pad.to_bytes(4, "big") + b"free" + b"\0" * (pad - 8))
    return path


def _generate_clip(out: Path, *, seconds: int, frames: int, pad: bool = True) -> Path:
    """Generate a solid-colour clip at *out* with a silent audio track.

    The audio track (anullsrc) is what lets run_speech's ffmpeg extraction
    produce a WAV, so the fake Whisper model is actually reached; a
    video-only clip collapses into the "no usable audio" path before any
    transcribe() call. *pad* lifts the result over the sidecar's size floor
    (see _pad_mp4); pass False to build a valid clip that is deliberately too
    small to register.
    """
    ffmpeg = _ffmpeg_exe()
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s=320x240:d={seconds}",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-frames:v",
            str(frames),
            "-shortest",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    return _pad_mp4(out) if pad else out


def _write_garbage(path: Path, seed: int = 1, size: int = _CLIP_TARGET_BYTES) -> Path:
    """Write *size* non-video bytes to *path* (a video extension, no video).

    Big enough to pass the sidecar's size floor, so a pass reaches ffprobe
    and fails there, which is the failure the error-isolation tests are
    about; a tiny garbage file would instead be skipped silently.
    """
    path.write_bytes(random.Random(seed).randbytes(size))
    return path


def _write_distinct_copy(sample: Path, dest: Path, seed: int) -> Path:
    """Copy *sample* to *dest* with a seed-specific trailing `free` atom.

    The copy plays identically (the atom is skipped) but carries different
    bytes, so it fingerprints to its own asset. Tests that need two files to
    complete or fail independently use this; a plain byte-identical copy
    attaches to the first file's asset and shares its done flags.
    """
    filler = random.Random(seed).randbytes(56)
    dest.write_bytes(sample.read_bytes() + (64).to_bytes(4, "big") + b"free" + filler)
    return dest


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
    """A short real video to probe: the smallest BRolls/ clip if present and
    over the sidecar's size floor, otherwise a freshly generated 1-second
    clip (never touches BRolls/) padded past that floor."""
    existing = _smallest_brolls_clip()
    if existing is not None and existing.stat().st_size >= _CLIP_TARGET_BYTES:
        return existing
    return _generate_clip(tmp_path / "generated_sample.mp4", seconds=1, frames=25)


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
    download, ...) must not abort the rest of the batch: the valid clips
    around it still get indexed, and the caller can see how many files
    failed instead of the whole pass raising uncaught. A 0-byte file is a
    different case: under the sidecar's size floor it is skipped silently
    (see TestRunAssetModel), never probed and never counted as failed."""

    def test_run_skips_invalid_files_without_aborting_the_valid_clip(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        valid = root / sample_clip.name
        valid.write_bytes(sample_clip.read_bytes())

        broken = _write_garbage(root / "broken.mp4")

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

        # Only the garbage file failed probing; the empty one was skipped
        # silently under the size floor. Both still ticked progress.
        assert result["failed"] == 1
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

        _write_garbage(root / "broken.mp4")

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
# OCR pass (run_ocr)
# ---------------------------------------------------------------------------
#
# Recognition is always monkeypatched here: these tests exercise frame
# sampling, dedup, sidecar wiring, and error isolation, never real Apple
# Vision output. Real-footage OCR quality is smoke-tested separately by the
# controller, per the task brief.


@pytest.fixture
def longer_clip(tmp_path):
    """A several-second generated clip, long enough to produce more than one
    sampled frame at OCR_FRAME_INTERVAL_SEC. Generated fresh (never touches
    BRolls/), since the dedup/multi-segment tests need a known duration
    rather than whatever the smallest real clip happens to be."""
    return _generate_clip(tmp_path / "longer_sample.mp4", seconds=6, frames=150)


def _stub_recognize(mapping: dict[int, str], calls: list | None = None):
    """Build a fake replacement for indexer_extra's frame-recognition hook.

    *mapping* maps a call index (0-based, in sampling order) to the text
    that call should return; any index beyond the mapping returns "". If
    *calls* is given, every frame path passed in is appended to it so a test
    can assert how many times recognition actually ran.
    """
    state = {"n": 0}

    def _fake(frame_path):
        if calls is not None:
            calls.append(frame_path)
        text = mapping.get(state["n"], "")
        state["n"] += 1
        return text

    return _fake


class TestRunOcr:
    def test_run_ocr_stores_recognized_text_with_timestamp_and_marks_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Booth 12"})
        )

        result = indexer_extra.run_ocr(str(root))

        segments = sidecar.search_segments("Booth", source="ocr")
        assert len(segments) == 1
        assert segments[0]["file"] == resolved
        assert segments[0]["text"] == "Booth 12"
        # Both the real smallest BRolls/ clip and the generated fallback are
        # ~1s long, so the only sampled frame is at t=0.
        assert segments[0]["start"] == 0.0
        assert segments[0]["end"] == 0.0
        assert sidecar.is_ocr_done(resolved) is True
        assert result["done"] == 1
        assert result["total"] == 1
        assert result["failed"] == 0

    def test_run_ocr_timestamp_is_within_clip_duration(
        self, isolated_data_dir, longer_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / longer_clip.name
        dest.write_bytes(longer_clip.read_bytes())
        resolved = str(dest.resolve())

        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({1: "Sale Today"})
        )

        indexer_extra.run_ocr(str(root))

        segments = sidecar.search_segments("Sale", source="ocr")
        assert len(segments) == 1
        # Second sampled frame (index 1) at OCR_FRAME_INTERVAL_SEC=2.0 lands
        # at t=2.0, well within the ~6s generated clip.
        assert segments[0]["start"] == pytest.approx(
            indexer_extra.OCR_FRAME_INTERVAL_SEC, abs=0.05
        )
        assert segments[0]["end"] == segments[0]["start"]

    def test_run_ocr_no_text_stores_nothing_but_marks_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({}))

        result = indexer_extra.run_ocr(str(root))

        assert sidecar.counts()["ocr"] == 0
        assert sidecar.is_ocr_done(resolved) is True
        assert result["failed"] == 0

    def test_run_ocr_dedupes_consecutive_identical_text(
        self, isolated_data_dir, longer_clip, tmp_path, monkeypatch
    ):
        """On-screen text often persists across several sampled frames; the
        same text repeated back-to-back must be stored once, not once per
        frame it was sampled in."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / longer_clip.name
        dest.write_bytes(longer_clip.read_bytes())
        resolved = str(dest.resolve())

        # Same text on every sampled frame of the ~6s clip.
        monkeypatch.setattr(
            indexer_extra,
            "_recognize_frame_text",
            lambda frame_path: "Grand Opening",
        )

        indexer_extra.run_ocr(str(root))

        segments = sidecar.search_segments("Grand", source="ocr")
        assert len(segments) == 1
        assert segments[0]["file"] == resolved

    def test_run_ocr_stores_each_distinct_text_change(
        self, isolated_data_dir, longer_clip, tmp_path, monkeypatch
    ):
        """A change in on-screen text (not just a repeat) must produce a new
        stored segment, unlike the pure-duplicate case above."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / longer_clip.name
        dest.write_bytes(longer_clip.read_bytes())

        monkeypatch.setattr(
            indexer_extra,
            "_recognize_frame_text",
            _stub_recognize({0: "Scene One", 1: "Scene Two", 2: "Scene Three"}),
        )

        indexer_extra.run_ocr(str(root))

        assert sidecar.counts()["ocr"] == 3

    def test_run_ocr_strips_and_drops_whitespace_only_text(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({0: "   "}))

        indexer_extra.run_ocr(str(root))

        assert sidecar.counts()["ocr"] == 0
        assert sidecar.is_ocr_done(resolved) is True

    def test_run_ocr_reports_progress_via_callback(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({}))

        events = []
        indexer_extra.run_ocr(str(root), progress_cb=lambda **kw: events.append(kw))

        assert events, "progress_cb should be called at least once"
        for event in events:
            assert set(event.keys()) == {"stage", "done", "total"}
            assert event["stage"] == "ocr"
        assert events[-1]["done"] == 1
        assert events[-1]["total"] == 1

    def test_run_ocr_does_not_import_qwen_embedder(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({}))

        def _boom(*args, **kwargs):
            raise AssertionError("run_ocr must not construct LocalEmbedder")

        monkeypatch.setattr("sentrysearch.local_embedder.LocalEmbedder", _boom)

        indexer_extra.run_ocr(str(root))  # must succeed without touching the embedder


class TestRunOcrIncremental:
    def test_run_ocr_skips_files_already_marked_ocr_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        calls: list = []
        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "First Pass"}, calls)
        )

        indexer_extra.run_ocr(str(root))
        assert len(calls) > 0
        first_pass_calls = len(calls)

        indexer_extra.run_ocr(str(root))
        assert len(calls) == first_pass_calls, "second run must not re-run recognition"
        assert sidecar.counts()["ocr"] == 1  # not duplicated either

    def test_run_ocr_skips_file_already_marked_done_by_someone_else(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A file already flagged ocr_done (e.g. from a prior process) is
        skipped even though this is the first call to run_ocr in-process."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        # Pre-populate the files row and mark it done, simulating a clip the
        # metadata pass already indexed and a prior OCR run already covered.
        sidecar.upsert_file(resolved, duration=1.0)
        sidecar.mark_ocr_done(resolved)

        calls: list = []
        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Should Not Run"}, calls)
        )

        indexer_extra.run_ocr(str(root))

        assert calls == []
        assert sidecar.counts()["ocr"] == 0


class TestRunOcrErrorIsolation:
    def test_frame_extraction_failure_on_one_file_does_not_abort_the_batch(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        valid = root / sample_clip.name
        valid.write_bytes(sample_clip.read_bytes())
        resolved_valid = str(valid.resolve())

        _write_garbage(root / "broken.mp4")

        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Still Works"})
        )

        result = indexer_extra.run_ocr(str(root))

        assert sidecar.is_ocr_done(resolved_valid) is True
        segments = sidecar.search_segments("Still", source="ocr")
        assert len(segments) == 1
        assert result["failed"] == 1
        assert result["total"] == 2
        assert result["done"] == 2

    def test_recognition_error_on_one_file_does_not_abort_the_batch(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A file that extracts frames fine but whose recognition call
        raises (e.g. a Vision framework hiccup) must be isolated the same
        way a frame-extraction failure is: the failing file is skipped (not
        marked ocr_done, so a later run can retry it), the other file in the
        batch still completes normally, and the batch as a whole does not
        raise. Which of the two files happens to fail is irrelevant here, so
        the assertions are phrased over the aggregate outcome rather than a
        specific filename.
        """
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        first = root / sample_clip.name
        first.write_bytes(sample_clip.read_bytes())
        second = _write_distinct_copy(sample_clip, root / f"second_{sample_clip.name}", seed=2)
        resolved = {str(first.resolve()), str(second.resolve())}

        def _fails_once(frame_path):
            if not _fails_once.tripped:
                _fails_once.tripped = True
                raise RuntimeError("Vision recognition failed")
            return "Fine"

        _fails_once.tripped = False
        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _fails_once)

        result = indexer_extra.run_ocr(str(root))

        done_files = {p for p in resolved if sidecar.is_ocr_done(p)}
        assert len(done_files) == 1, "exactly one of the two files should complete"
        assert result["failed"] == 1
        assert result["total"] == 2
        assert result["done"] == 2
        assert sidecar.search_segments("Fine", source="ocr")


# ---------------------------------------------------------------------------
# Transcript pass (run_speech)
# ---------------------------------------------------------------------------
#
# Whisper is always monkeypatched here via a fake Model class: these tests
# exercise centisecond-to-second conversion, sidecar wiring, model-reuse,
# and error isolation, never real pywhispercpp/whisper.cpp inference. Real
# transcription quality on real footage is smoke-tested separately by the
# controller, per the task brief.


def _segment(t0: float, t1: float, text: str):
    """Build a fake pywhispercpp Segment: only .t0/.t1 (centiseconds) and
    .text are read by run_speech, so a tiny namedtuple-like stand-in is
    enough without depending on the real Segment class's constructor."""
    from types import SimpleNamespace

    return SimpleNamespace(t0=t0, t1=t1, text=text, probability=1.0)


class _FakeWhisperModel:
    """Stands in for pywhispercpp.model.Model. Records every construction
    (model name) and transcribe() call so tests can assert the model is
    built at most once per run and reused across every clip in the batch.

    *segments_by_call* maps a 0-based transcribe() call index to the list of
    fake segments that call should return; any call index beyond the mapping
    returns []. *instances* (a module-level list) records one entry per
    constructed model so a test can assert construction count and the model
    name passed in.
    """

    instances: list = []

    def __init__(self, model_name: str, *args, **kwargs):
        self.model_name = model_name
        self.transcribe_calls: list = []
        _FakeWhisperModel.instances.append(self)

    def transcribe(self, wav_path, *args, **kwargs):
        self.transcribe_calls.append(wav_path)
        call_index = len(self.transcribe_calls) - 1
        mapping = getattr(self, "segments_by_call", {})
        return mapping.get(call_index, [])


@pytest.fixture(autouse=True)
def _reset_fake_whisper_instances():
    """Ensure _FakeWhisperModel.instances starts empty for every test in
    this module, since it is a class-level list shared across instances."""
    _FakeWhisperModel.instances = []
    yield
    _FakeWhisperModel.instances = []


def _install_fake_whisper(monkeypatch, indexer_extra, segments_by_call: dict | None = None):
    """Monkeypatch indexer_extra.Model with _FakeWhisperModel, pre-seeded to
    return *segments_by_call* from its first (and typically only, in a
    single-clip test) transcribe() call. Returns the fake class so a test
    can inspect .instances after run_speech returns."""

    def _factory(model_name, *args, **kwargs):
        fake = _FakeWhisperModel(model_name, *args, **kwargs)
        fake.segments_by_call = segments_by_call or {}
        return fake

    monkeypatch.setattr(indexer_extra, "Model", _factory)
    return _FakeWhisperModel


class TestIsNonSpeechMarker:
    """_is_non_speech_marker flags Whisper's non-lexical sound annotations
    (e.g. [Music], (car engine starts)) so run_speech can skip storing them
    as searchable transcript segments, without ever flagging real speech
    that merely contains a bracket or parenthesis mid-sentence."""

    @pytest.mark.parametrize(
        "text",
        [
            "[Music]",
            "[BLANK_AUDIO]",
            "[inaudible]",
            "(car engine starts)",
            "*laughs*",
            "   ",
            "",
        ],
    )
    def test_flags_non_speech_markers(self, text):
        from webui import indexer_extra

        assert indexer_extra._is_non_speech_marker(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "Wait, let's pull the car tray.",
            "hello there",
            "see [the] sign",
        ],
    )
    def test_does_not_flag_real_speech(self, text):
        from webui import indexer_extra

        assert indexer_extra._is_non_speech_marker(text) is False


class TestRunSpeech:
    def test_run_speech_skips_non_speech_marker_segments(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A canned transcript mixing a real sentence with a [Music] marker
        must only store the real sentence; the marker segment is dropped
        while the file is still marked speech_done, the same "not real
        speech" outcome as an empty-text segment."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        _install_fake_whisper(
            monkeypatch, indexer_extra,
            {0: [
                _segment(0, 100, "Wait, let's pull the car tray."),
                _segment(100, 200, "[Music]"),
            ]},
        )

        result = indexer_extra.run_speech(str(root))

        assert sidecar.counts()["speech"] == 1
        segments = sidecar.search_segments("car tray", source="speech")
        assert len(segments) == 1
        assert segments[0]["text"] == "Wait, let's pull the car tray."
        assert sidecar.search_segments("Music", source="speech") == []
        assert sidecar.is_speech_done(resolved) is True
        assert result["failed"] == 0

    def test_run_speech_stores_segments_with_seconds_converted_from_centiseconds(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        # t0=256 centiseconds -> 2.56s, t1=512 centiseconds -> 5.12s.
        _install_fake_whisper(
            monkeypatch, indexer_extra,
            {0: [_segment(256, 512, "hello there")]},
        )

        result = indexer_extra.run_speech(str(root))

        segments = sidecar.search_segments("hello", source="speech")
        assert len(segments) == 1
        assert segments[0]["file"] == resolved
        assert segments[0]["text"] == "hello there"
        assert segments[0]["start"] == pytest.approx(2.56)
        assert segments[0]["end"] == pytest.approx(5.12)
        assert sidecar.is_speech_done(resolved) is True
        assert result["done"] == 1
        assert result["total"] == 1
        assert result["failed"] == 0

    def test_run_speech_stores_multiple_segments_from_one_clip(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        _install_fake_whisper(
            monkeypatch, indexer_extra,
            {0: [
                _segment(0, 100, "first line"),
                _segment(100, 250, "second line"),
            ]},
        )

        indexer_extra.run_speech(str(root))

        assert sidecar.counts()["speech"] == 2
        first = sidecar.search_segments("first", source="speech")[0]
        assert first["start"] == pytest.approx(0.0)
        assert first["end"] == pytest.approx(1.0)
        second = sidecar.search_segments("second", source="speech")[0]
        assert second["start"] == pytest.approx(1.0)
        assert second["end"] == pytest.approx(2.5)

    def test_run_speech_skips_empty_text_segments(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        _install_fake_whisper(
            monkeypatch, indexer_extra,
            {0: [
                _segment(0, 100, "   "),
                _segment(100, 200, ""),
                _segment(200, 300, "real text"),
            ]},
        )

        indexer_extra.run_speech(str(root))

        assert sidecar.counts()["speech"] == 1
        segments = sidecar.search_segments("real", source="speech")
        assert len(segments) == 1
        assert sidecar.is_speech_done(resolved) is True

    def test_run_speech_strips_segment_text(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        _install_fake_whisper(
            monkeypatch, indexer_extra,
            {0: [_segment(0, 100, "  padded text  ")]},
        )

        indexer_extra.run_speech(str(root))

        segments = sidecar.search_segments("padded", source="speech")
        assert segments[0]["text"] == "padded text"

    def test_run_speech_no_speech_stores_nothing_but_marks_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        _install_fake_whisper(monkeypatch, indexer_extra, {0: []})

        result = indexer_extra.run_speech(str(root))

        assert sidecar.counts()["speech"] == 0
        assert sidecar.is_speech_done(resolved) is True
        assert result["failed"] == 0

    def test_run_speech_reads_model_name_from_env(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        monkeypatch.setenv("BROLL_WHISPER_MODEL", "small")
        fake_cls = _install_fake_whisper(monkeypatch, indexer_extra, {0: []})

        indexer_extra.run_speech(str(root))

        assert len(fake_cls.instances) == 1
        assert fake_cls.instances[0].model_name == "small"

    def test_run_speech_defaults_model_name_to_base(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        monkeypatch.delenv("BROLL_WHISPER_MODEL", raising=False)
        fake_cls = _install_fake_whisper(monkeypatch, indexer_extra, {0: []})

        indexer_extra.run_speech(str(root))

        assert fake_cls.instances[0].model_name == "base"

    def test_run_speech_loads_model_once_and_reuses_across_multiple_files(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        first = root / sample_clip.name
        first.write_bytes(sample_clip.read_bytes())
        _write_distinct_copy(sample_clip, root / f"second_{sample_clip.name}", seed=2)

        fake_cls = _install_fake_whisper(monkeypatch, indexer_extra, {0: [], 1: []})

        result = indexer_extra.run_speech(str(root))

        assert len(fake_cls.instances) == 1, "Model must be constructed at most once per run"
        assert result["total"] == 2
        assert result["done"] == 2

    def test_run_speech_reports_progress_via_callback(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        _install_fake_whisper(monkeypatch, indexer_extra, {0: []})

        events = []
        indexer_extra.run_speech(str(root), progress_cb=lambda **kw: events.append(kw))

        assert events, "progress_cb should be called at least once"
        for event in events:
            assert set(event.keys()) == {"stage", "done", "total"}
            assert event["stage"] == "speech"
        assert events[-1]["done"] == 1
        assert events[-1]["total"] == 1

    def test_run_speech_does_not_import_qwen_embedder(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())

        _install_fake_whisper(monkeypatch, indexer_extra, {0: []})

        def _boom(*args, **kwargs):
            raise AssertionError("run_speech must not construct LocalEmbedder")

        monkeypatch.setattr("sentrysearch.local_embedder.LocalEmbedder", _boom)

        indexer_extra.run_speech(str(root))  # must succeed without touching the embedder


class TestRunSpeechNoAudio:
    def test_no_audio_stream_stores_nothing_but_marks_done(
        self, isolated_data_dir, tmp_path, monkeypatch
    ):
        """A clip with no audio stream (e.g. silent screen recording) must
        not fail the batch: ffmpeg's audio extraction produces no usable
        WAV, so run_speech treats it the same as a clip with no intelligible
        speech, storing nothing but still marking it done so it is not
        retried every run."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        ffmpeg = _ffmpeg_exe()
        if not ffmpeg:
            pytest.skip("ffmpeg not available")

        # Generate a genuinely video-only clip (no -f lavfi audio input), so
        # ffmpeg's -vn audio extraction produces an empty/unusable WAV.
        silent = root / "silent.mp4"
        subprocess.run(
            [
                ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=1",
                "-frames:v", "25", str(silent),
            ],
            capture_output=True,
            check=True,
        )
        # Past the sidecar's size floor, or the pass would skip it before
        # ever reaching the audio-extraction step under test.
        _pad_mp4(silent)
        resolved = str(silent.resolve())

        # transcribe must never be reached for a clip with no audio: if
        # run_speech's ffmpeg extraction step is broken and it accidentally
        # feeds a bogus/empty path to Whisper anyway, this fake would return
        # segments and the "stores nothing" assertion below would catch it.
        _install_fake_whisper(monkeypatch, indexer_extra, {})

        result = indexer_extra.run_speech(str(root))

        assert sidecar.counts()["speech"] == 0
        assert sidecar.is_speech_done(resolved) is True
        assert result["failed"] == 0
        assert result["done"] == 1
        assert result["total"] == 1


class TestRunSpeechIncremental:
    def test_run_speech_skips_files_already_marked_speech_done(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        fake_cls = _install_fake_whisper(
            monkeypatch, indexer_extra, {0: [_segment(0, 100, "first pass")]}
        )

        indexer_extra.run_speech(str(root))
        assert len(fake_cls.instances) == 1
        first_pass_transcribe_calls = len(fake_cls.instances[0].transcribe_calls)
        assert first_pass_transcribe_calls == 1

        indexer_extra.run_speech(str(root))
        # A second run must not construct a new model or call transcribe
        # again for a file already marked speech_done.
        assert len(fake_cls.instances) == 1
        assert len(fake_cls.instances[0].transcribe_calls) == first_pass_transcribe_calls
        assert sidecar.counts()["speech"] == 1  # not duplicated either

    def test_run_speech_skips_file_already_marked_done_by_someone_else(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A file already flagged speech_done (e.g. from a prior process) is
        skipped even though this is the first call to run_speech in-process."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        sidecar.upsert_file(resolved, duration=1.0)
        sidecar.mark_speech_done(resolved)

        fake_cls = _install_fake_whisper(
            monkeypatch, indexer_extra, {0: [_segment(0, 100, "should not run")]}
        )

        indexer_extra.run_speech(str(root))

        assert fake_cls.instances == []
        assert sidecar.counts()["speech"] == 0

    def test_empty_run_does_not_construct_the_model(
        self, isolated_data_dir, tmp_path, monkeypatch
    ):
        """run_speech on a root with no new files must not construct the
        Whisper model at all, since loading it would be wasted work (and,
        for a real Model, real disk/memory cost) for an empty batch."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        fake_cls = _install_fake_whisper(monkeypatch, indexer_extra, {})

        result = indexer_extra.run_speech(str(root))

        assert fake_cls.instances == []
        assert result["done"] == 0
        assert result["total"] == 0


class TestRunSpeechErrorIsolation:
    def test_transcription_error_on_one_file_does_not_abort_the_batch(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A file whose transcription raises (e.g. a whisper.cpp hiccup, or
        a corrupt audio extract) must be isolated the same way the OCR
        pass's recognition-error isolation works: the failing file is
        skipped (not marked speech_done, so a later run can retry it), the
        other file in the batch still completes normally, and the batch as
        a whole does not raise."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        first = root / sample_clip.name
        first.write_bytes(sample_clip.read_bytes())
        second = _write_distinct_copy(sample_clip, root / f"second_{sample_clip.name}", seed=2)
        resolved = {str(first.resolve()), str(second.resolve())}

        class _FailsOnceModel(_FakeWhisperModel):
            tripped = False

            def transcribe(self, wav_path, *args, **kwargs):
                if not _FailsOnceModel.tripped:
                    _FailsOnceModel.tripped = True
                    raise RuntimeError("whisper.cpp transcription failed")
                return [_segment(0, 100, "fine")]

        def _factory(model_name, *args, **kwargs):
            return _FailsOnceModel(model_name, *args, **kwargs)

        monkeypatch.setattr(indexer_extra, "Model", _factory)

        result = indexer_extra.run_speech(str(root))

        done_files = {p for p in resolved if sidecar.is_speech_done(p)}
        assert len(done_files) == 1, "exactly one of the two files should complete"
        assert result["failed"] == 1
        assert result["total"] == 2
        assert result["done"] == 2
        assert sidecar.search_segments("fine", source="speech")

    def test_invalid_video_file_is_treated_as_no_audio_not_a_failure(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A non-video file with a video extension makes ffmpeg's audio
        extraction fail to produce a WAV, the same outward result as a
        genuinely video-only clip with no audio track. Per spec, both
        collapse into the same "no usable audio" continue path (store no
        segments, still mark_speech_done): ffmpeg cannot distinguish
        "corrupt file" from "no audio stream" from its exit code alone, so
        this must not be counted as a batch failure, unlike run_ocr's
        analogous test (there, invalid input fails an earlier ffprobe
        duration lookup that run_speech never performs)."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()

        valid = root / sample_clip.name
        valid.write_bytes(sample_clip.read_bytes())
        resolved_valid = str(valid.resolve())

        broken = _write_garbage(root / "broken.mp4")
        resolved_broken = str(broken.resolve())

        _install_fake_whisper(
            monkeypatch, indexer_extra, {0: [_segment(0, 100, "still works")]}
        )

        result = indexer_extra.run_speech(str(root))

        assert sidecar.is_speech_done(resolved_valid) is True
        segments = sidecar.search_segments("still", source="speech")
        assert len(segments) == 1

        assert sidecar.is_speech_done(resolved_broken) is True
        assert sidecar.search_segments("still", source="speech") == segments  # not duplicated

        assert result["failed"] == 0
        assert result["total"] == 2
        assert result["done"] == 2


# ---------------------------------------------------------------------------
# CLI orchestration (main / __main__)
# ---------------------------------------------------------------------------
#
# `python -m webui.indexer_extra <root>` must run every pass this module
# owns (metadata, then OCR, then transcripts, then faces), in that order,
# so a command-line index is complete without a caller having to invoke
# each pass separately. Vectors are a separate stage (sentrysearch index, driven
# by brolly.sh), not part of this module. Each pass here is monkeypatched
# directly, since this section tests orchestration (order, argument
# plumbing, output), never real ffmpeg/Whisper/Vision behavior, which the
# pass-specific test classes above already cover.


class TestMain:
    def test_main_runs_metadata_then_ocr_then_speech_then_faces_in_order(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        calls: list[str] = []

        def _fake_run(root, progress_cb=None):
            calls.append("metadata")
            return {"done": 1, "total": 1, "failed": 0}

        def _fake_run_ocr(root, progress_cb=None):
            calls.append("ocr")
            return {"done": 2, "total": 2, "failed": 0}

        def _fake_run_speech(root, progress_cb=None):
            calls.append("speech")
            return {"done": 3, "total": 3, "failed": 0}

        def _fake_run_faces(root, progress_cb=None):
            calls.append("faces")
            return {"done": 4, "total": 4, "failed": 0}

        monkeypatch.setattr(indexer_extra, "run", _fake_run)
        monkeypatch.setattr(indexer_extra, "run_ocr", _fake_run_ocr)
        monkeypatch.setattr(indexer_extra, "run_speech", _fake_run_speech)
        monkeypatch.setattr(indexer_extra, "run_faces", _fake_run_faces)

        indexer_extra.main(["/some/footage/root"])

        assert calls == ["metadata", "ocr", "speech", "faces"]

    def test_main_passes_the_given_root_to_every_pass(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        roots_seen: list[str] = []

        def _record(root, progress_cb=None):
            roots_seen.append(root)
            return {"done": 0, "total": 0, "failed": 0}

        monkeypatch.setattr(indexer_extra, "run", _record)
        monkeypatch.setattr(indexer_extra, "run_ocr", _record)
        monkeypatch.setattr(indexer_extra, "run_speech", _record)
        monkeypatch.setattr(indexer_extra, "run_faces", _record)

        indexer_extra.main(["/my/footage"])

        assert roots_seen == ["/my/footage"] * 4

    def test_main_wires_a_progress_callback_into_every_pass(
        self, isolated_data_dir, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        stages_reported: list[str] = []

        def _fake_pass(root, progress_cb=None):
            assert progress_cb is not None
            progress_cb(stage="whatever", done=1, total=1)
            return {"done": 1, "total": 1, "failed": 0}

        def _capture(**kw):
            stages_reported.append(kw["stage"])

        monkeypatch.setattr(indexer_extra, "run", _fake_pass)
        monkeypatch.setattr(indexer_extra, "run_ocr", _fake_pass)
        monkeypatch.setattr(indexer_extra, "run_speech", _fake_pass)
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
            indexer_extra, "run_ocr", lambda root, progress_cb=None: {"done": 4, "total": 4, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_speech", lambda root, progress_cb=None: {"done": 3, "total": 3, "failed": 2}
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
        ocr_lines = [ln for ln in lines if "ocr" in ln and "done" in ln]
        speech_lines = [ln for ln in lines if "speech" in ln and "done" in ln]
        faces_lines = [ln for ln in lines if "faces" in ln and "done" in ln]

        assert len(metadata_lines) == 1
        assert "5" in metadata_lines[0] and "1" in metadata_lines[0]
        assert len(ocr_lines) == 1
        assert "4" in ocr_lines[0]
        assert len(speech_lines) == 1
        assert "3" in speech_lines[0] and "2" in speech_lines[0]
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
            indexer_extra, "run_ocr", lambda root, progress_cb=None: {"done": 2, "total": 2, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_speech", lambda root, progress_cb=None: {"done": 2, "total": 2, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_faces", lambda root, progress_cb=None: {"done": 2, "total": 2, "failed": 0}
        )

        indexer_extra.main(["/some/root"])

        out = capsys.readouterr().out
        assert "metadata" in out
        assert "ocr" in out
        assert "speech" in out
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
            indexer_extra, "run_ocr", lambda root, progress_cb=None: {"done": 0, "total": 0, "failed": 0}
        )
        monkeypatch.setattr(
            indexer_extra, "run_speech", lambda root, progress_cb=None: {"done": 0, "total": 0, "failed": 0}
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
        _write_distinct_copy(sample_clip, root / "b.mp4", seed=2)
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
        first.write_bytes(sample_clip.read_bytes())
        second = _write_distinct_copy(sample_clip, root / "b.mp4", seed=2)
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
        """Run the pass twice in-process (the run_ocr/run_speech siblings'
        two-run idiom): the second run must skip the already-done file, make
        no detection calls, and store no duplicate rows."""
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

        def _record_extract(path, out_path, timestamp, width=indexer_extra._OCR_FRAME_WIDTH):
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

        # Simulate a pre-fingerprint row: metadata and folder recorded,
        # fingerprint NULL. Registration now fingerprints on the spot, so the
        # legacy state is reproduced by nulling the column afterwards. The
        # sentinel phash is a value probe_metadata would never produce, so
        # its survival proves the backfill did not re-probe the clip.
        sidecar.upsert_file(resolved, duration=5.0, phash="SENTINEL_PHASH", root=root)
        con = sidecar.connect()
        try:
            con.execute("UPDATE assets SET fingerprint = NULL")
            con.commit()
        finally:
            con.close()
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
        broken = _write_garbage(root / "broken.mp4")

        result = indexer_extra.run(str(root))

        assert sidecar.has_file(str(broken.resolve())) is False
        assert sidecar.get_fingerprint(str(broken.resolve())) is None
        assert result["failed"] == 1


# ---------------------------------------------------------------------------
# Asset model: registration order, copies, and the eligibility skips
# ---------------------------------------------------------------------------
#
# The sidecar keys metadata and done flags by asset (one set of bytes), not
# by path. These tests pin the indexer's side of that contract: an asset the
# vector indexer registered first is probed here, a byte-identical copy is
# attached and never re-probed, and files the sidecar must never register (a
# symlink escaping the root, a file under the size floor) are skipped
# silently by every pass.


def _escaping_root(tmp_path: Path, sample_clip: Path) -> Path:
    """Build a footage root whose only video is a symlink to *sample_clip*,
    which lives outside it (the fixture writes to tmp_path, the root is
    tmp_path/footage), so the link resolves outside the root."""
    root = tmp_path / "footage"
    root.mkdir()
    (root / "link.mp4").symlink_to(sample_clip)
    return root


def _spy_probe(monkeypatch, indexer_extra) -> list:
    """Wrap probe_metadata so a test can count how many clips were fully
    probed (ffprobe plus the phash frame extraction)."""
    calls: list = []
    real = indexer_extra.probe_metadata

    def _spy(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(indexer_extra, "probe_metadata", _spy)
    return calls


class TestRunAssetModel:
    def test_run_probes_a_cli_first_seen_asset(self, isolated_data_dir, sample_clip, tmp_path):
        """The vector indexer (sentrysearch index --identity sidecar) registers
        a clip through ensure_asset with a folder label but no metadata. The
        metadata pass must treat that asset as unprobed, fill in duration and
        the rest, and keep the same asset id (its Chroma chunks hash it) and
        fingerprint."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        sub = root / "day1"
        sub.mkdir(parents=True)
        dest = sub / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())

        asset_id = sidecar.ensure_asset(resolved, root=root)
        before = sidecar.get_file(resolved)
        assert before["duration"] is None
        assert before["folder"] == "day1"
        assert before["fingerprint"] is not None

        result = indexer_extra.run(str(root))

        after = sidecar.get_file(resolved)
        assert after["asset_id"] == asset_id
        assert after["duration"] > 0
        assert after["width"] > 0
        assert after["phash"]
        assert after["folder"] == "day1"
        assert after["fingerprint"] == before["fingerprint"]
        assert result == {"done": 1, "total": 1, "failed": 0}
        assert sidecar.counts()["files"] == 1

    def test_run_probes_a_bare_row_with_no_folder(self, isolated_data_dir, sample_clip, tmp_path):
        """A bare row (registered with no root, so no folder label, and no
        metadata) is probed and labelled, whichever pass created it."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        dest = root / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())
        sidecar.upsert_file(resolved)
        assert sidecar.get_file(resolved)["folder"] is None

        indexer_extra.run(str(root))

        row = sidecar.get_file(resolved)
        assert row["duration"] > 0
        assert row["folder"] == "."

    def test_run_does_not_reprobe_a_byte_identical_copy(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """Two byte-identical files in one walk are one asset with two
        locations: the second registration attaches to the first's asset and
        inherits its metadata, so only ONE full probe happens, yet both paths
        read back as fully indexed."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        a = root / "a.mp4"
        b = root / "b.mp4"
        a.write_bytes(sample_clip.read_bytes())
        b.write_bytes(sample_clip.read_bytes())
        calls = _spy_probe(monkeypatch, indexer_extra)

        result = indexer_extra.run(str(root))

        assert calls == [str(a)]
        row_a = sidecar.get_file(str(a.resolve()))
        row_b = sidecar.get_file(str(b.resolve()))
        assert row_a["asset_id"] == row_b["asset_id"]
        assert row_b["duration"] > 0
        assert row_b["folder"] == "."
        assert sidecar.counts()["files"] == 1
        assert result == {"done": 2, "total": 2, "failed": 0}

    def test_run_does_not_reprobe_a_copy_added_after_indexing(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A copy of an already-indexed clip that appears later costs one
        fingerprint read on the next run, never a probe."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        a = root / "a.mp4"
        a.write_bytes(sample_clip.read_bytes())
        indexer_extra.run(str(root))

        b = root / "copies" / "b.mp4"
        b.parent.mkdir()
        b.write_bytes(sample_clip.read_bytes())
        calls = _spy_probe(monkeypatch, indexer_extra)

        indexer_extra.run(str(root))

        assert calls == []
        row_b = sidecar.get_file(str(b.resolve()))
        assert row_b["asset_id"] == sidecar.get_file(str(a.resolve()))["asset_id"]
        assert row_b["duration"] > 0
        assert row_b["folder"] == "copies"

    def test_run_skips_a_file_under_the_size_floor_silently(
        self, isolated_data_dir, tmp_path
    ):
        """A valid clip that is nonetheless smaller than the sidecar's floor
        is never probed, registered or counted as failed; it only ticks
        progress. (A 0-byte export or a copy in flight looks the same.)"""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        tiny = _generate_clip(root / "tiny.mp4", seconds=1, frames=25, pad=False)
        assert tiny.stat().st_size < sidecar.MIN_FINGERPRINT_SIZE

        events = []
        result = indexer_extra.run(str(root), progress_cb=lambda **kw: events.append(kw))

        assert sidecar.has_file(str(tiny.resolve())) is False
        assert sidecar.counts()["files"] == 0
        assert result == {"done": 1, "total": 1, "failed": 0}
        assert [e["done"] for e in events] == [1]

    def test_run_skips_a_symlink_escaping_the_root(self, isolated_data_dir, sample_clip, tmp_path):
        """A file symlink whose target lies outside the footage root is
        walked (it is a video file by name) but never indexed: no row under
        either its link path or its resolved target, and no failure."""
        sidecar, indexer_extra = isolated_data_dir
        root = _escaping_root(tmp_path, sample_clip)

        result = indexer_extra.run(str(root))

        assert result == {"done": 1, "total": 1, "failed": 0}
        assert sidecar.has_file(str(root / "link.mp4")) is False
        assert sidecar.has_file(str(sample_clip.resolve())) is False
        assert sidecar.counts()["files"] == 0

    def test_run_skips_a_symlinked_directory_escaping_the_root(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        sidecar, indexer_extra = isolated_data_dir
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "clip.mp4").write_bytes(sample_clip.read_bytes())
        root = tmp_path / "footage"
        root.mkdir()
        (root / "linked").symlink_to(outside, target_is_directory=True)

        indexer_extra.run(str(root))

        assert sidecar.counts()["files"] == 0
        assert sidecar.list_paths() == []

    def test_run_still_indexes_a_symlink_that_stays_inside_the_root(
        self, isolated_data_dir, sample_clip, tmp_path
    ):
        """The escape rule is about where the bytes resolve, not about
        symlinks as such: a link to a clip inside the root is a second
        location of that clip's asset."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        real = root / "real.mp4"
        real.write_bytes(sample_clip.read_bytes())
        (root / "alias.mp4").symlink_to(real)

        result = indexer_extra.run(str(root))

        assert result == {"done": 2, "total": 2, "failed": 0}
        assert sidecar.has_file(str(real.resolve())) is True
        assert sidecar.counts()["files"] == 1


class TestExtraPassesAssetModel:
    def test_run_ocr_skips_escaping_symlink_and_tiny_file(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = _escaping_root(tmp_path, sample_clip)
        _generate_clip(root / "tiny.mp4", seconds=1, frames=25, pad=False)
        calls: list = []
        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Nope"}, calls)
        )

        result = indexer_extra.run_ocr(str(root))

        assert calls == []
        assert result == {"done": 2, "total": 2, "failed": 0}
        assert sidecar.list_paths() == []

    def test_run_speech_skips_escaping_symlink_and_tiny_file(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = _escaping_root(tmp_path, sample_clip)
        _generate_clip(root / "tiny.mp4", seconds=1, frames=25, pad=False)
        fake_cls = _install_fake_whisper(monkeypatch, indexer_extra, {0: [_segment(0, 100, "no")]})

        result = indexer_extra.run_speech(str(root))

        assert fake_cls.instances == []
        assert result == {"done": 2, "total": 2, "failed": 0}
        assert sidecar.list_paths() == []

    def test_run_faces_skips_escaping_symlink_and_tiny_file(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        sidecar, indexer_extra = isolated_data_dir
        root = _escaping_root(tmp_path, sample_clip)
        _generate_clip(root / "tiny.mp4", seconds=1, frames=25, pad=False)
        loads: list = []
        _install_fake_faces(monkeypatch, indexer_extra, loads=loads)

        result = indexer_extra.run_faces(str(root))

        assert loads == []
        assert result == {"done": 2, "total": 2, "failed": 0}
        assert sidecar.list_paths() == []

    def test_run_ocr_registers_the_clip_before_storing_text(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """add_segment refuses an unregistered path, so a clip the metadata
        pass has not seen must get its asset (with the root's folder label)
        before recognition, and its text must land on that asset."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        sub = root / "day2"
        sub.mkdir(parents=True)
        dest = sub / sample_clip.name
        dest.write_bytes(sample_clip.read_bytes())
        resolved = str(dest.resolve())
        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Aisle 4"}))

        result = indexer_extra.run_ocr(str(root))

        assert result["failed"] == 0
        row = sidecar.get_file(resolved)
        assert row["folder"] == "day2"
        assert row["duration"] is None  # metadata is run()'s job, untouched here
        assert row["fingerprint"] is not None
        assert sidecar.search_segments("Aisle", source="ocr")[0]["asset_id"] == row["asset_id"]

    def test_run_ocr_does_not_reocr_a_copy_of_a_done_asset(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A byte-identical copy attaches to an asset the OCR pass already
        finished: the done flag is the asset's, so the copy is not recognised
        again and its text is not stored twice."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        (root / "a.mp4").write_bytes(sample_clip.read_bytes())
        calls: list = []
        monkeypatch.setattr(
            indexer_extra, "_recognize_frame_text", _stub_recognize({0: "Booth 12"}, calls)
        )
        indexer_extra.run_ocr(str(root))
        first_calls = len(calls)

        b = root / "b.mp4"
        b.write_bytes(sample_clip.read_bytes())
        result = indexer_extra.run_ocr(str(root))

        assert len(calls) == first_calls
        assert sidecar.is_ocr_done(str(b.resolve())) is True
        assert sidecar.counts()["ocr"] == 1
        assert result == {"done": 2, "total": 2, "failed": 0}

    def test_bare_registration_never_nulls_a_known_assets_metadata(
        self, isolated_data_dir, sample_clip, tmp_path, monkeypatch
    ):
        """A copy of an indexed clip reaching run_ocr before run() attaches to
        the known asset; registering it must not wipe that asset's metadata
        (which an upsert_file with no metadata would)."""
        sidecar, indexer_extra = isolated_data_dir
        root = tmp_path / "footage"
        root.mkdir()
        a = root / "a.mp4"
        a.write_bytes(sample_clip.read_bytes())
        indexer_extra.run(str(root))
        duration = sidecar.get_file(str(a.resolve()))["duration"]
        assert duration > 0

        (root / "b.mp4").write_bytes(sample_clip.read_bytes())
        monkeypatch.setattr(indexer_extra, "_recognize_frame_text", _stub_recognize({}))
        indexer_extra.run_ocr(str(root))

        assert sidecar.get_file(str(a.resolve()))["duration"] == duration
        assert sidecar.get_file(str((root / "b.mp4").resolve()))["duration"] == duration
