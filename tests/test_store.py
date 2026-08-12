"""Tests for sentrysearch.store."""

import math

import pytest

from sentrysearch.store import _finite_embedding, _make_chunk_id


class TestMakeChunkId:
    def test_deterministic(self):
        id1 = _make_chunk_id("video.mp4", 30.0)
        id2 = _make_chunk_id("video.mp4", 30.0)
        assert id1 == id2

    def test_different_inputs_different_ids(self):
        id1 = _make_chunk_id("video.mp4", 30.0)
        id2 = _make_chunk_id("video.mp4", 60.0)
        id3 = _make_chunk_id("other.mp4", 30.0)
        assert id1 != id2
        assert id1 != id3

    def test_returns_hex_string(self):
        cid = _make_chunk_id("test.mp4", 0.0)
        assert len(cid) == 16
        int(cid, 16)  # should not raise


class TestFiniteEmbedding:
    def test_accepts_finite(self):
        assert _finite_embedding([0.1, -2.0, 3.5, 0.0])

    def test_rejects_nan(self):
        assert not _finite_embedding([0.1, float("nan"), 0.2])

    def test_rejects_inf(self):
        assert not _finite_embedding([0.1, float("inf"), 0.2])


def _make_embedding(seed: float = 1.0, dim: int = 768) -> list[float]:
    vec = [math.sin(seed + i * 0.1) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


class TestSentryStore:
    def test_empty_store_stats(self, tmp_store):
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 0
        assert stats["unique_source_files"] == 0
        assert stats["source_files"] == []

    def test_empty_store_search(self, tmp_store):
        results = tmp_store.search(_make_embedding(), n_results=5)
        assert results == []

    def test_add_chunk_and_retrieve(self, tmp_store):
        emb = _make_embedding(seed=1.0)
        tmp_store.add_chunk(
            chunk_id="chunk001",
            embedding=emb,
            metadata={
                "source_file": "/path/to/video.mp4",
                "start_time": 0.0,
                "end_time": 30.0,
            },
        )
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 1
        assert stats["unique_source_files"] == 1
        assert "/path/to/video.mp4" in stats["source_files"]

    def test_search_returns_sorted_results(self, tmp_store):
        emb_a = _make_embedding(seed=1.0)
        emb_b = _make_embedding(seed=100.0)
        tmp_store.add_chunk("a", emb_a, {
            "source_file": "vid.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("b", emb_b, {
            "source_file": "vid.mp4", "start_time": 30.0, "end_time": 60.0,
        })
        results = tmp_store.search(emb_a, n_results=2)
        assert len(results) == 2
        assert results[0]["start_time"] == 0.0
        assert results[0]["score"] > results[1]["score"]

    def test_add_chunks_batch(self, tmp_store):
        chunks = [
            {
                "source_file": "batch.mp4",
                "start_time": float(i * 30),
                "end_time": float((i + 1) * 30),
                "embedding": _make_embedding(seed=float(i)),
            }
            for i in range(5)
        ]
        tmp_store.add_chunks(chunks)
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 5
        assert stats["unique_source_files"] == 1

    def test_upsert_overwrites(self, tmp_store):
        emb1 = _make_embedding(seed=1.0)
        emb2 = _make_embedding(seed=2.0)
        meta = {"source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0}
        tmp_store.add_chunk("same_id", emb1, meta)
        tmp_store.add_chunk("same_id", emb2, meta)
        assert tmp_store.get_stats()["total_chunks"] == 1

    def test_add_chunk_skips_non_finite_embedding(self, tmp_store):
        # A NaN embedding must never be stored: ChromaDB's HNSW index build
        # spins forever on a non-finite vector and wedges the whole collection
        # (count()/query() hang), which is exactly what took the web UI down.
        bad = _make_embedding(seed=1.0)
        bad[0] = float("nan")
        tmp_store.add_chunk("bad", bad, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert tmp_store.get_stats()["total_chunks"] == 0

    def test_add_chunks_keeps_only_finite(self, tmp_store):
        good = _make_embedding(seed=1.0)
        nan = _make_embedding(seed=2.0); nan[5] = float("nan")
        inf = _make_embedding(seed=3.0); inf[7] = float("inf")
        tmp_store.add_chunks([
            {"source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0, "embedding": good},
            {"source_file": "v.mp4", "start_time": 30.0, "end_time": 60.0, "embedding": nan},
            {"source_file": "v.mp4", "start_time": 60.0, "end_time": 90.0, "embedding": inf},
        ])
        assert tmp_store.get_stats()["total_chunks"] == 1

    def test_has_chunk(self, tmp_store):
        cid = tmp_store.make_chunk_id("v.mp4", 30.0)
        assert not tmp_store.has_chunk(cid)
        tmp_store.add_chunk(cid, _make_embedding(), {
            "source_file": "v.mp4", "start_time": 30.0, "end_time": 60.0,
        })
        assert tmp_store.has_chunk(cid)
        assert not tmp_store.has_chunk("nonexistent_id")

    def test_is_indexed(self, tmp_store):
        assert not tmp_store.is_indexed("nonexistent.mp4")
        tmp_store.add_chunk("x", _make_embedding(), {
            "source_file": "found.mp4", "start_time": 0.0, "end_time": 10.0,
        })
        assert tmp_store.is_indexed("found.mp4")
        assert not tmp_store.is_indexed("other.mp4")

    def test_remove_file(self, tmp_store):
        emb = _make_embedding()
        tmp_store.add_chunk("a1", emb, {
            "source_file": "keep.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("b1", emb, {
            "source_file": "drop.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("b2", emb, {
            "source_file": "drop.mp4", "start_time": 30.0, "end_time": 60.0,
        })
        assert tmp_store.get_stats()["total_chunks"] == 3
        removed = tmp_store.remove_file("drop.mp4")
        assert removed == 2
        assert tmp_store.get_stats()["total_chunks"] == 1
        assert tmp_store.is_indexed("keep.mp4")
        assert not tmp_store.is_indexed("drop.mp4")

    def test_remove_file_nonexistent(self, tmp_store):
        removed = tmp_store.remove_file("nope.mp4")
        assert removed == 0

    def test_get_chunk_embedding_returns_matching_vector(self, tmp_store):
        emb = _make_embedding(seed=7.0)
        tmp_store.add_chunk("c1", emb, {
            "source_file": "v.mp4", "start_time": 5.0, "end_time": 8.0,
        })
        result = tmp_store.get_chunk_embedding("v.mp4", 5.0)
        assert result is not None
        assert len(result) == len(emb)
        assert result == pytest.approx(emb)

    def test_get_chunk_embedding_no_match_returns_none(self, tmp_store):
        tmp_store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 5.0, "end_time": 8.0,
        })
        assert tmp_store.get_chunk_embedding("v.mp4", 99.0) is None
        assert tmp_store.get_chunk_embedding("other.mp4", 5.0) is None

    def test_get_chunk_embedding_distinguishes_same_file_different_start(self, tmp_store):
        emb_a = _make_embedding(seed=1.0)
        emb_b = _make_embedding(seed=2.0)
        tmp_store.add_chunk("a", emb_a, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("b", emb_b, {
            "source_file": "v.mp4", "start_time": 30.0, "end_time": 60.0,
        })
        result = tmp_store.get_chunk_embedding("v.mp4", 30.0)
        assert result == pytest.approx(emb_b)

    def test_self_similarity_near_one(self, tmp_store):
        emb = _make_embedding(seed=42.0)
        tmp_store.add_chunk("self", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        results = tmp_store.search(emb, n_results=1)
        assert len(results) == 1
        assert results[0]["score"] > 0.99


class TestRenameFile:
    def test_rename_moves_chunks_to_new_path(self, tmp_store):
        for i in range(3):
            start = float(i * 30)
            tmp_store.add_chunk(
                tmp_store.make_chunk_id("/old/clip.mp4", start),
                _make_embedding(seed=float(i)),
                {
                    "source_file": "/old/clip.mp4",
                    "start_time": start,
                    "end_time": start + 30.0,
                },
            )
        before = tmp_store.get_stats()["total_chunks"]

        moved = tmp_store.rename_file("/old/clip.mp4", "/new/clip.mp4")

        assert moved == 3
        assert not tmp_store.is_indexed("/old/clip.mp4")
        assert tmp_store.is_indexed("/new/clip.mp4")
        # Nothing lost or duplicated: same total, all under the new path.
        assert tmp_store.get_stats()["total_chunks"] == before
        hits = tmp_store.search(_make_embedding(seed=0.0), n_results=10)
        assert hits
        assert all(h["source_file"] == "/new/clip.mp4" for h in hits)

    def test_rename_preserves_embedding_exactly(self, tmp_store):
        emb = _make_embedding(seed=7.0)
        tmp_store.add_chunk("c1", emb, {
            "source_file": "/old/v.mp4", "start_time": 5.0, "end_time": 8.0,
        })
        # Compare against what chroma actually holds (float32), not the float64
        # input, so this asserts the move copied the stored vector verbatim.
        stored_before = tmp_store.get_chunk_embedding("/old/v.mp4", 5.0)

        tmp_store.rename_file("/old/v.mp4", "/new/v.mp4")

        stored_after = tmp_store.get_chunk_embedding("/new/v.mp4", 5.0)
        assert stored_after is not None
        assert stored_after == stored_before
        assert tmp_store.get_chunk_embedding("/old/v.mp4", 5.0) is None

    def test_rename_rederives_chunk_ids(self, tmp_store):
        old_id = tmp_store.make_chunk_id("/old/v.mp4", 30.0)
        tmp_store.add_chunk(old_id, _make_embedding(), {
            "source_file": "/old/v.mp4", "start_time": 30.0, "end_time": 60.0,
        })
        assert tmp_store.has_chunk(old_id)

        tmp_store.rename_file("/old/v.mp4", "/new/v.mp4")

        new_id = tmp_store.make_chunk_id("/new/v.mp4", 30.0)
        assert tmp_store.has_chunk(new_id)
        assert not tmp_store.has_chunk(old_id)

    def test_rename_unindexed_path_returns_zero_and_no_change(self, tmp_store):
        tmp_store.add_chunk("keep", _make_embedding(), {
            "source_file": "/present.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        before = tmp_store.get_stats()

        moved = tmp_store.rename_file("/absent.mp4", "/whatever.mp4")

        assert moved == 0
        assert tmp_store.get_stats() == before
        assert not tmp_store.is_indexed("/whatever.mp4")

    def test_rename_onto_indexed_path_raises_and_leaves_both(self, tmp_store):
        tmp_store.add_chunk("o1", _make_embedding(seed=1.0), {
            "source_file": "/old.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("n1", _make_embedding(seed=2.0), {
            "source_file": "/new.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        old_before = tmp_store.get_chunk_embedding("/old.mp4", 0.0)
        new_before = tmp_store.get_chunk_embedding("/new.mp4", 0.0)

        with pytest.raises(ValueError, match="/new.mp4"):
            tmp_store.rename_file("/old.mp4", "/new.mp4")

        # Guard fires before any write, so both clips are exactly as they were.
        assert tmp_store.get_stats()["total_chunks"] == 2
        assert tmp_store.is_indexed("/old.mp4")
        assert tmp_store.is_indexed("/new.mp4")
        assert tmp_store.get_chunk_embedding("/old.mp4", 0.0) == old_before
        assert tmp_store.get_chunk_embedding("/new.mp4", 0.0) == new_before


# ---------------------------------------------------------------------------
# Backend support
# ---------------------------------------------------------------------------

class TestStoreBackend:
    def test_default_backend_is_gemini(self, tmp_store):
        assert tmp_store.get_backend() == "gemini"

    def test_local_backend_collection_name(self, tmp_path):
        from sentrysearch.store import SentryStore

        store = SentryStore(db_path=tmp_path / "db", backend="local")
        assert store.collection.name == "dashcam_chunks_local"

    def test_local_model_collection_name(self, tmp_path):
        from sentrysearch.store import SentryStore

        store = SentryStore(db_path=tmp_path / "db", backend="local", model="qwen2b")
        assert store.collection.name == "dashcam_chunks_local_qwen2b"

    def test_photo_collection_is_separate_from_video(self, tmp_path):
        from sentrysearch.store import SentryStore

        db = tmp_path / "db"
        video = SentryStore(db_path=db, backend="local", model="qwen2b")
        photo = SentryStore(db_path=db, backend="local", model="qwen2b", media_kind="photo")
        assert video.collection.name == "dashcam_chunks_local_qwen2b"
        assert photo.collection.name == "dashcam_photos_local_qwen2b"
        video.add_chunk("v1", _make_embedding(1.0), {
            "source_file": "/v.mp4", "start_time": 0.0, "end_time": 4.0,
        })
        photo.add_chunk("p1", _make_embedding(2.0), {
            "source_file": "/p.jpg", "start_time": 0.0, "end_time": 0.0,
        })
        v_files = video.get_stats()["source_files"]
        p_files = photo.get_stats()["source_files"]
        assert "/v.mp4" in v_files
        assert "/p.jpg" not in v_files
        assert "/p.jpg" in p_files
        assert "/v.mp4" not in p_files
        # A video-mode query must not surface the photo vector.
        hits = video.search(_make_embedding(2.0), n_results=5)
        assert all(h["source_file"] != "/p.jpg" for h in hits)

    def test_gemini_backend_collection_name(self, tmp_path):
        from sentrysearch.store import SentryStore

        store = SentryStore(db_path=tmp_path / "db", backend="gemini")
        assert store.collection.name == "dashcam_chunks"

    def test_qwen_cloud_backend_collection_name(self, tmp_path):
        from sentrysearch.store import SentryStore

        store = SentryStore(
            db_path=tmp_path / "db",
            backend="qwen-cloud",
            model="qwen3-vl-embedding",
        )
        assert store.collection.name == "dashcam_chunks_qwen_cloud_qwen3-vl-embedding"

    def test_qwen_cloud_collection_slug_sanitizes_special_chars(self, tmp_path):
        from sentrysearch.store import SentryStore

        raw = "org/model:v1@special"
        store = SentryStore(db_path=tmp_path / "db", backend="qwen-cloud", model=raw)
        suffix = store.collection.name.removeprefix("dashcam_chunks_qwen_cloud_")
        assert "/" not in suffix and ":" not in suffix and "@" not in suffix
        assert all(c.isalnum() or c in "._-" for c in suffix)

    def test_backends_use_separate_collections(self, tmp_path):
        from sentrysearch.store import SentryStore

        db = tmp_path / "db"
        gemini_store = SentryStore(db_path=db, backend="gemini")
        local_store = SentryStore(db_path=db, backend="local", model="qwen8b")

        emb = _make_embedding(seed=1.0)
        gemini_store.add_chunk("g1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })

        assert gemini_store.get_stats()["total_chunks"] == 1
        assert local_store.get_stats()["total_chunks"] == 0

    def test_models_use_separate_collections(self, tmp_path):
        from sentrysearch.store import SentryStore

        db = tmp_path / "db"
        store_8b = SentryStore(db_path=db, backend="local", model="qwen8b")
        store_2b = SentryStore(db_path=db, backend="local", model="qwen2b")

        emb = _make_embedding(seed=1.0)
        store_2b.add_chunk("c1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })

        assert store_2b.get_stats()["total_chunks"] == 1
        assert store_8b.get_stats()["total_chunks"] == 0

    def test_get_model(self, tmp_path):
        from sentrysearch.store import SentryStore

        store = SentryStore(db_path=tmp_path / "db", backend="local", model="qwen2b")
        assert store.get_model() == "qwen2b"

    def test_get_model_none_for_gemini(self, tmp_store):
        assert tmp_store.get_model() is None

    def test_check_backend_matching(self, tmp_store):
        tmp_store.check_backend("gemini")  # should not raise

    def test_check_backend_mismatch_raises(self, tmp_store):
        from sentrysearch.store import BackendMismatchError

        with pytest.raises(BackendMismatchError, match="gemini"):
            tmp_store.check_backend("local")


class TestDetectBackend:
    def test_empty_db_returns_none(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_backend

        SentryStore(db_path=tmp_path / "db", backend="gemini")
        assert detect_backend(tmp_path / "db") is None

    def test_detects_gemini(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_backend

        store = SentryStore(db_path=tmp_path / "db", backend="gemini")
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_backend(tmp_path / "db") == "gemini"

    def test_detects_local(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_backend

        store = SentryStore(db_path=tmp_path / "db", backend="local", model="qwen8b")
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_backend(tmp_path / "db") == "local"

    def test_nonexistent_path_returns_none(self, tmp_path):
        from sentrysearch.store import detect_backend

        assert detect_backend(tmp_path / "no_such_dir") is None


class TestDetectIndex:
    def test_empty_db(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        SentryStore(db_path=tmp_path / "db", backend="gemini")
        assert detect_index(tmp_path / "db") == (None, None)

    def test_detects_gemini(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        store = SentryStore(db_path=tmp_path / "db", backend="gemini")
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(tmp_path / "db") == ("gemini", None)

    def test_detects_local_model(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        store = SentryStore(db_path=tmp_path / "db", backend="local", model="qwen2b")
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(tmp_path / "db") == ("local", "qwen2b")

    def test_legacy_local_treated_as_qwen8b(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        # Legacy collection: no model specified
        store = SentryStore(db_path=tmp_path / "db", backend="local")
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(tmp_path / "db") == ("local", "qwen8b")

    def test_nonexistent_path(self, tmp_path):
        from sentrysearch.store import detect_index

        assert detect_index(tmp_path / "no_such_dir") == (None, None)

    def test_gemini_preferred_over_local(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        db = tmp_path / "db"
        emb = _make_embedding()
        gemini = SentryStore(db_path=db, backend="gemini")
        gemini.add_chunk("g1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        local = SentryStore(db_path=db, backend="local", model="qwen2b")
        local.add_chunk("l1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(db) == ("gemini", None)

    def test_gemini_preferred_over_qwen_cloud(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        db = tmp_path / "db"
        emb = _make_embedding()
        gemini = SentryStore(db_path=db, backend="gemini")
        gemini.add_chunk("g1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        qc = SentryStore(
            db_path=db, backend="qwen-cloud", model="qwen3-vl-embedding",
        )
        qc.add_chunk("q1", emb, {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(db) == ("gemini", None)

    def test_detects_qwen_cloud_model(self, tmp_path):
        from sentrysearch.store import SentryStore, detect_index

        store = SentryStore(
            db_path=tmp_path / "db",
            backend="qwen-cloud",
            model="qwen3-vl-embedding",
        )
        store.add_chunk("c1", _make_embedding(), {
            "source_file": "v.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        assert detect_index(tmp_path / "db") == ("qwen-cloud", "qwen3-vl-embedding")


class TestRenameFile:
    """rename_file re-keys a moved/renamed file's chunks without touching the
    embeddings, so a folder rename never costs a re-embed."""

    def test_moves_chunks_and_keeps_embeddings(self, tmp_store):
        emb1, emb2 = _make_embedding(seed=1.0), _make_embedding(seed=2.0)
        old = "/vids/day 4/C0001.MP4"
        new = "/vids/day4 final/C0001.MP4"
        tmp_store.add_chunks([
            {"source_file": old, "start_time": 0.0, "end_time": 30.0, "embedding": emb1},
            {"source_file": old, "start_time": 30.0, "end_time": 60.0, "embedding": emb2},
        ])

        moved = tmp_store.rename_file(old, new)

        assert moved == 2
        assert not tmp_store.is_indexed(old)
        assert tmp_store.is_indexed(new)
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 2
        assert stats["unique_source_files"] == 1
        got = tmp_store.get_chunk_embedding(new, 30.0)
        assert got == pytest.approx(emb2, abs=1e-5)

    def test_new_ids_match_what_the_indexer_would_compute(self, tmp_store):
        """The incremental scene pass gates per chunk on
        has_chunk(make_chunk_id(path, start)); the moved chunks must land on
        exactly those IDs or the pass would re-embed the whole file."""
        old, new = "/a/v.mp4", "/b/v.mp4"
        tmp_store.add_chunks([
            {"source_file": old, "start_time": 12.5, "end_time": 30.0,
             "embedding": _make_embedding()},
        ])

        tmp_store.rename_file(old, new)

        assert tmp_store.has_chunk(_make_chunk_id(new, 12.5))
        assert not tmp_store.has_chunk(_make_chunk_id(old, 12.5))

    def test_missing_file_is_a_noop(self, tmp_store):
        assert tmp_store.rename_file("/nope.mp4", "/still-nope.mp4") == 0

    def test_other_files_untouched(self, tmp_store):
        keep = "/vids/keep.mp4"
        tmp_store.add_chunks([
            {"source_file": keep, "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=3.0)},
            {"source_file": "/vids/move.mp4", "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=4.0)},
        ])

        tmp_store.rename_file("/vids/move.mp4", "/vids/moved.mp4")

        assert tmp_store.is_indexed(keep)
        assert tmp_store.has_chunk(_make_chunk_id(keep, 0.0))
