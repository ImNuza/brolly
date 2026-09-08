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

    def test_start_time_is_canonicalised_to_float(self):
        """The indexer hashes chunker floats; readers may arrive with an int
        parsed from a query string. Both must produce the same id, or the
        fast-path skip check would re-embed a whole clip."""
        assert _make_chunk_id("v.mp4", 30) == _make_chunk_id("v.mp4", 30.0)
        assert _make_chunk_id("v.mp4", "30") == _make_chunk_id("v.mp4", 30.0)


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
        assert stats["unique_assets"] == 0
        assert stats["assets"] == []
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
        # source_file is accepted as a legacy alias and stored as asset_id.
        assert stats["unique_assets"] == 1
        assert stats["assets"] == ["/path/to/video.mp4"]
        assert stats["unique_source_files"] == 1
        assert "/path/to/video.mp4" in stats["source_files"]
        stored = tmp_store.collection.get(ids=["chunk001"], include=["metadatas"])
        assert stored["metadatas"][0]["asset_id"] == "/path/to/video.mp4"
        assert "source_file" not in stored["metadatas"][0]

    def test_add_chunk_with_asset_id(self, tmp_store):
        tmp_store.add_chunk("c", _make_embedding(), {
            "asset_id": "asset-1", "start_time": 0.0, "end_time": 30.0,
        })
        assert tmp_store.is_indexed("asset-1")
        hits = tmp_store.search(_make_embedding(), n_results=1)
        assert hits[0]["asset_id"] == "asset-1"
        # Default resolver is identity: the id doubles as the path.
        assert hits[0]["source_file"] == "asset-1"

    def test_add_chunk_requires_an_identity(self, tmp_store):
        with pytest.raises(KeyError):
            tmp_store.add_chunk("c", _make_embedding(), {
                "start_time": 0.0, "end_time": 30.0,
            })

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
        assert results[0]["asset_id"] == "vid.mp4"
        assert results[0]["source_file"] == "vid.mp4"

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

    def test_remove_asset(self, tmp_store):
        tmp_store.add_chunks([
            {"asset_id": "keep", "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=1.0)},
            {"asset_id": "drop", "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=2.0)},
            {"asset_id": "drop", "start_time": 30.0, "end_time": 60.0,
             "embedding": _make_embedding(seed=3.0)},
        ])
        assert tmp_store.remove_asset("drop") == 2
        assert tmp_store.get_stats()["assets"] == ["keep"]
        assert tmp_store.remove_asset("drop") == 0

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


class TestResolver:
    """The store never holds a path. A resolver turns ids back into paths
    for readers; the default one is identity (the standalone CLI case)."""

    def _store(self, tmp_path, resolver):
        from sentrysearch.store import SentryStore

        return SentryStore(db_path=tmp_path / "db", resolver=resolver)

    def test_default_resolver_is_identity(self, tmp_store):
        assert tmp_store.resolve("/vids/a.mp4") == "/vids/a.mp4"
        assert tmp_store.resolver("x") == "x"

    def test_search_hits_resolve_source_file(self, tmp_path):
        paths = {"asset-1": "/vids/one.mp4"}
        store = self._store(tmp_path, paths.get)
        store.add_chunk("c1", _make_embedding(seed=1.0), {
            "asset_id": "asset-1", "start_time": 0.0, "end_time": 30.0,
        })
        store.add_chunk("c2", _make_embedding(seed=50.0), {
            "asset_id": "asset-2", "start_time": 0.0, "end_time": 30.0,
        })
        hits = store.search(_make_embedding(seed=1.0), n_results=2)
        assert hits[0]["asset_id"] == "asset-1"
        assert hits[0]["source_file"] == "/vids/one.mp4"
        # An asset the resolver has no path for still comes back, with None.
        assert hits[1]["asset_id"] == "asset-2"
        assert hits[1]["source_file"] is None

    def test_get_stats_resolves_and_drops_unresolvable(self, tmp_path):
        paths = {"b": "/vids/b.mp4", "a": "/vids/z.mp4"}
        store = self._store(tmp_path, paths.get)
        for aid in ("a", "b", "c"):
            store.add_chunk(aid, _make_embedding(), {
                "asset_id": aid, "start_time": 0.0, "end_time": 30.0,
            })
        stats = store.get_stats()
        assert stats["assets"] == ["a", "b", "c"]
        assert stats["unique_assets"] == 3
        # Compatibility keys: paths only, None dropped, sorted by path.
        assert stats["source_files"] == ["/vids/b.mp4", "/vids/z.mp4"]
        assert stats["unique_source_files"] == 3

    def test_legacy_unmigrated_chunk_still_reads(self, tmp_store):
        """A chunk written before asset ids (source_file only) must still
        show up in search and stats until migrate_legacy_chunks runs, so an
        old index is never invisible. Under path identity that value IS the
        asset id."""
        tmp_store.collection.upsert(
            ids=["legacy"], embeddings=[_make_embedding()],
            metadatas=[{"source_file": "/old/v.mp4", "start_time": 0.0, "end_time": 30.0}],
        )
        hits = tmp_store.search(_make_embedding(), n_results=1)
        assert hits[0]["asset_id"] == "/old/v.mp4"
        assert hits[0]["source_file"] == "/old/v.mp4"
        assert tmp_store.get_stats()["assets"] == ["/old/v.mp4"]


class TestRekeyAsset:
    """rekey_asset moves an asset's chunks under a new id without touching the
    embeddings. Only a sidecar merge (two assets found to be one) uses it; a
    plain move never does, because ids survive moves."""

    def test_moves_chunks_and_keeps_embeddings(self, tmp_store):
        emb1, emb2 = _make_embedding(seed=1.0), _make_embedding(seed=2.0)
        tmp_store.add_chunks([
            {"asset_id": "old", "start_time": 0.0, "end_time": 30.0, "embedding": emb1},
            {"asset_id": "old", "start_time": 30.0, "end_time": 60.0, "embedding": emb2},
        ])
        stored_before = tmp_store.get_chunk_embedding("old", 30.0)

        moved = tmp_store.rekey_asset("old", "new")

        assert moved == 2
        assert not tmp_store.is_indexed("old")
        assert tmp_store.is_indexed("new")
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 2
        assert stats["assets"] == ["new"]
        # Compare against what chroma actually holds (float32), so this asserts
        # the copy carried the stored vector verbatim.
        assert tmp_store.get_chunk_embedding("new", 30.0) == stored_before
        assert tmp_store.get_chunk_embedding("old", 30.0) is None

    def test_new_ids_match_what_the_indexer_would_compute(self, tmp_store):
        """The incremental pass gates per chunk on has_chunk(make_chunk_id(id,
        start)); re-keyed chunks must sit on exactly those ids or the pass
        would re-embed the whole clip."""
        tmp_store.add_chunks([
            {"asset_id": "old", "start_time": 12.5, "end_time": 30.0,
             "embedding": _make_embedding()},
        ])
        tmp_store.rekey_asset("old", "new")
        assert tmp_store.has_chunk(_make_chunk_id("new", 12.5))
        assert not tmp_store.has_chunk(_make_chunk_id("old", 12.5))

    def test_unknown_asset_is_a_noop(self, tmp_store):
        tmp_store.add_chunk("keep", _make_embedding(), {
            "asset_id": "present", "start_time": 0.0, "end_time": 30.0,
        })
        before = tmp_store.get_stats()
        assert tmp_store.rekey_asset("absent", "whatever") == 0
        assert tmp_store.get_stats() == before
        assert not tmp_store.is_indexed("whatever")

    def test_onto_indexed_asset_raises_and_leaves_both(self, tmp_store):
        tmp_store.add_chunk("o1", _make_embedding(seed=1.0), {
            "asset_id": "old", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("n1", _make_embedding(seed=2.0), {
            "asset_id": "new", "start_time": 0.0, "end_time": 30.0,
        })
        old_before = tmp_store.get_chunk_embedding("old", 0.0)
        new_before = tmp_store.get_chunk_embedding("new", 0.0)

        with pytest.raises(ValueError, match="new"):
            tmp_store.rekey_asset("old", "new")

        # Guard fires before any write, so both assets are exactly as they were.
        assert tmp_store.get_stats()["total_chunks"] == 2
        assert tmp_store.get_chunk_embedding("old", 0.0) == old_before
        assert tmp_store.get_chunk_embedding("new", 0.0) == new_before

    def test_other_assets_untouched(self, tmp_store):
        tmp_store.add_chunks([
            {"asset_id": "keep", "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=3.0)},
            {"asset_id": "move", "start_time": 0.0, "end_time": 30.0,
             "embedding": _make_embedding(seed=4.0)},
        ])
        tmp_store.rekey_asset("move", "moved")
        assert tmp_store.is_indexed("keep")
        assert tmp_store.has_chunk(_make_chunk_id("keep", 0.0))


def _write_legacy(store, path: str, starts, seed_base: float = 0.0) -> list[str]:
    """Write chunks the way the pre-asset indexer did: id from the path,
    metadata source_file only. Bypasses add_chunk on purpose, which would
    fold source_file into asset_id."""
    ids = []
    for k, start in enumerate(starts):
        cid = _make_chunk_id(path, start)
        store.collection.upsert(
            ids=[cid],
            embeddings=[_make_embedding(seed=seed_base + k)],
            metadatas=[{
                "source_file": path,
                "start_time": float(start),
                "end_time": float(start) + 30.0,
                "indexed_at": "2026-01-01T00:00:00+00:00",
            }],
        )
        ids.append(cid)
    return ids


def _metas(store) -> list[dict]:
    return store.collection.get(include=["metadatas"])["metadatas"]


class TestMigrateLegacyChunks:
    def test_path_identity_updates_metadata_in_place(self, tmp_store):
        """key_for(path) == path: the chunk id is already right, so only the
        metadata changes, and no path is left behind in the store."""
        ids = _write_legacy(tmp_store, "/vids/a.mp4", [0.0, 30.0])

        migrated = tmp_store.migrate_legacy_chunks(lambda p: p)

        assert migrated == 2
        assert tmp_store.get_stats()["total_chunks"] == 2
        for cid in ids:
            assert tmp_store.has_chunk(cid)
        for meta in _metas(tmp_store):
            assert meta["asset_id"] == "/vids/a.mp4"
            assert "source_file" not in meta
            assert meta["indexed_at"] == "2026-01-01T00:00:00+00:00"
        assert tmp_store.is_indexed("/vids/a.mp4")

    def test_new_key_rewrites_ids_and_copies_embedding_verbatim(self, tmp_store):
        old_ids = _write_legacy(tmp_store, "/vids/a.mp4", [0.0, 30.0, 60.0])
        raw_before = tmp_store.collection.get(ids=[old_ids[1]], include=["embeddings"])
        emb_before = raw_before["embeddings"][0].tolist()

        migrated = tmp_store.migrate_legacy_chunks(lambda p: "asset-a")

        assert migrated == 3
        assert tmp_store.get_stats()["total_chunks"] == 3
        assert tmp_store.get_stats()["assets"] == ["asset-a"]
        for cid in old_ids:
            assert not tmp_store.has_chunk(cid)
        for start in (0.0, 30.0, 60.0):
            assert tmp_store.has_chunk(_make_chunk_id("asset-a", start))
        assert tmp_store.get_chunk_embedding("asset-a", 30.0) == emb_before
        for meta in _metas(tmp_store):
            assert "source_file" not in meta
            assert meta["indexed_at"] == "2026-01-01T00:00:00+00:00"

    def test_already_migrated_chunks_are_left_alone(self, tmp_store):
        tmp_store.add_chunk("done", _make_embedding(), {
            "asset_id": "asset-done", "start_time": 0.0, "end_time": 30.0,
        })
        calls = []

        def key_for(path):
            calls.append(path)
            return "asset-x"

        assert tmp_store.migrate_legacy_chunks(key_for) == 0
        assert calls == []
        assert tmp_store.has_chunk("done")

    def test_idempotent_second_run_is_a_noop(self, tmp_store):
        _write_legacy(tmp_store, "/vids/a.mp4", [0.0, 30.0])
        assert tmp_store.migrate_legacy_chunks(lambda p: "asset-a") == 2
        assert tmp_store.migrate_legacy_chunks(lambda p: "asset-a") == 0
        assert tmp_store.get_stats()["total_chunks"] == 2

    def test_pages_through_collection_across_batches(self, tmp_store):
        """batch_size smaller than the collection, with a mix of rewritten
        and in-place rows, so the offset bookkeeping after deletes is
        exercised: every legacy chunk must be migrated exactly once and none
        skipped."""
        keys = {}
        for n in range(7):
            path = f"/vids/{n}.mp4"
            _write_legacy(tmp_store, path, [0.0], seed_base=n * 10.0)
            # Odd files keep their path as key (update in place), even files
            # get a new id (upsert + delete).
            keys[path] = path if n % 2 else f"asset-{n}"

        migrated = tmp_store.migrate_legacy_chunks(keys.__getitem__, batch_size=2)

        assert migrated == 7
        stats = tmp_store.get_stats()
        assert stats["total_chunks"] == 7
        assert stats["assets"] == sorted(keys.values())
        assert all("source_file" not in m for m in _metas(tmp_store))

    def test_key_for_failure_skips_that_path_and_continues(self, tmp_store):
        _write_legacy(tmp_store, "/vids/bad.mp4", [0.0])
        _write_legacy(tmp_store, "/vids/good.mp4", [0.0], seed_base=5.0)

        def key_for(path):
            if "bad" in path:
                raise OSError("cannot stat")
            return "asset-good"

        assert tmp_store.migrate_legacy_chunks(key_for) == 1
        assert tmp_store.is_indexed("asset-good")
        # The failed one is untouched, ready for the next run.
        remaining = [m for m in _metas(tmp_store) if "asset_id" not in m]
        assert len(remaining) == 1
        assert remaining[0]["source_file"] == "/vids/bad.mp4"
        # Next run, with the sidecar able to key it, finishes the job.
        assert tmp_store.migrate_legacy_chunks(lambda p: "asset-bad") == 1
        assert tmp_store.get_stats()["assets"] == ["asset-bad", "asset-good"]

    def test_empty_collection(self, tmp_store):
        assert tmp_store.migrate_legacy_chunks(lambda p: p) == 0
