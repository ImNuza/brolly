"""ChromaDB vector store."""

import hashlib
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import chromadb


DEFAULT_DB_PATH = Path(os.environ.get("BROLL_DB", str(Path.home() / ".sentrysearch" / "db")))

# Chroma collection names allow [a-zA-Z0-9._-] only.
_CHROMA_NAME_UNSAFE = re.compile(r"[^a-zA-Z0-9._-]+")


def _chroma_collection_slug(name: str) -> str:
    """Sanitize *name* for use inside a ChromaDB collection name segment."""
    s = _CHROMA_NAME_UNSAFE.sub("_", (name or "").strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "default"


class BackendMismatchError(RuntimeError):
    """Raised when search backend/model doesn't match the indexed backend/model."""


def _collection_name(backend: str, model: str | None = None) -> str:
    """Return ChromaDB collection name for a backend and optional model."""
    if backend == "gemini":
        return "dashcam_chunks"
    if backend == "qwen-cloud":
        slug = _chroma_collection_slug(model or "qwen3-vl-embedding")
        return f"dashcam_chunks_qwen_cloud_{slug}"
    if model:
        return f"dashcam_chunks_local_{model}"
    # Legacy: local backend without model distinction
    return "dashcam_chunks_local"


def detect_index(db_path: str | Path | None = None) -> tuple[str | None, str | None]:
    """Return ``(backend, model)`` for the first index with data.

    Returns ``(None, None)`` when no index contains data.
    Checks gemini first, then DashScope ``qwen-cloud`` collections, then
    model-specific local collections, then the legacy ``dashcam_chunks_local``
    collection (treated as qwen8b).
    """
    db_path = str(db_path or DEFAULT_DB_PATH)
    if not Path(db_path).exists():
        return None, None
    client = chromadb.PersistentClient(path=db_path)
    existing = {c.name for c in client.list_collections()}

    # Gemini first (default / legacy)
    if "dashcam_chunks" in existing:
        col = client.get_collection("dashcam_chunks")
        if col.count() > 0:
            return "gemini", None

    # DashScope qwen-cloud (dashcam_chunks_qwen_cloud_<model>)
    for name in sorted(existing):
        if name.startswith("dashcam_chunks_qwen_cloud_"):
            col = client.get_collection(name)
            if col.count() > 0:
                meta = col.metadata or {}
                model = meta.get("embedding_model")
                if model is None:
                    model = name.removeprefix("dashcam_chunks_qwen_cloud_")
                return "qwen-cloud", model

    # Model-specific local collections (dashcam_chunks_local_<model>)
    for name in sorted(existing):
        if name.startswith("dashcam_chunks_local_"):
            col = client.get_collection(name)
            if col.count() > 0:
                meta = col.metadata or {}
                model = meta.get("embedding_model")
                if model is None:
                    model = name.removeprefix("dashcam_chunks_local_")
                return "local", model

    # Legacy local collection (no model suffix) — treat as qwen8b
    if "dashcam_chunks_local" in existing:
        col = client.get_collection("dashcam_chunks_local")
        if col.count() > 0:
            meta = col.metadata or {}
            return "local", meta.get("embedding_model", "qwen8b")

    return None, None


def detect_backend(db_path: str | Path | None = None) -> str | None:
    """Return the backend that has indexed data, or None if empty."""
    backend, _ = detect_index(db_path)
    return backend


def _make_chunk_id(asset_id: str, start_time: float) -> str:
    """Deterministic chunk ID from asset id + start time.

    start_time is canonicalised with float() first so "30", 30 and 30.0 all
    hash the same: the indexer derives ids from chunker floats while readers
    (find-similar, the fast-path skip check) may arrive with an int parsed
    from a query string, and a mismatch there would re-embed a whole clip.
    """
    raw = f"{asset_id}:{float(start_time)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _finite_embedding(embedding) -> bool:
    """True only when every component of *embedding* is a finite number.

    A NaN or Inf embedding must never reach ChromaDB. Its cosine-distance HNSW
    index build spins forever on a non-finite vector, which wedges count() and
    query() for the WHOLE collection, not just the bad chunk. One NaN embedding
    (a single clip whose model output went bad) once hung the entire search
    index and, through /api/status calling count(), the web server with it.
    Skipping the offending chunk keeps one unembeddable clip from poisoning
    every other clip's searchability.
    """
    return all(math.isfinite(x) for x in embedding)


def _asset_id_of(metadata: dict) -> str:
    """Return the asset id a caller's chunk metadata names.

    `asset_id` is the real key. `source_file` is accepted as an alias so
    callers written before asset identity existed (where the path WAS the
    identity) keep working unchanged: under the default path identity the two
    are the same string anyway.
    """
    asset_id = metadata.get("asset_id")
    if asset_id is None:
        asset_id = metadata.get("source_file")
    if asset_id is None:
        raise KeyError("chunk metadata needs asset_id (or legacy source_file)")
    return str(asset_id)


def _stored_asset_id(meta: dict) -> str | None:
    """Asset id of a chunk already in Chroma, tolerating unmigrated rows.

    A chunk written before the asset_id migration carries only source_file.
    Reads fall back to it so a not-yet-migrated index still lists and searches
    (under path identity that value IS the asset id); writes never do.
    """
    asset_id = meta.get("asset_id")
    if asset_id is None:
        asset_id = meta.get("source_file")
    return None if asset_id is None else str(asset_id)


def _as_float_list(embedding) -> list[float]:
    """Plain floats for upsert; Chroma hands embeddings back as numpy arrays."""
    return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)


class SentryStore:
    """Persistent vector store backed by ChromaDB.

    Chunks are keyed by an opaque asset id, never by path: a clip that moves
    on disk keeps its id, so a move never touches this store. The optional
    *resolver* maps an asset id back to a playable path for readers; the
    default is the identity function, which is exactly the standalone CLI
    behaviour where the absolute path is the asset id.
    """

    def __init__(self, db_path: str | Path | None = None, backend: str = "gemini",
                 model: str | None = None, *, resolver=None):
        db_path = str(db_path or DEFAULT_DB_PATH)
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=db_path)
        self._backend = backend
        self._model = model
        self._resolver = resolver if resolver is not None else (lambda asset_id: asset_id)
        # Separate collection per backend+model so incompatible vectors never mix.
        col_name = _collection_name(backend, model)
        metadata = {"hnsw:space": "cosine", "embedding_backend": backend}
        if model:
            metadata["embedding_model"] = model
        self._collection = self._client.get_or_create_collection(
            name=col_name,
            metadata=metadata,
        )

    @property
    def collection(self) -> chromadb.Collection:
        return self._collection

    @property
    def resolver(self):
        """The asset_id -> path callable this store resolves hits with."""
        return self._resolver

    def resolve(self, asset_id: str) -> str | None:
        """Map *asset_id* to a path via the resolver (None when it has none)."""
        return self._resolver(asset_id)

    def reset(self) -> None:
        """Drop every vector in this collection and recreate it empty.

        Used when switching the footage folder: the stored chunk embeddings
        all point at the old folder's clips, so they are cleared rather than
        left to surface stale hits. The collection is recreated with the same
        name and metadata so subsequent add_chunk calls behave unchanged.
        """
        name = self._collection.name
        metadata = self._collection.metadata
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata=metadata,
        )

    def get_backend(self) -> str:
        """Return the backend this index was built with."""
        meta = self._collection.metadata or {}
        return meta.get("embedding_backend", "gemini")

    def get_model(self) -> str | None:
        """Return the model this index was built with, or None."""
        meta = self._collection.metadata or {}
        return meta.get("embedding_model")

    def check_backend(self, backend: str) -> None:
        """Raise BackendMismatchError if *backend* doesn't match the index."""
        indexed_backend = self.get_backend()
        if indexed_backend != backend:
            raise BackendMismatchError(
                f"This index was built with the {indexed_backend} backend. "
                f"Search with --backend {indexed_backend} or re-index with "
                f"--backend {backend}."
            )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_chunk(
        self,
        chunk_id: str,
        embedding: list[float],
        metadata: dict,
    ) -> None:
        """Store a single chunk embedding with metadata.

        Required metadata keys: asset_id (or legacy source_file), start_time,
        end_time. An indexed_at ISO timestamp is added automatically. A path
        is never written: source_file is folded into asset_id so the store
        holds no location that a later move could invalidate.
        """
        asset_id = _asset_id_of(metadata)
        meta = {
            "asset_id": asset_id,
            "start_time": float(metadata["start_time"]),
            "end_time": float(metadata["end_time"]),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        # Carry over any extra metadata the caller provides
        for key in metadata:
            if key not in meta and key not in ("embedding", "source_file"):
                meta[key] = metadata[key]

        if not _finite_embedding(embedding):
            print(f"[store] skipped non-finite embedding for "
                  f"{asset_id} @ {meta['start_time']}s")
            return

        self._collection.upsert(
            ids=[chunk_id],
            embeddings=[embedding],
            metadatas=[meta],
        )

    def add_chunks(self, chunks: list[dict]) -> None:
        """Batch-store chunks. Each dict must have 'embedding' and metadata keys."""
        now = datetime.now(timezone.utc).isoformat()
        ids = []
        embeddings = []
        metadatas = []

        for chunk in chunks:
            asset_id = _asset_id_of(chunk)
            if not _finite_embedding(chunk["embedding"]):
                print(f"[store] skipped non-finite embedding for "
                      f"{asset_id} @ {chunk['start_time']}s")
                continue
            chunk_id = _make_chunk_id(asset_id, chunk["start_time"])
            ids.append(chunk_id)
            embeddings.append(chunk["embedding"])
            metadatas.append({
                "asset_id": asset_id,
                "start_time": float(chunk["start_time"]),
                "end_time": float(chunk["end_time"]),
                "indexed_at": now,
            })

        # Every chunk in the batch was non-finite: nothing safe to write, and an
        # empty upsert would error, so bail out.
        if not ids:
            return

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        include_embeddings: bool = False,
    ) -> list[dict]:
        """Return top N results with distances and metadata.

        Each hit carries both `asset_id` (the stored key) and `source_file`
        (that id passed through the resolver, None when the resolver has no
        path for it) so callers that only ever knew paths keep working.
        """
        count = self._collection.count()
        if count == 0:
            return []

        include = ["metadatas", "distances"]
        if include_embeddings:
            include.append("embeddings")

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, count),
            include=include,
        )

        hits = []
        for i in range(len(results["ids"][0])):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            asset_id = _stored_asset_id(meta)
            hit = {
                "asset_id": asset_id,
                "source_file": self._resolver(asset_id) if asset_id is not None else None,
                "start_time": meta["start_time"],
                "end_time": meta["end_time"],
                "score": 1.0 - distance,  # cosine distance -> similarity
                "distance": distance,
            }
            if include_embeddings:
                hit["embedding"] = results["embeddings"][0][i]
            hits.append(hit)
        return hits

    def is_indexed(self, asset_id: str) -> bool:
        """Check whether any chunks of *asset_id* are already stored."""
        results = self._collection.get(
            where={"asset_id": asset_id},
            limit=1,
        )
        return len(results["ids"]) > 0

    def has_chunk(self, chunk_id: str) -> bool:
        """Check whether a specific chunk ID is already stored."""
        results = self._collection.get(ids=[chunk_id], limit=1)
        return len(results["ids"]) > 0

    def make_chunk_id(self, asset_id: str, start_time: float) -> str:
        """Return the deterministic chunk ID used by this store."""
        return _make_chunk_id(asset_id, start_time)

    def get_chunk_embedding(self, asset_id: str, start_time: float) -> list[float] | None:
        """Return the stored embedding for the chunk at (asset_id,
        start_time), or None if no chunk matches.

        Used by find-similar: the caller already knows which chunk a result
        came from (from a prior search response) and needs that chunk's own
        embedding to run a fresh similarity search against it.
        """
        results = self._collection.get(
            where={"$and": [
                {"asset_id": asset_id},
                {"start_time": float(start_time)},
            ]},
            include=["embeddings"],
            limit=1,
        )
        embeddings = results.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        return _as_float_list(embeddings[0])

    def remove_asset(self, asset_id: str) -> int:
        """Remove all chunks of *asset_id*. Returns count removed."""
        results = self._collection.get(where={"asset_id": asset_id})
        ids = results["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def remove_file(self, source_file: str) -> int:
        """Alias of remove_asset for path-keyed callers (the standalone CLI).

        Under path identity the path is the asset id, so this is the same
        operation; the name survives only so old call sites need no edit.
        """
        return self.remove_asset(source_file)

    def rekey_asset(self, old_id: str, new_id: str) -> int:
        """Move every chunk of *old_id* under *new_id* without re-embedding.

        Used only when two assets turn out to be the same bytes and get
        merged in the sidecar (a plain move never calls this: ids survive
        moves). Chunk ids derive from asset id plus start time, so a merge
        means re-deriving ids and rewriting asset_id, never paying to embed
        again. Returns the number of chunks re-keyed (0 when old_id holds
        none).

        Raises ValueError if new_id is already indexed: folding onto an id
        that owns chunks would silently mix two clips' embeddings under one
        asset with no way to tell them apart afterward.
        """
        old = self._collection.get(
            where={"asset_id": old_id},
            include=["embeddings", "metadatas", "documents"],
        )
        old_ids = old["ids"]
        if not old_ids:
            return 0

        # Guard before any write so a rejected rekey leaves both assets intact.
        if self.is_indexed(new_id):
            raise ValueError(f"{new_id} is already indexed")

        metadatas = old["metadatas"]
        embeddings = old["embeddings"]
        documents = old.get("documents")

        new_ids: list[str] = []
        new_embeddings: list[list[float]] = []
        new_metadatas: list[dict] = []
        for i in range(len(old_ids)):
            meta = metadatas[i]
            # Copy every key (start_time, end_time, indexed_at, plus any extras)
            # and swap only the asset id. start_time drives the id, so keeping
            # it exact is what makes make_chunk_id(new_id, start) reproducible.
            new_meta = dict(meta)
            new_meta["asset_id"] = new_id
            new_metadatas.append(new_meta)
            new_ids.append(_make_chunk_id(new_id, meta["start_time"]))
            # The vector is carried over verbatim: it already cleared the NaN
            # guard on the way in, so re-filtering or renormalizing here would
            # only risk corrupting a good embedding.
            new_embeddings.append(_as_float_list(embeddings[i]))

        # get() returns documents as a list of None when none were ever stored
        # (this store never sets them), and upsert rejects a None mixed among
        # real documents. So only forward documents when every chunk has one.
        upsert_kwargs = {
            "ids": new_ids,
            "embeddings": new_embeddings,
            "metadatas": new_metadatas,
        }
        if documents is not None and all(d is not None for d in documents):
            upsert_kwargs["documents"] = list(documents)

        # Write the new chunks before deleting the old ids: a crash in between
        # can leave a duplicate to clean up on the next reindex, but never drops
        # an embedding the way delete-then-upsert would.
        self._collection.upsert(**upsert_kwargs)
        self._collection.delete(ids=old_ids)
        return len(old_ids)

    def count_chunks(self) -> int:
        """Number of stored chunks, read from the collection count alone.

        get_stats() also resolves every asset id through the resolver (one
        sidecar lookup and a stat per asset), which is far too heavy for the
        UI's one-second status poll; callers that only need the total use this.
        """
        return int(self._collection.count())

    def get_stats(self) -> dict:
        """Return store statistics.

        `assets` / `unique_assets` are the truth (stored ids). `source_files`
        / `unique_source_files` are kept for callers that predate asset ids:
        the ids passed through the resolver, with unresolvable ones dropped,
        so the list only ever holds paths.
        """
        total = self._collection.count()
        if total == 0:
            return {
                "total_chunks": 0,
                "unique_assets": 0,
                "assets": [],
                "unique_source_files": 0,
                "source_files": [],
            }

        # Fetch all metadata (only the fields we need)
        all_meta = self._collection.get(include=["metadatas"])
        assets = sorted({
            aid for aid in (_stored_asset_id(m) for m in all_meta["metadatas"])
            if aid is not None
        })
        source_files = sorted({
            path for path in (self._resolver(aid) for aid in assets)
            if path is not None
        })
        return {
            "total_chunks": total,
            "unique_assets": len(assets),
            "assets": assets,
            "unique_source_files": len(assets),
            "source_files": source_files,
        }

    # ------------------------------------------------------------------
    # Migration
    # ------------------------------------------------------------------

    def migrate_legacy_chunks(self, key_for, batch_size: int = 500) -> int:
        """Re-key chunks written before asset ids existed. Returns how many.

        A legacy chunk has `source_file` metadata and no `asset_id`. For each
        one, key_for(source_file) names its asset. When that key is the path
        itself (path identity) only the metadata changes, in place. Otherwise
        the chunk is upserted under its new id with the embedding copied
        verbatim, then the old id is deleted; upsert-before-delete means a
        crash can leave a duplicate for the next run to finish, never a lost
        embedding. Chunks that already carry asset_id are skipped, so the
        method is idempotent and resumable: re-running after a crash picks
        up exactly where it stopped.

        A key_for that raises for one path (a clip the sidecar cannot stat or
        fingerprint) skips only that chunk; the rest of the index still
        migrates, and the stragglers are retried on the next run.
        """
        migrated = 0
        offset = 0
        while True:
            page = self._collection.get(
                limit=batch_size,
                offset=offset,
                include=["metadatas", "embeddings"],
            )
            ids = page["ids"]
            if not ids:
                break
            metadatas = page["metadatas"] or []
            embeddings = page["embeddings"]

            update_ids: list[str] = []
            update_metas: list[dict] = []
            new_ids: list[str] = []
            new_embeddings: list[list[float]] = []
            new_metas: list[dict] = []
            old_ids: list[str] = []

            for i, chunk_id in enumerate(ids):
                meta = metadatas[i] or {}
                if meta.get("asset_id") is not None or "source_file" not in meta:
                    continue
                source_file = meta["source_file"]
                try:
                    key = str(key_for(source_file))
                except Exception as exc:  # noqa: BLE001
                    print(f"[store] migrate: skipped {source_file}: "
                          f"{type(exc).__name__}: {exc}")
                    continue
                # Setting source_file to None is how Chroma's update deletes
                # a metadata key; leaving it would keep a path in the store.
                new_meta = {k: v for k, v in meta.items() if k != "source_file"}
                new_meta["asset_id"] = key
                if key == source_file:
                    update_ids.append(chunk_id)
                    update_metas.append({**new_meta, "source_file": None})
                else:
                    new_ids.append(_make_chunk_id(key, meta["start_time"]))
                    new_embeddings.append(_as_float_list(embeddings[i]))
                    new_metas.append(new_meta)
                    old_ids.append(chunk_id)

            if update_ids:
                self._collection.update(ids=update_ids, metadatas=update_metas)
            if new_ids:
                self._collection.upsert(
                    ids=new_ids, embeddings=new_embeddings, metadatas=new_metas,
                )
                self._collection.delete(ids=old_ids)
            migrated += len(update_ids) + len(new_ids)

            # Chroma pages in insertion order. Deleting rows from this page
            # shifts everything after it back by that many, so the offset only
            # advances past the rows that are still there; the re-upserted
            # rows land at the end and are skipped when reached because they
            # now carry asset_id.
            offset += len(ids) - len(old_ids)
        return migrated
