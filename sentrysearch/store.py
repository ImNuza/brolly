"""ChromaDB vector store."""

import hashlib
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import chromadb


def default_db_path() -> Path:
    """Resolve where scene vectors live.

    Order:
    1. ``BROLL_DB`` when set (explicit chroma path).
    2. ``BROLL_DATA/db`` when ``BROLL_DATA`` is set (portable index root).
    3. Default home layout: prefer ``~/.sentrysearch/broll_data/db`` for new
       installs, but keep using the legacy ``~/.sentrysearch/db`` when that
       folder already has data and the nested path does not (so existing
       libraries keep searching after upgrade).
    """
    explicit = os.environ.get("BROLL_DB")
    if explicit:
        return Path(explicit).expanduser()

    broll_data = os.environ.get("BROLL_DATA")
    if broll_data:
        return Path(broll_data).expanduser() / "db"

    nested = Path.home() / ".sentrysearch" / "broll_data" / "db"
    legacy = Path.home() / ".sentrysearch" / "db"
    if _chroma_dir_has_data(nested):
        return nested
    if _chroma_dir_has_data(legacy):
        return legacy
    return nested


def _chroma_dir_has_data(path: Path) -> bool:
    """True when *path* looks like an existing Chroma persist directory."""
    try:
        if not path.is_dir():
            return False
        return any(path.iterdir())
    except OSError:
        return False


# Kept for callers/tests that still import the constant. Resolved at import
# time for back-compat; live resolution always goes through default_db_path().
DEFAULT_DB_PATH = default_db_path()

# Chroma collection names allow [a-zA-Z0-9._-] only.
_CHROMA_NAME_UNSAFE = re.compile(r"[^a-zA-Z0-9._-]+")


def _chroma_collection_slug(name: str) -> str:
    """Sanitize *name* for use inside a ChromaDB collection name segment."""
    s = _CHROMA_NAME_UNSAFE.sub("_", (name or "").strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "default"


class BackendMismatchError(RuntimeError):
    """Raised when search backend/model doesn't match the indexed backend/model."""


def _collection_name(
    backend: str, model: str | None = None, media_kind: str = "video"
) -> str:
    """Return ChromaDB collection name for a backend, model, and media kind.

    Photo embeddings live in a distinct collection (``dashcam_photos_*``)
    so a Video-mode query that forgets a metadata filter still cannot
    rank stills against video chunks.
    """
    if media_kind == "photo":
        if backend == "gemini":
            return "dashcam_photos"
        if backend == "qwen-cloud":
            slug = _chroma_collection_slug(model or "qwen3-vl-embedding")
            return f"dashcam_photos_qwen_cloud_{slug}"
        if model:
            return f"dashcam_photos_local_{model}"
        return "dashcam_photos_local"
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
    db_path = str(db_path or default_db_path())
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


def _make_chunk_id(source_file: str, start_time: float) -> str:
    """Deterministic chunk ID from source file + start time."""
    raw = f"{source_file}:{start_time}"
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


class SentryStore:
    """Persistent vector store backed by ChromaDB."""

    def __init__(self, db_path: str | Path | None = None, backend: str = "gemini",
                 model: str | None = None, media_kind: str = "video"):
        if media_kind not in ("video", "photo"):
            raise ValueError(
                f"media_kind must be 'video' or 'photo', got {media_kind!r}"
            )
        db_path = str(db_path or default_db_path())
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._client = chromadb.PersistentClient(path=db_path)
        self._backend = backend
        self._model = model
        self._media_kind = media_kind
        # Separate collection per backend+model (and media kind) so
        # incompatible vectors never mix.
        col_name = _collection_name(backend, model, media_kind=media_kind)
        metadata = {"hnsw:space": "cosine", "embedding_backend": backend}
        if model:
            metadata["embedding_model"] = model
        # Only photo collections carry media_kind: adding a new metadata key
        # to an existing video collection can make get_or_create reject the
        # handle, and video libraries must keep opening after this change.
        if media_kind == "photo":
            metadata["media_kind"] = "photo"
        self._collection = self._client.get_or_create_collection(
            name=col_name,
            metadata=metadata,
        )

    @property
    def collection(self) -> chromadb.Collection:
        return self._collection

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

        Required metadata keys: source_file, start_time, end_time.
        An indexed_at ISO timestamp is added automatically.
        """
        meta = {
            "source_file": metadata["source_file"],
            "start_time": float(metadata["start_time"]),
            "end_time": float(metadata["end_time"]),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        # Carry over any extra metadata the caller provides
        for key in metadata:
            if key not in meta and key != "embedding":
                meta[key] = metadata[key]

        if not _finite_embedding(embedding):
            print(f"[store] skipped non-finite embedding for "
                  f"{meta['source_file']} @ {meta['start_time']}s")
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
            if not _finite_embedding(chunk["embedding"]):
                print(f"[store] skipped non-finite embedding for "
                      f"{chunk['source_file']} @ {chunk['start_time']}s")
                continue
            chunk_id = _make_chunk_id(chunk["source_file"], chunk["start_time"])
            ids.append(chunk_id)
            embeddings.append(chunk["embedding"])
            metadatas.append({
                "source_file": chunk["source_file"],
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
        """Return top N results with distances and metadata."""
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
            hit = {
                "source_file": meta["source_file"],
                "start_time": meta["start_time"],
                "end_time": meta["end_time"],
                "score": 1.0 - distance,  # cosine distance → similarity
                "distance": distance,
            }
            if include_embeddings:
                hit["embedding"] = results["embeddings"][0][i]
            hits.append(hit)
        return hits

    def is_indexed(self, source_file: str) -> bool:
        """Check whether any chunks from source_file are already stored."""
        results = self._collection.get(
            where={"source_file": source_file},
            limit=1,
        )
        return len(results["ids"]) > 0

    def has_chunk(self, chunk_id: str) -> bool:
        """Check whether a specific chunk ID is already stored."""
        results = self._collection.get(ids=[chunk_id], limit=1)
        return len(results["ids"]) > 0

    def make_chunk_id(self, source_file: str, start_time: float) -> str:
        """Return the deterministic chunk ID used by this store."""
        return _make_chunk_id(source_file, start_time)

    def get_chunk_embedding(self, source_file: str, start_time: float) -> list[float] | None:
        """Return the stored embedding for the chunk at (source_file,
        start_time), or None if no chunk matches.

        Used by find-similar: the caller already knows which chunk a result
        came from (from a prior search response) and needs that chunk's own
        embedding to run a fresh similarity search against it.
        """
        results = self._collection.get(
            where={"$and": [
                {"source_file": source_file},
                {"start_time": float(start_time)},
            ]},
            include=["embeddings"],
            limit=1,
        )
        embeddings = results.get("embeddings")
        if embeddings is None or len(embeddings) == 0:
            return None
        embedding = embeddings[0]
        return embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)

    def remove_file(self, source_file: str) -> int:
        """Remove all chunks for a given source file. Returns count removed."""
        results = self._collection.get(where={"source_file": source_file})
        ids = results["ids"]
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def rename_file(self, old_path: str, new_path: str) -> int:
        """Re-key every chunk of a moved clip from old_path to new_path.

        A clip that moves on disk is byte-for-byte the same footage, so its
        embeddings are still valid; only its identity changed. Chunk ids are
        derived from path plus start time (_make_chunk_id), so a move means
        re-deriving ids and rewriting the source_file metadata, never paying to
        re-embed. Returns the number of chunks re-keyed (0 when old_path holds
        no chunks).

        Raises ValueError if new_path is already indexed: folding a move onto a
        path that owns chunks would silently mix two clips' embeddings under one
        source_file with no way to tell them apart afterward.
        """
        old = self._collection.get(
            where={"source_file": old_path},
            include=["embeddings", "metadatas", "documents"],
        )
        old_ids = old["ids"]
        if not old_ids:
            return 0

        # Guard before any write so a rejected rename leaves both paths intact.
        if self.is_indexed(new_path):
            raise ValueError(f"{new_path} is already indexed")

        metadatas = old["metadatas"]
        embeddings = old["embeddings"]
        documents = old.get("documents")

        new_ids: list[str] = []
        new_embeddings: list[list[float]] = []
        new_metadatas: list[dict] = []
        for i in range(len(old_ids)):
            meta = metadatas[i]
            # Copy every key (start_time, end_time, indexed_at, plus any extras)
            # and swap only the path. start_time drives the id, so keeping it
            # exact is what makes make_chunk_id(new_path, start) reproducible.
            new_meta = dict(meta)
            new_meta["source_file"] = new_path
            new_metadatas.append(new_meta)
            new_ids.append(_make_chunk_id(new_path, meta["start_time"]))
            # Chroma hands embeddings back as numpy arrays; tolist() gives the
            # plain floats upsert wants. The vector is carried over verbatim: it
            # already cleared the NaN guard on the way in, so re-filtering or
            # renormalizing here would only risk corrupting a good embedding.
            emb = embeddings[i]
            new_embeddings.append(
                emb.tolist() if hasattr(emb, "tolist") else list(emb)
            )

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

    def get_stats(self) -> dict:
        """Return store statistics."""
        total = self._collection.count()
        if total == 0:
            return {"total_chunks": 0, "unique_source_files": 0, "source_files": []}

        # Fetch all metadata (only the fields we need)
        all_meta = self._collection.get(include=["metadatas"])
        source_files = sorted({m["source_file"] for m in all_meta["metadatas"]})
        return {
            "total_chunks": total,
            "unique_source_files": len(source_files),
            "source_files": source_files,
        }
