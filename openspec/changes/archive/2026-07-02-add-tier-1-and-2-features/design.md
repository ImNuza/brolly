## Context

The current tool is a FastAPI backend ([webui/app.py](webui/app.py)) that keeps a resident `sentrysearch.local_embedder.LocalEmbedder` (Qwen3-VL, `qwen2b`) and a `sentrysearch.store.SentryStore` (ChromaDB). A search embeds the query text, calls `store.search(embedding, n_results)`, and returns hits carrying `source_file`, `start_time`, `end_time`, and `score`. Thumbnails and previews are ffmpeg transcodes cached under a disposable cache dir. Re-index shells out to `sentrysearch index`. It is a single-user localhost tool with no auth by design.

This change layers ten features (all of Tier 1 and Tier 2 from `PROPOSE.md`) on top of that engine. The hard constraints are fixed: everything runs on-device on a 24GB Apple Silicon Mac, nothing is uploaded, and no paid service is added. The model choice (`qwen2b`, not the 8B) was made specifically to fit 24GB, so anything new that consumes memory must respect that ceiling.

The requirements for each feature live in the ten spec files under `specs/`. This document covers how they fit together.

## Goals / Non-Goals

**Goals:**

- Add scope, filters, image and similarity search, grouping, and highlights on top of the existing vector search with minimal new indexing.
- Add OCR and transcript search as new, timestamped, on-device indexing passes.
- Surface precise matched time ranges and make previews start at the moment, not the clip head.
- Add export to an editor and persistent collections.
- Keep one clean separation of storage: vectors in ChromaDB, everything structured or lexical in a local sidecar database.
- Keep the new indexing incremental and respectful of the memory ceiling.

**Non-Goals:**

- Face recognition and identity search (Tier 3, a separate later change).
- Multi-user, hosting, or a shared server. Still single-user localhost.
- Cloud backends of any kind.
- A single unified relevance-ranked list that merges scene, on-screen text, and spoken-word hits into one score. The three are offered as selectable search modes for now; merged ranking is deferred.
- Any trimming, rendering, or editing of clips. Export hands files and timecodes to the editor and stops there.

## Decisions

### 1. Storage split: ChromaDB for vectors, one SQLite sidecar for the rest

ChromaDB keeps doing what it does: scene-chunk vectors for semantic and image search. A new local SQLite database becomes the home for everything structured and lexical:

- `files`: path, folder, duration, capture date, resolution, perceptual hash.
- `segments`: OCR and transcript text keyed to `(file, start, end)`, indexed with FTS5 for literal text search.
- `collections`, `collection_members`, `favorites`.

Rationale: OCR and transcript search are literal ("a booth name", "a phrase someone said"), which FTS5 serves better than semantic vector matching. Filters and metadata are relational. Collections are user data. One embedded, zero-config, on-device database (SQLite) covers all of it with no new service.

Alternatives considered: embed OCR and transcript text into the same Qwen vector space so one query hits all modalities. Rejected for the MVP because it conflates literal text matching with semantic scene matching and complicates ranking; it stays open as a future unified mode.

### 2. Durable data dir separate from the disposable media cache

Collections and the sidecar index are user data and derived analysis that are expensive to rebuild. They must not live in the same disposable cache as thumbnails and previews. Introduce a durable data dir (for example `~/.sentrysearch/broll_data`) for the SQLite database, kept distinct from the thumb and preview cache which can be wiped safely.

Rationale: wiping the media cache to reclaim disk must never delete a project's collections or force a full re-OCR and re-transcribe.

### 3. Reuse the multimodal embedder for image and find-similar

Image search embeds the uploaded image with the same Qwen3-VL embedder (it already embeds video frames internally) and queries ChromaDB by that vector. Find-similar reuses the matched chunk's stored vector and queries ChromaDB with it. Both need `LocalEmbedder` to expose an image-embedding path and the store to query by a raw vector (which `store.search` already accepts).

Rationale: same vector space, no second model, no new index. Alternatives (a separate CLIP model) add memory and a second embedding space for no gain here.

### 4. Duplicate grouping and highlights computed from vectors, keyed by a cheap hash

- **Duplicate grouping:** compute a perceptual hash per clip at index time (cheap) and group results whose hashes are within a small Hamming distance, refined by high embedding cosine similarity. Grouping happens over an over-fetched candidate set at query time, then collapses to one representative (the highest-scoring take for the query).
- **Highlights:** rank a folder's clips by distance from the folder's embedding centroid (most distinctive first), using vectors already in ChromaDB. No query and no new model.

Rationale: both lean on data we already have (vectors) plus one cheap per-file hash, so they add little to indexing.

### 5. Precise timestamps come mostly for free; previews seek to the match

Hits already carry `start_time` and `end_time`. The work is to group multiple hits from the same file (best range plus secondary ranges) and to make the preview start at the match. The preview player seeks to `start` (video `currentTime`, or a `?t=` seek on the preview endpoint). Copy-timecode formats `start` as `HH:MM:SS.mmm`, with true frame-accurate timecode (`HH:MM:SS:FF`) requiring the clip's fps from ffprobe.

Rationale: the engine is already time-stamped; this is surfacing and seeking, not new analysis.

### 6. OCR via Apple Vision, transcripts via whisper.cpp, both offline

- **OCR:** Apple's Vision text recognizer through the `ocrmac` Python wrapper. It is on-device, free, high quality on Apple Silicon, and needs no model download. Sample frames at a modest rate (for example roughly 1 fps, or on scene changes), recognize text, store text and timestamp in the sidecar. Tesseract is the fallback only if Vision is unavailable.
- **Transcripts:** whisper.cpp via `pywhispercpp` with a small model, Metal-accelerated and fully offline. Store transcript segments with start and end times.

Rationale: both are the strongest free on-device options for this platform, MIT or system-provided, and keep footage local. Cloud speech and cloud OCR are excluded by the privacy constraint.

### 7. Memory: new passes run as separate index stages, never beside the resident model

OCR and transcription run during indexing as their own stages, not while the Qwen search model is resident. The search server loads the model; the indexer does its passes without holding the search model in memory at the same time.

Rationale: `qwen2b` was chosen to fit 24GB. Loading Whisper next to the resident Qwen model risks blowing the ceiling. Sequencing the passes keeps peak memory bounded.

### 8. Export: reliable folder first, richer import list best-effort

- **Folder export:** the backend gathers selected source files into a destination folder, as copies or macOS aliases, at a server-side path (typed or configured, guarded like the existing `_safe_media_path`). This is the reliable path.
- **Import list:** generate FCPXML with each clip's in and out points, since both DaVinci Resolve and Premiere can import it. Treated as best-effort because FCPXML fidelity varies across NLE versions.

Rationale: a folder of files always works; the timecoded import list is the nicer path where the editor's NLE cooperates. The browser cannot write arbitrary local folders, so the backend performs the write.

### 9. API surface: extend search, add focused endpoints

- Extend `/api/search` with `folder`, filter params (`min_dur`, `max_dur`, `after`, `before`, `min_res`), and a `group` flag.
- Add `/api/folders` (scope list), `/api/search_image` (multipart upload), `/api/similar`, `/api/highlights`, `/api/search_text` (OCR and transcript, lexical), `/api/export`, and `/api/collections` CRUD.
- Extend indexing (a Python step wired into `broll.sh index` and the Re-index button) to fill the sidecar incrementally: metadata, perceptual hash, OCR, transcript, only for files missing those records.

Rationale: keeps the existing scene-search endpoint stable while adding narrow, testable endpoints per capability.

## Risks / Trade-offs

- **Peak memory from Whisper plus Qwen** → Run OCR and transcription as separate index stages, not concurrently with the resident search model; use a small Whisper model.
- **Indexing time balloons** (OCR per frame, transcription per clip) → Sample frames rather than every frame, use a small Whisper model, keep every pass incremental, and keep it an overnight one-time job as today.
- **FCPXML fidelity across DaVinci and Premiere versions** → Ship folder export as the guaranteed path; treat the timecoded import list as best-effort and validate against the editor's actual NLE.
- **Duplicate-grouping false positives** (distinct clips grouped together) → Use a conservative hash and similarity threshold, keep groups expandable, and never hide takes, only collapse them.
- **Shoot-date reliability** → Prefer the container capture date via ffprobe (QuickTime or EXIF creation time); fall back to file mtime and mark it as approximate, since mtime drifts on copy.
- **Backend writes for export** (path traversal) → Reuse the existing footage-root and destination-path guards so the server only reads and writes intended locations.
- **Sidecar can drift from moved or renamed files** → Key records by path as today; a moved file needs re-indexing, consistent with the existing tool behavior. Note this in the how-to.
- **New local dependencies** (`ocrmac`, `pywhispercpp`) → Both are free and offline; pin them and document the one-time model or wheel setup in `broll.sh`.

## Migration Plan

1. Add the sidecar SQLite schema and the durable data dir; create it on first run alongside the existing cache dirs.
2. Add the incremental indexer step (metadata, perceptual hash, OCR, transcript) after the existing vector index, wired into `broll.sh index` and the Re-index button with staged progress.
3. Ship read-only and low-risk features first (folder scope, filters, precise timestamps, image and similarity search, grouping, highlights), which need only metadata and the perceptual hash.
4. Ship OCR and transcript search once their passes are validated on real footage.
5. Ship export and collections.
6. Update `HOWTO.md` and `broll.sh` for the new passes, the extra one-time indexing time, and any new local model or wheel.

Rollback: the sidecar and the new endpoints are additive. Disabling the new UI and endpoints returns the tool to today's scene-only search; ChromaDB and the existing flow are untouched.

## Open Questions

- Whisper model size (base versus small): the quality, speed, and memory trade-off should be settled by testing on the editor's real footage, the same way Phase 0 validated the scene model.
- OCR frame sampling: fixed rate versus scene-change sampling, tuned to how much on-screen text the footage actually carries.
- Primary import-list target: the build plan names DaVinci, so confirm the editor's main NLE and target its import format first.
- Whether and when to add a unified search mode that merges scene, on-screen text, and spoken-word hits into one ranked list.
- Copy-timecode format: frame-accurate `HH:MM:SS:FF` needs per-clip fps from ffprobe; confirm whether millisecond precision is enough for the editor's workflow.
