## Context

See proposal.md for motivation. Today indexing walks only `.mp4`/`.mov`, scene vectors are chunked with timestamps, and the web UI assumes video previews. Photos already enter the system as query/enrollment images only. A concurrent 1.13 TB video index may be running in another checkout; all photo work MUST use a separate tree and `BROLL_DATA`.

Verification footage for implementation: `/Volumes/T7 Shield 1/brollyPhotosTest` (268 `.JPG` under `jpg/`). Suggested data dir: `/Volumes/T7 Shield 1/brolly-index-photos-test`.

## Goals / Non-Goals

**Goals:**

- Media mode Video | Photos in the UI, with Photos hiding speech and video-only controls.
- Index stills: scene (1 vector/file), metadata, faces, optional OCR.
- Formats v1: jpg/jpeg/png; heic when decode works; arw only via explicit preview path or skipped with a clear reason.
- No cross-ranking of photo vectors into Video-mode scene search.
- Safe parallel development: second worktree + separate `BROLL_DATA`.

**Non-Goals:**

- Full RAW color pipeline for ARW.
- iCloud Photos / Apple Photos library integration.
- CapCut hand-off for stills.
- Speech/transcripts on images.
- Merging video and photo person libraries across modes in v1 (shared persons table is OK if media_type filters exports and search; do not require dual enroll).

## Decisions

### D1: Media kind on sidecar rows, not a second app binary

Add `media_type` (`video` | `photo`) on `files` (and filter faces/segments by file). One FastAPI app, mode switch sets a client + server filter default.

**Alternatives:** separate process/port only for photos. Rejected for ops cost; isolation is via `BROLL_DATA` and worktree instead.

### D2: Separate Chroma collection (or model+kind suffix) for photos

Photo embeddings live in a collection distinct from video chunks (e.g. local model slug including `photo` or metadata + dedicated collection name). Video-mode search opens only the video collection.

**Alternatives:** single collection with metadata filter only. Riskier if any query path forgets the filter.

### D3: Photo scene embed reuses LocalEmbedder.embed_image

No video chunker. Index path: decode → embed_image → upsert one vector per path with `start_time=0`, `end_time=0` (or omit ranges in API for photos).

### D4: Photo index orchestrator

Either extend `indexer_extra` + a `sentrysearch`-like photo embed CLI step, or `python -m webui.indexer_photos` for vectors+sidecar in one process with staged unload. Prefer staged passes matching video (vectors process, then metadata/faces/ocr) so RAM budget habits stay familiar.

### D5: Format policy

| Format | v1 |
|--------|-----|
| jpg/jpeg/png | required |
| heic | best-effort decode; skip if unavailable |
| arw | skip or embedded preview only; never claim full RAW |

### D6: Test isolation

Document and use:

```text
Checkout: .../brolly-photos (worktree)
BROLL_FOOTAGE=/Volumes/T7 Shield 1/brollyPhotosTest
BROLL_DATA=/Volumes/T7 Shield 1/brolly-index-photos-test
BROLL_MODEL=qwen2b
BROLL_PORT=8757
```

Never point this at the video run's data dir.

### D7: UI

- Mode toggle near search modes.
- Photo cards: image thumb via `/api/file` or a static image route; no scrubber.
- Speech mode hidden in Photos.
- Person export already supports copy/hardlink/zip; ensure face match inventory includes photo paths.

## Risks / Trade-offs

- **[Risk] Concurrent disk load on T7** → Mitigation: small test set first; full `attn hse/photos` only after video job finishes or on another volume.
- **[Risk] HEIC/ARW decode failures** → Mitigation: skip + count; don't fail batch.
- **[Risk] Shared persons across modes confuses users** → Mitigation: search/export always respect media mode filter.
- **[Risk] Implementing in the video indexing checkout** → Mitigation: worktree only; do not restart the video indexer process.

## Migration Plan

- Existing video libraries: default `media_type=video` for all current rows (migration on open).
- No forced re-index of video.
- Photos require an explicit Photos-mode index of a photo folder.

## Open Questions

- Whether a single "All media" search is ever wanted (default no for v1).
- Whether ARW embedded-preview is worth day-1 or strictly post-v1 (default post-v1; test folder is JPG-only).
