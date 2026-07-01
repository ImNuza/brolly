## 1. Foundation: storage and indexer

- [ ] 1.1 Add a durable data dir (for example `~/.sentrysearch/broll_data`), separate from the disposable thumb and preview cache, and create it on startup in `lifespan`.
- [ ] 1.2 Create the SQLite sidecar schema and a small access module: `files`, `segments` (FTS5), `collections`, `collection_members`, `favorites`, plus connection and migration helpers.
- [ ] 1.3 Add an incremental indexer step (Python) that runs after `sentrysearch index`, walks the footage, and skips files that already have sidecar records.
- [ ] 1.4 Wire the indexer into `broll.sh index` and `/api/reindex`, and extend `reindex_status` and `/api/status` to report the new pass stages (metadata, phash, ocr, transcript).

## 2. Clip metadata and perceptual hash

- [ ] 2.1 In the indexer, probe each clip with ffprobe for duration, capture date (fall back to mtime and mark it approximate), and resolution; store in `files`.
- [ ] 2.2 Compute a perceptual hash from a representative frame per clip and store it in `files`.
- [ ] 2.3 Backfill metadata and hashes for already-indexed footage incrementally.

## 3. Folder-scoped search

- [ ] 3.1 Add `GET /api/folders` returning the subfolders that contain at least one indexed clip.
- [ ] 3.2 Add a `folder` parameter to `/api/search` that restricts hits to source paths under the chosen subfolder, defaulting to the whole library.
- [ ] 3.3 Frontend: a folder-scope control populated from `/api/folders`, passed into the search request.
- [ ] 3.4 Verify scoping to a subfolder, the whole-library default, and the empty-scope message on real footage.

## 4. Result filters

- [ ] 4.1 Add filter parameters (`min_dur`, `max_dur`, `after`, `before`, `min_res`) to `/api/search`, joining hits to `files` metadata to apply them.
- [ ] 4.2 Frontend: length, date, and resolution controls with a clear-all action, combined with the active query.
- [ ] 4.3 Verify each filter, a filter combined with a scene query, and clearing filters.

## 5. Precise timestamps

- [ ] 5.1 Group multiple hits from the same file into a best matched range plus secondary ranges in the `/api/search` response.
- [ ] 5.2 Frontend: make the preview seek to the matched start (video `currentTime` or a `?t=` seek) instead of the clip head.
- [ ] 5.3 Add copy-timecode as `HH:MM:SS.mmm`, probing fps with ffprobe for frame-accurate `HH:MM:SS:FF` where available.
- [ ] 5.4 Verify the preview starts at the match and the timecode copies correctly.

## 6. Image and similarity search

- [ ] 6.1 Add an image-embedding path using the existing Qwen embedder and `POST /api/search_image` (multipart) that embeds the image and queries the store.
- [ ] 6.2 Add `/api/similar` that queries the store with a matched chunk's stored vector.
- [ ] 6.3 Reject unsupported image formats with a clear error and no search.
- [ ] 6.4 Frontend: image upload or drop, plus a "find similar" action on each result.
- [ ] 6.5 Verify image queries rank by visual similarity, find-similar returns related clips, and nothing is uploaded off the machine.

## 7. Duplicate and best-take grouping

- [ ] 7.1 Over-fetch candidates and group them by perceptual-hash Hamming distance refined by embedding cosine similarity, collapsing to the highest-scoring representative with a take count.
- [ ] 7.2 Add a `group` flag to `/api/search` that returns groups with their members.
- [ ] 7.3 Frontend: show the collapsed representative with an expand-to-compare action.
- [ ] 7.4 Verify grouping, expansion, the no-duplicates case, and representative selection.

## 8. Highlights

- [ ] 8.1 Add `/api/highlights` that ranks a folder's clips by distance from the folder's embedding centroid, handling folders too small to rank.
- [ ] 8.2 Frontend: a highlights view for a folder or the whole library that needs no text query.
- [ ] 8.3 Verify distinctiveness ordering and small-folder handling.

## 9. OCR text search

- [ ] 9.1 Add an OCR pass to the indexer: sample frames, recognize text with `ocrmac` (Apple Vision), and store text with its timestamp in `segments` (FTS5), skipping clips already done, all on-device.
- [ ] 9.2 Add `/api/search_text` with `source=ocr` that runs an FTS query and returns clips with their matching timestamps, ranked.
- [ ] 9.3 Frontend: an on-screen-text search mode whose results point to the moment.
- [ ] 9.4 Verify text is captured with its timestamp, clips without legible text are skipped, search lands on the right moment, and nothing is uploaded.

## 10. Transcript search

- [ ] 10.1 Add a transcription pass with `pywhispercpp` (small model) over each clip's audio, storing segments with start and end times in `segments` (FTS5), skipping done clips, on-device, and run as a separate stage from the resident search model.
- [ ] 10.2 Extend `/api/search_text` with `source=speech` returning clips with segment timestamps, ranked.
- [ ] 10.3 Frontend: a spoken-words search mode whose preview starts at the matching segment.
- [ ] 10.4 Verify speech is transcribed with timing, silent or music-only clips are skipped, phrase search jumps to the line, and nothing is uploaded.

## 11. Editor export

- [ ] 11.1 Add `POST /api/export` folder mode that gathers selected files (copy or macOS alias) into a guarded destination path, with an empty selection as a no-op that prompts the user.
- [ ] 11.2 Add an import-list mode that generates FCPXML with in and out points for the selection (best-effort).
- [ ] 11.3 Frontend: multi-select on results plus an export tray for folder or list.
- [ ] 11.4 Verify folder export, import-list import into the editor's NLE, and the empty-selection prompt.

## 12. Collections and favorites

- [ ] 12.1 Add `/api/collections` CRUD (create, list, open, add member, remove member, delete) backed by the sidecar, with members storing file and optional timecode.
- [ ] 12.2 Add a built-in favorites collection with a one-click toggle and a favorited state shown on results.
- [ ] 12.3 Frontend: a collections sidebar, an add-to-collection action on results, and opening a collection with the same result actions.
- [ ] 12.4 Verify create and add, persistence across restart, remove and delete, and favorites.

## 13. Packaging and docs

- [ ] 13.1 Add `ocrmac` and `pywhispercpp` (and any wheels or models) to `broll.sh setup`, and document the one-time download.
- [ ] 13.2 Update `HOWTO.md` for the new indexing passes, the extra one-time indexing time, and the new features.
- [ ] 13.3 Update `broll.sh index` to run the extended incremental passes with staged progress.

## 14. End-to-end verification on real footage

- [ ] 14.1 Re-index a real sample and confirm each pass fills the sidecar incrementally.
- [ ] 14.2 Run the editor's real queries across scene, on-screen-text, and spoken-word modes, confirming quality and that memory stays within the 24GB budget.
- [ ] 14.3 Run `openspec validate "add-tier-1-and-2-features"` and confirm the change is archive-ready.
