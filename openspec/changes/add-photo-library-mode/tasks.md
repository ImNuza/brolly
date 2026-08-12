## 1. Isolation and schema

- [x] 1.1 Document worktree + conf for photo dev (`brolly-photos`, port 8757, separate `BROLL_DATA` under T7 `brolly-index-photos-test`) so video index data is never opened
- [x] 1.2 Add `media_type` (video|photo) to sidecar `files` with migration defaulting existing rows to `video`
- [x] 1.3 Add photo file discovery helper (jpg/jpeg/png required; heic/arw skipped in v1)

## 2. Photo indexing pipeline

- [x] 2.1 Implement photo scene embed stage: one `embed_image` vector per still into a photo-specific Chroma collection
- [x] 2.2 Implement photo metadata stage (dimensions, EXIF date when present, phash, folder, `media_type=photo`)
- [x] 2.3 Implement photo faces stage (InsightFace on still; incremental; no Qwen load)
- [x] 2.4 Implement optional photo OCR stage (default off; whole-image text; ocr_done marks only after real process)
- [x] 2.5 Wire CLI/orchestrator entry (`brolly.sh` and/or module) to index a photo folder with OCR/speech flags (speech no-op for photos)

## 3. Search and API

- [x] 3.1 Photos-mode scene search against photo collection only
- [x] 3.2 Photos-mode face search / person_clips inventory limited to photo files
- [x] 3.3 Photos-mode OCR text search over photo segments
- [x] 3.4 Image-as-query search in Photos mode returns stills
- [x] 3.5 Serve photo results without requiring video preview (file or image preview route)

## 4. UI (BrollyPhotos mode)

- [x] 4.1 Add Video | Photos mode switch; persist session preference
- [x] 4.2 Hide speech and video-only controls in Photos mode
- [x] 4.3 Photo result cards (still thumb, no scrubber/ranges)
- [x] 4.4 Browse faces works for photo detections in Photos mode
- [x] 4.5 Person export dialog works for photo matches (copy/hardlink/zip)

## 5. Verification on brollyPhotosTest

- [x] 5.1 Index `/Volumes/T7 Shield 1/brollyPhotosTest` with isolated `BROLL_DATA` (scene + faces; OCR off)
- [x] 5.2 Confirm scene text search returns relevant JPGs
- [x] 5.3 Confirm Browse faces shows groups and crops load when root is tracked
- [x] 5.4 Confirm person name + export copies matching JPGs to a temp folder on T7
- [x] 5.5 Confirm video checkout's `BROLL_DATA` / indexer process was not written or killed by this work
- [x] 5.6 Unit tests for media_type migration, photo walk, and search filter isolation

## 6. Docs

- [x] 6.1 HOWTO: Photos mode, formats, separate index location, test folder example
- [x] 6.2 AGENTS.md: photo media_type + isolation rules for concurrent video index
