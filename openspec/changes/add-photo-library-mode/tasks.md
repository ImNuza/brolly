## 1. Isolation and schema

- [ ] 1.1 Document worktree + conf for photo dev (`brolly-photos`, port 8757, separate `BROLL_DATA` under T7 `brolly-index-photos-test`) so video index data is never opened
- [ ] 1.2 Add `media_type` (video|photo) to sidecar `files` with migration defaulting existing rows to `video`
- [ ] 1.3 Add photo file discovery helper (jpg/jpeg/png required; heic best-effort; arw skip or preview-only later)

## 2. Photo indexing pipeline

- [ ] 2.1 Implement photo scene embed stage: one `embed_image` vector per still into a photo-specific Chroma collection
- [ ] 2.2 Implement photo metadata stage (dimensions, EXIF date when present, phash, folder, `media_type=photo`)
- [ ] 2.3 Implement photo faces stage (InsightFace on still; incremental; no Qwen load)
- [ ] 2.4 Implement optional photo OCR stage (default off; whole-image text; ocr_done marks only after real process)
- [ ] 2.5 Wire CLI/orchestrator entry (`brolly.sh` and/or module) to index a photo folder with OCR/speech flags (speech no-op for photos)

## 3. Search and API

- [ ] 3.1 Photos-mode scene search against photo collection only
- [ ] 3.2 Photos-mode face search / person_clips inventory limited to photo files
- [ ] 3.3 Photos-mode OCR text search over photo segments
- [ ] 3.4 Image-as-query search in Photos mode returns stills
- [ ] 3.5 Serve photo results without requiring video preview (file or image preview route)

## 4. UI (BrollyPhotos mode)

- [ ] 4.1 Add Video | Photos mode switch; persist session preference
- [ ] 4.2 Hide speech and video-only controls in Photos mode
- [ ] 4.3 Photo result cards (still thumb, no scrubber/ranges)
- [ ] 4.4 Browse faces works for photo detections in Photos mode
- [ ] 4.5 Person export dialog works for photo matches (copy/hardlink/zip)

## 5. Verification on brollyPhotosTest

- [ ] 5.1 Index `/Volumes/T7 Shield 1/brollyPhotosTest` with isolated `BROLL_DATA` (scene + faces; OCR off)
- [ ] 5.2 Confirm scene text search returns relevant JPGs
- [ ] 5.3 Confirm Browse faces shows groups and crops load when root is tracked
- [ ] 5.4 Confirm person name + export copies matching JPGs to a temp folder on T7
- [ ] 5.5 Confirm video checkout's `BROLL_DATA` / indexer process was not written or killed by this work
- [ ] 5.6 Unit tests for media_type migration, photo walk, and search filter isolation

## 6. Docs

- [ ] 6.1 HOWTO: Photos mode, formats, separate index location, test folder example
- [ ] 6.2 AGENTS.md: photo media_type + isolation rules for concurrent video index
