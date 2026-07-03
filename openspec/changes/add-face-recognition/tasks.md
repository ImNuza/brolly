# Tasks: add-face-recognition

Each milestone ends with an independent spec-and-quality review, verification on the real 401-clip library where applicable, and its own commit.

## 1. Dependencies and model spike (M0)

- [x] 1.1 Add `insightface>=1.0.1` and `onnxruntime` to the `webui` extra in pyproject.toml, run `uv lock` + `uv sync --extra webui`, and resolve the `protobuf<7` vs onnx constraint (pin onnx if needed, documenting the pin). Resolved with no pin: onnx 1.22.0 accepted protobuf 6.33.6 under the repo's `<7` cap
- [x] 1.2 Trigger the one-time buffalo_l download (326MB to `~/.insightface/models/`) via `FaceAnalysis(allowed_modules=["detection", "recognition"])` and confirm a second load works with the network off. Downloaded (325MB on disk); cached reload takes 0.3s
- [x] 1.3 Spike sanity check: embed two Cordillia Tan reference photos from `docs/face/Cordillia Tan/` plus one unrelated face, confirm same-person cosine similarity is clearly above different-person similarity, and note the observed values for threshold calibration. Went further: all five references pairwise 0.598-0.709; other people in footage below 0.18; her actual footage appearance 0.794, visually confirmed; values recorded in design.md
- [ ] 1.4 Commit milestone 0

## 2. Sidecar schema and face index pass (M1)

- [x] 2.1 Tests first (sidecar): `faces` table insert/read helpers, `persons`/`person_photos` CRUD with delete cascade, `faces_done` mark/check, and the migration adding tables and column idempotently to an existing database
- [x] 2.2 Tests first (pass): `run_faces` with a monkeypatched `_detect_faces` fake covering incremental skip, per-file failure isolation (one raising clip leaves it unmarked and continues), clip with no faces still marked done, bare-row insert never clobbering metadata, `progress_cb(stage="faces")`, and the det-score/min-size floors dropping weak detections
- [x] 2.3 Implement sidecar additions: `faces` table with file index, `persons` and `person_photos` tables, `faces_done` via `_PER_PASS_TRACKING_COLUMNS`, and the new helpers
- [x] 2.4 Implement `run_faces` in indexer_extra.py: 2.0s frame sampling at 1280px extraction width, `_detect_faces` seam wrapping FaceAnalysis (lazy, loaded at most once per call), normalized bbox + L2-normalized embedding storage, appended to `main()` after speech (plus the "faces" stage in app.py's reindex pipeline, per design D3)
- [x] 2.5 Independent spec-and-quality review of milestone 1; fix findings. Verdict was FIX-FIRST with six should-fixes, all addressed: bbox corners now clamp onto the frame before normalizing (the one durable-data bug), `_detect_faces` gained direct tests with a stub analyzer including the clamp case, the three `main()` orchestration tests now patch and assert the faces pass, a two-run no-duplicates test and a frame-width/interval wiring test were added, and the stale "final stage" and migration docstrings were corrected. Suite: 326 passed
- [x] 2.6 Verify on the real library: run the faces pass over BRolls (401 clips), record runtime and detection counts, confirm a re-run skips everything. Full pass: 401/401, 0 failed, 2,920 detections across 327 clips, 2,395s (~6s per 4K clip, extraction-dominated); incremental re-run: 401/401 skipped in 0.75s; stored invariants verified (bboxes within [0,1], min det_score 0.501, every embedding 2,048 bytes)
- [x] 2.7 Commit milestone 1

## 3. Person library API (M2)

- [x] 3.1 Tests first: `POST /api/persons` multipart with a fake face engine covering successful enrollment, per-photo skip reporting, zero-usable-photos 400, same-name enrollment merging into the existing person, and RGBA/grayscale photo conversion; `GET /api/persons` listing; `POST /api/persons/{id}/photos` extending and recomputing the mean; `DELETE /api/persons/{id}` cascading (17 tests, red first)
- [x] 3.2 Implement the person endpoints in app.py: in-memory photo decode, largest-face selection, per-photo embeddings plus normalized mean, small JPEG crop stored for display, lazy resident FaceAnalysis shared by all face endpoints
- [x] 3.3 Independent spec-and-quality review of milestone 2; fix findings. Verdict was FIX-FIRST with one blocker and four should-fixes, all addressed: empty-byte uploads are guarded (cv2.imdecode raises on an empty buffer; previously a 500 that orphaned a half-created person), the enrollment endpoints became sync handlers so first-touch model loads run in the threadpool instead of blocking the event loop, cleanup of a failed new enrollment now catches any exception, add-photos backfills a missing display crop, and new tests pin the failed-re-enroll and failed-add-photos guards, name trimming, plus the real _embed_photo_faces seam (RGBA decode, largest-first, crop bytes, empty-buffer regression). Suite: 349 passed
- [x] 3.4 Verify with the real model: enroll Cordillia Tan through the API from `docs/face/Cordillia Tan/` and confirm all five photos embed (any skips visible in the response). All 5 used, 0 skipped, 5 per-photo embeddings plus a 2,048-byte mean stored, and the served crop visually confirmed as her portrait
- [x] 3.5 Commit milestone 2

## 4. Face search API (M3)

- [x] 4.1 Tests first: `GET /api/search_face` over seeded faces rows covering grouping by file with per-file matched timestamps, ranking by best score, `min_sim` narrowing, empty result when nothing clears the threshold, and standard filters combining; `POST /api/search_face_photo` covering the no-detectable-face 400 and the match path (11 tests, red first; 2 guard tests added post-review)
- [x] 4.2 Implement matching and endpoints: numpy cosine (dot product over pre-normalized embeddings) across the faces table, grouped into the `_build_result` card shape with `source: "face"` and presence spans as `ranges` chips (per amended design D5), filters via `_hit_passes_filters`
- [x] 4.3 Independent spec-and-quality review of milestone 3; fix findings. Verdict was SHIP with no code defects; landed its commit-worthy findings anyway: swept the stale `matched` wording from task 4.2 and design D6 to match amended D5, pinned the empty-faces-table and NULL-reference-embedding guards with tests, made the span-merge test seed out of chronological order, asserted face results carry no `matched` key, and exercised a non-folder filter. Suite: 362 passed
- [x] 4.4 Smoke test on real footage: search the enrolled Cordillia Tan, confirm her clips return with sensible timestamps, and note false positives/negatives for calibration. 48 clips at min_sim 0.5 (scores 0.50-0.80) with clean presence spans; photo search agrees with person search; visual spot-checks both true positives, including the top hit (her presenting in front of a slide bearing her name, 0.801) and the weakest hit (her TikTok profile shown on a TV in frame, 0.473, a screen-within-screen catch); zero false positives observed down to min_sim 0.3
- [x] 4.5 Commit milestone 3

## 5. People UI mode (M4)

- [x] 5.1 Tests first: any response-shape contracts the UI depends on that are not yet covered (person list fields, search_face result fields). Already pinned by the M2/M3 suites: person list field shape and blob exclusion, crop route status codes, search_face envelope with per-result `source: "face"`, ranges-not-matched, and strictness narrowing; no new contracts were introduced by the UI, so no redundant tests added
- [x] 5.2 Implement the People mode in index.html: fourth mode button, persons rail with face crops and names, enroll modal (name + multi-file picker), add-photos via same-name re-enroll, delete action, find-from-photo upload, strictness select (strict/normal/loose mapped to `min_sim`), person-click search rendering standard cards with presence-span range chips, live name filtering of the rail, find-similar hidden on face results; `escapeHtml` on all user text; no console.log, no emojis
- [x] 5.3 Verify in the browser against the real library: enroll flow, browse Cordillia Tan's clips, photo search, strictness change, delete person. Driven through the running app with the real model and sidecar: person-chip search returned her 24 top clips (scores 0.79-0.80, matching the API smoke test), strictness change re-ran the search, photo search from a real frame worked, the enroll modal enrolled a scratch person through the actual file input (DataTransfer) and the rail refreshed, chip delete removed them after confirm, live name filter narrowed and restored the rail, her crop serves 200, and the console showed zero errors
- [x] 5.4 Independent spec-and-quality review of milestone 4; fix findings. Verdict was FIX-FIRST with five should-fixes, all landed and re-verified live: filter changes now re-run the displayed face search (person or photo), the last searched photo is retained so strictness re-runs it too, the enroll path has a reentrancy guard against double-Enter, dropping a photo on the search field in People mode routes to face search instead of scene search, and the rail filter re-syncs from the input on mode re-entry; plus delete now checks the response and long names ellipsize. XSS audit found no new unescaped surface
- [x] 5.5 Commit milestone 4

## 6. Packaging, docs, calibration, and final verification (M5)

- [ ] 6.1 brolly.sh: confirm `index` runs the faces stage via indexer_extra and that `setup` installs the new deps; adjust output text if a stage list is printed
- [ ] 6.2 HOWTO.md: add the People feature section covering what it does, the one-time 326MB model download, the non-commercial research license note for the face model weights, and a troubleshooting row (model download failed / person gets no matches)
- [x] 6.3 Calibrate `FACE_MATCH_THRESHOLD` and the detection floors against the real library using the Cordillia Tan enrollment; record the chosen defaults and observed similarity ranges in design.md. Calibration surfaced and fixed a real design flaw: matching against the normalized mean embedding both inflated impostor scores (0.377 vs a true 0.361) and diluted hard poses (a genuine head-tilted-back appearance scored 0.395, a false negative at the default), so D5 was amended to max-over-photo-embeddings, recovering three additional true-positive clips (54 at the 0.4 default, verified zero false positives) while the impostor band stays below 0.4. Defaults kept: threshold 0.4, strict 0.5, loose 0.3, floors unchanged. Full measurements recorded in design.md
- [ ] 6.4 Full end-to-end verification on the 401-clip library: incremental reindex including faces, enroll, search by person, search by photo, filters combined, delete person, full test suite green
- [ ] 6.5 Independent final review across the whole change; fix findings
- [ ] 6.6 Commit milestone 5
- [ ] 6.7 Archive the change (sync specs to main) once verified
