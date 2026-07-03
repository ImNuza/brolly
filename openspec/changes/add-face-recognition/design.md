# Design: add-face-recognition

## Context

Brolly indexes a personal b-roll library (currently 401 clips, 1.28 hours, avg 11.5s per clip) through staged passes: vectors (Qwen3-VL embedder via sentrysearch), then metadata, OCR, and speech in `webui/indexer_extra.py`, all recorded in the SQLite sidecar (`webui/sidecar.py`). Search endpoints in `webui/app.py` share a result shape built by `_build_result()` and a guard, `_safe_media_path()`, that confines file access to the footage root. The single-page UI switches search modes via `data-mode` buttons and renders everything through one `render()` function.

The Tier 1 and 2 design explicitly deferred face recognition. This change adds it as the next pass and search mode. Deployment targets: the editor's MacBook M5 Pro 128GB (primary) and the developer's MacBook M4 Pro 48GB. The original 24GB ceiling no longer binds, but the discipline it forced (each heavy pass runs as its own stage, never stacked on the Qwen embedder) is kept: it costs nothing and keeps Brolly usable on smaller machines.

Reference photos for the real-footage verification are provided at `docs/face/Cordillia Tan/` (five PNG screenshots from non-BRolls video sources, so verification is cross-domain).

## Goals / Non-Goals

**Goals:**

- Index every face appearance in the library fully on-device: embeddings, timestamps, bounding boxes in the sidecar.
- Enroll named persons from a few reference photos; manage them (list, extend with more photos, delete).
- Search clips by enrolled person or by an ad-hoc photo, with timestamps, tunable match strictness, and the standard result filters.
- Incremental and resilient passes (skip done files, one bad clip never aborts a batch), matching `run_ocr`/`run_speech` exactly.
- Zero network at inference; the only network event is the one-time model download.

**Non-Goals:**

- Face clustering or auto-discovery of unlabeled people (browse "unknown person 3"): future work; the `faces` table stores what it needs to add this later.
- Tracking or re-identification across frames within a clip; independent per-frame detections are sufficient at 2s sampling.
- Age, gender, or landmark attributes; those buffalo_l sub-models are not even loaded.
- Renaming a person (delete and re-enroll covers v1; the schema does not preclude adding rename later).
- Any cloud fallback.

## Decisions

### D1: InsightFace buffalo_l over CompreFace, Faceplugin, dlib, DeepFace, and Apple Vision

buffalo_l (SCRFD-10GF detection + ArcFace ResNet50@WebFace600K recognition, 512-d embeddings) via `insightface` + `onnxruntime`, CPU execution provider.

- Note the detector is SCRFD-10GF, RetinaFace's successor from the same lab; docs often conflate the two names.
- insightface 1.0.1 ships a pure-Python wheel (the old Cython build pain is gone); the dependency set resolves to prebuilt wheels on macOS arm64 (verified by dry-run on the dev machine).
- Production precedent: Immich's face recognition uses this exact model pack.
- Only the detection and recognition modules are loaded (`FaceAnalysis(allowed_modules=["detection", "recognition"])`), skipping genderage and landmark models.
- Alternatives rejected: CompreFace is Apache-2.0 but a Docker/Java REST service, the wrong shape for an embedded index pass; Faceplugin's repo has no explicit FOSS license and pitches commercial licensing; dlib/face_recognition is dated (128-d, weaker accuracy); DeepFace drags TensorFlow; Apple Vision (the ocrmac pattern) has no public identity-embedding API.
- CPU execution provider only: at ~2,300 sampled frames per full pass, CPU finishes in minutes; the CoreML EP adds failure modes without a needed win.

**LICENSE:** the InsightFace code is MIT, but the pretrained buffalo_l weights are for non-commercial research use only. That is acceptable for this internal tool and is flagged in HOWTO.md; any future productization of Brolly MUST replace or relicense the face models before shipping.

### D2: Storage schema (sidecar, additive)

- `faces` table: `id INTEGER PRIMARY KEY, file TEXT, t REAL, x REAL, y REAL, w REAL, h REAL, det_score REAL, embedding BLOB`, with an index on `file`. Bbox stored normalized (fractions of frame width/height) so it is resolution-independent. Embeddings are 512 float32 (2KB), L2-normalized before storing so cosine similarity is a plain dot product later. Plain table, not FTS5 (nothing lexical here).
- `persons` table: `id INTEGER PRIMARY KEY, name TEXT UNIQUE, created_at TEXT, embedding BLOB, crop BLOB`. `embedding` is the L2-normalized mean of the per-photo embeddings; `crop` is a small JPEG face crop for the People UI.
- `person_photos` table: `id INTEGER PRIMARY KEY, person_id INTEGER, embedding BLOB, added_at TEXT`. Kept so the mean can be recomputed exactly when photos are added, and to enable per-photo max matching later if the mean proves too blunt.
- `faces_done` column on `files`, added by extending `_PER_PASS_TRACKING_COLUMNS`, reusing the existing PRAGMA-checked ALTER TABLE migration. Everything is additive; a rollback simply leaves tables an older build ignores.

At current scale this is roughly 5k-15k face rows (10-30MB); loaded per query as a numpy matrix in tens of milliseconds, so no in-memory cache or ANN index is needed. Brute-force cosine is the deliberate choice; revisit only if the library grows by orders of magnitude.

### D3: run_faces mirrors run_speech

`run_faces(root, progress_cb)` in `indexer_extra.py`: walk files, skip `is_faces_done`, per-file try/except with stderr skip logging, bare-row insert before `mark_faces_done` (never clobbering other passes' data), `progress_cb(stage="faces", ...)`, and the model loaded lazily at most once per call (the Whisper pattern), so a nothing-to-do run never pays the load. Frames are sampled every `FACE_FRAME_INTERVAL_SEC = 2.0` seconds (same cadence as OCR) but extracted at `_FACE_FRAME_WIDTH = 1280` (vs OCR's 640): detection needs more pixels than text recognition to catch small background faces in 4K footage. Detections below `FACE_MIN_DET_SCORE = 0.5` or smaller than `FACE_MIN_SIZE_FRAC = 0.03` of frame height are dropped to keep blurry background faces from polluting matches; both are module constants tuned during real-library verification. The pass appends to `indexer_extra.main()` after speech and to `_run_reindex()` in app.py as stage "faces", so `brolly.sh index` and the UI reindex button pick it up with no launcher changes.

The pass never loads the Qwen model. Its own footprint (onnxruntime + buffalo_l) is well under 1GB.

### D4: Enrollment is multipart upload; the largest face wins; same-name enrolls merge

`POST /api/persons` accepts `name` plus one or more image files (multipart, like the existing `/api/search_image`; `python-multipart` is already a dependency). Photos are decoded in memory (`cv2.imdecode` with `IMREAD_COLOR`, which collapses alpha and grayscale inputs to BGR: the provided reference photos are RGBA PNGs), never written to disk by the app. Per photo: detect, consider only the most prominent (largest) face, and skip the photo when that face is below the detection floor (never falling back to a smaller background face, which could silently enroll the wrong person). Photos with no usable face are reported back as skipped, not fatal; zero usable photos across the request is a 400. Re-enrolling an existing name adds photos to that person and recomputes the mean, mirroring `create_collection`'s use-that-one behavior. A small JPEG crop from the first usable photo is stored for the UI. `GET /api/persons` lists `{id, name, created_at, photo_count}`; `POST /api/persons/{id}/photos` extends; `DELETE /api/persons/{id}` removes the person, its photos, and its crop. Enrollment uses the resident FaceAnalysis instance held by the app (loaded lazily on first face endpoint use), not a per-request load.

Privacy: only embeddings and one small crop persist; original photo bytes are discarded after the request. Deleting a person removes everything derived from their photos. The unlabeled `faces` table is independent of persons and untouched by person deletion.

### D5: Search endpoints reuse the text-search response shape

- `GET /api/search_face?person_id=<id>&min_sim=<float>&n=<int>` plus the standard filter params (`folder`, `min_dur`, `max_dur`, `after`, `before`, `min_res`).
- `POST /api/search_face_photo` (multipart photo, same params) for find-this-person-from-a-photo without enrolling.
- Matching: each stored detection scores as the MAX cosine over the person's per-photo reference embeddings (photo search has exactly one), keeping detections with score >= `min_sim` (default `FACE_MATCH_THRESHOLD = 0.4`, calibrated during verification); group by file. Max-over-photos replaced the original query-the-normalized-mean design during milestone 5 calibration, on measured evidence: normalizing the averaged embedding inflates every similarity by 1/||mean|| (an impostor's best detection scored 0.377 via the mean but only 0.361 via max), while the mean dilutes hard poses (a real head-tilted-back appearance scored 0.395 via the mean, a false negative at the default threshold, but 0.460 via max against the pose-closest reference photo). The stored mean remains as a fallback for a person with no per-photo rows and for the UI crop pairing, and the extra dot products are negligible (photos x detections is a tiny matmul). Within a file, consecutive matched detections merge into presence spans (gap <= `FACE_SPAN_MERGE_GAP_SEC`, slightly over the 2s sampling interval), so ten seconds on screen is one clickable range, not five chips; each span's score is its best detection. Spans go into the standard `ranges` list (best score first, primary = best span) via `_build_result`, NOT into the text-search `matched` array: the existing renderer treats `matched` entries as text snippets, while `ranges` chips render and seek natively, so `render()` needs no new card type. Each result and the response carry `source: "face"` (the UI uses it to hide find-similar, which cannot resolve face timestamps to vector chunks). Response: `{query: <person name or photo filename>, source: "face", results: [...]}`. Filters reuse `_hit_passes_filters`. `_safe_media_path` continues to guard every media path served (thumbs, previews); enrollment and photo search take uploads, so no new client-path surface is added.

### D6: People UI mode

A fourth mode button (`data-mode="people"`). The mode shows a persons rail (face-crop chips with names, from `GET /api/persons`), an enroll control (name + multi-file picker in a small modal, following the collection-modal pattern), a find-from-photo upload button, and a strictness select (strict 0.5 / normal 0.4 / loose 0.3 mapped to `min_sim`). Clicking a person chip fetches their clips and renders standard cards whose presence spans arrive as clickable `ranges` chips (see amended D5). The search input filters the persons rail by name in this mode. All user text goes through `escapeHtml()`; no console.log; no emojis.

### D7: Model distribution and first run

buffalo_l (326MB) auto-downloads to `~/.insightface/models/buffalo_l` on first use, matching the Whisper and Qwen download-once precedent. If the download is impossible (offline first run), the faces pass fails its model load with a clear stderr message, leaves every file unmarked, and the other passes are unaffected; the next online run picks up where it left off. HOWTO.md documents the one-time download, the license restriction, and that everything after the download is fully offline.

### D8: Testing seams

- `_detect_faces(frame_path) -> list[(bbox, det_score, embedding)]` in `indexer_extra.py` wraps the FaceAnalysis call, the exact seam pattern of `_recognize_frame_text`; pass tests monkeypatch it with deterministic fakes and never download models.
- App endpoint tests monkeypatch the app-level face engine (enrollment/photo search embedding) and seed `faces` rows directly in the sidecar via the tmp `BROLL_DATA` fixture; TestClient runs without lifespan, so nothing heavy loads, matching `test_app.py`'s existing fixtures.
- Real-model behavior is covered by the milestone verification on the actual library (enroll Cordillia Tan from `docs/face/`, confirm her clips return), not by unit tests.

## Risks / Trade-offs

- [protobuf pin conflict: repo pins `protobuf<7`, current onnx prefers 7] → Milestone 0 runs the uv lock first and pins a compatible onnx if needed; nothing else builds until the resolve is proven on-machine.
- [2s sampling can miss a person who appears for under ~2 seconds] → Accepted for b-roll (avg clip 11.5s, people on screen for sustained stretches); the interval is one constant, and halving it only doubles a minutes-long pass.
- [Threshold too strict or too loose on real footage] → 0.4 is a starting point from ArcFace practice; calibrated against the Cordillia Tan enrollment during verification, with per-query `min_sim` override and a UI strictness control so a bad default never blocks the user.
- [Small, profile, or masked faces recall poorly] → Detection floors deliberately drop marginal faces to protect precision; documented behavior, revisit floors during calibration.
- [Reference photos from screenshots may embed poorly] → The five provided photos are large, sharp, near-frontal; if verification disagrees, enrollment reports per-photo skips so bad references are visible rather than silent.
- [insightface pulls opencv-python, scipy, scikit-image into the webui extra] → Accepted: all prebuilt wheels; setup stays one `uv sync` command.
- [Model weights are non-commercial research only] → Recorded here and in HOWTO.md; MUST be resolved before any commercial use of Brolly.
- [First run needs network once for 326MB] → Same precedent as Whisper/Qwen model downloads; clear failure message offline, resumes cleanly.

## Migration Plan

1. Add dependencies to the `webui` extra; verify the uv lock resolves (M0 gate).
2. Sidecar migration is additive (two tables plus one flag column) and runs automatically via `init_db()`; existing databases upgrade in place, no backfill needed.
3. First `brolly.sh index` after upgrade downloads buffalo_l once, then runs the faces pass over the whole library incrementally.
4. Rollback: revert the code; the new tables and column are inert to older builds. No destructive step exists.

## Open Questions

None blocking. The match threshold default (0.4) and the detection floors are explicitly provisional until the milestone 5 calibration on the real library; the constants and the calibration step are called out in tasks.md.

**Milestone 0 spike measurements (real photos, real footage, defaults untuned):** the five Cordillia Tan reference photos score 0.598-0.709 pairwise (mean 0.647); faces of other people in sampled footage frames score below 0.18 against her averaged embedding; a clear frontal appearance of her in footage (C1675.MP4) scores 0.794, visually confirmed. One borderline 0.407 came from a small distant face in a crowd frame (C1725.MP4), identity uncertain, so the 0.4 default is plausible but sits near the small-face boundary; milestone 5 calibrates against more of her appearances.

**Milestone 5 calibration (real library, 2,920 detections, one enrolled person):** with max-over-photos matching (adopted during this calibration, see D5), her verified appearances score 0.40-0.80: clear frontal 0.5-0.8, hard poses (head tilted back, near-profile) 0.40-0.47, and a screen-within-screen appearance (her TikTok profile on a TV in frame) 0.45. The strongest wrong-person detection scores 0.361, so the bands separate cleanly at the 0.4 default: 54 clips returned, every visually spot-checked hit a true positive, zero observed false positives. Decision: keep `FACE_MATCH_THRESHOLD = 0.4` (UI Normal), strict 0.5 (drops hard poses and screen-in-screen, keeps only clear appearances), loose 0.3 (admits the impostor band, for recall-at-all-costs digging). Detection floors stay as shipped: FACE_MIN_DET_SCORE 0.5 and FACE_MIN_SIZE_FRAC 0.03 produced no observed junk across the library's 2,920 stored detections (7.3 per clip average, faces found in 327 of 401 clips).
