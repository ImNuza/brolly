# Proposal: add-face-recognition

## Why

Finding every clip a specific person appears in is a constant editing need (b-roll of the host, a guest, a teammate), and today it means scrubbing footage by hand: Brolly can already search scenes, on-screen text, and spoken words, but people are the missing search axis. The Tier 1 and 2 design explicitly deferred face recognition; this Tier 3 change adds it, fully on-device, now that the pass/sidecar/search architecture it slots into is proven.

## What Changes

- New face indexing pass `run_faces(root)` in `webui/indexer_extra.py`: samples frames at a fixed interval, detects faces with InsightFace buffalo_l (SCRFD-10GF detection + ArcFace 512-d embeddings) via onnxruntime, and stores each detection's embedding, timestamp, bounding box, and detection score in a new sidecar `faces` table. Incremental via a `faces_done` flag, per-file failure isolation, never loads the Qwen model (runs as its own stage after speech).
- Person library: enroll a person by name from reference photos (multipart upload to the local server), storing per-photo face embeddings, a normalized averaged reference embedding, and a small face crop for display. List, add photos to, and delete persons.
- Face search: find clips where an enrolled person appears (each stored detection scored by its best cosine similarity across the person's per-photo reference embeddings, above a tunable threshold; see design D5's calibration amendment), grouped by file with matched timestamps reusing the existing result shape; plus one-off find-this-person-from-a-photo without enrolling. Standard result filters (folder, duration, date, resolution) apply.
- People UI mode in `webui/static/index.html`: enroll from photos, browse the person list, click a person to see their clips, search by photo, delete a person.
- Packaging: `insightface` and `onnxruntime` added to the `webui` extra; documented one-time buffalo_l model download (326MB, cached under `~/.insightface/models/`); `brolly.sh` and `HOWTO.md` updated, including the model license note.

## Capabilities

### New Capabilities

- `person-library`: enroll, list, extend, and delete named persons built from reference photos, stored on-device in the sidecar.
- `face-search`: index face appearances in footage during indexing and search clips by enrolled person or by an ad-hoc photo, returning clips with the timestamps where the person appears.

### Modified Capabilities

None. Existing specs do not enumerate search modes, so adding a face mode changes no existing requirement (`result-filters` applies to face results by reference, not by delta).

## Impact

- Code: `webui/indexer_extra.py` (new pass), `webui/sidecar.py` (new `faces`, `persons`, and `person_photos` tables, `faces_done` column via the existing migration pattern), `webui/app.py` (person CRUD + face search endpoints, "faces" reindex stage), `webui/static/index.html` (People mode), `pyproject.toml` (webui extra), `brolly.sh`, `HOWTO.md`.
- Dependencies: `insightface>=1.0.1` (pure-Python wheel) and `onnxruntime`, pulling opencv-python, onnx, scipy, scikit-image. One compatibility check: the repo pins `protobuf>=4.0,<7` while current onnx prefers protobuf 7, so the uv lock must settle a compatible onnx before implementation proceeds.
- Model and license: buffalo_l pretrained weights are for non-commercial research use only (the InsightFace code itself is MIT). Acceptable for this internal tool; MUST be revisited before any commercial productization. Recorded in design.md and flagged in HOWTO.md.
- Hardware: detection and embedding run in well under 1GB of RAM, so the pass is comfortable on every target machine (developer M4 Pro 48GB, editor M5 Pro 128GB) and keeps the established discipline of never stacking on the Qwen embedder.
- No breaking changes: sidecar migration is additive (new tables and a new flag column), existing endpoints and UI modes are untouched.
