## Why

Brolly only indexes video (`.mp4` / `.mov`). Attention House and similar shoots also leave large stills libraries (JPG, and later HEIC / PNG / JPEG / ARW) that need the same jobs: find a scene by description, find a person, read on-screen text, hand someone every file of them. Photos today are only queries (search-by-image, enroll), never first-class library rows. A Photos mode keeps video B-roll indexing undisturbed while stills get their own index path and UI surface.

## What Changes

- Add a **media mode** in the app: **Video** (current behavior) vs **Photos** ("BrollyPhotos").
- Index **still images** from a footage folder: v1 formats **`.jpg` / `.jpeg` / `.png`**; **`.heic`** when decode is available; **`.arw`** via embedded preview or deferred (not full RAW develop in v1).
- Per photo: **scene embedding** (one vector per file), **metadata** (dimensions, EXIF date when present, phash), **faces** (InsightFace on the image), **OCR** (whole image; optional pass like video, default off).
- No speech / transcript pass for photos.
- Search modes in Photos: scene, people/faces, OCR. Result cards show the still (no video scrubber or time ranges).
- Person batch export works for matching **photos** (copy / hardlink / zip), same idea as person video export.
- Isolated verification root for development: `/Volumes/T7 Shield 1/brollyPhotosTest` (268 JPGs under `jpg/`), with its own `BROLL_DATA` so a live video library index is never written.
- Index and run photos work from a **separate checkout/worktree** when a video re-index is in progress on another tree.

Not in this change: CapCut for photos, full RAW develop pipeline, iCloud Photos library integration, Live Photos, mixing photo vectors into video scene rankings without a media-type filter.

## Capabilities

### New Capabilities

- `photo-library`: Index stills as first-class library items (formats, media kind, photo-specific metadata and result shape); Photos mode switch and photo-only re-index walks.

### Modified Capabilities

- `visual-similarity-search`: Scene search returns photos when in Photos mode (or when media filter is photo); one embedding per still, not video chunks.
- `face-search`: Face match and Browse faces operate on photo detections; Find clips / export lands on image files.
- `person-library`: Enrollment and person export can target photo matches; people rail works in Photos mode.
- `ocr-text-search`: OCR segments for photos (path + full-image text; no meaningful timeline, or t=0).
- `folder-scoped-search`: Folder filter applies to photo libraries the same way as video.
- `face-browser`: Cluster grid works for photo-sourced faces when Photos mode (or folder) scopes to stills.
- `editor-export` / person export paths: export copy/hardlink/zip of still files for a person (person export already exists for video; extend to photos).

## Impact

- `webui/indexer_extra.py`, scene index entry (`sentrysearch` or photo-specific embed path), `webui/sidecar.py` schema (`media_type` or equivalent).
- `webui/app.py` search/status/reindex, face overview, person export.
- `webui/static/index.html`: mode switch, photo result cards, hide speech in Photos mode.
- `brolly.sh` / `brolly.conf.example`: optional photos footage root or mode docs; `BROLL_DATA` isolation for tests.
- Chroma: separate collection or strict metadata filter so photo and video vectors never cross-rank.
- Dependencies: possible HEIC decode helper later; ARW preview path optional.
- Risk: concurrent work must not share `BROLL_DATA` with an in-progress video index on another machine path.
