# Tasks: trove-bridge

- [x] `/api/assets/{id}` detail (availability, locations, transcript) and `/api/assets/{id}/{file|preview|thumb}` media routes behind `_safe_media_path`
- [x] `POST /api/reconcile` (same-origin, 409 while a scan runs) for a lightweight location rescan
- [x] `integration_version` in `/api/status`
- [x] `embed=trove` workspace mode: theme sync, Save to Trove Library (single + multi-select), `asset=` deep link
- [x] Isolated SQLite + Chroma bridge tests (rename, copy, offline, rejects)
