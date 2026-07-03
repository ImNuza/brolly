# Tasks: add-face-browser

Same process as add-face-recognition: each milestone is tests-first, ends with an independent spec-and-quality review, verification on the real library where applicable, and its own commit. Any live probe (by an agent or a script) MUST point BROLL_DATA at a temp dir unless it is a deliberate real-data verification.

## 1. Clustering calibration spike (M0)

- [x] 1.1 Spike `cluster_faces` (greedy centroid assignment per design D1) in the scratchpad and run it over the real library's 2,920 detections: measure cluster count, sizes, and purity at thresholds 0.45-0.65
- [x] 1.2 Verify the hardest cases visually: Cordillia Tan's detections should form one dominant cluster (not several), and the crowd-frame detections (C1725-style) should not fuse distinct people; extract and view representative crops for the top clusters
- [x] 1.3 Pick the strict/normal/loose threshold defaults from the measurements and record them with the evidence in design.md
- [x] 1.4 Commit milestone 0

## 2. Sidecar: scope, rename, merge, cluster reads (M1)

- [x] 2.1 Tests first: `persons.folder` additive migration on an existing database (existing persons stay global, column defaults NULL, idempotent); `rename_person` (success, collision with a different person surfaces the conflict, same-person no-op); `merge_persons` (photo references move, target crop kept or backfilled, source deleted, faces table untouched); `list_persons(folder=...)` returns global plus matching-folder persons; `faces_for_files`/folder-filtered detection reads return stable ids
- [x] 2.2 Implement the sidecar additions
- [x] 2.3 Tests first then implement: the `cluster_faces` helper as a real module function (pure numpy over detection rows, deterministic given input order, threshold parameter, det_score-descending seeding)
- [x] 2.4 Independent spec-and-quality review of milestone 1; fix findings
- [x] 2.5 Commit milestone 1

## 3. API: faces overview, crops, enroll-from-faces, rename, merge (M2)

- [x] 3.1 Tests first: `GET /api/faces_overview` (folder scoping, frequency sort, known-person labeling above the match threshold, strictness param mapping, cluster payload carries stable face ids and a best detection); `GET /api/face_crop?face_id` (cached jpeg, 404 unknown id); `POST /api/persons/from_faces` (name + face_ids + scope, references from the faces table, crop from best detection, same-name extends, unknown ids rejected, scope stored); `PATCH /api/persons/{id}` (rename, 409 with both ids on collision, promote-to-global via folder null); `POST /api/persons/{id}/merge` (references move, source gone, 404s, self-merge rejected); `GET /api/search_face` accepting a `face_id` query variant (search by a stored detection without re-embedding); `GET /api/persons` folder-aware listing
- [x] 3.2 Implement the endpoints
- [x] 3.3 Independent spec-and-quality review of milestone 2; fix findings
- [x] 3.4 Verify on the real library: overview for the BRolls folder returns Cordillia Tan labeled on her cluster, crops render as her face, enroll a second real person from their cluster, rename them, merge a deliberately duplicated person, confirm searches behave
- [x] 3.5 Commit milestone 2

## 4. Faces page UI (M3)

- [x] 4.1 Tests first: any response-shape contracts the UI needs that are not yet pinned
- [x] 4.2 Implement the faces view inside People mode: cluster grid (crop, count, name or Name action), folder scope follows the active folder filter, strictness select, find-clips action rendering the standard results grid, name dialog with the global/this-folder choice, known-person clusters linking to their clips; escapeHtml on all user text; no console.log, no emojis
- [x] 4.3 Verify in the browser against the real library: browse, strictness re-cluster, name a cluster, find clips, promote to global, rename from the rail (pencil), merge flow from a rename collision
- [x] 4.4 Independent spec-and-quality review of milestone 3; fix findings
- [x] 4.5 Commit milestone 3

## 5. Player face highlighter (M4)

- [ ] 5.1 Tests first: `GET /api/clip_faces?file&t` (nearest-sample selection within one interval, its timestamp in the payload, `_safe_media_path` guard, empty for face-less clips)
- [ ] 5.2 Implement the highlighter: viewer toggle (default off, session-only state), paused-only boxes via the letterbox-aware mapping seam, nearest-sample hint when paused between samples, click a box for find / name / known-person shortcut, reusing the faces-page actions
- [ ] 5.3 Verify in the browser on real clips at two aspect ratios (portrait and landscape) that boxes sit on the faces; verify toggle default, playback hides boxes, and both click actions end to end
- [ ] 5.4 Independent spec-and-quality review of milestone 4; fix findings
- [ ] 5.5 Commit milestone 4

## 6. Docs, calibration record, end-to-end, archive (M5)

- [ ] 6.1 HOWTO.md: extend the Finding People section with the faces view (cast list per folder, naming from footage, scope, rename/merge) and the highlighter toggle; AGENTS.md People paragraph updated
- [ ] 6.2 Re-verify the calibrated thresholds against the whole library and record final defaults and measurements in design.md
- [ ] 6.3 Full end-to-end verification on the real library through the live app: browse folder cast list, name, find, rename, merge, promote, highlighter on a real clip, full test suite green
- [ ] 6.4 Independent final review across the whole change; fix findings
- [ ] 6.5 Commit milestone 5
- [ ] 6.6 Archive the change (sync specs to main) once verified
