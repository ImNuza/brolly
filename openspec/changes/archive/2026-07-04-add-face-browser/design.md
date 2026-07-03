# Design: add-face-browser

## Context

The add-face-recognition change (archived 2026-07-03) shipped the engine this change builds surfaces for: a `faces` table holding one row per detection (stable `id`, `file`, `t`, normalized bbox fractions, `det_score`, L2-normalized 512-float32 embedding BLOB), a `persons` library matched by max-cosine over per-photo reference embeddings, search endpoints, and a People mode in the UI. Detections exist every 2.0 seconds of footage. On the reference library (401 clips, 2,920 detections), measured cosine bands: the same person across footage scores roughly 0.5-0.8 (harder poses 0.40-0.47), different people stay under 0.4.

The editor's workflow is folder-per-event. The two new surfaces (a folder-scoped faces page and a paused-player highlighter) both resolve to the same two actions on a selected face: find their clips, or name them. Decisions made in the brainstorm and confirmed by the user: approach A (use stored detections; no free-drawing in this change), highlighter is an explicit off-by-default toggle, naming supports save-globally vs this-folder-only, and rename is required (merge follows from it).

## Goals / Non-Goals

**Goals:**

- A cast-list page per folder: unnamed detections clustered, sorted by frequency, one face crop each, known persons labeled, find and name actions, adjustable strictness.
- Enroll-from-cluster: naming uses the cluster's own best detections as reference embeddings (no external photos needed) and stores the standard display crop.
- Person scope: a person is global or folder-scoped; folder-scoped persons appear in the People rail and the faces page whenever their folder is active; one-click promote to global.
- Rename and merge persons.
- Player face highlighter: paused-only boxes from stored detections, click to find or name.
- Fully on-device; clusters ephemeral; no new persisted artifacts until a person is named.

**Non-Goals:**

- Drawing a box on an arbitrary frame and detecting inside it (v2; needs an on-demand single-frame detection path).
- Deep-scan (re-indexing one clip at a tighter interval on demand): future companion, not here.
- Automatic background clustering or persisted cluster ids: clusters are computed per request; only naming persists anything.
- Cross-machine sharing of enrolled persons (export/import): out of scope.
- Boxes during playback: detections are 2s apart; live overlay would stutter and mislead.

## Decisions

### D1: Clustering is greedy centroid assignment, on demand, in numpy

`cluster_faces(rows, threshold)` walks detections sorted by det_score descending; each detection joins the first cluster whose running mean embedding (re-normalized) it matches at >= `FACE_CLUSTER_THRESHOLD`, else founds a new cluster. One pass, O(n x k) dot products, no n x n matrix, so the same code serves a folder (hundreds to thousands of detections) and the whole library (tens of thousands) without a memory cliff. Same algorithm family as the existing `_cluster_duplicate_takes` greedy pass, deliberately: simple, predictable, good enough at this scale, and the page's strictness control (see D4) is the escape hatch for imperfect boundaries.

- Default `FACE_CLUSTER_THRESHOLD = 0.55`, calibrated on the real library at M0 (see the calibration record below D4).
- Sorting detections by det_score first means cluster centroids are seeded by the sharpest faces, which resists drift.
- First-match assignment (join the first cluster above threshold, in founding order), not best-match: the M0 spike measured both, and best-match fragments a person by pose (two nearby attractors split subsequent detections between them; the main person's dominant-cluster recall drops from 0.98 to 0.78 at 0.55) while first-match lets the earliest, sharpest-seeded cluster win every borderline detection. First-match also keeps the pass deterministic and cheaper (short-circuit on first hit).
- Detections already enrolled do not get special treatment during clustering; instead the finished clusters are labeled (D3). This keeps clustering pure and makes recognition quality visible.

### D2: Clusters are ephemeral; identity persists only by naming

No `cluster_id` column, no cluster cache. A cluster exists in one API response: `{cluster_index, count, files, best: {face_id, file, t, bbox, det_score}, sample_face_ids: [...], person: {id, name} | null}`. Anything the user does with a cluster references the stable `faces.id` values inside it (enrollment posts detection ids, not cluster indexes), so nothing breaks when re-clustering shuffles boundaries. This dodges the hardest state problem (keeping persisted clusters fresh as the index grows) at the cost of recomputing per request, which D1 makes cheap.

### D3: Known persons are labeled on the page, not hidden

After clustering, each cluster's centroid is scored (max-cosine, the shipped matching) against every enrolled person's references; above `FACE_MATCH_THRESHOLD` (the existing 0.4) the cluster carries that person's name. Labeled clusters render with the name and link to that person's clips; they double as visible confirmation that recognition works, and as the place the user notices a wrong label (fix by renaming or re-enrolling). Unnamed clusters are the to-do list.

### D4: The page's strictness control re-clusters, mirroring the search strictness pattern

Strict / Normal / Loose maps to cluster thresholds (0.62 / 0.55 / 0.48, confirmed by the M0 calibration below). Over-merged twins separate under Strict; an over-split person gathers under Loose. This is the cheap correction path that makes destructive cluster-editing UX (split/merge tools) unnecessary in v1, matching the user's guidance to keep that investment low until real crowds prove otherwise.

#### M0 calibration record (2026-07-03, real library: 401 clips, 2,920 detections across 327 files)

Method: greedy centroid clustering (D1) at thresholds 0.45-0.65, measuring cluster count, singletons, same-frame violations (two detections from the same sampled frame in one cluster are certainly two different people, an objective over-merge signal needing no labels), and Cordillia Tan (the enrolled person, 212 detections at the >= 0.4 reference proxy) fragmentation and contamination. Representative crops were extracted and inspected for the top clusters, the violating pairs, and the crowd file C1725 (up to 9 faces per frame).

| threshold | clusters | singletons | same-frame violations (pairs) | her clusters (>= 2 det) | dominant recall |
|-----------|----------|------------|-------------------------------|-------------------------|-----------------|
| 0.45 | 329 | 193 | 4 | 1 | 1.00 |
| 0.48 | 389 | 234 | 3 | 1 | 1.00 |
| 0.52 | 457 | 294 | 3 | 1 | 1.00 |
| 0.55 | 544 | 378 | 3 | 2 | 0.98 |
| 0.58 | 617 | 432 | 3 | 5 | 0.92 |
| 0.62 | 747 | 534 | 2 | 6 | 0.85 |
| 0.65 | 853 | 626 | 2 | 9 | 0.76 |

Findings that locked the defaults:

- Normal 0.55: Cordillia forms one 240-member dominant cluster (recall 0.98) that is visually pure, including profile shots her single frontal reference scores as low as 0.27 (the centroid walk gathers hard poses that per-reference matching would miss). The top 14 clusters are 14 visually distinct people. Same-frame violations are 3 pairs out of 2,920 detections: one stray detection of a different woman in her cluster, plus two pairs inside one "blurry profiles" junk cluster that only fuses indistinct side/back-of-head shots.
- Loose 0.48: recall 1.00 with violations still at 3 pairs; gathers an over-split person without visibly fusing clear faces.
- Strict 0.62: splits her by pose into 6 clusters and drops contamination to zero, which is exactly the separating behavior Strict exists for.
- Crowd frames do not fuse: C1725's busiest frames (up to 9 faces) resolve to all-distinct clusters at 0.55, and the same person tracks to the same cluster across frames.

M5 re-verification (whole library, through the shipped `/api/faces_overview` path rather than the spike): loose 389 clusters (top: the enrolled person, 268 detections across 56 clips, labeled), normal 544 (top: her, 240 detections across 52 clips, labeled; 4 smaller pose groups also labeled hers by D3), strict 747 (her footage fragments by pose across labeled groups and the top cluster becomes the second-most-frequent person, the separating behavior Strict exists for). Numbers match the M0 record exactly; the defaults 0.62 / 0.55 / 0.48 are final.

### D5: Enroll-from-cluster references the cluster's best detections

`POST /api/persons/from_faces` takes `{name, face_ids, folder}` (folder is the scope: null or absent means global): the server loads those detections' embeddings from the `faces` table, stores each as a person photo-reference (the same `person_photos` rows the photo path writes), computes the normalized mean for the fallback column, and cuts the display crop from the best detection's (file, t, bbox) frame. The client sends the cluster's top `FACE_ENROLL_REFERENCES = 5` detection ids by det_score, and the server enforces the same cap (top 5 by det_score of whatever was sent): the over-merge risk mitigation counts on this bound, so it is not trusted client-side (M2 review). Because matching is already max-over-references, a cluster enrollment is multi-angle by construction, typically stronger than photo-upload enrollment. Same-name behavior mirrors the existing endpoint: an existing name means add-to-that-person.

### D6: Person scope is one nullable column

`persons.folder TEXT` (NULL = global), added by an additive PRAGMA-checked migration like `faces_done` was. Enrollment paths accept a scope (the faces page defaults to this-folder with a save-globally checkbox; the existing photo-upload path stays global). Listings become scope-aware: `list_persons(folder=...)` returns global persons plus those matching the folder; the People rail passes the active folder filter; the faces page passes its folder. Promote-to-global sets the column NULL via the rename/update endpoint. Deleting and matching are scope-blind (scope only controls visibility, never search math), which keeps the search pipeline untouched.

### D7: Rename and merge

- Rename: `PATCH /api/persons/{id}` with `{name}` (trimmed, non-empty). If the name belongs to a different person, respond 409 with both ids so the UI can offer merge instead of silently fusing people. The same endpoint accepts `{folder: null}` for promote-to-global.
- Merge: `POST /api/persons/{id}/merge` with `{into_id}`. Moves the source's `person_photos` rows to the target, recomputes the target's mean, keeps the target's name and crop (backfilling the crop only if the target has none), deletes the source. Merge is not undoable, so the UI confirms with both names, but nothing in the footage index is touched (faces rows never belong to a person).
- UI: a pencil action on person chips opens rename; a 409 offers "Merge into <name>" as the follow-up.

### D8: Highlighter overlay math and data

- `GET /api/clip_faces?file=...&t=...` returns the detections at the sampled timestamp nearest `t` (within one sampling interval), plus that timestamp, so the UI can show "from 0:06" when the playhead sits between samples. Guarded by `_safe_media_path` like every file-taking endpoint.
- Boxes are drawn as absolutely positioned divs over the `<video>`. Stored bboxes are frame fractions, but the video element letterboxes (`object-fit` behavior), so the overlay maps fractions through the displayed content rect computed from `videoWidth/videoHeight` vs the element box. This mapping is the only nontrivial UI math and gets its own seam so the browser verification can check it at two aspect ratios.
- The toggle lives in the viewer, default off, state kept for the session only. Boxes render only while paused; play hides them. Clicking a box opens the same find-or-name actions as the faces page, reusing its enrollment flow with the clicked detection (find uses the existing photo-search matching path but with the stored embedding, via a small `search by face_id` variant so no re-embedding happens).
- Naming from one box passes `strengthen: true` to `POST /api/persons/from_faces`: the server fills the reference set up to `FACE_ENROLL_REFERENCES` with the index's closest detections to the clicked one, admitted at or above `FACE_CLUSTER_THRESHOLD` (the M0-calibrated same-footage bar). This is how a single-detection enrollment satisfies the spec's "strengthened by matching detections the index already holds" without the client re-clustering anything; cluster naming from the faces page keeps `strengthen` off because it already sends the cluster's top detections.

### D9: Face crops are cut on demand, cached, never persisted per detection

`GET /api/face_crop?face_id=...` extracts the detection's frame (existing ffmpeg seek path), crops the stored bbox with the standard padding, downscales to the chip height, and caches the JPEG in the disposable cache dir keyed by face id (same `_cache_key` pattern as thumbs). Nothing new lands in the sidecar; wiping the cache costs only re-extraction. Person display crops still persist only at enrollment, exactly as today.

## Risks / Trade-offs

- [Over-merged clusters (two similar people shown as one)] -> The worst failure, because naming an over-merged cluster enrolls a contaminated reference. Mitigations: threshold calibrated on real footage at M0, strictness control for in-the-moment correction, enrollment limited to the cluster's top 5 detections (bounds contamination), and merge/rename/delete to repair afterward. The M0 spike must specifically test the hardest real pair (two similar-looking people in the same event).
- [Over-split clusters (one person appears as three clusters)] -> Annoying, not damaging: naming one cluster labels the others via D3 on the next load, and same-name enrollment merges references. Loose strictness gathers them proactively.
- [Ephemeral clusters shift between visits] -> Accepted by design (D2); only named persons are stable, and the page is a triage surface, not a database view.
- [Crop-on-demand latency on first page load] -> One ffmpeg seek per cluster (only the representative face); a folder page with 30 clusters costs ~30 cached extractions on first view, then cache hits. Acceptable; lazy-load images like the results grid already does.
- [Letterbox math errors put boxes off the face] -> Isolated mapping function, verified in the browser at portrait and landscape aspect ratios during the milestone verification.
- [Scope semantics confusing (person invisible because wrong folder active)] -> The rail shows a subtle scope hint on folder-scoped chips, and the faces page's enroll dialog defaults to this-folder with the global checkbox explicit, so visibility always traces to a user choice.
- [Merge is destructive] -> Confirmation with both names; footage index unaffected either way; re-enrollment from clusters makes recovery cheap even after a bad merge.

## Migration Plan

1. Additive sidecar migration: `persons.folder` column (NULL default) via the existing PRAGMA-checked pattern; existing persons stay global. No data backfill.
2. No index changes: everything reads the existing `faces` rows by stable id.
3. Rollback: revert the code; the extra column is inert to older builds.

## Open Questions

- ~~Cluster threshold defaults (0.62 / 0.55 / 0.48) are provisional until the milestone 0 calibration on the real library.~~ Resolved at M0: the provisional values are confirmed by measurement; see the calibration record under D4. Re-verified against the whole library at M5 before archiving.
- Whether the editor's real events surface crowds large enough to justify split-cluster tooling stays open; v1 deliberately leans on strictness re-clustering per the user's direction. M0's measurements show no heavy over-merging at any measured threshold (worst case 4 same-frame pairs at 0.45), so the decision stands.
