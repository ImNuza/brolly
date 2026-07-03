# Proposal: add-face-browser

## Why

The face index knows every face in the library, but discovering WHO is in an event's footage still means scrubbing clips by hand, and naming someone means hunting down external reference photos. The editor works folder-by-folder (one event at a time), so the highest-value view is a cast list: every face detected in this folder, sorted by how often it appears, ready to name or search in one click. Add face recognition shipped the engine; this change gives it the two surfaces that make it a daily driver, plus the library hygiene (rename, merge, scope) that one-click naming makes necessary.

## What Changes

- Faces page ("cast list"): a folder-scoped browse view that clusters all unnamed face detections, sorts clusters by appearance frequency, shows a face crop per cluster (cut on demand, nothing new persisted), labels clusters that match an already-enrolled person, and offers two actions per cluster: find their clips, or name them. Naming enrolls the person directly from the footage (the cluster's best detections become the reference embeddings), with a choice between saving to the global library or keeping the person scoped to this folder.
- Face highlighter in the player: an off-by-default toggle in the clip viewer. While paused, the stored detections nearest the playhead are drawn as boxes over the video; clicking a box offers the same find-or-name actions. Boxes never render during playback (detections exist every 2 seconds, so live boxes would stutter).
- Person management: rename a person (with a clear conflict signal when the name is taken), merge two persons into one (their reference embeddings combine), and person scope (global vs a single folder, promotable to global later). The People rail lists global persons plus those scoped to the active folder.
- Everything stays fully on-device, consistent with the shipped face-recognition privacy stance: clusters are computed on request and never stored, crops live in the disposable cache, and nothing persists until the user names someone.

## Capabilities

### New Capabilities

- `face-browser`: browse detected faces per folder as frequency-sorted clusters, with find-clips and name-person actions, known-person labeling, and adjustable cluster strictness.
- `face-highlighter`: toggleable face boxes over the paused player, with click-to-find and click-to-name.

### Modified Capabilities

- `person-library`: gains rename, merge, and scope (global vs folder) requirements; listing behavior extends to include folder-scoped persons when their folder is active. All additive requirements; existing enrollment/delete behavior is unchanged.

## Impact

- Code: `webui/sidecar.py` (persons scope column via additive migration, rename/merge helpers, folder-filtered face reads), a small clustering helper (numpy, greedy centroid assignment, same family as the existing duplicate-take grouping), `webui/app.py` (faces-overview, face-crop, enroll-from-cluster, rename, merge endpoints; person listing scope), `webui/static/index.html` (Faces page surface in People mode, highlighter toggle and overlay in the viewer), HOWTO.md and AGENTS.md.
- No new dependencies and no index format change: clustering reads the existing `faces` table (detection ids are stable, so enroll-from-cluster references them directly).
- No breaking changes: the persons migration is additive (nullable folder column defaults to global), and all new endpoints are additions.
- Calibration risk is the cluster threshold (over-merging two similar-looking people is the embarrassing failure); mitigated the same way as the search threshold last time: measured on the real library before defaults lock, plus a strictness control on the page so a bad default never blocks the user.
