## Why

Today the tool answers one question well: "which file matches this scene." The editor still has to scrub inside long clips to find the moment, retype a look in words when a reference image would be faster, scroll past near-identical takes, and drop into Finder to get clips onto the timeline. This change adds the next layer of search and library features from `PROPOSE.md` (all of Tier 1 and Tier 2) so the editor can narrow, compare, locate the exact moment, and hand clips to the edit, all still on-device, free, and within the 24GB Mac budget.

## What Changes

Tier 1, quick wins (the engine can nearly do these already):

- **Folder-scoped search:** limit any query to a chosen subfolder instead of the whole library.
- **Search by image and find similar:** run a query from a reference photo, and get "more like this" from any result, matching look and composition without words.
- **Duplicate and best-take grouping:** cluster near-identical takes so the grid shows one clip with an expand-to-compare action.
- **Highlights:** a view that surfaces the most visually distinctive clips in a folder for quick exploration.
- **Result filters:** narrow results by clip length, shoot date, and resolution.

Tier 2, core additions (the main upgrades):

- **Precise timestamps:** every result carries the exact time range where the match happens, and the preview starts there instead of at the clip head.
- **OCR text search:** index on-screen text (signs, slides, name tags, product boxes) with an on-device recognizer, search for those words, and land on the moment they appear.
- **Transcript search:** transcribe each clip's audio with a local speech-to-text model, search spoken phrases, and jump to the line.
- **Export selections to your editor:** select several results and send them to DaVinci or Premiere as a folder or a ready-to-import list.
- **Collections:** save clips into named bins and favorites that persist across search sessions.

Constraints preserved: everything runs on the editor's Mac, nothing is uploaded, and no new paid service is added. The main trade-off is a longer one-time indexing pass, since OCR and transcripts add new analysis steps.

## Capabilities

### New Capabilities

- `folder-scoped-search`: restrict a search to a chosen subfolder of the indexed library.
- `visual-similarity-search`: search by a reference image and find visually similar clips from a result.
- `duplicate-grouping`: detect and group near-duplicate takes, with expand-to-compare.
- `highlights`: surface the most visually distinctive clips in a folder.
- `result-filters`: filter results by clip length, shoot date, and resolution.
- `precise-timestamps`: return the exact matched time range per result and start previews there.
- `ocr-text-search`: index and search on-screen text, timestamped to the moment it appears.
- `transcript-search`: transcribe clip audio locally and search spoken words, timestamped to the line.
- `editor-export`: export selected results to an editor as a folder or import list.
- `collections`: save clips into named, persistent collections and favorites.

### Modified Capabilities

None. `openspec/specs/` currently holds no capability specs, so there are no existing requirements to change. The features above build on the existing search and indexing code, but that behavior was never captured as an OpenSpec capability, so each is introduced fresh here.

## Impact

- **Backend (`webui/app.py`):** new and extended endpoints for folder scope, image-query and find-similar, grouped results, highlights, filters, OCR and transcript search, export, and collections CRUD. Search responses gain a precise time range per hit.
- **Indexing layer:** new one-time passes for OCR and speech-to-text, plus propagation of chunk-level timestamps to results. Perceptual-hash or embedding-distance step for duplicate grouping. Indexing time increases; it stays a background, incremental job.
- **Frontend (`webui/static/index.html`):** folder picker, image drop / find-similar, grouped and highlight views, filter controls, timestamped previews, an export tray, and a collections sidebar.
- **Storage:** additional ChromaDB metadata and/or sidecar records for text, transcript segments, timestamps, and hashes; a small local store for collections.
- **Dependencies:** an on-device OCR recognizer and a local speech-to-text model (exact tools chosen in `design.md`), both free and offline. No cloud backends, no accounts.
- **Docs / packaging:** `HOWTO.md` and `broll.sh` gain notes for the new indexing passes and any new local model download.
