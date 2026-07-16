# CapCut hand-off + move-resilient index: build plan

Date: 2026-07-16. CapCut for Mac 8.9.1 installed (same version the recovered code was verified against).
Executed by parallel Opus agents orchestrated via workflows. Adjusted along the way if anything is off.

## Goal

1. Batch hand-off to CapCut: stage clips in one tray, then either (a) one drag drops them all into CapCut while it is open, or (b) send them into a closed CapCut project's media panel so they are there on next open. Additive only, never removes anything from a project.
2. Move-resilient index: a clip moved or renamed on disk (same bytes) keeps its embeddings, favorites, collections, faces and text rows. No re-embedding. Healing runs as a reindex pre-pass.

Explicitly out of scope: clipboard paste into CapCut (CapCut has no OS-file paste), timeline auto-placement, re-encoded/trimmed matching (exact-bytes moves only, per decision).

## Decisions already made

- Additive-only send. The old mirror-sync removal semantics stay dead.
- Send requires the target draft closed (.locked + pgrep guard). That is a CapCut constraint, accepted as a staging workflow.
- Fingerprint: `v1:<size>:<sha256_16>` over size + first 4 MiB + last 4 MiB. Whole file when under 8 MiB.
- Fingerprints live in the sidecar only. Chroma is re-keyed on heal, not fingerprinted.
- Tray state lives client-side (localStorage), no server bin tables. The send endpoint takes explicit file lists.
- Offline drives are not moves: heal skips any vanished path whose footage root is not currently connected.

## Baseline

Commit `6aaa555` (idle-unload WIP checkpointed). Test baseline: 611 passed, 8 pre-existing environmental failures in `webui/tests/test_indexer_extra.py` `TestRunSpeech*` (transcription backend absent on this machine). Those 8 are not ours and must not regress further or be "fixed" by agents.

## Phase A: parallel modules (no shared files)

| Agent | Owns | Builds |
|---|---|---|
| store-rename | `sentrysearch/store.py`, `tests/test_store.py` | `SentryStore.rename_file(old, new) -> int`: re-key chunks under new path-derived ids, embeddings preserved exactly, upsert-then-delete, collision raises ValueError |
| sidecar-fingerprint | `webui/sidecar.py`, `webui/fingerprint.py` (new), `webui/indexer_extra.py`, their tests | fingerprint util; `files.fingerprint` column + migration; `set/get_fingerprint`, `files_missing_fingerprint`, `fingerprint_map`; `rename_file(old, new)` cascading every path-keyed table incl. FTS; metadata pass computes + backfills fingerprints |
| shelf-multidrag | `webui/shelf.py`, `webui/tests/test_shelf.py` | `SHELF_FILES` JSON-array env var (SHELF_FILE kept), one NSDraggingItem per file, "N clips" card, auto mode gating unchanged, Move stays excluded from SOURCE_MASK |
| capcut-engine | `webui/capcut.py` (new), `webui/tests/test_capcut.py` (new) | Revive from `git show 1df34a9^:webui/capcut.py` as additive-only: `list_projects()`, `draft_is_open()`, `send_clips(draft, files)`, `restore_last_backup(draft)`. Keeps backup + atomic write + open-draft guard + NFC dedupe. Read-only sanity check against the real drafts root, never writes there |
| heal-engine (after store + sidecar) | `webui/heal.py` (new), `webui/tests/test_heal.py` (new) | `heal_moves(store, sidecar, roots)`: vanished-with-fingerprint x unindexed candidates, size prefilter then fingerprint match, unique matches re-keyed store-then-sidecar with rollback, ties reported not acted on, offline roots skipped |

## Phase B: integration (two agents, disjoint files)

- app-integration (`webui/app.py`, `webui/tests/test_app.py`):
  - `POST /api/shelf` accepts `{files: [...]}` (legacy `{file}` kept), each validated by `_safe_media_path`, spawns shelf.py with `SHELF_FILES`.
  - `GET /api/capcut/projects` -> `{projects: [{name, path, open, modified}]}`.
  - `POST /api/capcut/send` `{draft, files}` -> `{added, skipped, backup, panel_count}`; 409 when draft open; draft path validated against the capcut drafts root; clips via `_safe_media_path`; cross-origin guard like /api/shelf.
  - `POST /api/capcut/undo` `{draft}` -> `{restored}`.
  - Heal stage in `_run_reindex` BEFORE the vectors stage (so moved clips re-key before the vector pass decides what is new). Healed/ambiguous counts into `reindex_status` and the partial-success notice payload.
- frontend (`webui/static/index.html`):
  - Export tray becomes the staging tray: existing folder export unchanged, plus "Drag all" handle (dragend posts `/api/shelf` with all staged files) and "Send to CapCut" (project picker; open drafts disabled with "close it in CapCut first"; result toast with counts and Undo).
  - Tray persists in localStorage. Reindex notice shows re-linked count when healing happened.

## Phase C: verification

- Full pytest run compared against baseline (611 pass / 8 known fails).
- Review agent over the whole diff for correctness, then fixes.
- Read-only CapCut format check happened in Phase A; no automated test ever writes to the real drafts root or real footage (BROLL_DATA isolation protocol).

## Manual checks for Dewa afterward

1. Drag one card into CapCut (regression of existing hand-off).
2. Stage 3+ clips, "Drag all" into an open CapCut timeline.
3. Send staged clips to a closed scratch project, open it in CapCut, confirm the media panel, try Undo.
4. Move one clip to another folder in Finder, hit re-index, confirm it heals without re-embedding (fast) and favorites/collections survive.

## Risks

- Programmatic multi-item drop into CapCut is unverified headless; if CapCut takes only the first item, fallback is sequential drops from the card (adjust in Phase B/C).
- CapCut format drift: mitigated by same-version match (8.9.1) plus the read-only sanity check.
- FTS rename cascades are fiddly; covered by dedicated tests.
