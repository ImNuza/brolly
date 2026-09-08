# Asset identity: build plan

Date: 2026-09-08. Baseline main @ db4ff82: 1053 passed, 8 pre-existing environmental failures in `webui/tests/test_indexer_extra.py` `TestRunSpeech*` (no transcription backend on this machine). Those 8 are not ours.

## Goal

A clip is identified by a permanent asset id plus a content fingerprint; a path is just one of its locations. Moving, renaming, or copying a clip never re-embeds it and never loses favorites, collections, segments or faces. Missing clips are hidden and counted, removable only by explicit action that re-verifies on disk.

## Decisions (short form; the full list with rationale is in the openspec change)

- One asset = one set of bytes. Identical copies are extra locations of one asset; re-encodes stay separate assets (phash grouping unchanged).
- Chroma stores `asset_id` only. A move never touches Chroma. `rekey_asset` exists solely for merging two assets.
- Standalone `sentrysearch` keeps path identity by default; the web app passes `--identity sidecar`.
- Reconcile marks, rediscovers, attaches and re-points; it never deletes an asset. Deletion happens only in the prune endpoint (re-verified on disk, max-fraction guard kept) and in folder removal.
- Migration: SQLite in one `BEGIN IMMEDIATE` transaction with a `schema_meta` version row written last; Chroma re-keyed in resumable batches at startup. Legacy tables kept as `legacy_*` for one release.
- Registration gates: files under 64 KiB are never registered; discovery double-stats to skip files still being written; a location's stat is compared on every ensure so replaced bytes are caught.
- Case-only and NFC/NFD renames update the existing location in place (samefile proof), never add a second row.

## Phases

| Phase | Owner | Files |
|---|---|---|
| A1 store | agent | sentrysearch/store.py, identity.py, cli.py, highlights.py, tests/ |
| A2 sidecar | agent | webui/sidecar.py, webui/tests/test_sidecar.py |
| B1 reconcile | agent (after A2) | webui/reconcile.py (new), webui/heal.py (delete), webui/relink.py, their tests |
| B2 indexer | agent (after A2) | webui/indexer_extra.py, webui/tests/test_indexer_extra.py |
| C app + UI | after A and B | webui/app.py, webui/static/index.html, webui/tests/test_app.py, HOWTO.md, AGENTS.md |
| D verify | | full pytest vs baseline; code review; live migration of the real library (backup at ~/brolly-backups) |

## Out of scope

macOS bookmark data per location (following a move outside tracked roots), xattr asset-id hints, full-file hash confirmation, the Trove integration itself.
