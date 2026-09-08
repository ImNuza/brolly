# Proposal: asset-identity

## Why

Every record Brolly derives from a clip (scene vectors, OCR and transcript segments, face detections, favorites, collection memberships) is keyed by the clip's absolute path. A path is where a file is, not what it is, so every rename or move has to be repaired: relink and heal rewrite six SQLite tables and re-upsert every vector, across two stores with no shared transaction. The repair also has a hole: on startup the ghost prune runs before any content matching and only spares clips whose basename still exists, so a clip renamed and moved while the app was closed loses its whole index. Trove will embed Brolly's engine, and it already identifies media by UUID; Brolly has to do the same before that integration makes sense.

## What Changes

- A clip becomes an `asset` with a permanent UUID and a content fingerprint. Paths become `locations` of an asset (one asset can have several, for identical copies). Segments, faces, favorites and collection memberships key by asset id. Chroma chunk ids and metadata carry the asset id and no path at all, so a move never touches the vector store.
- A `reconcile` pass replaces heal and the destructive prune: it marks vanished locations missing (never deletes derived data), rediscovers moved files by fingerprint, attaches identical copies as extra locations, and detects a path whose bytes were replaced. It runs at startup (cheap stat sweep plus targeted rediscovery in the background) and at the start of every Re-index.
- Missing clips are hidden from results instead of pruned. The header count shows how many cannot be found and the Folders panel offers an explicit Remove, which re-verifies on disk before deleting anything.
- The `sentrysearch index` CLI gains `--identity sidecar`, which registers assets through the sidecar; the default `path` identity keeps the standalone CLI behaving as before.
- A one-time, crash-safe migration converts an existing library (SQLite in one transaction with a version marker; Chroma chunks re-keyed in resumable batches).

## Capabilities

### New Capabilities

- `asset-identity`: permanent asset ids with content fingerprints, multi-location assets, move and copy handling without re-embedding, hidden-then-removable missing clips, crash-safe migration.

### Modified Capabilities

- `folder-scoped-search`: scope is decided by any present location's folder label.
- `duplicate-grouping`: identical byte copies are one asset (one card) before phash grouping of re-encodes.
- `collections`: favorites and memberships attach to assets and follow the file wherever it goes.

## Impact

- Code: `webui/sidecar.py` (schema, migration, compatibility layer), `webui/reconcile.py` (new), `webui/heal.py` removed, `webui/relink.py` restricted to legacy rows without a fingerprint, `webui/indexer_extra.py`, `webui/app.py`, `webui/static/index.html`, `sentrysearch/store.py`, `sentrysearch/identity.py` (new), `sentrysearch/cli.py`, `sentrysearch/highlights.py`, HOWTO.md, AGENTS.md.
- No new dependencies. API responses keep `file` and add `asset_id` and `locations`; `/api/status` adds `missing_clips`; new `POST /api/missing/prune`.
- Data: existing libraries migrate in place on first start. Legacy tables are kept as `legacy_*` for one release. Back up `~/.sentrysearch` before upgrading anyway.
