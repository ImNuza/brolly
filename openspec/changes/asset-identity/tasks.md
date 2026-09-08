# Tasks: asset-identity

Build plan with per-file ownership lives in docs/plans/2026-09-08-asset-identity.md.

- [x] 1. Store: asset-keyed chunks, resolver, migrate_legacy_chunks, rekey_asset; identity module; CLI --identity; highlights asset_ids
- [x] 2. Sidecar: assets/locations schema, crash-safe migration, compatibility layer, merge_assets
- [x] 3. Reconcile module replacing heal; relink limited to NULL-fingerprint assets; indexer passes register through the sidecar
- [x] 4. App integration: startup reconcile, reindex pre-pass, hidden missing assets, prune endpoint, asset_id in payloads, Chroma migration at startup
- [x] 5. UI: copies chip, missing count and Remove row, reconcile toast, header wrap
- [x] 6. Docs (HOWTO, AGENTS), full test run against baseline (1053 pass / 8 known speech failures), live verification against the real library
