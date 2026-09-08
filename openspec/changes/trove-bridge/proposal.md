# Trove local integration

Expose a versioned local integration contract without duplicating Brolly's model
pipeline or index. Trove embeds the complete footage workspace behind its
same-origin, local-only gateway. Stable asset IDs, never filesystem paths, are
stored in Trove's Library. Every media request resolves the current available
location and remains subject to Brolly's tracked-root containment checks.

The bridge supports asset metadata, original/preview/thumb media, a lightweight
location rescan, and selected clip handoff to Trove. Offline assets retain their
identity and analysis. No source footage is copied or deleted by a Trove import.
Headless service startup is supported; model loading remains lazy when configured.

Verify isolated-data API tests, rename/copy/offline round trips, Trove import
idempotency, origin rejection, type checking, and the local browser workflow.
