## Context

A re-index today runs a fixed sequence: `vectors` (the `sentrysearch index` subprocess), then `metadata`, `ocr`, `speech`, `faces`, each as its own stage so no two models are resident at once. The web path is `_run_reindex()` in `webui/app.py`; the command line path is `main()` in `webui/indexer_extra.py`, driven by `./brolly.sh index`. Both hard-code all four extra passes.

The two expensive ones are OCR (sample frames, run each through Apple Vision) and speech (extract a 16 kHz WAV per clip, transcribe with a resident Whisper model). Both scale with total footage duration, not clip count, so a library with a few long clips pays heavily. A user who only searches by scene and by person pays that cost for nothing.

The groundwork for making them skippable is already there. Each pass is incremental against a per-file mark in the sidecar (`ocr_done`, `speech_done`), set only after the pass actually processes that file. A pass that never runs leaves every file unmarked, so switching it on later backfills the whole library with no extra bookkeeping. That property is what makes this change small.

There is already a persisted indexing preference with the exact shape needed: "Skip long videos", stored as `index_settings.json` in the data dir (`BROLL_DATA`, default `~/.sentrysearch/broll_data/`), edited through `/api/index_settings`, rendered as a toggle in the Settings panel.

## Goals / Non-Goals

**Goals:**
- OCR and speech run only when the user has asked for them, off by default.
- Scene, metadata, and faces stay mandatory. No switch, no way to end up with a library that cannot be searched.
- One stored choice governs both the web re-index and the command line pass, so the two entry points cannot drift.
- Turning a pass on later backfills every clip it skipped, with no manual reset or forced full re-index.
- Data already indexed stays searchable after a pass is switched off. Nothing is deleted.
- The progress UI reports the stages a run will actually execute, not a fixed five.

**Non-Goals:**
- Per-folder or per-clip pass selection. One library-wide choice per pass.
- Making faces or metadata optional. Metadata carries duration, folder, and the perceptual hash that duplicate grouping depends on; faces is the capability the user named as always-on.
- Deleting OCR or transcript segments when a pass is turned off. That is destructive and reversible only by re-running the slow pass.
- Changing how either pass works internally. Sampling rates, model choice, and per-file resilience are untouched.
- Pausing or resuming a stage mid-run.

## Decisions

### Store the flags in the existing `index_settings.json`

Add `ocr: false` and `speech: false` to `_DEFAULT_INDEX_SETTINGS`. `_load_index_settings` already falls back to the default on a missing key, a corrupt file, or a wrong type, so an older settings file with only `skip_long` and `max_minutes` reads as both passes off, which is the intended default anyway.

Alternatives considered. Environment variables in `brolly.conf`: rejected, because `brolly.conf` is read at launch and cannot be edited from the Settings panel, so the toggle would not be a toggle. A separate settings file: rejected, two files behind one panel with no benefit.

### Extract the settings read into a shared module

`indexer_extra.main()` needs the same stored choice, and it must not import `webui.app` to get it. Importing `app.py` pulls in FastAPI, resolves the footage roots, and runs module-level side effects, for the sake of reading one JSON file.

Move the load into a small `webui/index_settings.py` that resolves its path from `sidecar.data_dir()`, the existing env-honoring, read-live helper that both modules already depend on. `app.py` keeps its module-level `INDEX_SETTINGS` cache and both `/api/index_settings` handlers, and delegates the file read and write. The two processes reading the same file at different times is fine; they never run concurrently on the same library.

This also fixes a small latent inconsistency: `app.py` currently resolves `INDEX_SETTINGS_FILE` at import time while `sidecar.data_dir()` reads `BROLL_DATA` live, so a test that sets the env var after import gets two different directories. Routing through `data_dir()` makes the whole app agree on one location.

### Gate at the orchestrator, not inside the pass functions

`_run_reindex()` decides whether to call `_run_ocr_stage()` and `_run_speech_stage()`. `run_ocr()` and `run_speech()` themselves stay exactly as they are, knowing nothing about settings.

The reason is the backfill guarantee. A pass that is never called leaves `ocr_done` unset for every file, so the next run with the pass on picks all of them up. If instead the gate lived inside `run_ocr` and it returned early per file, there would be a standing risk that some future edit marks a file done on the early-return path and silently poisons the backfill. Keeping the pass functions unaware of the preference makes that mistake impossible to make in the place it matters.

It also keeps them trivially testable: `webui/tests/test_indexer_extra.py` can go on calling them directly with no settings fixture.

### Report the planned stages from the backend

The frontend hard-codes `RX_STAGES` and `RX_ORDER` as five entries and renders "Step 3 of 5". With passes optional, a run may have three stages or five, and the stepper must not show a step that will never light up.

`/api/status` grows an `index_passes` object (`{"ocr": bool, "speech": bool}`) reflecting the current preferences. The frontend keeps the label and short-name table keyed by stage id, but builds the visible order and the step numbers by filtering that table against `index_passes`. Same rendering code, data-driven length.

Alternative considered: have the backend send a fully built stage list with labels. Rejected, it moves user-facing copy out of the UI layer for no gain.

### Let search distinguish "not indexed" from "no match"

`/api/search_text` returns results plus two booleans for the queried source: whether the pass is currently enabled, and whether the sidecar holds any segment of that source at all (one cheap `EXISTS` query, not a count over the table).

That is enough for the UI to pick honest copy for an empty result:
- pass off, nothing ever indexed: explain that on-screen text is not indexed and point at Settings.
- pass off, some segments exist: normal no-results, plus a quiet note that only clips indexed before it was switched off are covered.
- pass on: normal no-results.

The mode buttons stay enabled in every case, per the decision to keep old data reachable.

### Default off for everyone, including existing libraries

An alternative was a one-time migration: when a settings file lacks the new keys, default a pass to on if the sidecar already holds segments from it, so existing users keep their current behavior and only new installs get the fast default. Rejected. The point of the change is that the next re-index gets faster, and a migration that preserves the status quo delivers that to nobody who currently has the problem. The toggle is one click in Settings, so restoring the old behavior costs a user who wants it almost nothing, and they find out either from the Settings panel or from the shorter stage list.

### Make the heavy imports lazy

`indexer_extra.py` imports `ocrmac` and `pywhispercpp` at module top. Both are now potentially unused for a whole run, and `pywhispercpp` in particular is not cheap to import. Move each into its pass function.

Care is needed on failure behavior. Per-file resilience must not swallow an import error: if `pywhispercpp` cannot be imported at all, every file would "fail" one by one and the run would look like a hundred broken clips instead of one missing dependency. The import goes at the top of the pass function, outside the per-file loop, and a failure there aborts that pass with one clear message while the rest of the run continues.

## Risks / Trade-offs

- **A user turns speech on for a large library and the next re-index runs for hours with no warning.** → The Settings copy says plainly that it makes indexing slower and that the next re-index will catch up on clips already in the library. The stage list gains a visible step, so the longer run is signposted before it starts.
- **An existing user quietly stops getting new OCR and transcript data after upgrading.** → Accepted, this is the requested behavior. The shorter stepper and the two new Settings toggles are the discovery path. Worth a line in `HOWTO.md` release notes.
- **Someone turns a pass off mid-run.** → Preferences are read once at the start of `_run_reindex()`, same as `max_seconds` and `force_paths` already are, so a run's stage list is fixed when it starts. Changing a toggle takes effect on the next run.
- **Empty-state copy drifts out of sync with the real state.** → The two booleans come from the same request that returned the results, so they describe the library at query time rather than a cached page-load value.
- **Lazy imports move a startup failure to run time.** → Mitigated by importing once per pass rather than per file, and by aborting the pass with a single clear message. A missing dependency is now reported when the pass is used, which is also when it actually matters.
- **Tests assume the five-stage sequence.** → `webui/tests/test_app.py` covers the reindex orchestration and needs auditing for hard-coded stage assumptions before the gate lands.

## Migration Plan

No data migration. The settings file gains two keys; a file without them already reads as both passes off through the existing tolerant loader. Nothing in the sidecar or the vector store changes shape, so a rollback is just reverting the code, and any OCR or transcript data indexed in the meantime stays valid and searchable.

## Open Questions

- Should the command line flags be symmetric (`--no-ocr`, `--no-speech` as well as `--ocr`, `--speech`) for a one-off run that skips a pass the user normally has on? Cheap to add, and the current plan includes both, but worth confirming that a command line override is wanted at all rather than always deferring to the stored choice.
- Is a per-clip "read the text in this one now" action wanted later, for the case where a user finds one clip whose on-screen text they need without enabling the pass library-wide? Out of scope here, but the force-index table is the obvious model if it comes up.
