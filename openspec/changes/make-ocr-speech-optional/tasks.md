## 1. Shared settings module

- [x] 1.1 Create `webui/index_settings.py` with `load()` and `save()` that read and write `index_settings.json` under `sidecar.data_dir()`, carrying the existing `skip_long` and `max_minutes` keys plus new `ocr` and `speech` booleans defaulting to `False`
- [x] 1.2 Keep the loader tolerant in the way `_load_index_settings` already is: a missing file, corrupt JSON, a missing key, or a wrong type falls back to the default rather than raising
- [x] 1.3 Move `_DEFAULT_INDEX_SETTINGS`, `_load_index_settings`, and `_save_index_settings` out of `webui/app.py` and have `app.py` delegate to the new module, so `INDEX_SETTINGS_FILE` no longer resolves `BROLL_DATA` at import time while `sidecar.data_dir()` reads it live
- [x] 1.4 Add tests in `webui/tests/` for the loader: fresh install defaults both passes off, a legacy file with only `skip_long`/`max_minutes` reads both off, a corrupt file reads both off, a saved choice round-trips

## 2. Backend: gate the passes

- [x] 2.1 Extend `IndexSettingsBody` and both `/api/index_settings` handlers in `webui/app.py` with the `ocr` and `speech` booleans
- [x] 2.2 In `_run_reindex()`, read the two preferences once at run start alongside `max_seconds` and `force_paths`, and call `_run_ocr_stage()` / `_run_speech_stage()` only when the matching preference is on
- [x] 2.3 Add an `index_passes` object (`{"ocr": bool, "speech": bool}`) to the `/api/status` payload
- [x] 2.4 Add tests: a reindex with both passes off never calls the OCR or speech stage, with one on calls only that one, and a preference changed mid-run does not affect the run in flight

## 3. Backend: search empty-state signal

- [x] 3.1 Add a cheap `EXISTS`-style helper to `webui/sidecar.py` that answers whether any segment of a given source has ever been stored, without counting the table
- [x] 3.2 Return the pass-enabled and ever-indexed booleans for the queried source from `/api/search_text`
- [x] 3.3 Add tests covering the three states: pass off with nothing indexed, pass off with segments present, pass on

## 4. Command line path

- [x] 4.1 Give `indexer_extra.main()` argument parsing for `--ocr` / `--no-ocr` and `--speech` / `--no-speech`, falling back to the stored preference when a flag is absent
- [x] 4.2 Skip the corresponding `run_ocr` / `run_speech` call and its summary line when the pass is off, and print which passes the run will execute before it starts
- [x] 4.3 Update `brolly.sh` to pass any flags through to `python -m webui.indexer_extra`, and adjust the "Recording clip metadata, on-screen text, transcripts, and faces..." message so it does not name passes that will not run
- [x] 4.4 Add tests for the flag-versus-stored-preference precedence

## 5. Lazy imports

- [x] 5.1 Move the `ocrmac` import from module top into `run_ocr()`, and the `pywhispercpp` import into `run_speech()`, once per pass rather than per file
- [x] 5.2 Make an import failure abort just that pass with one clear message, so a missing dependency never surfaces as every clip failing individually
- [x] 5.3 Add a test that a failed pass import is reported once and does not abort the rest of the run

## 6. Frontend: Settings toggles

- [x] 6.1 Add "Read on-screen text" and "Transcribe speech" toggles to the Settings panel in `webui/static/index.html`, next to the existing "Skip long videos" control
- [x] 6.2 Wire both into the existing `loadIndexSettings` / `saveIndexSettings` pair so they persist through `/api/index_settings`
- [x] 6.3 Write the hint copy: each pass makes indexing slower, turning one on catches up on clips already in the library at the next re-index, turning one off keeps everything already indexed searchable

## 7. Frontend: progress stepper

- [x] 7.1 Build `RX_ORDER` and the step numbers by filtering the `RX_STAGES` table against `index_passes` from `/api/status`, instead of the hard-coded five-entry list
- [x] 7.2 Confirm the "Step N of M" text, the stepper dots, and the partial-success all-done path all read correctly for a three-stage run and a five-stage run

## 8. Frontend: search empty states

- [x] 8.1 Keep the "On-screen text" and "Spoken" mode buttons enabled at all times
- [x] 8.2 When a text or spoken search returns nothing and that pass has never indexed anything, show the not-indexed message pointing at Settings instead of the generic no-results state
- [x] 8.3 When the pass is off but segments exist, show the normal no-results state with a quiet note that only clips indexed before it was switched off are covered

## 9. Docs and verification

- [x] 9.1 Update `AGENTS.md`, which currently describes `indexer_extra.py` as four unconditional passes
- [x] 9.2 Update `HOWTO.md` with the two new settings, the off-by-default behavior, and what changes for an existing library after upgrading
- [x] 9.3 Audit `webui/tests/test_app.py` and `webui/tests/test_indexer_extra.py` for assumptions that all four extra passes always run
- [x] 9.4 Run the full suite with `uv run python -m pytest webui/tests -q` (whole directory, not a single file)
- [x] 9.5 Manual verify against the real library with `BROLL_DATA` pointed at a temp dir first: default run skips both passes and shows three steps, turning OCR on backfills clips indexed while it was off, turning it back off leaves that text searchable
