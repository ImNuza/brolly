## Why

A re-index runs five stages back to back, and two of them (on-screen text and speech) are the slow ones nobody always needs. Reading text off sampled frames and transcribing every clip's audio with Whisper can double or triple the wall-clock time of a run, even when the user only ever searches by scene and by person. Those two passes should be something you switch on when you want them, not a tax on every index.

## What Changes

- Add two indexing preferences, "Read on-screen text" and "Transcribe speech", both **off by default**. Scene indexing, clip metadata, and face recognition stay always-on and cannot be switched off.
- Gate the OCR and speech stages of a re-index on those preferences. When a preference is off, that stage is skipped entirely and the run reports fewer steps rather than showing an empty stage.
- Persist the preferences next to the existing "Skip long videos" setting, so one stored choice governs both the web re-index and the `./brolly.sh index` command line path.
- Add `--ocr` and `--speech` opt-in flags to the command line pass, for a one-off run that ignores the stored preference.
- Surface both toggles in the Settings panel, alongside the length limit, with a plain-language note that turning one on makes indexing slower and that the next re-index will backfill the clips it skipped.
- Keep the "On-screen text" and "Spoken" search modes visible and usable at all times. Anything indexed while a pass was on stays searchable after it is switched off. When a search in one of those modes finds nothing and that pass has never run, the results area explains why and points at Settings instead of showing a bare "no results".
- **BREAKING** (behavioral, not API): after this change a fresh install indexes no on-screen text and no transcripts until the user asks for them. Existing libraries keep every OCR and transcript segment already stored; they simply stop gaining new ones until the preference is turned on.

## Capabilities

### New Capabilities
- `optional-index-passes`: which indexing passes are mandatory versus opt-in, the stored preferences that control them, their defaults, how a run reports the stages it actually plans to run, and the guarantee that enabling a pass later backfills the clips it previously skipped.

### Modified Capabilities
- `ocr-text-search`: the "Index on-screen text" requirement becomes conditional on the on-screen-text preference rather than running on every index. Search gains an explicit not-indexed-yet response so an empty result is distinguishable from "the pass ran and found nothing".
- `transcript-search`: the "Transcribe clip audio" requirement becomes conditional on the speech preference in the same way, with the matching not-indexed-yet response for spoken search.

## Impact

- `webui/app.py`: `_DEFAULT_INDEX_SETTINGS`, `_load_index_settings`, `IndexSettingsBody`, and the `/api/index_settings` endpoints gain the two flags. `_run_reindex` gates its calls to `_run_ocr_stage` and `_run_speech_stage`. `/api/status` reports the enabled passes so the progress bar can size itself. `/api/search_text` reports whether the relevant pass has ever run.
- `webui/indexer_extra.py`: `main()` learns the two flags and reads the stored preference when they are absent.
- `webui/static/index.html`: two Settings toggles, a stage list that adapts to the enabled passes rather than a hard-coded five, and the not-indexed-yet empty state for text and spoken search.
- `webui/sidecar.py`: no schema change. The existing `ocr_done` and `speech_done` marks already make each pass incremental, which is what makes switching a pass on later backfill correctly with no extra bookkeeping.
- `brolly.sh`: passes the new flags through to the `python -m webui.indexer_extra` call.
- No new dependencies. `ocrmac` and `pywhispercpp` stay required, since a user can turn either pass on at any time.
- Docs: `HOWTO.md` and `AGENTS.md` both describe indexing as four unconditional extra passes and need updating.
