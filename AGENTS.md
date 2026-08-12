# Brolly

Local, on-device semantic search over B-roll footage, running entirely on an
Apple Silicon Mac. No uploads, no accounts, no cloud. This repo is a fork of
sentrysearch with a web UI (`webui/`) added on top. Four search modes: scene
(describe the shot), on-screen text (OCR), spoken words (transcript), and
people (face recognition). Footage is indexed once, then searched instantly.

Note: `README.md` is the upstream sentrysearch CLI readme, not the Brolly
guide. The Brolly web app is documented in `HOWTO.md`.

## Running it (the common request)

Users drive everything through `./brolly.sh`, never by calling Python directly:

- `./brolly.sh setup`: one-time install of uv, Python 3.12, ffmpeg, and deps.
- `./brolly.sh index [FOLDER]`: indexes footage. Incremental and safe to re-run
  (skips clips already done). Uses `brolly.conf` for the footage folder when
  FOLDER is omitted. Add `--ocr` / `--speech` (or `--no-ocr` / `--no-speech`)
  to override the stored optional-pass preference for that one run. Add
  `--photos` or `--video` to walk only stills or only clips; default
  auto-detects. Speech is a no-op for photos.
- `./brolly.sh start`: launches the web UI at http://localhost:8756 and opens
  the browser. Use `BROLL_PORT=8757` (or another free port) when a video
  Brolly is already on 8756.

Config is `brolly.conf` (copy from `brolly.conf.example`): `BROLL_FOOTAGE` (the
footage folder), `BROLL_MODEL` (`qwen2b` default; `qwen8b` on a 32GB+ Mac for
higher quality at more memory and time), `BROLL_PORT`, and optionally
`BROLL_DATA` (durable index root: SQLite + Chroma under `db/`). Default index
location is `~/.sentrysearch/broll_data`. Point `BROLL_DATA` at a folder on the
footage SSD (or set it in Settings → Index location) so the index can travel
with the drive. Settings also export/import that index folder for hand-off;
model weights stay separate (`HF_HOME` / `INSIGHTFACE_HOME`).

## Fresh-machine setup (what a new install must know)

The code is in git. The footage and the search index are NOT, and do not
transfer with a clone:

- Footage (whatever `BROLL_FOOTAGE` points at) is gitignored.
- The index (scene vectors in ChromaDB, plus faces, text, and metadata in
  SQLite) lives under `~/.sentrysearch/` on each machine, keyed by absolute
  file paths. It is per-machine and must be rebuilt locally.

So a fresh clone must: get the footage onto the machine, run `./brolly.sh
setup`, set `BROLL_FOOTAGE` in `brolly.conf`, run `./brolly.sh index` (the slow
part; first run downloads models: about 4GB scene, 150MB speech, 330MB faces),
then `./brolly.sh start`. Enrolled people also live in the local index, so they
are re-enrolled per machine. Indexing a large library is an overnight-scale
job; it is incremental, so adding footage later just re-runs the index command.

## Layout

- `webui/`: FastAPI backend (`app.py`), single-page UI (`static/index.html`),
  index passes (`indexer_extra.py`: metadata, OCR, speech, faces;
  `indexer_photos.py`: stills), media discovery (`media.py`), indexing
  preferences (`index_settings.py`), SQLite storage (`sidecar.py`).
- `sentrysearch/`: the underlying CLI and local Qwen3-VL embedder plus ChromaDB
  store.
- `openspec/`: capability specs (`specs/`) and the OpenSpec change workflow. New
  features are proposed as a change here before implementation.
- `~/.sentrysearch/`: per-machine index data (not in the repo).

## Face recognition (People mode)

InsightFace buffalo_l (RetinaFace-family detection plus ArcFace embeddings) via
onnxruntime, on-device. Enroll a person from a few reference photos, or skip
photos entirely: Browse faces clusters every indexed detection into a per-folder
cast list (on demand, never persisted; webui/faces.py holds the calibrated
greedy clustering), where naming a group enrolls that person from their own
footage, scoped globally or to one folder. Persons can be renamed, merged, and
promoted between scopes; the clip viewer has an off-by-default Faces toggle
that outlines indexed detections while paused, with find-or-name actions per
box. Enrollment photos are never persisted, only a face signature plus one
small crop for the UI. The pretrained face model weights are licensed for
non-commercial research use only: fine for internal use on your own footage,
but they must be replaced or relicensed before Brolly could become a
commercial product.

## Conventions (when editing)

- No `console.log` in shipped code; no emojis in code; no em dashes in prose.
- Run tests with `uv run python -m pytest webui/tests -q` (fixtures isolate
  their own data dirs).
- Index passes must stay incremental and per-file resilient (one bad clip never
  aborts the batch) and must never load the Qwen model: OCR, speech, and faces
  each run as their own stage to respect the on-device memory budget.
- Scene, metadata and faces always run. OCR and speech are optional and default
  to OFF (both dominate a run's wall clock), gated in the orchestrators
  (`_run_reindex`, `indexer_extra.main`) and never inside `run_ocr`/`run_speech`.
  That is what keeps the `ocr_done`/`speech_done` marks meaning "processed", so
  enabling a pass later backfills the whole library on the next run.
- Any live probe of the app (TestClient, uvicorn, or direct sidecar calls) hits
  the real `~/.sentrysearch/` index unless `BROLL_DATA` is pointed at a temp dir
  first.
- Sidecar `files.media_type` is `video` or `photo`. Existing rows migrate to
  `video`. Photo scene vectors live in a separate Chroma collection
  (`dashcam_photos_local_<model>`), never in the video chunk collection.
- Photo work in this repo must not open or write a concurrent video index.
  Use a dedicated `BROLL_DATA` (for example
  `/Volumes/T7 Shield 1/brolly-index-photos-test`) and never point it at the
  video checkout's data dir. Do not stop or restart a video indexer running
  in `/Users/dewa/Documents/github-experiments/brolly`.
- v1 stills: `.jpg` / `.jpeg` / `.png` only. Skip `.heic` and `.arw` entirely
  (do not decode, do not claim support).
