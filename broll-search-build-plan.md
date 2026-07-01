# B-roll Semantic Search — Build Plan

A spec for building an in-house tool that lets the editor search their B-roll by describing a scene ("me walking", "someone eating") and get back the matching files and timestamps. Written to be handed to a coding agent.

## Goal

Give the Petani editor a search box for their B-roll library. Type a plain-language description, get back the video files (and the moment inside each) that match, ranked by relevance. Runs entirely on their MacBook Pro, no cloud, no accounts.

## Locked decisions

- **Base:** fork `ssrajadh/sentrysearch` (Apache-2.0, permissive, fine for in-house use). It already does the hard part: split video into chunks, embed each chunk into a shared vector space with text, store in ChromaDB, search by cosine similarity.
- **Embedding model:** the repo's local Qwen3-VL 8B backend (`--backend local`). Auto-selected on Apple Silicon with 24GB+ RAM. Free, private, footage never leaves the laptop.
- **Vector store:** ChromaDB, local file on the laptop (already what the repo uses).
- **Footage source:** a folder the editor points at. Can be a mounted NAS path. Recursive scan of `.mp4` and `.mov`, which the repo already does.
- **Interface:** a local web UI on `localhost`. Single user, so no login, no hosting. FastAPI backend that calls the fork's index/search functions, plus a simple single-page frontend.
- **Not cloud.** 24GB runs the good local model, and the footage is someone else's unreleased work, so keeping it on the machine is the right default.

## Assumptions and constraints

- The Mac is Apple Silicon with 24GB RAM. If it's actually 16GB, the model drops to Qwen 2B and search quality falls, revisit this.
- Dewa is driving a coding agent and not writing code by hand. That means every phase needs a real test step, because the agent can produce something that runs but returns bad matches, and you have to catch that by testing on real footage, not by reading code.
- Python must be 3.11 or 3.12. macOS often defaults to 3.13+, which breaks the PyTorch wheels the local model needs. Pin 3.12 with `uv`.
- `ffmpeg` installed via `brew install ffmpeg` (the local video decoder needs it).
- "Find me specifically" (identity, not just "a person") is out of scope for v1. It's a separate face-recognition layer, noted at the end.

## The core design, in one paragraph

Heavy work happens once, at indexing. Each video gets chunked, each chunk is embedded into a vector, vectors go into ChromaDB. That's the slow, expensive step, and it only reruns when new footage is added. Search is cheap: the query text is embedded into the same space and matched against stored vectors in well under a second, even across tens of hours. You are storing vectors, not written captions. Do not build a "describe every clip in text, then match words" version. It loses information and it's slower.

## Environment setup

### Working directory and the fork

Agent: create the working directory at `/Users/dewa/Documents/github-experiments` if it doesn't exist, then clone SentrySearch into it. Do all work inside there.

```
mkdir -p /Users/dewa/Documents/github-experiments
cd /Users/dewa/Documents/github-experiments
git clone https://github.com/ssrajadh/sentrysearch.git broll-search
cd broll-search
```

If Dewa has already made his own fork on GitHub, clone his fork's URL instead of upstream, so he can commit his changes. Everything lives in `/Users/dewa/Documents/github-experiments/broll-search`.

### Footage folder

The B-roll stays where it already lives. Point the tool at that folder, do not copy videos into the project.

- Pick one top-level folder that holds all the B-roll. Subfolders are fine, the scan is recursive. If it's on a NAS or external drive, use the mounted path, e.g. `/Volumes/BRollDrive/...`.
- That folder or drive must be connected both when indexing and when opening a result.
- Do not move or rename source files after indexing. The index stores each file's path, so moving a file breaks its result. If files move, re-index (incremental, not a full redo).
- Keep the ChromaDB index on the laptop's internal disk, not on the NAS, so search stays fast.

### Who installs what

The local AI model is not a manual install. It downloads itself the first time you run indexing with `--backend local` (~16GB for the 8B model, one time). Make sure there's disk space and a decent connection, then let it run.

The agent handles, once it can run commands:

- create the working directory and clone the repo
- install `uv` (curl script, no password)
- pin Python 3.12 (`uv python install 3.12`)
- `uv tool install ".[local]"` (pulls PyTorch and the model library)
- `brew install ffmpeg`, but only if Homebrew is already installed
- trigger the model download by running the first index
- write all the code

Dewa does personally, because these hit password prompts or GUI dialogs an agent can't click:

- Install Homebrew, if you don't already have it. The install script asks for your Mac admin password and may pop the Xcode Command Line Tools installer, which you click "Install" on. After that, the agent handles `brew install ffmpeg`.
- Type your Mac password for any `sudo` step.
- Grant the coding agent permission to run shell commands and access `/Users/dewa/Documents/github-experiments`.
- Free up disk for the ~16GB model plus the index.

Quick check before starting: run `brew --version` and `git --version` in Terminal. If both print a version, the agent can take it from there. If `brew` is missing, install it first, that's the one thing most likely to need you.

## Phases

### Phase 0 — Validate before committing (0.5 to 1 day)

Do not skip this. It decides whether the whole local approach works on their actual footage.

- Install `sentrysearch` unmodified, `uv tool install ".[local]"`, Python 3.12, `brew install ffmpeg`.
- Index a real sample of the editor's B-roll (a few dozen clips, mixed content) with `--backend local`.
- Run the queries the editor actually cares about: "person walking", "eating", "close up of hands", whatever their real searches look like.
- Decision gate: is the top result right often enough to be useful? If yes, go local, proceed to Phase 1. If the matches are weak, stop and reconsider Gemini Embedding 2 as a cloud fallback before building anything on top.

Effort: an afternoon. Value: saves you from building a UI on a search engine that doesn't work for this footage.

### Phase 1 — Fork and get a clean baseline (1 to 2 days)

- Fork the repo. Don't touch the code yet.
- Set up the Mac environment cleanly (uv, pinned Python 3.12, ffmpeg, the `.[local]` extra).
- Reproduce Phase 0's index + search from the CLI inside your fork.
- Goal: a green, working baseline you understand, before you change anything.

Do NOT delete the Tesla overlay, the highlights command, or the sibling-tool hooks now. Unused code costs nothing. Deleting code you haven't read, through an agent, is how you break the core for no functional gain. Cleanup is a last step, if you bother at all.

### Phase 2 — Tune for B-roll (2 to 4 days)

The repo's defaults are tuned for 30-second dashcam clips. B-roll is often 3 to 10 second clips, many separate files.

- Drop `--chunk-duration` and adjust `--overlap` so short clips index sensibly.
- Your ask is "give me the files that show walking", so results should rank **files**, not just spit out one trimmed clip. Add a thin layer that maps chunk hits back to their source file, dedupes multiple hits from the same file, and returns a ranked file list with the best timestamp in each.
- Test file-level ranking against real queries again. This is where the agent needs your feedback most.

Effort estimate is wide because footage variety decides how much tuning you need.

### Phase 3 — Local web UI (3 to 5 days)

- FastAPI backend that imports the fork's index and search functions. No auth (single user, localhost).
- Frontend: one page. Search box up top. Results as cards: thumbnail, filename, timestamp, similarity score. Click a card to open the file at that moment or reveal it in Finder.
- Add a "re-index folder" button so the editor can refresh after dropping in new footage. Use the repo's incremental indexing so it only processes new files.

### Phase 4 — Package it for the editor (1 to 2 days)

- One-command start (a shell script, or a small menu-bar launcher).
- Point-at-folder setup for the footage path (NAS mount or local).
- A one-page how-to. This is the gap between "works on Dewa's machine" and "the editor uses it without you."

### Phase 5 — "Find me specifically" (deferred, optional, 1 to 2 weeks)

Only if the editor needs identity, not just "a person." Add a face-recognition pass that filters results to clips containing a known subject, seeded from a few reference photos. Finicky, genuinely separate work. Ship v1 without it.

## Deferred on purpose

- **Cloud backends** (Gemini, DashScope): only if Phase 0 says local quality isn't enough.
- **Multi-user / shared server:** you chose single-user. Building the server shape now would be wasted work.
- **Deleting repo "junk":** last step if ever, never first.
- **Identity matching:** Phase 5, after v1 works.

## Timeline

- Working demo (index + search on real footage, rough UI): end of week 1.
- A tool the editor uses daily: roughly 2 to 3 weeks part-time, assuming Phase 0 clears local quality.
- Anyone promising a weekend is picturing the demo, not the delivery.

## Risks

- **Biggest risk:** local 8B search quality on B-roll is unknown until you test it. Phase 0 exists to catch this early. Fallback is Gemini.
- **Chunking mismatch:** defaults assume long continuous footage, your clips are short. Phase 2 handles it, but budget for iteration.
- **"Zero lines of code" friction:** modifying a forked codebase through an agent still needs you to read diffs and test outputs to steer it. Plan for that time, or you stall at 80%.
- **Python version:** 3.13 default breaks the model. Pin 3.12.
- **Index speed:** tens of hours indexes slowly on a base M-series chip, single-digit seconds per chunk. It's a one-time overnight job, fine, just don't expect it instant.

## Open questions

- Exact Mac chip (base M, Pro, or Max) and confirmed 24GB. Affects index speed, not whether it works.
- Roughly how many hours of B-roll total, and how short are typical clips. Feeds the Phase 2 chunk tuning.
- Does the editor need "me specifically", or is "a person doing X" enough for now.
