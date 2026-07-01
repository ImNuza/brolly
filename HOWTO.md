# B-roll Search: How to Use It

Search your B-roll by describing a scene ("someone handing over a box", "boats on the river at night") and get the matching clips back, ranked, with previews. Everything runs on your Mac. Nothing is uploaded.

## What you need

- An Apple Silicon Mac (M1 or newer) with **24GB of memory** or more.
- About **20GB of free disk** (the AI model is ~4GB, plus room for the search index).
- macOS, and a few minutes for the one-time setup.

## One-time setup

1. Install Homebrew if you do not have it (it asks for your Mac password):
   open https://brew.sh and follow the one-line install, then continue.

2. In Terminal, go to this project folder and run setup:
   ```
   cd /path/to/broll-search
   ./broll.sh setup
   ```
   This installs everything (uv, Python 3.12, ffmpeg, and PyTorch). Run it once.

3. Tell it where your footage is:
   ```
   cp broll.conf.example broll.conf
   ```
   Open `broll.conf` and set `BROLL_FOOTAGE` to your B-roll folder. It can be a
   local folder or a mounted drive such as `/Volumes/YourDrive/BRoll`.

## Index your footage (once, and after adding new clips)

```
./broll.sh index
```

The first run downloads the model (~4GB), then processes every clip. Indexing is
the slow part: budget roughly 7 to 10 seconds per clip, so a large library is an
overnight job. It only runs once. When you add new footage later, run it again
(it skips clips it has already done) or use the **Re-index** button in the app.

## Search

```
./broll.sh start
```

Your browser opens to the search page. Type what you are looking for, press Enter,
and you get a grid of matching clips ranked by relevance (the orange number is the
confidence score). For each result you can:

- **Click the thumbnail** to preview the clip inline.
- **Reveal in Finder** to grab the file and drag it into DaVinci or Premiere.
- **Copy path** to paste the file path anywhere.

To stop the app, press Ctrl+C in the Terminal window, or just close it.

## Good to know

- Keep the footage folder connected (plugged in or mounted) whenever you index or
  open results. The index stores each file's location.
- Do not rename or move clips after indexing, or their results will not open. If
  you reorganize, just run `./broll.sh index` again.
- Search itself is instant. Only indexing is slow, and only the first time.
- The model (`qwen2b`) is chosen to fit a 24GB Mac. If it feels slow, close heavy
  apps (like a video editor) while the search app is running.

## If something goes wrong

- **"command not found: brew"** during setup: install Homebrew (step 1 above).
- **Setup fails on PyTorch or Python**: make sure setup finished step by step; it
  pins Python 3.12 on purpose, because newer Python breaks PyTorch.
- **Results will not open / previews are blank**: the footage drive is probably
  disconnected, or files were moved. Reconnect the drive, or re-index.
- **"address already in use"**: the app is already running, or change `BROLL_PORT`
  in `broll.conf`.
