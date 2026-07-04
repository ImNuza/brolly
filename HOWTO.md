# Brolly: How to Use It

Brolly finds your B-roll footage four ways, all from one search box on your Mac:

- **Describe a scene** ("someone handing over a box", "boats on the river at night").
- **Search on-screen text** (a booth name, a slide title, a product box).
- **Search spoken words** (a phrase someone said on camera).
- **Find a person** (enroll someone once from a few photos, then see every clip they appear in).

You can also drop in a reference photo to find similar-looking clips. Everything runs on your Mac. Nothing is uploaded, there are no accounts, and there is no monthly cost.

## What you need

- An Apple Silicon Mac (M1 or newer) with **24GB of memory** or more. On a
  machine with 32GB or more you can switch to the higher-quality `qwen8b`
  scene model (see "Good to know" below).
- Free disk for the models (about **5GB** total: a few GB for scene search,
  ~150MB for speech, ~330MB for faces) plus the search index. The index is
  small next to the footage but grows with the size of your library, so leave
  headroom for a large one.
- macOS, and a few minutes for the one-time setup.

## One-time setup

1. Install Homebrew if you do not have it (it asks for your Mac password):
   open https://brew.sh and follow the one-line install, then continue.

2. In Terminal, go to this project folder and run setup:
   ```
   cd /path/to/brolly
   ./brolly.sh setup
   ```
   This installs everything (uv, Python 3.12, ffmpeg, PyTorch, the on-screen-text
   reader, and the speech-to-text model library). Run it once.

3. Tell it where your footage is:
   ```
   cp brolly.conf.example brolly.conf
   ```
   Open `brolly.conf` and set `BROLL_FOOTAGE` to your B-roll folder. It can be a
   local folder or a mounted drive such as `/Volumes/YourDrive/BRoll`.

## Index your footage (once, and after adding new clips)

```
./brolly.sh index
```

Indexing now does five things per clip: it learns the scene (for scene search),
records basic details (length, date, resolution), reads any on-screen text,
transcribes any speech, and detects faces (for People search). The first run
downloads the models (a few GB for scene search, about 150MB for speech, about
330MB for faces). This is the slow part, so a large library is an overnight
job. It runs once; when you add new footage later, run it again (it skips
clips it has already done) or press **Re-index** in the app.

## Searching

```
./brolly.sh start
```

Your browser opens to the search page. Next to the search box is a **mode**
switch:

- **Scene**: type what happens in the shot.
- **On-screen text**: type words that appear in the picture.
- **Spoken**: type a phrase someone said.
- **People**: click a person you have enrolled and see every clip they appear in.

Two more ways in:

- **Search by image**: use the image button by the search box to pick a photo,
  and get clips that look similar.
- **Find similar**: on any scene result, ask for more clips like it.

Narrow the results with the controls under the search box:

- **Folder**: limit the search to one subfolder of your library.
- **Filters**: clip length, shoot date, and minimum resolution.
- **Group takes**: collapse near-identical takes into one card; expand to compare.
- **Highlights**: skip the query and surface the most visually distinctive clips
  in the chosen folder.

For each result you can:

- **Click the thumbnail** to preview. The preview starts at the moment that
  matched, not the top of the clip.
- **Copy the timecode** of that moment.
- **Reveal in Finder** to grab the file, or **Copy path**.
- **Favorite** it, or **add it to a collection**.

To stop the app, press Ctrl+C in the Terminal window, or just close it.

## Finding people

Switch to the **People** mode and enroll someone once:

1. Click **+ Add person**, type their name, and pick a few clear photos of them
   (2 to 5 work well; different settings help). The photos can come from
   anywhere: exports from other videos, phone pictures, screenshots.
2. Their face appears as a chip in the People row. Click it to see every clip
   they are in, each pointing at the exact moments they are on screen.
3. **Match** controls how strict the face matching is. Normal is right for most
   libraries; use Strict if you see wrong people in the results, or Loose if
   clips you know they are in are missing.
4. To improve matching later, enroll the same name again with more photos; they
   are added to the same person. The small x on a chip removes the person.
5. **Search by photo** finds whoever is in a photo without enrolling them.

### Browse faces: the cast list

You do not need reference photos at all. **Browse faces** shows every face
detected in the footage you are looking at (scoped to the folder filter, or the
whole library), grouped by person and sorted by how many clips they appear in:
the cast list for that event.

- Anyone already enrolled is labeled with their name; click their card to see
  their clips.
- An unnamed group offers **Find clips** (where else they appear) and **Name**.
  Naming enrolls them straight from the footage, using that group's best face
  shots as the reference, so it is one click from "who is this?" to searchable.
- When a folder is active, a new person is saved **for that folder only** by
  default: they show up in the People row whenever that folder is active and
  stay out of the way otherwise. Tick "Save globally" to make them visible
  everywhere, or click the small folder badge on their chip later to promote
  them.
- **Grouping** controls how strictly shots are grouped into one person. If two
  similar-looking people got merged into one group, switch to Strict; if one
  person is split across several groups, Loose gathers them. Groups are
  recomputed each visit and never stored: browsing writes nothing.

### Renaming and merging people

The pencil on a person's chip renames them. If the new name already belongs to
someone else, nothing is silently combined: you are asked whether to merge the
two into one person instead (their face references combine, so searches find
what either matched before). Merging cannot be undone, but your footage index
is never touched by it.

### Face boxes in the player

The **Faces** button in the clip viewer outlines the indexed faces while the
clip is paused (it stays off unless you turn it on). Click a box to see who it
is, jump to their clips, or name them on the spot; naming from a single box
automatically pulls in the closest matching face shots from the rest of your
footage as references. Faces are indexed every couple of seconds, so while
paused between sampled moments the boxes show the nearest sampled moment and
say which one they came from. Boxes never draw during playback.

Notes:

- Enrollment photos are processed on your Mac and are not kept: only a compact
  face signature and one small face image (for the chip) are stored, and
  removing the person deletes both.
- Faces are sampled every couple of seconds during indexing, so someone who
  flashes past for under about two seconds can be missed.
- The typed name only labels the person on this Mac; nothing about them is
  looked up anywhere.

## Collections and favorites

Gather clips as you work. Favorite a clip for one-click saving, or add clips to a
named collection (for a project or a theme). Collections and favorites are saved
on your Mac and are still there next time you open the app. Open a collection
from the sidebar to see its clips with the same preview and reveal actions.

## Sending clips to CapCut

**Drag a single clip straight in.** Drag any result thumbnail out of the
browser and let go over CapCut's media panel. A small orange dot appears where
you let go and the clip drops itself in within about a second. If Brolly does
not have permission to finish the drop for you, a small card appears at that
spot instead; drag that card the last inch into CapCut and you are done. The
card also shows up whenever the app under your cursor can't take the clip
automatically (including Finder and the Desktop), so the drag is never lost.
This works across monitors too: if CapCut lives on your other screen, drag
the clip over to it and let go; Brolly checks where your mouse really is,
so a second display never confuses it.

Why the extra step exists: web browsers are not allowed to hand a real file
to another app when you drag out of a page; the drop lands empty no matter
what the page does. The card is a native macOS hand-off that carries the
actual file, exactly like dragging from Finder.

If CapCut is in full-screen mode (on its own desktop), you cannot drop onto
it directly; let go anywhere, swipe over to CapCut, and the card will be
waiting there (it stays for a few minutes); drag it into the media panel. For
the smoothest experience keep CapCut as a regular window next to your browser.

To let Brolly finish the drop automatically (no card, it just lands): open
**System Settings → Privacy & Security → Accessibility** and switch on the
Brolly entry. macOS asks for this the first time a card appears. Note the
entry may be listed as **Brolly**, **python**, or **Terminal** depending on
how you launched the app; it is whichever one is asking. This is a broad
permission to control the mouse and keyboard while Brolly is running; Brolly
only ever uses it to finish a drop, and you can switch it back off anytime.

**Send several clips at once.** Select several results, turn on **Select**,
and export them: the app gathers the selected clips into a folder. Import
that folder into CapCut to bring the clips into your project.

Before exporting, choose how the folder should hold the clips:

- **Aliases (default)**: lightweight links to the original files. Nothing is
  copied or duplicated, so exporting is instant even for a large selection, but
  the footage folder must stay connected and in place for CapCut to read them.
- **Copies**: check "Copy files (portable)" to write real, independent copies
  instead. The exported folder is then self-contained and can be moved, zipped,
  or handed off, at the cost of using more disk space and taking longer to write.

Exports go to `~/broll-exports` by default (change it with `BROLL_EXPORT_DIR`).

**Mirror a CapCut project's import list with a bin.** Brolly's search is more
powerful than CapCut's, so you can curate clips here and have them show up in
CapCut. Click **CapCut bin** in the header to open the bin, then add clips to
it — either with the small **+** on any result, or by dragging a result onto
the open bin. Pick the CapCut project you want at the top of the bin, then
click **Sync to CapCut**: CapCut's import list (its media panel) is made to
match the bin exactly — new clips are added, and clips no longer in the bin are
removed.

It is built to be safe:

- **You see everything before it happens.** Whenever a sync would remove
  anything, Brolly shows you the exact list first and waits for you to confirm.
  Clips you imported inside CapCut yourself are flagged clearly.
- **Your edit is never touched.** Only the import list changes. Clips already
  on your timeline stay there, and are never removed even if they are not in
  the bin.
- **Undo.** After a sync, an **Undo last sync** link puts the project back
  exactly as it was.
- **The project must be closed in CapCut** for a sync to take (CapCut
  overwrites an open project from memory). Brolly tells you if it is open;
  close it, click **Refresh**, and sync. Your footage drive also has to be
  awake — Brolly refuses rather than sync a half-available bin.

The bin only ever manages video clips from your footage folder; music, images,
and anything you added from elsewhere in CapCut are left alone.

## Good to know

- Everything runs locally. Your footage never leaves the Mac, and the app makes
  no network calls once set up.
- Search is instant. Only indexing is slow, and only the first time (and after
  you add new footage).
- Keep the footage folder connected whenever you index or open results. The index
  stores each file's location.
- Do not rename or move clips after indexing, or their results will not open. If
  you reorganize, run `./brolly.sh index` again.
- The scene model defaults to `qwen2b`, which fits a 24GB Mac. If your Mac has
  32GB or more, set `BROLL_MODEL="qwen8b"` in `brolly.conf` for a higher
  ceiling (it uses noticeably more memory and takes longer to index). Switching
  models means a fresh index, since the two are stored separately, so pick one
  before indexing a large library. If search feels slow, close heavy apps (like
  a video editor) while the app is running.
- The face models (InsightFace buffalo_l) are licensed for non-commercial
  research use only. That is fine for using Brolly on your own footage, but if
  Brolly is ever turned into a product or sold, the face models must be
  replaced or relicensed first.

## If something goes wrong

- **"command not found: brew"** during setup: install Homebrew (step 1 above).
- **Setup fails on PyTorch or Python**: it pins Python 3.12 on purpose, because
  newer Python breaks PyTorch. Let setup finish each step.
- **On-screen-text or spoken search finds nothing**: those come from the indexing
  passes. Run `./brolly.sh index` (or press Re-index) so on-screen text and
  transcripts are recorded, then search again.
- **A person search finds nothing or misses clips**: make sure indexing has run
  since the People feature was added (faces are recorded at index time). Then
  try Loose match, or enroll the same name again with a few more, clearer
  photos.
- **The face model download failed**: the first index after adding People needs
  internet once (about 330MB). Reconnect and run `./brolly.sh index` again; it
  resumes where it stopped.
- **Results will not open / previews are blank**: the footage drive is probably
  disconnected, or files were moved. Reconnect the drive, or re-index.
- **"address already in use"**: the app is already running, or change `BROLL_PORT`
  in `brolly.conf`.
