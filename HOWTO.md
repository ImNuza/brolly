# Brolly: How to Use It

Brolly finds your B-roll footage two ways, all from one search box on your Mac:

- **Describe a scene** ("someone handing over a box", "boats on the river at night").
- **Find a person** (enroll someone once from a few photos, then see every clip they appear in).

You can also drop in a reference photo to find similar-looking clips. Everything runs on your Mac. Nothing is uploaded, there are no accounts, and there is no monthly cost.

## What you need

- An Apple Silicon Mac (M1 or newer) with **24GB of memory** or more. On a
  machine with 32GB or more you can switch to the higher-quality `qwen8b`
  scene model (see "Good to know" below).
- Free disk for the models (about **4.5GB** total: a few GB for scene search
  and ~330MB for faces) plus the search index. The index is small next to the
  footage but grows with the size of your library, so leave headroom for a
  large one.
- macOS, and a few minutes for the one-time setup.

## One-time setup

1. Install Homebrew if you do not have it (it asks for your Mac password):
   open https://brew.sh and follow the one-line install, then continue.

2. In Terminal, go to this project folder and run setup:
   ```
   cd /path/to/brolly
   ./brolly.sh setup
   ```
   This installs everything Brolly needs (uv, Python 3.12, ffmpeg, PyTorch, and
   the face-recognition library). Run it once.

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

Indexing does three things per clip: it learns the scene (for scene search),
records basic details (length, date, resolution, and a small fingerprint that
lets Brolly reconnect clips you later rename or move), and detects faces (for
People search). The first run downloads the models (a few GB for scene search
and about 330MB for faces). This is the slow part, so a large library is an
overnight job. It runs once; when you add new footage later, run it again (it
skips clips it has already done) or press **Re-index** in the app.

You do not have to wait for indexing to finish before you start searching.
Search stays available the whole time a re-index is running, and freshly
indexed clips show up in results as they land.

### The two-pane layout

The app has two sides:

- The **left pane** is your list of folders. Each folder shows how many clips
  are indexed in it, plus a small **+N** badge counting videos sitting on disk
  in that folder that Brolly has not indexed yet. This is also where indexing
  progress and the Pause / Resume buttons appear while a re-index runs.
- The **right pane** is where you search: the search box, the Scene / People
  mode switch, the filters, and your result cards.

### Choosing which folder to search

Brolly keeps a *list* of folders and can search across all of them at once, or
just one.

- Click any folder in the left pane to scope every search to just that folder.
- Click the **All folders** row at the top of the list to search your whole
  library again. That is the default.

There is no separate "Folder" dropdown by the search box any more; picking a
folder on the left is how you narrow things down.

### Adding and removing folders

Open **Folders** (the button in the top bar, next to Re-index) to manage the list:

- **Add this folder** stacks a folder onto your library without disturbing the
  folders already indexed, handy for a second drive or another shoot. Adding a
  folder that Brolly already covers just checks it for new clips rather than
  indexing anything twice.
- The **✕** next to a folder (in the left pane or in Folders) removes it: its
  clips stop showing in search. Your actual video files on disk are never
  touched.

If a folder lives on a drive that is currently unplugged, it is dimmed and
marked **offline** in the left pane, and its clips are dimmed and marked
**drive not connected** in results. Reconnect the drive to play or export them
again. If a clip's file was moved or renamed on disk, it is marked **file
moved**; the next re-index reconnects it automatically.

## Searching

```
./brolly.sh start
```

Your browser opens to the search page. At the top of the right pane is a
**mode** switch:

- **Scene**: type what happens in the shot.
- **People**: click a person you have enrolled and see every clip they appear in.

Two more ways in:

- **Search by image**: use the image button by the search box to pick a photo
  (or drag a photo onto the box), and get clips that look similar. The photo
  stays on your Mac.
- **Find similar**: on any scene result, ask for more clips like it.

Narrow the results with the two filters under the search box:

- **Shoot date**: a "Shot ... to ..." date range that limits results to
  footage filmed in that window.
- **Confidence**: a dropdown (Show all / Medium & up / High only) that hides
  weaker matches.

**Clear filters** resets those two (your folder choice on the left is left
alone). **Highlights** skips the query and surfaces the most visually
distinctive clips in whatever folder you have selected.

For each result you can:

- **Click the thumbnail** to preview. The preview starts at the moment that
  matched, not the top of the clip.
- **Skim by hovering**: sweep the mouse across a card's thumbnail and it plays
  through the clip like a Final Cut or CapCut library, with a line and a live
  time following your cursor.
- **Copy the timecode** of that moment.
- **Reveal in Finder** to grab the file, or **Copy path**.
- **Favorite** it, or **add it to a collection**.

Some cards show small clickable timecodes underneath: other moments in the
same clip that also matched. Click one to open the clip right there.

To stop the app, press Ctrl+C in the Terminal window, or just close it.

## Finding people

Switch to the **People** mode and enroll someone once:

1. Click **+ Add person**, type their name, and pick a few clear photos of them
   (2 to 5 work well; different settings help). The photos can come from
   anywhere: exports from other videos, phone pictures, screenshots.
2. Their face appears as a chip in the People row. Click it to see every clip
   they are in, each pointing at the exact moments they are on screen. Typing
   in the box filters that row of people by name.
3. **Match** controls how strict the face matching is. Normal is right for most
   libraries; use Strict if you see wrong people in the results, or Loose if
   clips you know they are in are missing.
4. To improve matching later, enroll the same name again with more photos; they
   are added to the same person. The small x on a chip removes the person.
5. **Search by photo** finds whoever is in a photo without enrolling them.

### Browse faces: the cast list

You do not need reference photos at all. **Browse faces** shows every face
detected in the footage you are looking at (scoped to the folder you picked on
the left, or the whole library), grouped by person and sorted by how many clips
they appear in: the cast list for that event.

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
on your Mac and are still there next time you open the app. Open **Collections**
to see Favorites and every collection you have made, each shown in the normal
result grid with the same preview and reveal actions.

## Sending clips to CapCut

**Drag a single clip straight in.** Drag any result thumbnail out of the
browser and let go over CapCut's media panel. A small orange dot appears where
you let go and the clip drops itself in within about a second. If Brolly does
not have permission to finish the drop for you, a small card appears at that
spot instead; drag that card the last inch into CapCut and you are done. The
card also shows up whenever the app under your cursor can't take the clip
automatically (including Finder, the Desktop, and the browser window itself,
so letting go anywhere on your own screen works), and the drag is never lost.
This works across monitors too: if CapCut lives on your other screen, drag
the clip over to it and let go; Brolly checks where your mouse really is,
so a second display never confuses it.

Why the extra step exists: web browsers are not allowed to hand a real file
to another app when you drag out of a page; the drop lands empty no matter
what the page does. The card is a native macOS hand-off that carries the
actual file, exactly like dragging from Finder.

**Skip the extra step: the corner grip.** Hover a result and a small dotted
grip appears in its top-right corner. Press it and drag in one continuous
motion; nothing needs to be dropped twice. Release over CapCut and, with the
Accessibility permission, the clip drops itself in right there; release
anywhere else and the pickup card appears exactly where you let go. The same
grip on the staging tray aims the whole selected batch at once. (In Select
mode the corner shows the checkmark instead; use the tray's grip there.)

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

**Send several clips at once.** Turn on **Select**, pick your clips, and the
staging tray offers three exits:

- **Drag all** (the dotted grip at the tray's left): one drag drops every
  staged clip into CapCut at once, same hand-off card as the single-clip drag.
- **Send to CapCut**: pick one of your CapCut projects and the clips land in
  its media panel, ready the next time you open it. The project must be closed
  in CapCut first (CapCut only re-reads a project when it opens it), so open
  projects are shown greyed out with a "close it first" hint; one click undoes
  a send.
- **Export folder**: gather the clips into a folder on disk, for hand-offs,
  archiving, or any other editor.

Your staged selection survives a page reload, so you will not lose it by
refreshing. Before exporting a folder, choose how it should hold the clips:

- **Links (default)**: lightweight links to the original files. Nothing is
  copied, so exporting is instant even for a large selection. Fine for Finder
  and most apps, but **CapCut refuses to import them**, its importer only
  accepts real files.
- **Copies**: check "Copy files (CapCut needs this)" to write real,
  independent copies. Self-contained, movable, and CapCut-friendly, at the
  cost of disk space and write time. For CapCut, skip the folder entirely
  when you can: Drag all and Send to CapCut both reference your originals
  with zero copying.

Exports go to `~/broll-exports` by default (change it with `BROLL_EXPORT_DIR`).

## Good to know

- Everything runs locally. Your footage never leaves the Mac, and the app makes
  no network calls once set up.
- Search is instant. Only indexing is slow, and only the first time (and after
  you add new footage) - and you can keep searching while it runs.
- You can search while a re-index is running; only the Re-index button is
  switched off during a run. Freshly indexed clips appear in results as they
  land, and you can Pause and Resume indexing from the left pane at any time.
- Keep the footage folder connected whenever you index or open results. The index
  stores each file's location.
- If you rename or move clips, the next re-index reconnects them automatically
  (no re-indexing from scratch, and your favorites are kept). Run
  `./brolly.sh index` again after a big reorganize.
- The scene model defaults to `qwen2b`, which fits a 24GB Mac. If your Mac has
  32GB or more, set `BROLL_MODEL="qwen8b"` in `brolly.conf` for a higher
  ceiling (it uses noticeably more memory and takes longer to index). Switching
  models means a fresh index, since the two are stored separately, so pick one
  before indexing a large library. If search feels slow, close heavy apps (like
  a video editor) while the app is running.
- **Skip long videos** (in Folders) keeps your library full of short B-roll: turn
  it on with a minutes value and clips longer than that are left out (and any
  already indexed are removed on the next re-index). Anything skipped shows up in
  a "Not added yet (too long)" list with an **Add anyway** button for the odd
  one you do want.
- **Model memory** (in Folders) can unload the model when you have not searched
  for a while, freeing memory, with a live countdown to sleep. Turn it off and
  every search is instant.
- The face models (InsightFace buffalo_l) are licensed for non-commercial
  research use only. That is fine for using Brolly on your own footage, but if
  Brolly is ever turned into a product or sold, the face models must be
  replaced or relicensed first.

## If something goes wrong

- **"command not found: brew"** during setup: install Homebrew (step 1 above).
- **Setup fails on PyTorch or Python**: it pins Python 3.12 on purpose, because
  newer Python breaks PyTorch. Let setup finish each step.
- **A person search finds nothing or misses clips**: make sure indexing has run
  since the People feature was added (faces are recorded at index time). Then
  try Loose match, or enroll the same name again with a few more, clearer
  photos.
- **The face model download failed**: the first index after adding People needs
  internet once (about 330MB). Reconnect and run `./brolly.sh index` again; it
  resumes where it stopped.
- **Results will not open / previews are blank**: the footage drive is probably
  disconnected, or files were moved. Reconnect the drive, or re-index (a
  re-index reconnects moved and renamed clips).
- **"address already in use"**: the app is already running, or change `BROLL_PORT`
  in `brolly.conf`.