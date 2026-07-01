# B-roll Search: Proposed Features

Date: 2026-07-01

## What we have today

The tool already lets the editor search the B-roll library by describing a scene in plain language ("someone handing over a box", "boats on the river at night") and getting back the matching clips, ranked by relevance, with instant previews. It runs entirely on the editor's Mac. No uploads, no accounts, no monthly cost, and the footage never leaves the machine.

This document proposes the next set of features. It focuses on what each one lets the editor do and why it helps, not on how it is built.

## Principles these features keep

- **Private by default.** Everything runs on the editor's Mac. Unreleased footage never leaves it.
- **No ongoing cost.** All of it uses free, on-device tools.
- **Fits the editor's machine.** Designed to run on a 24GB Mac. The main trade-off is a longer one-time indexing pass as we add more kinds of analysis.

Features are grouped by effort and value, so the cheapest high-impact wins come first.

---

## Tier 1: Quick wins (the engine can nearly do these already)

### Folder-scoped search
- **Purpose:** sometimes you only care about one shoot or one project folder, not the whole library.
- **Outcome:** limit any search to a chosen subfolder.
- **Benefit:** cleaner, faster results when you already know roughly where to look.

### Search by image and "find similar clips"
- **Purpose:** words are not always the fastest way to describe a look.
- **Outcome:** drop in a reference photo, or click a clip and ask for "more like this", to find visually similar shots.
- **Benefit:** match a style, color, or composition without having to put it into words.

### Duplicate and best-take grouping
- **Purpose:** a shoot produces many near-identical takes of the same moment.
- **Outcome:** near-duplicate clips are grouped, so you see one and expand to compare takes.
- **Benefit:** less scrolling through repeats, and a faster pick of the best take.

### Highlights
- **Purpose:** sometimes you just want to see what is interesting in a folder.
- **Outcome:** a view that surfaces the most visually distinctive clips.
- **Benefit:** a quick way to explore unfamiliar footage or resurface forgotten gems.

### Filters
- **Purpose:** narrow results by simple properties.
- **Outcome:** filter by clip length, shoot date, or resolution.
- **Benefit:** reach the right clip faster when a scene match alone returns a lot.

---

## Tier 2: Core additions (the main upgrades)

### Precise timestamps: jump to the moment
- **Purpose:** a longer clip is not one single thing; the moment you want might be ninety seconds in.
- **Outcome:** results point to the exact time range where the match happens, and the preview starts there.
- **Benefit:** no more scrubbing through a clip to find the second that matters. This mostly comes for free once the two features below are in, because both are naturally time-stamped.

### OCR: search on-screen text
- **Purpose:** a lot of meaning is written in the picture, on signs, slides, posters, name tags, and product boxes.
- **Outcome:** search for words that appear on screen, like a booth name or a slide title, and land on the clip and the moment they show.
- **Benefit:** find footage by the text inside it, which scene search alone cannot do.

### Transcripts: search spoken words
- **Purpose:** in interviews and events, what people say is often how you remember a clip.
- **Outcome:** every clip's audio is transcribed, so you can search for a phrase someone said and jump to that exact line.
- **Benefit:** find the soundbite, not just the scene. Most useful on clips that contain real speech.

### Export selections to your editor
- **Purpose:** finding the clip is only useful if it gets into the edit.
- **Outcome:** select several results and send them straight to DaVinci or Premiere, as a folder or a ready-to-import list.
- **Benefit:** closes the loop from "found it" to "it is on my timeline" without hunting in Finder.

### Bins, favorites, and collections
- **Purpose:** a project needs the same clips gathered in one place across several sessions.
- **Outcome:** save clips into named collections for a project or theme.
- **Benefit:** build a shortlist as you search, and return to it later.

---

## Tier 3: Bigger bet

### Face recognition: find a person
- **Purpose:** often the real search is "every shot with this person in it."
- **Outcome:** upload a photo of someone and get back the clips they appear in.
- **Benefit:** assemble a person's shots in seconds instead of watching everything.
- **Note:** this is the heaviest and most finicky feature (angles, blur, and crowds need tuning) and runs as its own separate analysis pass. As an internal tool we can use a strong free model; if it ever becomes a product, we would choose one with a commercial-friendly license.

---

## What powers this (kept brief)

All of these layer on top of the existing search engine using free, on-device tools: the same AI already handles search-by-image, similar-clips, duplicates, and highlights; on-device text recognition handles OCR; a local speech-to-text model handles transcripts; and a local face model handles face recognition. Nothing new to pay for, and nothing sent to the cloud.

## Suggested order

Start with Tier 1, since it is fast and mostly already possible. Then Tier 2, where OCR and transcripts add the biggest new reach and bring precise timestamps along with them. Treat face recognition as its own focused project at the end.
