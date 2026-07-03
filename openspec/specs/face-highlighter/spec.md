# face-highlighter Specification

## Purpose

Outline the indexed face detections over the paused clip viewer behind an off-by-default toggle, positioned correctly regardless of the video's aspect ratio and letterboxing, never during playback. A highlighted face can be acted on in place: identify a known person with a shortcut to their clips, find the clips an unknown face appears in, or name them, all without re-detecting or re-embedding anything.

## Requirements

### Requirement: Toggleable face boxes over the paused player

The system SHALL provide a face-highlighter toggle in the clip viewer, off by default, that draws the indexed face detections nearest the paused playhead as boxes over the video, positioned correctly regardless of the video's aspect ratio and letterboxing. Boxes SHALL NOT render during playback.

#### Scenario: Toggle on, pause, see faces

- **WHEN** the user enables the highlighter and pauses the clip
- **THEN** the faces detected nearest that moment are outlined over the video

#### Scenario: Off by default and during playback

- **WHEN** the viewer opens, or the clip is playing
- **THEN** no face boxes are shown unless the toggle is on and the clip is paused

#### Scenario: Paused between sampled moments

- **WHEN** the user pauses between two sampled timestamps
- **THEN** the nearest sample's boxes are shown together with an indication of the moment they belong to

### Requirement: Act on a highlighted face

The system SHALL let the user click a highlighted face and either find the clips where that face appears or name that person, reusing the same enrollment and matching behavior as the faces view, without re-detecting or re-embedding the face.

#### Scenario: Find from the player

- **WHEN** the user clicks a highlighted face and chooses to find their clips
- **THEN** the clips containing that face are returned with appearance timestamps

#### Scenario: Name from the player

- **WHEN** the user clicks a highlighted face and names the person
- **THEN** the person is enrolled from that detection (strengthened by matching detections the index already holds) and becomes searchable in People mode

#### Scenario: Known face is identified in place

- **WHEN** the user clicks a highlighted face that matches an enrolled person
- **THEN** the person's name is shown with a shortcut to their clips
