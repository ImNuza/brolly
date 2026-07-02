# precise-timestamps Specification

## Purpose

Return the matched time range within each source clip, start inline previews at the matched moment rather than the clip head, and let the user copy a result's matched start time in a standard timecode format.

## Requirements

### Requirement: Return the matched time range

Each search result SHALL include the time range within the source clip where the match occurs, derived from the matched chunk or chunks.

#### Scenario: Result reports a time range

- **WHEN** a query matches a moment inside a clip
- **THEN** the result reports the start and end time of the matched range within that clip

#### Scenario: Clip matches at multiple moments

- **WHEN** a clip matches the query at more than one moment
- **THEN** the result exposes the best matched range and can surface the other matching ranges

### Requirement: Preview starts at the matched moment

When previewing a result, the system SHALL begin playback at the matched range's start time rather than at the clip head.

#### Scenario: Inline preview jumps to the match

- **WHEN** the user previews a result that matched partway into the clip
- **THEN** playback begins at the matched range's start time

### Requirement: Copy the matched timecode

The system SHALL let the user copy a result's matched start time in a standard timecode format.

#### Scenario: Copying the timecode

- **WHEN** the user copies a result's timecode
- **THEN** the matched start time is placed on the clipboard in a standard timecode format
