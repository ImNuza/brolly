## MODIFIED Requirements

### Requirement: Transcribe clip audio

During indexing, the system SHALL transcribe each clip's audio with a local speech-to-text model and store transcript segments, each with a start and end time, but only when the speech pass is enabled. When the pass is disabled the system SHALL skip transcription entirely and index the clip's other data as normal. Transcription SHALL run locally with no upload of audio or footage.

#### Scenario: Speech transcribed with timing

- **WHEN** a clip contains intelligible speech and the speech pass is enabled
- **THEN** indexing stores transcript segments, each carrying a start and end time

#### Scenario: Clip has no intelligible speech

- **WHEN** a clip has no intelligible speech, such as silence or music only, and the speech pass is enabled
- **THEN** no transcript segments are stored for that clip and indexing continues

#### Scenario: Pass is disabled

- **WHEN** a clip is indexed while the speech pass is disabled
- **THEN** no transcription runs for that clip, no transcript segments are stored, and the clip is still indexed for scene search, metadata, and faces

#### Scenario: Transcription stays on-device

- **WHEN** the speech-to-text model runs
- **THEN** it executes locally with no network upload of audio or footage

## ADDED Requirements

### Requirement: Spoken search remains available

The system SHALL keep spoken search available whether or not the speech pass is currently enabled, so that transcripts stored while the pass was enabled stay searchable after it is disabled.

#### Scenario: Searching after the pass is disabled

- **WHEN** the user searches spoken words after the pass has been disabled, and transcripts were stored while it was enabled
- **THEN** the matching clips are returned as normal

#### Scenario: Search mode stays offered

- **WHEN** the speech pass is disabled
- **THEN** spoken search is still offered to the user rather than removed or blocked

### Requirement: Distinguish never-transcribed from no-match

When a spoken search returns no results, the system SHALL indicate whether this is because no audio has ever been transcribed, so the user can tell an unindexed library from a genuine absence of matches.

#### Scenario: Nothing has ever been transcribed

- **WHEN** a spoken search returns no results and no transcript segments exist for any clip
- **THEN** the user is told that speech is not transcribed and how to enable it

#### Scenario: Transcripts exist but do not match

- **WHEN** a spoken search returns no results and transcript segments exist for at least one clip
- **THEN** the user is told the search found no match, not that the feature is unindexed
