# transcript-search Specification

## Purpose

Transcribe each clip's audio during indexing with a local speech-to-text model into time-stamped segments, and let the user search for spoken phrases and jump each matching clip's preview to the matching transcript line.

## Requirements

### Requirement: Transcribe clip audio

During indexing, the system SHALL transcribe each clip's audio with a local speech-to-text model and store transcript segments, each with a start and end time. Transcription SHALL run locally with no upload of audio or footage.

#### Scenario: Speech transcribed with timing

- **WHEN** a clip contains intelligible speech
- **THEN** indexing stores transcript segments, each carrying a start and end time

#### Scenario: Clip has no intelligible speech

- **WHEN** a clip has no intelligible speech, such as silence or music only
- **THEN** no transcript segments are stored for that clip and indexing continues

#### Scenario: Transcription stays on-device

- **WHEN** the speech-to-text model runs
- **THEN** it executes locally with no network upload of audio or footage

### Requirement: Search spoken words

The system SHALL let the user search for a spoken phrase and return clips whose transcript matches, each pointing to the matching line's timestamp.

#### Scenario: Phrase match jumps to the line

- **WHEN** the user searches for a phrase that was spoken in a clip
- **THEN** the clip is returned and its preview can start at the matching transcript segment

#### Scenario: Multiple clips contain the phrase

- **WHEN** several clips contain the searched phrase
- **THEN** the results are ranked and each points to its own matching segment
