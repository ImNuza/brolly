## MODIFIED Requirements

### Requirement: Index on-screen text

During indexing, the system SHALL run an on-device text recognizer over sampled frames of each clip and store the recognized text together with the timestamp where it appears, but only when the on-screen text pass is enabled. When the pass is disabled the system SHALL skip recognition entirely and index the clip's other data as normal. Recognition SHALL run locally with no upload of frames or footage.

#### Scenario: Text captured with its timestamp

- **WHEN** a clip contains legible on-screen text and the on-screen text pass is enabled
- **THEN** indexing stores that text associated with the time within the clip where it appears

#### Scenario: Clip has no legible text

- **WHEN** a clip contains no legible on-screen text and the on-screen text pass is enabled
- **THEN** no OCR text is stored for that clip and indexing continues

#### Scenario: Pass is disabled

- **WHEN** a clip is indexed while the on-screen text pass is disabled
- **THEN** no text recognition runs for that clip, no OCR text is stored, and the clip is still indexed for scene search, metadata, and faces

#### Scenario: Recognition stays on-device

- **WHEN** the text recognizer runs
- **THEN** it executes locally with no network upload of frames or footage

## ADDED Requirements

### Requirement: On-screen text search remains available

The system SHALL keep on-screen text search available whether or not the on-screen text pass is currently enabled, so that text recognized while the pass was enabled stays searchable after it is disabled.

#### Scenario: Searching after the pass is disabled

- **WHEN** the user searches on-screen text after the pass has been disabled, and text was recognized while it was enabled
- **THEN** the matching clips are returned as normal

#### Scenario: Search mode stays offered

- **WHEN** the on-screen text pass is disabled
- **THEN** on-screen text search is still offered to the user rather than removed or blocked

### Requirement: Distinguish never-indexed from no-match

When an on-screen text search returns no results, the system SHALL indicate whether this is because no on-screen text has ever been indexed, so the user can tell an unindexed library from a genuine absence of matches.

#### Scenario: Nothing has ever been indexed

- **WHEN** an on-screen text search returns no results and no on-screen text has ever been recognized for any clip
- **THEN** the user is told that on-screen text is not indexed and how to enable it

#### Scenario: Indexed text exists but does not match

- **WHEN** an on-screen text search returns no results and on-screen text has been recognized for at least one clip
- **THEN** the user is told the search found no match, not that the feature is unindexed
