# face-search Specification

## Purpose

Detect faces in each clip during indexing with an on-device detector, store an identity embedding with the timestamp and position of every appearance, and let the user find the clips where a person appears, either by picking an enrolled person or by supplying a photo. Matches are ranked, point to the moments the person is on screen, respect a user-tunable strictness threshold, and combine with the standard result filters.

## Requirements

### Requirement: Index face appearances

During indexing, the system SHALL run an on-device face detector over sampled frames of each clip and store, for every detected face, an identity embedding together with the timestamp and position where it appears. Detection and embedding SHALL run locally with no upload of frames or footage. The face pass SHALL be incremental (a clip already processed is not re-processed on a later run), SHALL isolate per-file failures (one unreadable clip never aborts the rest of the batch), and SHALL run as its own stage that never loads the scene-embedding model.

#### Scenario: Faces stored with their timestamps

- **WHEN** a clip contains one or more visible faces
- **THEN** indexing stores an embedding for each detected face together with the time and position within the clip where it appears

#### Scenario: Clip with no faces

- **WHEN** a clip contains no detectable faces
- **THEN** no face entries are stored, the clip is still marked as processed, and indexing continues

#### Scenario: Failing clip is retried later

- **WHEN** a clip raises an error during face indexing
- **THEN** the clip is skipped without aborting the batch, left unmarked, and retried on the next run

#### Scenario: Detection stays on-device

- **WHEN** the face detector and embedder run
- **THEN** they execute locally with no network upload of frames or footage

### Requirement: Search clips by enrolled person

The system SHALL let the user pick an enrolled person and return the clips where that person appears, ranked by match strength, each pointing to the timestamps of the appearances.

#### Scenario: Person appears in several clips

- **WHEN** the user searches for an enrolled person who appears in multiple clips
- **THEN** each of those clips is returned, ranked, pointing to the moments the person is on screen

#### Scenario: Person not in the footage

- **WHEN** the user searches for an enrolled person who appears in no indexed clip
- **THEN** an empty result is returned rather than weak false matches

### Requirement: Search clips by photo

The system SHALL let the user supply a photo of a person without enrolling them and return the clips where that person appears, using the same matching as enrolled-person search.

#### Scenario: Photo of a person who is in the footage

- **WHEN** the user submits a photo containing a detectable face of someone in the library
- **THEN** the clips where that person appears are returned with timestamps

#### Scenario: Photo without a detectable face

- **WHEN** the submitted photo contains no detectable face
- **THEN** the search is rejected with a clear error instead of returning unrelated results

### Requirement: Tunable match strictness

The system SHALL apply a similarity threshold when matching faces and SHALL let the user adjust it at search time, so precision and recall can be traded per query without reindexing.

#### Scenario: Stricter threshold

- **WHEN** the user raises the match strictness on the same person search
- **THEN** only clips with stronger matches remain in the results

### Requirement: Face results honor standard filters

Face search results SHALL combine with the standard result filters (folder scope, clip length, shoot date, resolution) the same way other search modes do.

#### Scenario: Filtered person search

- **WHEN** the user searches for a person with a folder scope or metadata filter active
- **THEN** only that person's clips satisfying every active filter are returned
