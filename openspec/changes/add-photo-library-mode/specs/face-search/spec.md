## ADDED Requirements

### Requirement: Index faces on still images

During photo indexing, the system SHALL run the on-device face detector on each still (not video frame sampling) and store identity embeddings with position on the image. The pass SHALL be incremental, per-file resilient, and SHALL NOT load the scene-embedding model.

#### Scenario: Faces stored for a photo

- **WHEN** a photo contains one or more detectable faces
- **THEN** indexing stores embeddings and positions for those faces associated with the photo path

#### Scenario: Photo with no faces

- **WHEN** a photo has no detectable faces
- **THEN** no face rows are stored for it, the file can still be marked face-processed, and indexing continues

### Requirement: Search photos by enrolled person

The system SHALL let the user search for an enrolled person in Photos mode and return the photos where that person appears, ranked by match strength.

#### Scenario: Person appears in several photos

- **WHEN** the user searches for an enrolled person who appears in multiple indexed photos
- **THEN** those photos are returned ranked by match strength
