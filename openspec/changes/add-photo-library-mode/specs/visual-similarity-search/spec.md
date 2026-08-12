## ADDED Requirements

### Requirement: Scene search over indexed photos

The system SHALL embed each indexed photo into the same family of scene embeddings used for text search (one embedding per still) and SHALL return photos ranked by similarity to a text query when the user searches in Photos mode.

#### Scenario: Text query finds matching stills

- **WHEN** photos are indexed and the user runs a scene text query in Photos mode
- **THEN** the system returns stills ranked by visual similarity to the query

#### Scenario: Photo vectors do not pollute video scene rankings

- **WHEN** the user runs a scene search in Video mode
- **THEN** results are drawn from video scene vectors only, not from photo embeddings

### Requirement: Image query can target photos in Photos mode

The system SHALL accept a reference image query in Photos mode and return indexed stills ranked by visual similarity, on-device.

#### Scenario: Reference image finds similar stills

- **WHEN** the user provides a supported reference image in Photos mode
- **THEN** the system returns indexed photos ranked by similarity without uploading the query image
