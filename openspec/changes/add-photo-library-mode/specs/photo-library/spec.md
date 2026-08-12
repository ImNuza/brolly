## Purpose

Lets Brolly treat still images as first-class library items in a Photos mode: walk photo folders, record media kind, and present photo results without pretending they are video clips.

## ADDED Requirements

### Requirement: Photos mode is distinct from video mode

The system SHALL expose a user-visible media mode with at least Video and Photos. When Photos mode is active, library browsing, search defaults, and re-index walks SHALL target still images and SHALL NOT require the user to scrub video timelines. When Video mode is active, existing video behavior remains the default.

#### Scenario: User switches to Photos mode

- **WHEN** the user selects Photos mode
- **THEN** the UI presents photo-oriented search (no speech mode) and subsequent photo index operations apply to stills

#### Scenario: Video mode unchanged for B-roll

- **WHEN** the user remains in Video mode
- **THEN** scene, faces, OCR, and speech behave as today for video footage

### Requirement: Supported still formats for indexing

The system SHALL accept for photo indexing at least `.jpg`, `.jpeg`, and `.png` (case-insensitive). The system SHALL accept `.heic` when a local decode path is available, and SHALL skip unsupported files without aborting the batch. Full RAW develop of `.arw` is not required in the first delivery; if `.arw` is accepted, it MUST use a documented preview path (for example an embedded JPEG) rather than a silent empty success.

#### Scenario: JPG folder indexes

- **WHEN** the user indexes a folder containing only `.jpg` files
- **THEN** each readable file is eligible for photo scene, metadata, faces, and optional OCR passes

#### Scenario: Unsupported or unreadable still is skipped

- **WHEN** a file extension is unsupported or the image cannot be decoded
- **THEN** that file is skipped, the batch continues, and the failure does not abort other files

### Requirement: Photo library items have media kind

The system SHALL record that an indexed still is a photo (distinct from video) so search and UI can filter by media kind and avoid ranking photos against video chunks as if they were the same result type.

#### Scenario: Photo rows are filterable

- **WHEN** photos have been indexed
- **THEN** Photos-mode search returns photo items and does not return video clips unless the product explicitly offers a combined search (combined search is not required)

### Requirement: Photo result presentation

The system SHALL present a photo search hit as an image result with file path and available metadata (for example capture date, dimensions), without requiring a video preview player or time-range chips.

#### Scenario: Opening a photo result

- **WHEN** the user opens a photo hit
- **THEN** they can view the still (or a generated preview) and act on the file path (reveal, export) without a scrubber

### Requirement: Isolated verification root

Development and acceptance testing of photo indexing SHALL be able to use a dedicated footage folder and a dedicated data directory so a concurrent video index on another data directory is not written or reset.

#### Scenario: Test folder does not touch video index data dir

- **WHEN** photo indexing is run with a separate data directory against `/Volumes/T7 Shield 1/brollyPhotosTest`
- **THEN** no writes occur under the video library's active data directory
