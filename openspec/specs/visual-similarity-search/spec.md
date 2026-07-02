# visual-similarity-search Specification

## Purpose

Accept an image as a query and rank clips by visual similarity using the same vector space as text search, let the user find more clips like a given result, reject unsupported image formats, and keep all embedding and matching on-device.

## Requirements

### Requirement: Search by reference image

The system SHALL accept an image as a query and return clips ranked by visual similarity to that image, embedding the image into the same vector space used for text search.

#### Scenario: Image query returns ranked clips

- **WHEN** the user provides a reference image and runs a search
- **THEN** the system returns clips ranked by visual similarity to that image

#### Scenario: Unsupported image is rejected

- **WHEN** the user provides a file that is not a supported image format
- **THEN** the system rejects it with a clear message and runs no search

### Requirement: Find similar from a result

The system SHALL let the user request more clips like a given result, returning clips ranked by visual similarity to that result's matched frame or chunk.

#### Scenario: More like this

- **WHEN** the user chooses "find similar" on a result
- **THEN** the system returns clips ranked by visual similarity to that result's matched content

#### Scenario: Similarity search stays on-device

- **WHEN** an image or find-similar search runs
- **THEN** all embedding and matching happen locally with no upload of the image or footage
