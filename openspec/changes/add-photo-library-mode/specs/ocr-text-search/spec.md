## ADDED Requirements

### Requirement: Optional OCR pass on photos

The system SHALL support an optional on-device OCR pass over indexed photos that stores recognized text for lexical search. The pass SHALL default to off, SHALL be incremental, and SHALL NOT load the scene-embedding model. Photo OCR has no multi-second timeline; text is associated with the whole image.

#### Scenario: OCR finds text in a still

- **WHEN** OCR is enabled and a photo contains readable on-screen text
- **THEN** that text is stored and searchable via on-screen text search in Photos mode

#### Scenario: OCR off leaves photos unmarked for OCR

- **WHEN** OCR is disabled for a photo index run
- **THEN** photos are not marked OCR-complete solely by being skipped, so enabling OCR later can backfill them
