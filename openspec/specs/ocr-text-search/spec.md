# ocr-text-search Specification

## Purpose

Recognize on-screen text in each clip during indexing with an on-device recognizer, store it with the timestamp where it appears, and let the user search for words that appear on screen, returning each matching clip pointed at the moment the text appears.

## Requirements

### Requirement: Index on-screen text

During indexing, the system SHALL run an on-device text recognizer over sampled frames of each clip and store the recognized text together with the timestamp where it appears. Recognition SHALL run locally with no upload of frames or footage.

#### Scenario: Text captured with its timestamp

- **WHEN** a clip contains legible on-screen text
- **THEN** indexing stores that text associated with the time within the clip where it appears

#### Scenario: Clip has no legible text

- **WHEN** a clip contains no legible on-screen text
- **THEN** no OCR text is stored for that clip and indexing continues

#### Scenario: Recognition stays on-device

- **WHEN** the text recognizer runs
- **THEN** it executes locally with no network upload of frames or footage

### Requirement: Search on-screen text

The system SHALL let the user search for words that appear on screen and return clips whose recognized text matches, each pointing to the moment the text appears.

#### Scenario: On-screen text match

- **WHEN** the user searches for a word that appears on screen in some clip
- **THEN** that clip is returned with the timestamp where the text appears

#### Scenario: Multiple clips contain the text

- **WHEN** more than one clip contains the searched text
- **THEN** the results are ranked and each points to its own matching moment
