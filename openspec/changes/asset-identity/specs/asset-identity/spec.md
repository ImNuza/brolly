# asset-identity Specification

## Purpose

Identify a clip by what it is (its bytes) rather than where it is (its path), so that everything Brolly derives from a clip survives renames, moves, and copies without re-processing.

## Requirements

### Requirement: Permanent asset identity

The system SHALL assign every indexed clip a permanent asset id and a content fingerprint, and SHALL key scene vectors, text segments, face detections, favorites and collection memberships by that asset id, never by path.

#### Scenario: Clip renamed and moved while the app was closed
- **WHEN** an indexed clip is renamed and moved to another folder under a tracked root and Brolly is restarted
- **THEN** the clip keeps its vectors, segments, faces, favorites and collection memberships, and appears under its new path after the next reconcile without any re-embedding

#### Scenario: Identical copy appears
- **WHEN** a byte-identical copy of an indexed clip appears under a tracked root
- **THEN** the copy becomes a second location of the same asset, no pass re-processes it, and results show one card for the asset

### Requirement: Missing clips are hidden, not destroyed

The system SHALL never delete derived data automatically when a file cannot be found. A clip whose every location is gone under a connected drive SHALL be hidden from results and counted, and SHALL be deletable only by an explicit user action that re-verifies absence on disk.

#### Scenario: Drive unplugged
- **WHEN** the drive holding a clip is not connected
- **THEN** the clip shows as offline and is neither hidden as missing nor removable

#### Scenario: Explicit removal
- **WHEN** the user chooses Remove for missing clips
- **THEN** only assets whose every location is re-verified as gone under a readable connected root are deleted, the video files on disk are untouched, and the deletions are logged

### Requirement: Replaced bytes at a known path

The system SHALL detect when a path holds different bytes than it did when indexed and SHALL treat the new bytes as a new asset while carrying favorites and collection memberships over when the old asset has no other location.

#### Scenario: Re-export over the original
- **WHEN** a clip is re-exported over its original file name
- **THEN** the new file is indexed as a new asset, keeps the favorite, and the stale vectors are removed

### Requirement: Crash-safe migration

The system SHALL migrate an existing path-keyed library in one transaction with a version marker, so an interruption leaves the legacy data intact and a rerun completes the migration.
