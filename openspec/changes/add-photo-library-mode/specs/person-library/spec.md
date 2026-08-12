## ADDED Requirements

### Requirement: Person export includes matching photos

The system SHALL allow exporting every reachable photo that matches an enrolled person (or a face identity used for export), with a preview of count and total byte size, to a user-chosen folder using copy (default), hardlink when possible, or zip.

#### Scenario: Export all photos of a person

- **WHEN** the user exports all matches for a person in Photos mode to a destination folder with copy mode
- **THEN** each reachable matching photo is copied into that folder and the response reports count and total size

#### Scenario: Offline photos are skipped with a count

- **WHEN** some matching photos are not on disk
- **THEN** they are omitted from the export and the user is told how many were skipped
