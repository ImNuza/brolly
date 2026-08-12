## ADDED Requirements

### Requirement: Folder filter applies to photos

The system SHALL apply the active folder filter to photo search and photo face browse the same way it scopes video results, using the photo's recorded folder relative to its footage root.

#### Scenario: Folder-scoped photo search

- **WHEN** the user selects a subfolder and runs a Photos-mode search
- **THEN** only photos under that folder scope are returned
