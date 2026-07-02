# folder-scoped-search Specification

## Purpose

Let the user restrict a search to a chosen subfolder of the indexed library, defaulting to the whole library when no subfolder is chosen, and offer as scope options only subfolders that contain indexed clips.

## Requirements

### Requirement: Restrict search to a subfolder

The system SHALL allow the user to restrict a search to a chosen subfolder of the indexed library, so results only include clips whose source path is under that subfolder. When no subfolder is chosen, the search SHALL cover the entire indexed library.

#### Scenario: Scoping a query to a subfolder

- **WHEN** the user selects a subfolder and runs a query
- **THEN** only clips whose source path is under that subfolder appear in the results

#### Scenario: Default to whole library

- **WHEN** the user runs a query with no subfolder selected
- **THEN** the search covers every indexed clip in the library

#### Scenario: Scoped folder has no matches

- **WHEN** the selected subfolder contains no clips matching the query
- **THEN** the system returns an empty result set and indicates that nothing matched within the chosen scope

### Requirement: Scope options reflect indexed content

The system SHALL present, as scope options, only subfolders that contain at least one indexed clip.

#### Scenario: Listing available scopes

- **WHEN** the user opens the folder-scope control
- **THEN** it lists the subfolders that contain at least one indexed clip
