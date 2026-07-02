# highlights Specification

## Purpose

Provide a query-free highlights view that surfaces the most visually distinctive clips within a chosen folder or the whole library, ordered by distinctiveness and resilient to folders too small to rank meaningfully.

## Requirements

### Requirement: Surface distinctive clips without a query

The system SHALL provide a highlights view that surfaces the most visually distinctive clips within a chosen folder, or the whole library, without requiring a text query.

#### Scenario: Highlights for a folder

- **WHEN** the user opens highlights for a folder
- **THEN** the system returns a set of the most visually distinctive clips in that folder, with no text query required

#### Scenario: Ordered by distinctiveness

- **WHEN** highlights are shown
- **THEN** clips are ordered by a distinctiveness measure, most distinctive first

#### Scenario: Folder too small to rank

- **WHEN** a folder has too few clips to rank meaningfully
- **THEN** the system shows the available clips without failing
