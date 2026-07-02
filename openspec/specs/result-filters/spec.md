# result-filters Specification

## Purpose

Let the user filter the current results by clip length, shoot date, and resolution on top of the active query, restore the unfiltered results when filters are cleared, and rely on metadata captured at index time so filtering never re-reads source files.

## Requirements

### Requirement: Filter results by clip properties

The system SHALL let the user filter the current results by clip length, shoot date, and resolution. Filters SHALL apply on top of the active query, and clearing them SHALL restore the unfiltered query results.

#### Scenario: Filter by clip length

- **WHEN** the user sets a clip-length range
- **THEN** only results whose duration falls within that range remain

#### Scenario: Filter by shoot date

- **WHEN** the user sets a shoot-date range
- **THEN** only results whose recorded date falls within that range remain

#### Scenario: Filter by resolution

- **WHEN** the user selects a minimum resolution
- **THEN** only results at that resolution or higher remain

#### Scenario: Combine filters with a scene query

- **WHEN** one or more filters are active together with a scene query
- **THEN** the remaining results satisfy both the query relevance and every active filter

#### Scenario: Clearing filters

- **WHEN** the user clears all filters
- **THEN** the full, unfiltered query results return

### Requirement: Filterable metadata captured at index time

The system SHALL capture each clip's duration, date, and resolution during indexing and store them so filtering does not require re-reading the source files at search time.

#### Scenario: Metadata stored during indexing

- **WHEN** a clip is indexed
- **THEN** its duration, date, and resolution are stored for later filtering
