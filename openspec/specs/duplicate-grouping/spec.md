# duplicate-grouping Specification

## Purpose

Detect near-duplicate takes of the same moment and group them so the results grid shows one deterministic representative per group by default, while still letting the user expand a group to compare every take.

## Requirements

### Requirement: Group near-duplicate takes

The system SHALL detect near-duplicate clips, meaning near-identical takes of the same moment, and group them so the results grid shows one representative per group by default, with an indicator of how many takes the group contains.

#### Scenario: Grouped display

- **WHEN** the results contain near-duplicate takes
- **THEN** the grid shows a single representative clip per group, marked with the number of takes in the group

#### Scenario: Expand to compare takes

- **WHEN** the user expands a group
- **THEN** the system reveals every take in the group so they can be compared

#### Scenario: No duplicates present

- **WHEN** the results contain no near-duplicates
- **THEN** each clip appears on its own with no group indicator

### Requirement: Representative selection

The system SHALL choose each group's collapsed representative deterministically, defaulting to the take with the highest relevance score for the current query.

#### Scenario: Highest-ranked take represents the group

- **WHEN** a group is shown collapsed for a given query
- **THEN** the representative is the take with the highest relevance score for that query
