# collections Specification

## Purpose

Let the user organize clips into named collections and a built-in favorites collection that persist across search sessions and app restarts, and revisit saved clips with the same actions available on search results.

## Requirements

### Requirement: Save clips to named collections

The system SHALL let the user create named collections and add clips to them. Collections and their members SHALL persist across search sessions and app restarts.

#### Scenario: Create a collection and add a clip

- **WHEN** the user adds a result to a new named collection
- **THEN** the collection is created and the clip becomes a member

#### Scenario: Members persist across restarts

- **WHEN** the app is restarted after clips were saved
- **THEN** the previously saved collections and their members are still present

#### Scenario: Remove a clip or delete a collection

- **WHEN** the user removes a clip from a collection or deletes a collection
- **THEN** the change is saved and persists across restarts

### Requirement: Favorites

The system SHALL provide a built-in favorites collection for one-click saving of a result.

#### Scenario: Favorite a result

- **WHEN** the user favorites a result
- **THEN** it is added to the favorites collection and shown as favorited when it appears in later searches

### Requirement: View a collection

The system SHALL let the user open a collection and see its member clips with the same preview and open actions available on search results.

#### Scenario: Open a collection

- **WHEN** the user opens a collection
- **THEN** its member clips are listed with the same preview, reveal, and copy-path actions as search results
