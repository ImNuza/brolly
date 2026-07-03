## ADDED Requirements

### Requirement: Rename a person

The system SHALL let the user rename an enrolled person. Renaming to a name held by a different person SHALL be rejected with a clear signal that offers merging instead, never silently fusing two people.

#### Scenario: Simple rename

- **WHEN** the user renames a person to an unused name
- **THEN** the person appears under the new name everywhere, with references and face image intact

#### Scenario: Rename collides with another person

- **WHEN** the user renames a person to a name another person already holds
- **THEN** the rename is rejected with the conflict identified, and merging the two is offered as the follow-up

### Requirement: Merge two persons

The system SHALL let the user merge one person into another: the source's reference embeddings join the target, matching strength combines, and the source ceases to exist. The footage face index SHALL be unaffected by a merge.

#### Scenario: Duplicate people combined

- **WHEN** the user merges a duplicate person into the original
- **THEN** one person remains, holding both sets of references, and searching them returns the union of what either matched before

#### Scenario: Merge leaves footage detections untouched

- **WHEN** a merge completes
- **THEN** no indexed face detection is modified or removed

### Requirement: Person scope

The system SHALL support two person scopes: global (visible everywhere) and folder-scoped (visible when that folder is active). Scope SHALL be chosen at enrollment where the enrollment surface supports it, SHALL be promotable from folder to global afterward, and SHALL only affect where the person is listed, never how matching scores.

#### Scenario: Folder-scoped person stays local

- **WHEN** a person is enrolled scoped to a folder
- **THEN** they are listed in People mode and the faces view when that folder is active, and not elsewhere

#### Scenario: Promote to global

- **WHEN** the user promotes a folder-scoped person to global
- **THEN** the person is listed everywhere from then on

#### Scenario: Scope never changes match results

- **WHEN** a person of either scope is searched
- **THEN** the matching behaves identically; scope only controlled the listing
