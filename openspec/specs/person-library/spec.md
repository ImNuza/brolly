# person-library Specification

## Purpose

Maintain the library of enrolled persons that powers face search. The user enrolls a named person from one or more reference photos, processed entirely on-device with only derived embeddings and a small display crop persisted (never the photo bytes), can add more photos to an existing person to improve matching, can browse the enrolled persons by name and face image, and can delete a person along with every stored artifact derived from their photos, can rename a person or merge two persons into one, and can scope a person to a single folder (promotable to global later), which controls where they are listed but never how matching scores.

## Requirements

### Requirement: Enroll a person from reference photos

The system SHALL let the user enroll a named person from one or more reference photos, detecting the face in each photo and storing a reference embedding derived from all usable photos. Processing SHALL run entirely on-device, and the original photo bytes SHALL NOT be persisted; only derived embeddings and one small face crop for display are stored.

#### Scenario: Successful enrollment

- **WHEN** the user enrolls a name with photos that each contain a detectable face
- **THEN** the person is added to the library with a reference embedding built from every photo and appears in the person list

#### Scenario: Photo without a detectable face

- **WHEN** one of the submitted photos contains no detectable face
- **THEN** that photo is reported as skipped and enrollment proceeds with the remaining photos

#### Scenario: No usable photos

- **WHEN** none of the submitted photos contains a detectable face
- **THEN** enrollment is rejected with a clear error and no person is created

#### Scenario: Photo with several faces

- **WHEN** a submitted photo contains more than one face
- **THEN** the most prominent face is used for enrollment

#### Scenario: Enrollment stays on-device

- **WHEN** reference photos are processed during enrollment
- **THEN** processing executes locally with no network upload of photos

### Requirement: Manage the person library

The system SHALL list enrolled persons with their name and a face image for recognition at a glance, SHALL let the user add more reference photos to an existing person to improve matching, and SHALL let the user delete a person, removing every stored artifact derived from their photos.

#### Scenario: List enrolled persons

- **WHEN** the user opens the person library
- **THEN** each enrolled person is shown with their name and a face image

#### Scenario: Add photos to an existing person

- **WHEN** the user adds reference photos to an already-enrolled person (including enrolling again under the same name)
- **THEN** the new photos extend that person's reference embedding rather than creating a duplicate person

#### Scenario: Delete a person

- **WHEN** the user deletes a person
- **THEN** the person, their reference embeddings, and their stored face crop are removed and the person no longer appears in the library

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
