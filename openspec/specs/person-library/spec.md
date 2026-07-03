# person-library Specification

## Purpose

Maintain the library of enrolled persons that powers face search. The user enrolls a named person from one or more reference photos, processed entirely on-device with only derived embeddings and a small display crop persisted (never the photo bytes), can add more photos to an existing person to improve matching, can browse the enrolled persons by name and face image, and can delete a person along with every stored artifact derived from their photos.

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
