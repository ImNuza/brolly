## ADDED Requirements

### Requirement: Browse faces over photo detections

The system SHALL cluster face detections from indexed photos when the user browses faces in Photos mode (or when scoped to a photo folder), on demand without persisting clusters, and SHALL use a representative crop from the still.

#### Scenario: Photo cast list

- **WHEN** the user opens Browse faces while photo detections exist in scope
- **THEN** they see face groups with counts and can name or find matching photos
