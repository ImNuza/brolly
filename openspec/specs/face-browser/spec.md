# face-browser Specification

## Purpose

Browse every face detected in the indexed footage as clusters of the same person: scoped to a folder or the whole library, computed on demand and never persisted, sorted by how many clips each person appears in, labeled with already-enrolled persons, and actionable in place. A cluster can be named (enrolling the person from the footage's own best detections, globally or scoped to the folder) or searched (find every clip that face appears in), and the grouping strictness is adjustable so over-merged or over-split clusters can be corrected without destructive editing.

## Requirements

### Requirement: Browse detected faces as frequency-sorted clusters

The system SHALL let the user browse the faces detected in the library, scoped to a folder, grouped into clusters of the same person and sorted by how many clips each cluster appears in, with a representative face image per cluster. Clustering SHALL run on-device over the already-indexed detections, and clusters SHALL NOT be persisted; only naming a cluster creates durable data.

#### Scenario: Cast list for an event folder

- **WHEN** the user opens the faces view scoped to a folder
- **THEN** the faces detected in that folder's clips are shown as clusters, most frequently appearing first, each with a face image and its clip count

#### Scenario: Unscoped browse

- **WHEN** the user opens the faces view with no folder selected
- **THEN** clusters cover the whole library

#### Scenario: Nothing persisted by browsing

- **WHEN** the user opens the faces view and leaves without naming anyone
- **THEN** no new durable data exists; representative images live only in the disposable cache

### Requirement: Known persons are labeled in the cluster view

Clusters matching an already-enrolled person SHALL be labeled with that person's name rather than hidden, so recognition coverage is visible and mislabels are noticeable.

#### Scenario: Enrolled person appears in the folder

- **WHEN** a cluster matches an enrolled person above the match threshold
- **THEN** the cluster shows that person's name and links to their clips

#### Scenario: Unknown faces remain unlabeled

- **WHEN** a cluster matches no enrolled person
- **THEN** it is presented as unnamed, with naming offered

### Requirement: Name a person directly from a cluster

The system SHALL let the user name a cluster, enrolling that person using the cluster's own best detections as reference embeddings (no external photos required), with a choice between saving the person globally or scoped to the current folder. Naming with an existing person's name SHALL add the references to that person rather than creating a duplicate.

#### Scenario: One-click enrollment from footage

- **WHEN** the user names an unnamed cluster
- **THEN** a person is created from the cluster's strongest detections, with a face image, and the cluster shows the new name

#### Scenario: Scope choice at naming time

- **WHEN** the user names a cluster without choosing global
- **THEN** the person is scoped to the current folder, and choosing global instead makes them visible everywhere

#### Scenario: Naming with an existing name merges

- **WHEN** the user names a cluster with a name that is already enrolled
- **THEN** the cluster's references extend that existing person

### Requirement: Find clips from a cluster

The system SHALL let the user jump from any cluster to the clips where that face appears, using the same matching as person search.

#### Scenario: Where else do they appear

- **WHEN** the user asks for a cluster's clips
- **THEN** the clips containing that face are returned with the timestamps of the appearances

### Requirement: Adjustable cluster strictness

The system SHALL let the user adjust how strictly faces are grouped, re-clustering on demand, so an over-merged pair of similar people can be separated and an over-split person can be gathered without any destructive editing.

#### Scenario: Separating similar people

- **WHEN** two similar-looking people land in one cluster and the user raises strictness
- **THEN** the view re-clusters and the two separate

#### Scenario: Gathering an over-split person

- **WHEN** one person is split across clusters and the user lowers strictness
- **THEN** the view re-clusters and the appearances gather
