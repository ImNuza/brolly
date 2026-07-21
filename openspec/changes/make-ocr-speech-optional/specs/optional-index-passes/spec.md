## ADDED Requirements

### Requirement: Mandatory and optional indexing passes

The system SHALL always run scene indexing, clip metadata, and face recognition during an index, with no user control to disable them. The system SHALL treat on-screen text recognition and speech transcription as optional passes, each governed by its own user preference.

#### Scenario: Mandatory passes always run

- **WHEN** an index runs with any combination of optional-pass preferences
- **THEN** scene indexing, clip metadata, and face recognition all run

#### Scenario: No control to disable a mandatory pass

- **WHEN** the user views the indexing preferences
- **THEN** no option is offered to disable scene indexing, clip metadata, or face recognition

### Requirement: Optional passes default to off

The system SHALL default both the on-screen text preference and the speech preference to off, so an installation with no stored preference indexes neither on-screen text nor transcripts.

#### Scenario: Fresh installation

- **WHEN** an index runs on an installation that has never stored an indexing preference
- **THEN** the on-screen text pass and the speech pass are both skipped

#### Scenario: Stored preferences predate the optional passes

- **WHEN** a stored indexing preference exists but records no value for the on-screen text or speech passes
- **THEN** the missing values are read as off and those passes are skipped

#### Scenario: Unreadable stored preferences

- **WHEN** the stored indexing preference cannot be read or parsed
- **THEN** the optional passes are treated as off and the index runs rather than failing

### Requirement: Enabling a pass

The system SHALL let the user turn each optional pass on and off, SHALL persist that choice so it survives a restart, and SHALL apply the same stored choice to an index started from the web interface and to one started from the command line.

#### Scenario: Turning a pass on

- **WHEN** the user turns on the on-screen text preference and starts an index
- **THEN** the on-screen text pass runs during that index

#### Scenario: Choice survives a restart

- **WHEN** the user turns on an optional pass and the application is restarted
- **THEN** the pass is still on

#### Scenario: Command line honors the same choice

- **WHEN** an index is started from the command line with no pass options given
- **THEN** it runs exactly the optional passes the stored preference enables

#### Scenario: Command line overrides the stored choice for one run

- **WHEN** an index is started from the command line with an explicit option enabling or disabling an optional pass
- **THEN** that run follows the option given and the stored preference is left unchanged

### Requirement: Enabling a pass backfills skipped clips

When an optional pass is turned on, the system SHALL process every clip in the library that the pass has not previously processed, not only clips added since it was turned on.

#### Scenario: Backfill after enabling

- **WHEN** clips are indexed with an optional pass off, the pass is then turned on, and an index runs
- **THEN** the pass processes those earlier clips

#### Scenario: Already-processed clips are not repeated

- **WHEN** an index runs with an optional pass on and some clips were already processed by that pass
- **THEN** those clips are not processed again

### Requirement: Disabling a pass preserves indexed data

When an optional pass is turned off, the system SHALL retain everything that pass has already stored and SHALL keep it searchable. Turning a pass off SHALL only stop it from processing further clips.

#### Scenario: Existing data stays searchable

- **WHEN** the user turns off an optional pass after some clips were processed by it
- **THEN** the data that pass stored remains searchable

#### Scenario: New clips are not processed

- **WHEN** a clip is added to the library while an optional pass is off and an index runs
- **THEN** that pass does not process the new clip

### Requirement: Index progress reflects the passes that will run

The system SHALL report the passes an index run will actually execute, and progress SHALL be presented over only those passes.

#### Scenario: Skipped passes are absent from progress

- **WHEN** an index runs with an optional pass off
- **THEN** that pass does not appear as a step in the reported progress

#### Scenario: Step count matches the enabled passes

- **WHEN** an index runs
- **THEN** the reported number of steps equals the number of passes that run

### Requirement: A change of preference applies to the next run

The system SHALL fix an index run's set of passes when the run starts, so that changing a preference while an index is running SHALL NOT alter that run.

#### Scenario: Toggling during a run

- **WHEN** the user changes an optional pass preference while an index is running
- **THEN** the running index completes with the passes it started with, and the change applies to the next run
