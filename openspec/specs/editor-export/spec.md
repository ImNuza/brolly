# editor-export Specification

## Purpose

Let the user select multiple results and export them for a video editor, either by gathering the source files into a destination folder or by producing an import list that DaVinci or Premiere can read.

## Requirements

### Requirement: Export selected results

The system SHALL let the user select multiple results and export them for a video editor, either by gathering the selected source files into a chosen destination folder or by producing an import list that the editor can read.

#### Scenario: Export as a folder

- **WHEN** the user exports a selection as a folder
- **THEN** the system gathers the selected source files, or links to them, into a chosen destination folder

#### Scenario: Export as an import list

- **WHEN** the user exports a selection as a list
- **THEN** the system writes a file that DaVinci or Premiere can import, referencing each selected clip and, where the format supports it, its matched timecode

#### Scenario: Nothing selected

- **WHEN** the user triggers export with no results selected
- **THEN** the system performs no export and prompts the user to select clips first
