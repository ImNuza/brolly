"""Pure-logic tests for webui/shelf.py, the native drag hand-off helper.

The helper is an AppKit process and can't run headless, but its decision
logic — chiefly "is the target window a full-screen Space?" — is plain
arithmetic and must stay pinned: a false positive silently downgrades a
working automatic drop to the manual card, and a false negative costs the
user a ~2s stall before the card appears.

shelf.py reads its environment contract at import time, so the module is
imported once here with a placeholder contract.
"""

import os

import pytest

pytest.importorskip("AppKit")

os.environ.setdefault("SHELF_FILE", "/tmp/shelf-test-placeholder.mp4")
os.environ.setdefault("SHELF_X", "100")
os.environ.setdefault("SHELF_Y", "100")

from webui import shelf  # noqa: E402 — needs the env contract above


# The real two-display arrangement this feature was debugged on: a laptop
# primary and an ultrawide arranged ABOVE it (negative coordinates).
DISPLAYS = [(0.0, 0.0, 2048.0, 1280.0), (-709.0, -1440.0, 3440.0, 1440.0)]


class TestCoversWholeDisplay:
    @pytest.fixture(autouse=True)
    def _fixed_displays(self, monkeypatch):
        monkeypatch.setattr(shelf, "_display_bounds", lambda: list(DISPLAYS))

    def test_exact_cover_of_any_display_is_fullscreen(self):
        assert shelf._covers_whole_display(
            {"X": 0, "Y": 0, "Width": 2048, "Height": 1280}
        )
        assert shelf._covers_whole_display(
            {"X": -709, "Y": -1440, "Width": 3440, "Height": 1440}
        )

    def test_one_point_of_rounding_slack_is_tolerated(self):
        assert shelf._covers_whole_display(
            {"X": -708.5, "Y": -1440.5, "Width": 3439.5, "Height": 1440.5}
        )

    def test_maximized_below_the_menu_bar_is_not_fullscreen(self):
        """The robot works on a maximized window — it must not be skipped.
        These are the live CapCut bounds from the bug report (display height
        1440, window 1410 = everything under a 30pt menu bar)."""
        assert not shelf._covers_whole_display(
            {"X": -709, "Y": -1410, "Width": 3440, "Height": 1410}
        )

    def test_an_ordinary_window_is_not_fullscreen(self):
        assert not shelf._covers_whole_display(
            {"X": 0, "Y": 30, "Width": 1024, "Height": 1250}
        )

    def test_missing_bounds_fields_are_not_fullscreen(self):
        assert not shelf._covers_whole_display({})

    def test_no_displays_means_not_fullscreen(self, monkeypatch):
        """All displays asleep/detached: never claim fullscreen (the card
        fallback is still the safe outcome, but not via a false match)."""
        monkeypatch.setattr(shelf, "_display_bounds", lambda: [])
        assert not shelf._covers_whole_display(
            {"X": 0, "Y": 0, "Width": 2048, "Height": 1280}
        )


class TestIsEditor:
    def test_known_editors_match_and_others_do_not(self):
        assert shelf._is_editor("CapCut")
        assert shelf._is_editor("DaVinci Resolve 19")
        assert not shelf._is_editor("Finder")
        assert not shelf._is_editor(None)
