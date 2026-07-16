"""Pure-logic tests for webui/shelf.py, the native drag hand-off helper.

The helper is an AppKit process and can't run headless, but the pieces that
decide WHAT gets handed off and HOW are plain functions, and each must stay
pinned. The fullscreen check ("is the target window a full-screen Space?"): a
false positive silently downgrades a working automatic drop to the manual
card, a false negative costs the user a ~2s stall before the card appears.
The env-contract parsing (SHELF_FILES vs SHELF_FILE precedence), the card
label, and the multi-clip drag-image offset: a wrong pick there drops clips,
hands off the wrong file, or piles every icon on one spot.

shelf.py reads its environment contract at import time, so the module is
imported once here with a placeholder single-file contract; the parsing
helpers are then exercised directly with explicit arguments, independent of
that import-time environment.
"""

import os

import pytest

pytest.importorskip("AppKit")

# Satisfy the import-time contract, then remove whatever this module added:
# pytest collection imports every test file into ONE process, so a leftover
# SHELF_FILE here would leak into os.environ and poison test_app.py's spawn-env
# assertions (the /api/shelf handler builds the child env from os.environ).
_placeholder_keys = []
for _key, _val in (
    ("SHELF_FILE", "/tmp/shelf-test-placeholder.mp4"),
    ("SHELF_X", "100"),
    ("SHELF_Y", "100"),
):
    if _key not in os.environ:
        os.environ[_key] = _val
        _placeholder_keys.append(_key)

from webui import shelf  # noqa: E402 - needs the env contract above

for _key in _placeholder_keys:
    del os.environ[_key]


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
        """The robot works on a maximized window, it must not be skipped.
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


class TestParseFiles:
    """Precedence of the two file env vars. SHELF_FILES (a JSON array) is the
    multi-clip contract and wins; SHELF_FILE is the single-clip form the server
    may still send. A wrong pick here either drops clips or hands off the wrong
    one, so every branch is pinned. An empty return is deliberate: it is what
    main() turns into a logged error and a non-zero exit."""

    def test_files_json_array_wins_over_single(self):
        assert shelf._parse_files('["/a/one.mp4", "/b/two.mp4"]', "/c/other.mp4") == [
            "/a/one.mp4",
            "/b/two.mp4",
        ]

    def test_single_file_used_when_files_absent(self):
        assert shelf._parse_files(None, "/c/only.mp4") == ["/c/only.mp4"]

    def test_order_is_preserved(self):
        assert shelf._parse_files('["/z.mp4", "/a.mp4", "/m.mp4"]', None) == [
            "/z.mp4",
            "/a.mp4",
            "/m.mp4",
        ]

    def test_malformed_json_falls_back_to_single(self):
        """A truncated or non-JSON SHELF_FILES must not lose the drag: fall
        back to the single SHELF_FILE the server sent alongside it."""
        assert shelf._parse_files("[not valid json", "/c/only.mp4") == ["/c/only.mp4"]

    def test_empty_array_falls_back_to_single(self):
        assert shelf._parse_files("[]", "/c/only.mp4") == ["/c/only.mp4"]

    def test_non_list_json_falls_back_to_single(self):
        # A bare JSON string or object is not the array contract.
        assert shelf._parse_files('"/a/one.mp4"', "/c/only.mp4") == ["/c/only.mp4"]
        assert shelf._parse_files('{"path": "/a/one.mp4"}', "/c/only.mp4") == [
            "/c/only.mp4"
        ]

    def test_non_string_entries_are_dropped(self):
        assert shelf._parse_files('["/a.mp4", 3, null, "/b.mp4"]', None) == [
            "/a.mp4",
            "/b.mp4",
        ]

    def test_nothing_usable_returns_empty(self):
        """Both env vars unusable -> empty list, the signal main() turns into a
        logged error + exit 1, mirroring the old 'file does not exist' path."""
        assert shelf._parse_files(None, None) == []
        assert shelf._parse_files("[]", None) == []
        assert shelf._parse_files("garbage", None) == []
        assert shelf._parse_files("[]", "") == []


class TestDeriveLabel:
    def test_single_file_uses_basename(self):
        assert shelf._derive_label(["/vol/clips/sunset.mp4"], None) == "sunset.mp4"

    def test_several_files_use_n_clips(self):
        assert shelf._derive_label(["/a.mp4", "/b.mp4"], None) == "2 clips"
        assert (
            shelf._derive_label(["/a.mp4", "/b.mp4", "/c.mp4", "/d.mp4"], None)
            == "4 clips"
        )

    def test_explicit_label_always_wins(self):
        assert shelf._derive_label(["/a.mp4"], "My clip") == "My clip"
        assert shelf._derive_label(["/a.mp4", "/b.mp4"], "Both") == "Both"


class TestStackOffset:
    """The per-item drag-image offset that makes a multi-clip drag read as a
    stack of cards. HandoffView is unflipped (bottom-left origin), so each card
    steps right and DOWN, i.e. +x and -y."""

    def test_first_item_sits_on_the_cursor(self):
        assert shelf._stack_offset(0) == (0, 0)

    def test_each_item_steps_right_and_down(self):
        assert shelf._stack_offset(1) == (shelf.STACK_OFFSET, -shelf.STACK_OFFSET)
        assert shelf._stack_offset(3) == (
            3 * shelf.STACK_OFFSET,
            -3 * shelf.STACK_OFFSET,
        )

    def test_offset_grows_linearly(self):
        dx2, dy2 = shelf._stack_offset(2)
        dx4, dy4 = shelf._stack_offset(4)
        assert dx4 == 2 * dx2
        assert dy4 == 2 * dy2
