"""Tests for webui.index_settings, the stored indexing preferences.

The loader is deliberately tolerant: a hand-edited, truncated, or
older-version settings file must never wedge startup or abort an index, it
must fall back to the default. The defaults themselves matter just as much,
since they decide what a fresh install pays for on its first index.

BROLL_DATA is pointed at a tmp dir so nothing here touches the real
~/.sentrysearch/broll_data.
"""

from __future__ import annotations

import json

import pytest


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """webui.index_settings pointed at an empty tmp data dir.

    No module reload needed: settings_path() resolves through
    sidecar.data_dir(), which reads BROLL_DATA live on every call.
    """
    monkeypatch.setenv("BROLL_DATA", str(tmp_path / "broll_data"))
    from webui import index_settings

    return index_settings


class TestDefaults:
    def test_fresh_install_has_both_optional_passes_off(self, settings):
        """The core of the change: a fresh install indexes scene, metadata and
        faces, and never pays for OCR or transcription until asked."""
        loaded = settings.load()

        assert loaded["ocr"] is False
        assert loaded["speech"] is False

    def test_fresh_install_keeps_the_existing_length_limit_default(self, settings):
        """The optional passes are new; the skip-long default is not, and must
        not have shifted underneath it."""
        loaded = settings.load()

        assert loaded["skip_long"] is True
        assert loaded["max_minutes"] == 3.0

    def test_enabled_passes_reports_both_optional_passes(self, settings):
        assert settings.enabled_passes(settings.load()) == {
            "ocr": False, "speech": False,
        }


class TestTolerance:
    def test_legacy_file_without_the_pass_keys_reads_as_off(self, settings):
        """An upgrade from before the passes existed: the file has only the
        length-limit keys, and the missing ones take the default."""
        settings.settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings.settings_path().write_text(
            json.dumps({"skip_long": False, "max_minutes": 12.0})
        )

        loaded = settings.load()

        assert loaded["ocr"] is False
        assert loaded["speech"] is False
        # The keys that were present still survive.
        assert loaded["skip_long"] is False
        assert loaded["max_minutes"] == 12.0

    def test_corrupt_json_falls_back_to_every_default(self, settings):
        settings.settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings.settings_path().write_text("{not valid json")

        assert settings.load() == settings.DEFAULTS

    def test_a_non_object_file_falls_back_to_every_default(self, settings):
        settings.settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings.settings_path().write_text("[1, 2, 3]")

        assert settings.load() == settings.DEFAULTS

    def test_missing_file_falls_back_to_every_default(self, settings):
        assert not settings.settings_path().exists()

        assert settings.load() == settings.DEFAULTS

    def test_a_wrong_typed_pass_value_reads_as_the_default(self, settings):
        """A stray 1 or "yes" must not silently enable an expensive pass."""
        settings.settings_path().parent.mkdir(parents=True, exist_ok=True)
        settings.settings_path().write_text(
            json.dumps({"ocr": 1, "speech": "yes"})
        )

        loaded = settings.load()

        assert loaded["ocr"] is False
        assert loaded["speech"] is False


class TestRoundTrip:
    def test_a_saved_choice_reads_back(self, settings):
        assert settings.save({**settings.DEFAULTS, "ocr": True}) is True

        assert settings.load()["ocr"] is True
        assert settings.load()["speech"] is False

    def test_save_creates_the_data_dir(self, settings):
        assert not settings.settings_path().parent.exists()

        assert settings.save(dict(settings.DEFAULTS)) is True
        assert settings.settings_path().exists()

    def test_save_reports_failure_instead_of_raising(self, settings, monkeypatch):
        """A failed write is reported to the caller so the settings endpoint
        can say "applied but not saved" rather than returning a 500."""
        def _boom(*a, **k):
            raise OSError("read-only file system")

        monkeypatch.setattr(type(settings.settings_path()), "write_text", _boom)

        assert settings.save(dict(settings.DEFAULTS)) is False


class TestMaxIndexSeconds:
    def test_limit_off_is_the_no_limit_sentinel(self, settings):
        assert settings.max_index_seconds({"skip_long": False, "max_minutes": 3.0}) == 0.0

    def test_minutes_convert_to_seconds(self, settings):
        assert settings.max_index_seconds({"skip_long": True, "max_minutes": 2.5}) == 150.0
