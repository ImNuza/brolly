"""Indexing preferences: the length limit and the optional index passes.

Persisted as JSON in the durable data dir, next to the sidecar DB and the
tracked-folders list, so a choice survives a restart.

This lives in its own module rather than in app.py because two processes
need it. The web server edits it through /api/index_settings, and the
command-line pass (`python -m webui.indexer_extra`) has to honor the same
stored choice so the two entry points cannot drift. Importing app.py from
the CLI to read one JSON file would pull in FastAPI, resolve the footage
roots, and run every module-level side effect app.py has, which is far too
much for a settings read.

The path is resolved through sidecar.data_dir() on every call rather than
cached at import time. data_dir() reads BROLL_DATA live, so tests that point
the env at a tmp dir get a consistent answer from the settings file and the
sidecar DB without having to reload this module.

Two of the index passes are optional and default to OFF: on-screen text
(OCR) and speech transcription. Both scale with total footage duration and
dominate a run's wall clock, and a user who only searches by scene and by
person never needs either. The mandatory passes (scene vectors, clip
metadata, faces) have no key here on purpose: there is no supported way to
end up with a library that cannot be searched. Metadata in particular can
never be optional, since duplicate grouping depends on the perceptual hash
it records.
"""

from __future__ import annotations

import json
from pathlib import Path

from webui import sidecar

SETTINGS_FILENAME = "index_settings.json"

# The passes a user can switch off, in the order they run during an index.
# Anything not listed here is mandatory.
OPTIONAL_PASSES = ("ocr", "speech")

DEFAULTS: dict = {
    # Skip-long-videos: on at 3 minutes, so the library stays full of short,
    # usable B-roll rather than full interviews.
    "skip_long": True,
    "max_minutes": 3.0,
    # Optional passes, off until the user asks for them.
    "ocr": False,
    "speech": False,
}


def settings_path() -> Path:
    """Where the preferences live. Resolved live, never cached."""
    return sidecar.data_dir() / SETTINGS_FILENAME


def load() -> dict:
    """Read the stored preferences, falling back to DEFAULTS per key.

    Deliberately tolerant, matching how the tracked-folders list is read: a
    missing file, unreadable file, corrupt JSON, a missing key, or a value of
    the wrong type all fall back to that key's default rather than raising.
    A hand-edited or truncated settings file must never wedge startup or
    abort an index.

    Note the bool check on the pass flags excludes ints: `True`/`False` are
    the only accepted values, so a stray `1` in the file reads as the default
    rather than silently enabling an expensive pass.
    """
    settings = dict(DEFAULTS)
    try:
        raw = json.loads(settings_path().read_text())
    except (OSError, ValueError, TypeError):
        return settings
    if not isinstance(raw, dict):
        return settings

    if isinstance(raw.get("skip_long"), bool):
        settings["skip_long"] = raw["skip_long"]

    minutes = raw.get("max_minutes")
    if isinstance(minutes, (int, float)) and not isinstance(minutes, bool) and minutes > 0:
        settings["max_minutes"] = float(minutes)

    for name in OPTIONAL_PASSES:
        if isinstance(raw.get(name), bool):
            settings[name] = raw[name]

    return settings


def save(settings: dict) -> bool:
    """Persist *settings*. Returns False when the write fails.

    A failed write is reported to the caller rather than raised, so the
    settings endpoint can tell the user their choice applies to this session
    but did not persist, instead of returning a 500.
    """
    try:
        path = settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2))
        return True
    except OSError:
        return False


def max_index_seconds(settings: dict) -> float:
    """The active length limit in seconds, or 0.0 when the feature is off.

    0.0 is the "no limit" sentinel every indexer stage (and the sentrysearch
    CLI's --max-duration) already understands, so callers can pass it straight
    through without a separate on/off flag.
    """
    if not settings.get("skip_long"):
        return 0.0
    return float(settings.get("max_minutes", 0) or 0) * 60.0


def enabled_passes(settings: dict) -> dict:
    """Which optional passes are on, as {"ocr": bool, "speech": bool}.

    The single shape both the reindex orchestrator and /api/status use, so
    the progress UI sizes its stage list from the same answer that decides
    which stages actually run.
    """
    return {name: bool(settings.get(name, DEFAULTS[name])) for name in OPTIONAL_PASSES}
