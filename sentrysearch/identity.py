"""Asset identity strategies for the indexer and the read commands.

The store keys every chunk by an opaque asset id and knows nothing about
paths. Something has to decide what that id is for a file on disk, and how
to turn it back into a playable path for a human. That something is an
identity:

- PathIdentity: the absolute path IS the id. This is the standalone CLI's
  behaviour from before assets existed, kept as the default so `sentrysearch
  index DIR` on its own works exactly as it always did.
- SidecarIdentity: the id comes from the web UI's SQLite sidecar
  (`webui.sidecar.ensure_asset`), which fingerprints the bytes and hands back
  a permanent uuid. A clip that is renamed or moved keeps its id, so its
  vectors never need re-embedding and a move never touches Chroma.

`webui` is imported lazily inside the sidecar methods: the CLI must stay
usable (and importable) on an install without the webui extra, and the tests
swap in a fake `webui.sidecar` module through sys.modules.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

IDENTITY_CHOICES = ("path", "sidecar")


class PathIdentity:
    """Absolute path as asset id: the legacy, standalone-CLI identity."""

    name = "path"

    def key_for(self, abs_path: str) -> str:
        return abs_path

    def resolve(self, key: str) -> str | None:
        return key


class SidecarIdentity:
    """Asset id issued by the web UI's sidecar (fingerprint-backed uuid).

    *root* is the footage root the indexed files live under; the sidecar uses
    it to label each location's folder, the same label the UI's folder filter
    keys on. Read-only callers (search, stats) can pass None: resolving an id
    back to a path needs no root.
    """

    name = "sidecar"

    def __init__(self, root: str | Path | None = None):
        self.root = str(root) if root is not None else None

    @staticmethod
    def _sidecar():
        # import_module returns whatever sys.modules holds for the name, which
        # is what lets tests inject a fake without a real webui install.
        return importlib.import_module("webui.sidecar")

    def key_for(self, abs_path: str) -> str:
        # Files under the sidecar's fingerprint floor (placeholders, half
        # written exports) are never registered as assets (design D6): the
        # sidecar would otherwise give them a blind, fingerprint-less asset
        # that then counts as an indexed clip. Raising makes the CLI skip the
        # file the same way it skips one it cannot read.
        sidecar = self._sidecar()
        floor = getattr(sidecar, "MIN_FINGERPRINT_SIZE", 0)
        try:
            size = os.stat(abs_path).st_size
        except OSError:
            size = None
        if size is not None and size < floor:
            raise ValueError(f"file is below the {floor}-byte size floor")
        return sidecar.ensure_asset(abs_path, root=self.root)

    def resolve(self, key: str) -> str | None:
        return self._sidecar().primary_path(key)


def get_identity(name: str, root: str | Path | None = None):
    """Build the identity named by the CLI's --identity flag."""
    if name == "sidecar":
        return SidecarIdentity(root)
    if name == "path":
        return PathIdentity()
    raise ValueError(f"unknown identity: {name!r} (expected one of {IDENTITY_CHOICES})")
