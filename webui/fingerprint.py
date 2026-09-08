"""Content fingerprints for detecting a clip that moved rather than changed.

A fingerprint is a cheap, content-derived identity for a video file: two paths
with the same fingerprint are almost certainly the same footage under a
different name, and a change to the bytes (or the size) yields a different
fingerprint. The reconcile pass uses this to tell "this clip was renamed or moved"
apart from "this is a brand new clip", so a move re-keys the existing index
(metadata, segments, faces, vectors) instead of paying to re-probe and
re-embed multi-GB footage from scratch.

Why partial hashing, not a full-file digest: the library lives on external
drives (see the model-storage notes), where reading every byte of a 4K clip
that can run into the gigabytes, for every file, on every reindex, would make
the reconcile pass unusably slow. Instead the digest covers the 8-byte file size
plus only the first and last 4 MiB. That is enough to distinguish real clips
in practice (a container's header/moov and its trailing frames both differ
between distinct recordings) while reading a bounded amount no matter how long
the clip is. The trade-off is deliberate and documented: an edit confined to
the middle of a large clip, with the size unchanged, is invisible to this
fingerprint. For the move-detection job it is built for that is the right call,
since a moved file's bytes do not change at all.

The string form is "v1:<size>:<digest16>" so the scheme can be versioned if the
sampling ever changes, and so a size prefilter (parse_size) can rule out
non-matches without hashing.
"""

from __future__ import annotations

import hashlib
import os

# Version tag on every fingerprint string. Bump this if the bytes fed into the
# digest ever change, so a stored v1 fingerprint is never compared against a
# differently-computed one under the same value.
_FINGERPRINT_VERSION = "v1"

# How many bytes to read from each of the head and the tail of a large file.
# 4 MiB comfortably spans a typical container header (ftyp/moov and the first
# frames) at the front and the trailing frames at the back.
_CHUNK_SIZE = 4 * 1024 * 1024

# At or below this size, head and tail would overlap (their two 4 MiB windows
# would cover the same middle bytes twice), so the whole file is hashed once
# instead. 8 MiB is exactly two chunks: above it the two windows are disjoint.
_SMALL_FILE_THRESHOLD = 2 * _CHUNK_SIZE

# How many hex characters of the sha256 digest to keep. 16 hex chars (64 bits)
# is far more than enough to avoid accidental collisions across one person's
# footage library, while keeping the stored string short.
_DIGEST_HEX_LEN = 16


def compute_fingerprint(path: str | os.PathLike) -> str:
    """Return the "v1:<size>:<digest16>" content fingerprint for *path*.

    The digest is sha256 over, in order: the 8-byte little-endian file size,
    then the file's first 4 MiB, then its last 4 MiB. For a file of 8 MiB or
    less the whole content is hashed once instead (head and tail would
    otherwise overlap and double-read the middle). Only the first 16 hex chars
    of the digest are kept.

    Deterministic and location-independent: the same bytes at any path produce
    the same string, so a pure move or rename keeps the fingerprint identical.
    Any change to a head or tail byte, or to the size, changes it. An
    unreadable or missing file raises OSError through to the caller (reconcile
    treats that as "cannot fingerprint", not as a silent empty result).
    """
    # os.path.getsize (a stat) raises OSError for a missing/unreadable path,
    # which we deliberately let propagate rather than swallowing.
    size = os.path.getsize(path)
    hasher = hashlib.sha256()
    # Length-prefix with the size so two files that share a sampled head and
    # tail but differ in overall length can never collide, and so truncation
    # or growth always changes the digest even when the sampled bytes do not.
    hasher.update(size.to_bytes(8, "little"))
    with open(path, "rb") as handle:
        if size <= _SMALL_FILE_THRESHOLD:
            # Small file: read the whole thing once, in chunks, so no byte is
            # fed to the digest twice (an overlapping head/tail read on a file
            # between 4 and 8 MiB would hash its middle region twice).
            while True:
                block = handle.read(_CHUNK_SIZE)
                if not block:
                    break
                hasher.update(block)
        else:
            # Large file: hash only the first and last 4 MiB. Reads are bounded
            # regardless of clip length, which is the whole point on external
            # drives holding multi-GB footage.
            hasher.update(handle.read(_CHUNK_SIZE))
            handle.seek(-_CHUNK_SIZE, os.SEEK_END)
            hasher.update(handle.read(_CHUNK_SIZE))
    digest16 = hasher.hexdigest()[:_DIGEST_HEX_LEN]
    return f"{_FINGERPRINT_VERSION}:{size}:{digest16}"


def parse_size(fingerprint: str) -> int:
    """Return the file-size field encoded in a "v1:<size>:<digest16>" string.

    Heal uses this as a cheap prefilter: two clips whose fingerprints carry a
    different size cannot be the same file, so the size can rule out most
    candidates before any digest comparison. Raises ValueError on a string that
    is not in the expected three-field shape.
    """
    _version, size, _digest = fingerprint.split(":")
    return int(size)
