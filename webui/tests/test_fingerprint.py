"""Tests for webui.fingerprint, the move-stable content fingerprint.

fingerprint.py is pure (hashlib + os only), so these tests need no BROLL_DATA
isolation or sidecar; they build real files on disk of controlled sizes and
assert the digest's determinism, its stability across a move, and exactly which
byte changes it does and does not notice. The head/tail-sampling tests read the
module's own _CHUNK_SIZE/_SMALL_FILE_THRESHOLD so the byte offsets track the
real constants rather than hardcoded magic numbers.
"""

from __future__ import annotations

import os

import pytest

from webui import fingerprint


# A size comfortably under the small-file threshold: the whole content is
# hashed, so every byte matters. A few KB keeps the write cheap.
_SMALL_SIZE = 4096

# A size just over the threshold: head and tail (4 MiB each) are sampled and
# the 1 MiB between them is not. size // 2 lands squarely in that gap for any
# size strictly greater than the threshold.
_LARGE_SIZE = fingerprint._SMALL_FILE_THRESHOLD + 1024 * 1024


def _write_file(path, size: int, fill: int = 0x00) -> None:
    """Write a *size*-byte file of a single repeated *fill* byte."""
    block = bytes([fill]) * 65536
    with open(path, "wb") as handle:
        written = 0
        while written < size:
            piece = block[: min(len(block), size - written)]
            handle.write(piece)
            written += len(piece)


def _flip_byte(path, offset: int) -> None:
    """Invert the single byte at *offset* in place, leaving the size intact."""
    with open(path, "r+b") as handle:
        handle.seek(offset)
        original = handle.read(1)
        handle.seek(offset)
        handle.write(bytes([original[0] ^ 0xFF]))


class TestFormat:
    def test_shape_is_version_size_digest16(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        fp = fingerprint.compute_fingerprint(target)
        version, size, digest = fp.split(":")
        assert version == "v1"
        assert int(size) == _SMALL_SIZE
        assert len(digest) == 16
        assert all(c in "0123456789abcdef" for c in digest)

    def test_size_field_reflects_real_file_size(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, 12345)
        fp = fingerprint.compute_fingerprint(target)
        assert fingerprint.parse_size(fp) == 12345 == os.path.getsize(target)


class TestDeterminism:
    def test_repeated_calls_match(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        assert fingerprint.compute_fingerprint(target) == fingerprint.compute_fingerprint(target)

    def test_repeated_calls_match_for_large_file(self, tmp_path):
        target = tmp_path / "big.mp4"
        _write_file(target, _LARGE_SIZE)
        assert fingerprint.compute_fingerprint(target) == fingerprint.compute_fingerprint(target)


class TestMoveStability:
    def test_copy_elsewhere_keeps_same_fingerprint(self, tmp_path):
        """A move or rename is byte-for-byte the same footage at a new path, so
        the fingerprint must not change: copy the identical bytes to a
        different directory and filename and confirm the digest is unchanged."""
        original = tmp_path / "shoot-a" / "clip.mp4"
        original.parent.mkdir()
        _write_file(original, _SMALL_SIZE, fill=0x5A)

        moved = tmp_path / "archive" / "renamed.mp4"
        moved.parent.mkdir()
        moved.write_bytes(original.read_bytes())

        assert fingerprint.compute_fingerprint(moved) == fingerprint.compute_fingerprint(original)

    def test_move_stability_holds_for_large_file(self, tmp_path):
        original = tmp_path / "big.mp4"
        _write_file(original, _LARGE_SIZE, fill=0x33)
        moved = tmp_path / "moved_big.mov"
        moved.write_bytes(original.read_bytes())
        assert fingerprint.compute_fingerprint(moved) == fingerprint.compute_fingerprint(original)


class TestContentSensitivitySmallFile:
    """A file under the threshold is hashed in full, so any byte change and any
    size change must alter the fingerprint."""

    def test_head_byte_change_alters_fingerprint(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, 0)
        assert fingerprint.compute_fingerprint(target) != before

    def test_tail_byte_change_alters_fingerprint(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, _SMALL_SIZE - 1)
        assert fingerprint.compute_fingerprint(target) != before

    def test_middle_byte_change_alters_fingerprint(self, tmp_path):
        """Unlike a large file, a small file has no unsampled middle: a change
        anywhere is seen."""
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, _SMALL_SIZE // 2)
        assert fingerprint.compute_fingerprint(target) != before

    def test_growing_the_file_alters_fingerprint(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        before = fingerprint.compute_fingerprint(target)
        with open(target, "ab") as handle:
            handle.write(b"\x00")
        assert fingerprint.compute_fingerprint(target) != before

    def test_truncating_the_file_alters_fingerprint(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        before = fingerprint.compute_fingerprint(target)
        with open(target, "r+b") as handle:
            handle.truncate(_SMALL_SIZE - 1)
        assert fingerprint.compute_fingerprint(target) != before


class TestContentSensitivityLargeFile:
    """A file over the threshold is sampled head + tail only. Head and tail
    changes must be seen; a change confined to the unsampled middle must not be
    (the documented partial-hash trade-off), while a size change is always
    seen because the size is length-prefixed into the digest."""

    def test_head_byte_change_alters_fingerprint(self, tmp_path):
        target = tmp_path / "big.mp4"
        _write_file(target, _LARGE_SIZE)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, 0)
        assert fingerprint.compute_fingerprint(target) != before

    def test_tail_byte_change_alters_fingerprint(self, tmp_path):
        target = tmp_path / "big.mp4"
        _write_file(target, _LARGE_SIZE)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, _LARGE_SIZE - 1)
        assert fingerprint.compute_fingerprint(target) != before

    def test_middle_byte_change_is_not_noticed(self, tmp_path):
        """A byte flip in the unsampled middle leaves the fingerprint
        identical: this is the deliberate cost of reading only head and tail on
        multi-GB clips, and it is exactly why a move (which changes no bytes at
        all) is what this fingerprint reliably detects."""
        target = tmp_path / "big.mp4"
        _write_file(target, _LARGE_SIZE)
        before = fingerprint.compute_fingerprint(target)
        middle = _LARGE_SIZE // 2
        assert fingerprint._CHUNK_SIZE <= middle < _LARGE_SIZE - fingerprint._CHUNK_SIZE
        _flip_byte(target, middle)
        assert fingerprint.compute_fingerprint(target) == before

    def test_size_change_alters_fingerprint_even_with_same_sampled_bytes(self, tmp_path):
        """Growing the file in its middle keeps every sampled head/tail byte
        the same, yet the size prefix changes, so the fingerprint must still
        differ (guards against two different-length clips colliding)."""
        target = tmp_path / "big.mp4"
        _write_file(target, _LARGE_SIZE)
        before = fingerprint.compute_fingerprint(target)
        # Rewrite the file one byte longer, padding in the middle so the first
        # and last 4 MiB are byte-identical to before.
        data = bytearray(target.read_bytes())
        data[_LARGE_SIZE // 2 : _LARGE_SIZE // 2] = b"\x00"
        target.write_bytes(bytes(data))
        assert fingerprint.compute_fingerprint(target) != before


class TestSmallFileBoundary:
    def test_exactly_threshold_uses_whole_content(self, tmp_path):
        """At exactly the threshold the whole file is hashed, so a byte in what
        would be the 'gap' of the large-file path is still seen."""
        target = tmp_path / "edge.mp4"
        _write_file(target, fingerprint._SMALL_FILE_THRESHOLD)
        before = fingerprint.compute_fingerprint(target)
        _flip_byte(target, fingerprint._SMALL_FILE_THRESHOLD // 2)
        assert fingerprint.compute_fingerprint(target) != before

    def test_empty_file_has_a_stable_fingerprint(self, tmp_path):
        target = tmp_path / "empty.mp4"
        target.touch()
        fp = fingerprint.compute_fingerprint(target)
        assert fingerprint.parse_size(fp) == 0
        assert fp == fingerprint.compute_fingerprint(target)


class TestUnreadable:
    def test_missing_file_raises_oserror(self, tmp_path):
        missing = tmp_path / "does_not_exist.mp4"
        with pytest.raises(OSError):
            fingerprint.compute_fingerprint(missing)


class TestParseSize:
    def test_extracts_size_field(self):
        assert fingerprint.parse_size("v1:987654321:0123456789abcdef") == 987654321

    def test_roundtrips_with_compute(self, tmp_path):
        target = tmp_path / "clip.mp4"
        _write_file(target, _SMALL_SIZE)
        assert fingerprint.parse_size(fingerprint.compute_fingerprint(target)) == _SMALL_SIZE

    def test_malformed_string_raises_value_error(self):
        with pytest.raises(ValueError):
            fingerprint.parse_size("not-a-fingerprint")
