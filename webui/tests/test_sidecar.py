"""Tests for webui.sidecar, the SQLite access layer for structured/lexical data.

All tests point BROLL_DATA at a tmp dir (via the isolated_data_dir fixture) so
they never touch the real ~/.sentrysearch/broll_data.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture
def isolated_data_dir(tmp_path, monkeypatch):
    """Point BROLL_DATA at a tmp dir and return a fresh sidecar module.

    sidecar reads BROLL_DATA at import/call time via a function (not a
    module-level constant baked in at import), so we reload the module after
    setting the env var to be safe regardless of how it is implemented.
    """
    data_dir = tmp_path / "broll_data"
    monkeypatch.setenv("BROLL_DATA", str(data_dir))
    from webui import sidecar

    importlib.reload(sidecar)
    return sidecar, data_dir


def _register(sidecar, *paths):
    """Give each path a location row. Under the assets model the writers that
    attach derived data (add_segment, add_face, add_favorite,
    add_to_collection) refuse an unregistered path, so tests that used to
    write straight to a bare path register it first, as the metadata pass
    (upsert_file) does in production."""
    for path in paths:
        if not sidecar.has_file(path):
            sidecar.upsert_file(path)


class TestDataDir:
    def test_default_data_dir_under_home_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("BROLL_DATA", raising=False)
        from webui import sidecar

        importlib.reload(sidecar)
        assert str(sidecar.data_dir()).endswith(
            str_path_suffix := "/.sentrysearch/broll_data"
        ), str_path_suffix

    def test_env_override_is_respected(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        assert sidecar.data_dir() == data_dir

    def test_init_db_creates_data_dir(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        assert not data_dir.exists()
        sidecar.init_db()
        assert data_dir.exists()

    def test_init_db_creates_sqlite_file(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        sidecar.init_db()
        assert (data_dir / "broll.sqlite3").exists()


class TestInitDbIdempotent:
    def test_init_db_can_be_called_twice_without_error(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.init_db()  # must not raise

    def test_init_db_twice_preserves_existing_rows(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.init_db()  # re-running init must not wipe data
        assert sidecar.has_file("/videos/a.mp4")


class TestPerPassTrackingMigration:
    """ocr_done/speech_done back the incremental OCR and transcript passes:
    each pass skips a file once its column is set, so a clip with no text
    or no speech is not reprocessed on every run. SQLite has no ADD COLUMN
    IF NOT EXISTS, so init_db() must check PRAGMA table_info and only alter
    an older files table that predates these columns."""

    def test_init_db_adds_ocr_and_speech_done_columns(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        columns = {row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()}
        con.close()
        assert "ocr_done" in columns
        assert "speech_done" in columns

    def test_new_rows_default_ocr_and_speech_done_to_zero(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        row = sidecar.get_file("/videos/a.mp4")
        assert row["ocr_done"] == 0
        assert row["speech_done"] == 0

    def test_migration_adds_columns_to_older_db_without_losing_rows(self, isolated_data_dir):
        """Simulate a pre-M3 database: a files table created without
        ocr_done/speech_done, already holding a row. Calling init_db() must
        add the missing columns without disturbing that row."""
        sidecar, data_dir = isolated_data_dir
        data_dir.mkdir(parents=True, exist_ok=True)  # normally init_db()'s job
        con = sidecar.connect()
        con.execute(
            """
            CREATE TABLE files (
                path TEXT PRIMARY KEY,
                folder TEXT,
                duration REAL,
                captured_at TEXT,
                captured_approx INTEGER,
                width INTEGER,
                height INTEGER,
                phash TEXT,
                indexed_at TEXT
            )
            """
        )
        con.execute(
            "INSERT INTO files(path, duration, indexed_at) VALUES (?, ?, ?)",
            ("/videos/old.mp4", 5.0, "2026-01-01T00:00:00"),
        )
        con.commit()
        con.close()

        sidecar.init_db()  # must migrate the older table, not recreate it

        row = sidecar.get_file("/videos/old.mp4")
        assert row is not None
        assert row["duration"] == 5.0
        assert row["indexed_at"] == "2026-01-01T00:00:00"
        assert row["ocr_done"] == 0
        assert row["speech_done"] == 0

    def test_migration_is_idempotent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.init_db()  # must not raise on an already-migrated table
        con = sidecar.connect()
        columns = [row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()]
        con.close()
        # Exactly one ocr_done column, not duplicated by a second ALTER.
        assert columns.count("ocr_done") == 1
        assert columns.count("speech_done") == 1


class TestOcrAndSpeechDoneHelpers:
    def test_is_ocr_done_false_when_row_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.is_ocr_done("/videos/missing.mp4") is False

    def test_is_speech_done_false_when_row_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.is_speech_done("/videos/missing.mp4") is False

    def test_is_ocr_done_false_before_marking(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        assert sidecar.is_ocr_done("/videos/a.mp4") is False

    def test_mark_ocr_done_roundtrip(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.mark_ocr_done("/videos/a.mp4")
        assert sidecar.is_ocr_done("/videos/a.mp4") is True

    def test_mark_speech_done_roundtrip(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.mark_speech_done("/videos/a.mp4")
        assert sidecar.is_speech_done("/videos/a.mp4") is True

    def test_marking_ocr_done_does_not_affect_speech_done(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.mark_ocr_done("/videos/a.mp4")
        assert sidecar.is_speech_done("/videos/a.mp4") is False

    def test_mark_ocr_done_on_unknown_path_does_not_raise(self, isolated_data_dir):
        """Marking a path with no files row yet must not error; it simply
        has no row to update (there is nothing to mark done)."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.mark_ocr_done("/videos/never_indexed.mp4")  # must not raise
        assert sidecar.is_ocr_done("/videos/never_indexed.mp4") is False


class TestUpsertAndGetFile:
    def test_roundtrip_all_fields(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file(
            "/videos/clip.mp4",
            folder="videos",
            duration=12.5,
            captured_at="2026-01-15T10:00:00",
            captured_approx=0,
            width=1920,
            height=1080,
            phash="a1b2c3d4",
            indexed_at="2026-01-15T10:05:00",
        )
        row = sidecar.get_file("/videos/clip.mp4")
        assert row is not None
        assert row["path"] == "/videos/clip.mp4"
        assert row["folder"] == "videos"
        assert row["duration"] == 12.5
        assert row["captured_at"] == "2026-01-15T10:00:00"
        assert row["captured_approx"] == 0
        assert row["width"] == 1920
        assert row["height"] == 1080
        assert row["phash"] == "a1b2c3d4"
        assert row["indexed_at"] == "2026-01-15T10:05:00"

    def test_upsert_updates_existing_row_not_duplicate(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/clip.mp4", duration=5.0)
        sidecar.upsert_file("/videos/clip.mp4", duration=9.0)
        row = sidecar.get_file("/videos/clip.mp4")
        assert row["duration"] == 9.0
        assert sidecar.counts()["files"] == 1

    def test_get_file_returns_none_for_missing_path(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.get_file("/videos/does_not_exist.mp4") is None

    def test_upsert_file_partial_fields_default_sensibly(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/minimal.mp4")
        row = sidecar.get_file("/videos/minimal.mp4")
        assert row is not None
        assert row["path"] == "/videos/minimal.mp4"


class TestHasFile:
    def test_has_file_false_before_insert(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.has_file("/videos/clip.mp4") is False

    def test_has_file_true_after_upsert(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/clip.mp4")
        assert sidecar.has_file("/videos/clip.mp4") is True


class TestCounts:
    def test_counts_all_zero_on_fresh_db(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.counts() == {"files": 0, "segments": 0, "ocr": 0, "speech": 0}

    def test_counts_files(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.upsert_file("/videos/b.mp4")
        assert sidecar.counts()["files"] == 2

    def test_counts_segments_split_by_source(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_segment("/videos/a.mp4", start=0.0, end=1.0, source="ocr", text="Booth 12")
        sidecar.add_segment("/videos/a.mp4", start=1.0, end=2.0, source="ocr", text="Sale Today")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=3.0, source="speech", text="hello there"
        )
        counts = sidecar.counts()
        assert counts["segments"] == 3
        assert counts["ocr"] == 2
        assert counts["speech"] == 1


class TestSegmentsSearch:
    def test_search_segments_matches_text(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="Grand Opening Sale"
        )
        sidecar.add_segment(
            "/videos/b.mp4", start=0.0, end=2.0, source="speech", text="totally unrelated words"
        )
        hits = sidecar.search_segments("opening")
        assert len(hits) == 1
        assert hits[0]["file"] == "/videos/a.mp4"
        assert hits[0]["source"] == "ocr"
        assert "Opening" in hits[0]["text"]

    def test_search_segments_can_filter_by_source(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="pineapple pizza"
        )
        sidecar.add_segment(
            "/videos/b.mp4", start=0.0, end=2.0, source="speech", text="pineapple smoothie"
        )
        hits = sidecar.search_segments("pineapple", source="speech")
        assert len(hits) == 1
        assert hits[0]["file"] == "/videos/b.mp4"

    def test_search_segments_no_match_returns_empty(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_segment("/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="hello world")
        assert sidecar.search_segments("nonexistentword") == []

    def test_search_segments_two_word_query_is_and(self, isolated_data_dir):
        """A two-word query must require both tokens (FTS5 implicit AND),
        not match a segment containing only one of them."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="Grand Opening Sale"
        )
        sidecar.add_segment(
            "/videos/b.mp4", start=0.0, end=2.0, source="ocr", text="Grand total due"
        )
        hits = sidecar.search_segments("grand opening")
        assert len(hits) == 1
        assert hits[0]["file"] == "/videos/a.mp4"

    def test_search_segments_source_filter_composes_with_query(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4", "/videos/c.mp4")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="pineapple pizza"
        )
        sidecar.add_segment(
            "/videos/b.mp4", start=0.0, end=2.0, source="speech", text="pineapple smoothie"
        )
        sidecar.add_segment(
            "/videos/c.mp4", start=0.0, end=2.0, source="ocr", text="totally unrelated"
        )
        hits = sidecar.search_segments("pineapple", source="ocr")
        assert len(hits) == 1
        assert hits[0]["file"] == "/videos/a.mp4"
        assert hits[0]["source"] == "ocr"

    def test_search_segments_empty_query_returns_empty_without_executing(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_segment("/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="hello world")
        assert sidecar.search_segments("   ") == []


class TestSegmentsUsesFts5:
    def test_detects_fts5_virtual_table_case_insensitively(self, isolated_data_dir):
        """Regression for the case bug: the real schema creates the segments
        table with `CREATE VIRTUAL TABLE segments USING fts5(...)` (uppercase
        USING), so the detection must not depend on the needle's case
        matching the source SQL's case after lowering the haystack.

        If this sqlite3 build lacks the FTS5 extension, init_db() falls back
        to the plain table and this must report False instead; either way,
        the assertion below reflects the actual table that got created.
        """
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        try:
            row = con.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table', 'virtual table') "
                "AND name = 'segments'"
            ).fetchone()
            actually_fts5 = "using fts5" in (row["sql"] or "").lower()
            assert sidecar._segments_uses_fts5(con) is actually_fts5
            # This machine's segments table is confirmed FTS5 (see brief), so
            # pin the regression down to True rather than only asserting
            # self-consistency.
            assert actually_fts5 is True
        finally:
            con.close()


class TestSegmentsSearchHostileInput:
    """search_segments must never raise sqlite3.OperationalError on user
    input that is not valid FTS5 query syntax, once FTS5 MATCH is in use."""

    @pytest.mark.parametrize(
        "query",
        [
            "C++",
            "hello@alavana.com",
            "100%",
            "(booth",
            '"',
            "booth OR",
        ],
    )
    def test_no_crash_on_hostile_input(self, isolated_data_dir, query):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_segment(
            "/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="Booth 12 grand opening"
        )
        hits = sidecar.search_segments(query)
        assert isinstance(hits, list)


class TestConnectTolerance:
    def test_connect_usable_from_multiple_call_sites(self, isolated_data_dir):
        """Sidecar must tolerate being used from FastAPI's threadpool and the
        indexer's own process/thread without a 'check_same_thread' error."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con1 = sidecar.connect()
        con2 = sidecar.connect()
        con1.execute(
            "INSERT INTO assets(id, indexed_at) VALUES (?, ?)", ("a" * 32, "now")
        )
        con1.commit()
        row = con2.execute("SELECT id FROM assets WHERE id = ?", ("a" * 32,)).fetchone()
        assert row is not None
        con1.close()
        con2.close()


class TestCollectionsAndFavoritesSchema:
    """Group 1 requires these tables to exist even though later features fill
    them in. Verify init_db() creates usable tables now."""

    def test_collections_table_usable(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        con.execute(
            "INSERT INTO collections(name, created_at) VALUES (?, ?)", ("My Picks", "now")
        )
        con.commit()
        row = con.execute("SELECT name FROM collections WHERE name = ?", ("My Picks",)).fetchone()
        assert row is not None
        con.close()

    def test_collection_members_table_usable(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        con.execute(
            "INSERT INTO collections(name, created_at) VALUES (?, ?)", ("My Picks", "now")
        )
        con.commit()
        collection_id = con.execute(
            "SELECT id FROM collections WHERE name = ?", ("My Picks",)
        ).fetchone()[0]
        con.close()
        sidecar.upsert_file("/videos/a.mp4")
        asset_id = sidecar.asset_for_path("/videos/a.mp4")
        con = sidecar.connect()
        con.execute(
            "INSERT INTO collection_members(collection_id, asset_id, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, asset_id, 3.5, "now"),
        )
        con.commit()
        row = con.execute(
            "SELECT asset_id, timecode FROM collection_members WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
        assert tuple(row) == (asset_id, 3.5)
        con.close()

    def test_favorites_table_usable(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        asset_id = sidecar.asset_for_path("/videos/a.mp4")
        con = sidecar.connect()
        con.execute("INSERT INTO favorites(asset_id, added_at) VALUES (?, ?)", (asset_id, "now"))
        con.commit()
        row = con.execute(
            "SELECT asset_id FROM favorites WHERE asset_id = ?", (asset_id,)
        ).fetchone()
        assert row is not None
        con.close()


class TestCreateAndListCollections:
    def test_create_collection_returns_int_id(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        assert isinstance(collection_id, int)

    def test_create_collection_persists_name_and_server_side_timestamp(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        collections = sidecar.list_collections()
        assert len(collections) == 1
        row = collections[0]
        assert row["id"] == collection_id
        assert row["name"] == "My Picks"
        assert row["created_at"]  # server-generated, non-empty

    def test_create_collection_with_existing_name_returns_existing_id_not_error(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        first_id = sidecar.create_collection("My Picks")
        second_id = sidecar.create_collection("My Picks")
        assert first_id == second_id
        assert len(sidecar.list_collections()) == 1

    def test_list_collections_includes_member_count(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.add_to_collection(collection_id, "/videos/b.mp4")
        collections = sidecar.list_collections()
        assert collections[0]["member_count"] == 2

    def test_list_collections_member_count_zero_for_empty_collection(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_collection("Empty")
        collections = sidecar.list_collections()
        assert collections[0]["member_count"] == 0

    def test_list_collections_empty_when_none_created(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.list_collections() == []

    def test_list_collections_returns_multiple(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_collection("A")
        sidecar.create_collection("B")
        names = {row["name"] for row in sidecar.list_collections()}
        assert names == {"A", "B"}


class TestDeleteCollection:
    def test_delete_collection_removes_it_from_list(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        sidecar.delete_collection(collection_id)
        assert sidecar.list_collections() == []

    def test_delete_collection_removes_its_members(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.delete_collection(collection_id)
        assert sidecar.get_collection_members(collection_id) == []

    def test_delete_collection_does_not_affect_other_collections(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        keep_id = sidecar.create_collection("Keep")
        delete_id = sidecar.create_collection("Delete")
        sidecar.add_to_collection(keep_id, "/videos/a.mp4")
        sidecar.delete_collection(delete_id)
        remaining = sidecar.list_collections()
        assert len(remaining) == 1
        assert remaining[0]["name"] == "Keep"
        assert sidecar.get_collection_members(keep_id) == [
            row for row in sidecar.get_collection_members(keep_id)
        ]  # sanity: still queryable
        assert len(sidecar.get_collection_members(keep_id)) == 1

    def test_delete_unknown_collection_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.delete_collection(9999)  # must not raise


class TestCollectionMembers:
    def test_add_to_collection_appears_in_members(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=3.5)
        members = sidecar.get_collection_members(collection_id)
        assert len(members) == 1
        assert members[0]["file"] == "/videos/a.mp4"
        assert members[0]["timecode"] == 3.5
        assert members[0]["added_at"]  # server-generated, non-empty

    def test_add_to_collection_timecode_defaults_to_none(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        members = sidecar.get_collection_members(collection_id)
        assert members[0]["timecode"] is None

    def test_add_to_collection_is_idempotent(self, isolated_data_dir):
        """Adding the same file to the same collection twice must not create
        a duplicate row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=1.0)
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=1.0)
        members = sidecar.get_collection_members(collection_id)
        assert len(members) == 1

    def test_same_file_can_belong_to_different_collections(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        first_id = sidecar.create_collection("First")
        second_id = sidecar.create_collection("Second")
        sidecar.add_to_collection(first_id, "/videos/a.mp4")
        sidecar.add_to_collection(second_id, "/videos/a.mp4")
        assert len(sidecar.get_collection_members(first_id)) == 1
        assert len(sidecar.get_collection_members(second_id)) == 1

    def test_remove_from_collection_deletes_member(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.remove_from_collection(collection_id, "/videos/a.mp4")
        assert sidecar.get_collection_members(collection_id) == []

    def test_remove_from_collection_only_removes_matching_file(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.add_to_collection(collection_id, "/videos/b.mp4")
        sidecar.remove_from_collection(collection_id, "/videos/a.mp4")
        members = sidecar.get_collection_members(collection_id)
        assert [m["file"] for m in members] == ["/videos/b.mp4"]

    def test_remove_unknown_member_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        sidecar.remove_from_collection(collection_id, "/videos/never-added.mp4")  # must not raise

    def test_get_collection_members_ordered_by_added_at(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        _register(sidecar, "/videos/later.mp4", "/videos/earlier.mp4")
        later = sidecar.asset_for_path("/videos/later.mp4")
        earlier = sidecar.asset_for_path("/videos/earlier.mp4")
        con = sidecar.connect()
        con.execute(
            "INSERT INTO collection_members(collection_id, asset_id, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, later, None, "2026-01-02T00:00:00+00:00"),
        )
        con.execute(
            "INSERT INTO collection_members(collection_id, asset_id, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, earlier, None, "2026-01-01T00:00:00+00:00"),
        )
        con.commit()
        con.close()

        members = sidecar.get_collection_members(collection_id)

        assert [m["file"] for m in members] == ["/videos/earlier.mp4", "/videos/later.mp4"]

    def test_get_collection_members_empty_for_unknown_collection(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.get_collection_members(9999) == []


class TestFavorites:
    def test_add_favorite_then_is_favorite_true(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        assert sidecar.is_favorite("/videos/a.mp4") is True

    def test_is_favorite_false_before_adding(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.is_favorite("/videos/a.mp4") is False

    def test_add_favorite_sets_server_side_timestamp(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        favorites = sidecar.list_favorites()
        assert favorites[0]["added_at"]  # non-empty, server-generated

    def test_add_favorite_twice_does_not_duplicate(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        assert len(sidecar.list_favorites()) == 1

    def test_remove_favorite_then_is_favorite_false(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        sidecar.remove_favorite("/videos/a.mp4")
        assert sidecar.is_favorite("/videos/a.mp4") is False

    def test_remove_favorite_not_favorited_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.remove_favorite("/videos/never-favorited.mp4")  # must not raise

    def test_list_favorites_returns_all(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        sidecar.add_favorite("/videos/b.mp4")
        files = {row["file"] for row in sidecar.list_favorites()}
        assert files == {"/videos/a.mp4", "/videos/b.mp4"}

    def test_list_favorites_empty_when_none_added(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.list_favorites() == []


class TestCollectionsAndFavoritesPersistAcrossReconnect:
    """Simulates an app restart: create data with one sidecar module
    instance, reload the module (fresh connect() calls against the same
    on-disk file), and confirm everything is still there."""

    def test_collection_and_member_survive_reconnect(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=2.0)

        import importlib
        reloaded = importlib.reload(sidecar)

        collections = reloaded.list_collections()
        assert len(collections) == 1
        assert collections[0]["name"] == "My Picks"
        members = reloaded.get_collection_members(collection_id)
        assert len(members) == 1
        assert members[0]["file"] == "/videos/a.mp4"
        assert members[0]["timecode"] == 2.0

    def test_favorite_survives_reconnect(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")

        import importlib
        reloaded = importlib.reload(sidecar)

        assert reloaded.is_favorite("/videos/a.mp4") is True


class TestListFolders:
    def test_returns_distinct_sorted_folders(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/root.mp4", folder=".")
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/a2.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/day1/a3.mp4", folder="shoot-a/day1")
        assert sidecar.list_folders() == [".", "shoot-a", "shoot-a/day1"]

    def test_excludes_null_folder(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/unknown.mp4", folder=None)
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        assert sidecar.list_folders() == ["shoot-a"]

    def test_returns_each_folder_once_regardless_of_clip_count(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/a2.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/a3.mp4", folder="shoot-a")
        assert sidecar.list_folders() == ["shoot-a"]

    def test_empty_db_returns_empty_list(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.list_folders() == []


# ---------------------------------------------------------------------------
# Faces and persons (face recognition storage)
# ---------------------------------------------------------------------------
#
# The faces table stores per-detection embeddings written by the faces pass;
# persons/person_photos store the enrolled library. Embeddings are opaque
# BLOBs at this layer (numpy encoding is the caller's concern), so these
# tests only assert exact byte round-trips, never vector math.


class TestFacesSchemaMigration:
    """faces_done backs the incremental faces pass exactly like ocr_done and
    speech_done back theirs; the faces/persons/person_photos tables must be
    created by init_db() and added to an older database without losing rows."""

    def test_init_db_adds_faces_done_column(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        columns = {row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()}
        con.close()
        assert "faces_done" in columns

    def test_new_rows_default_faces_done_to_zero(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        row = sidecar.get_file("/videos/a.mp4")
        assert row["faces_done"] == 0

    def test_migration_adds_faces_done_to_tier2_db_without_losing_rows(self, isolated_data_dir):
        """Simulate a database from before this change: a files table that
        already has ocr_done/speech_done but predates faces_done, holding a
        fully indexed row. init_db() must add only the missing column."""
        sidecar, data_dir = isolated_data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        con = sidecar.connect()
        con.execute(
            """
            CREATE TABLE files (
                path TEXT PRIMARY KEY,
                folder TEXT,
                duration REAL,
                captured_at TEXT,
                captured_approx INTEGER,
                width INTEGER,
                height INTEGER,
                phash TEXT,
                indexed_at TEXT,
                ocr_done INTEGER DEFAULT 0,
                speech_done INTEGER DEFAULT 0
            )
            """
        )
        con.execute(
            "INSERT INTO files(path, duration, ocr_done, speech_done) VALUES (?, ?, 1, 1)",
            ("/videos/old.mp4", 7.5),
        )
        con.commit()
        con.close()

        sidecar.init_db()

        row = sidecar.get_file("/videos/old.mp4")
        assert row is not None
        assert row["duration"] == 7.5
        assert row["ocr_done"] == 1
        assert row["speech_done"] == 1
        assert row["faces_done"] == 0

    def test_migration_is_idempotent_for_faces_done(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.init_db()
        con = sidecar.connect()
        columns = [row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()]
        con.close()
        assert columns.count("faces_done") == 1

    def test_faces_persons_and_person_photos_tables_created(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        names = {
            row["name"]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        con.close()
        assert {"faces", "persons", "person_photos"} <= names


class TestFacesDoneHelpers:
    def test_is_faces_done_false_when_row_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.is_faces_done("/videos/missing.mp4") is False

    def test_mark_faces_done_roundtrip(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        assert sidecar.is_faces_done("/videos/a.mp4") is False
        sidecar.mark_faces_done("/videos/a.mp4")
        assert sidecar.is_faces_done("/videos/a.mp4") is True

    def test_marking_faces_done_does_not_affect_other_passes(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.mark_faces_done("/videos/a.mp4")
        assert sidecar.is_ocr_done("/videos/a.mp4") is False
        assert sidecar.is_speech_done("/videos/a.mp4") is False

    def test_mark_faces_done_on_unknown_path_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.mark_faces_done("/videos/never_indexed.mp4")  # must not raise
        assert sidecar.is_faces_done("/videos/never_indexed.mp4") is False


class TestAddAndListFaces:
    def test_add_face_roundtrips_all_fields_and_exact_embedding_bytes(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        embedding = bytes(range(64))
        sidecar.add_face(
            "/videos/a.mp4",
            t=4.0,
            x=0.25,
            y=0.1,
            w=0.2,
            h=0.3,
            det_score=0.87,
            embedding=embedding,
        )
        faces = sidecar.all_faces()
        assert len(faces) == 1
        face = faces[0]
        assert face["file"] == "/videos/a.mp4"
        assert face["t"] == 4.0
        assert face["x"] == 0.25
        assert face["y"] == 0.1
        assert face["w"] == 0.2
        assert face["h"] == 0.3
        assert face["det_score"] == 0.87
        assert face["embedding"] == embedding

    def test_all_faces_returns_every_stored_detection(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4", "/videos/b.mp4")
        for t in (0.0, 2.0):
            sidecar.add_face(
                "/videos/a.mp4", t=t, x=0.1, y=0.1, w=0.2, h=0.2,
                det_score=0.9, embedding=b"\x01",
            )
        sidecar.add_face(
            "/videos/b.mp4", t=0.0, x=0.1, y=0.1, w=0.2, h=0.2,
            det_score=0.8, embedding=b"\x02",
        )
        faces = sidecar.all_faces()
        assert len(faces) == 3
        assert {f["file"] for f in faces} == {"/videos/a.mp4", "/videos/b.mp4"}

    def test_face_counts(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        assert sidecar.face_counts() == {"faces": 0, "persons": 0}
        sidecar.add_face(
            "/videos/a.mp4", t=0.0, x=0.1, y=0.1, w=0.2, h=0.2,
            det_score=0.9, embedding=b"\x01",
        )
        sidecar.create_person("Cordillia Tan")
        assert sidecar.face_counts() == {"faces": 1, "persons": 1}


class TestPersons:
    def test_create_person_returns_int_id(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        assert isinstance(person_id, int)

    def test_create_person_with_existing_name_returns_existing_id(self, isolated_data_dir):
        """Re-enrolling a name means "add to that person", mirroring
        create_collection's use-that-one behavior, so the storage layer must
        hand back the same id rather than raising on the UNIQUE name."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        first = sidecar.create_person("Cordillia Tan")
        second = sidecar.create_person("Cordillia Tan")
        assert first == second
        assert len(sidecar.list_persons()) == 1

    def test_get_person_none_for_missing_id(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.get_person(9999) is None

    def test_person_photos_extend_photo_count(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, b"\x01" * 8)
        sidecar.add_person_photo(person_id, b"\x02" * 8)
        persons = sidecar.list_persons()
        assert len(persons) == 1
        assert persons[0]["photo_count"] == 2
        assert persons[0]["name"] == "Cordillia Tan"
        assert persons[0]["created_at"]  # server-generated, non-empty

    def test_person_photo_embeddings_roundtrip_in_insertion_order(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, b"first")
        sidecar.add_person_photo(person_id, b"second")
        assert sidecar.person_photo_embeddings(person_id) == [b"first", b"second"]

    def test_set_person_reference_stores_embedding_and_crop(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.set_person_reference(person_id, embedding=b"mean-emb", crop=b"jpeg-bytes")
        person = sidecar.get_person(person_id)
        assert person["embedding"] == b"mean-emb"
        assert person["crop"] == b"jpeg-bytes"

    def test_set_person_reference_without_crop_preserves_existing_crop(self, isolated_data_dir):
        """Adding photos later recomputes the mean embedding but should not
        wipe the display crop chosen at first enrollment."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.set_person_reference(person_id, embedding=b"mean-1", crop=b"jpeg-bytes")
        sidecar.set_person_reference(person_id, embedding=b"mean-2")
        person = sidecar.get_person(person_id)
        assert person["embedding"] == b"mean-2"
        assert person["crop"] == b"jpeg-bytes"

    def test_get_person_includes_photo_count(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, b"\x01")
        person = sidecar.get_person(person_id)
        assert person["photo_count"] == 1

    def test_delete_person_removes_person_and_photos(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, b"\x01")
        sidecar.set_person_reference(person_id, embedding=b"mean", crop=b"crop")
        sidecar.delete_person(person_id)
        assert sidecar.get_person(person_id) is None
        assert sidecar.list_persons() == []
        assert sidecar.person_photo_embeddings(person_id) == []

    def test_delete_person_does_not_touch_faces_table(self, isolated_data_dir):
        """The unlabeled faces index is independent of the person library;
        deleting a person must never delete footage detections."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_face(
            "/videos/a.mp4", t=0.0, x=0.1, y=0.1, w=0.2, h=0.2,
            det_score=0.9, embedding=b"\x01",
        )
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.delete_person(person_id)
        assert len(sidecar.all_faces()) == 1

    def test_delete_unknown_person_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.delete_person(9999)  # must not raise

    def test_list_persons_excludes_blobs(self, isolated_data_dir):
        """The list endpoint feeds the UI rail; blobs are served separately,
        so the listing must stay lightweight."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.set_person_reference(person_id, embedding=b"mean", crop=b"crop")
        persons = sidecar.list_persons()
        assert "embedding" not in persons[0]
        assert "crop" not in persons[0]


# ---------------------------------------------------------------------------
# Person scope, rename, merge, and folder-filtered face reads (face browser)
# ---------------------------------------------------------------------------
#
# persons.folder is the scope column (NULL = global) added by an additive
# PRAGMA-checked migration, like faces_done before it. rename/merge are the
# library-hygiene helpers behind PATCH /api/persons/{id} and
# POST /api/persons/{id}/merge; embeddings stay opaque BLOBs at this layer,
# so merge moves reference rows and leaves recomputing the mean to the
# caller. Folder visibility follows the same in-scope rule as clips (exact
# folder or nested beneath it), so a person scoped to an event folder
# behaves like a virtual member of that folder.


class TestPersonsFolderMigration:
    def test_init_db_adds_folder_column_to_persons(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        columns = {row["name"] for row in con.execute("PRAGMA table_info(persons)").fetchall()}
        con.close()
        assert "folder" in columns

    def test_migration_adds_folder_to_older_persons_table_without_losing_rows(
        self, isolated_data_dir
    ):
        """Simulate a database from add-face-recognition: a persons table
        created without the folder column, holding an enrolled person.
        init_db() must add the column and the existing person must stay
        global (folder NULL)."""
        sidecar, data_dir = isolated_data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        con = sidecar.connect()
        con.execute(
            """
            CREATE TABLE persons (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE,
                created_at TEXT,
                embedding BLOB,
                crop BLOB
            )
            """
        )
        con.execute(
            "INSERT INTO persons(name, created_at, embedding, crop) VALUES (?, ?, ?, ?)",
            ("Cordillia Tan", "2026-07-01T00:00:00+00:00", b"mean", b"crop"),
        )
        con.commit()
        con.close()

        sidecar.init_db()

        person = sidecar.get_person(1)
        assert person is not None
        assert person["name"] == "Cordillia Tan"
        assert person["embedding"] == b"mean"
        assert person["crop"] == b"crop"
        assert person["folder"] is None

    def test_migration_is_idempotent_for_persons_folder(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.init_db()
        con = sidecar.connect()
        columns = [row["name"] for row in con.execute("PRAGMA table_info(persons)").fetchall()]
        con.close()
        assert columns.count("folder") == 1

    def test_create_person_defaults_to_global(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        assert sidecar.get_person(person_id)["folder"] is None

    def test_create_person_with_folder_stores_scope(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Alex", folder="shoot-a")
        assert sidecar.get_person(person_id)["folder"] == "shoot-a"

    def test_create_person_existing_name_keeps_original_scope(self, isolated_data_dir):
        """Same-name enrollment means add-to-that-person: the existing
        person's scope must not be silently rewritten by the new call's
        scope choice (scope changes go through set_person_folder)."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        first = sidecar.create_person("Alex", folder="shoot-a")
        second = sidecar.create_person("Alex", folder=None)
        assert first == second
        assert sidecar.get_person(first)["folder"] == "shoot-a"


class TestRenamePerson:
    def test_rename_updates_name_everywhere(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordi")
        sidecar.rename_person(person_id, "Cordillia Tan")
        assert sidecar.get_person(person_id)["name"] == "Cordillia Tan"
        assert [p["name"] for p in sidecar.list_persons()] == ["Cordillia Tan"]

    def test_rename_preserves_references_and_crop(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordi")
        sidecar.add_person_photo(person_id, b"ref-1")
        sidecar.set_person_reference(person_id, embedding=b"mean", crop=b"crop")
        sidecar.rename_person(person_id, "Cordillia Tan")
        person = sidecar.get_person(person_id)
        assert person["embedding"] == b"mean"
        assert person["crop"] == b"crop"
        assert sidecar.person_photo_embeddings(person_id) == [b"ref-1"]

    def test_rename_to_own_name_is_noop_success(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordi")
        sidecar.rename_person(person_id, "Cordi")  # must not raise
        assert sidecar.get_person(person_id)["name"] == "Cordi"

    def test_rename_collision_raises_with_existing_id(self, isolated_data_dir):
        """Renaming onto a DIFFERENT person's name must surface the conflict
        (never silently fuse two people); the error carries the existing
        holder's id so the API can offer merge as the follow-up."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        cordi_id = sidecar.create_person("Cordi")
        alex_id = sidecar.create_person("Alex")
        with pytest.raises(sidecar.PersonNameConflictError) as excinfo:
            sidecar.rename_person(alex_id, "Cordi")
        assert excinfo.value.existing_id == cordi_id
        # Nothing changed on either person.
        assert sidecar.get_person(alex_id)["name"] == "Alex"
        assert sidecar.get_person(cordi_id)["name"] == "Cordi"

    def test_rename_unknown_id_is_noop(self, isolated_data_dir):
        """The API layer 404s unknown persons before renaming; the storage
        layer just updates zero rows rather than raising."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.rename_person(9999, "Nobody")  # must not raise
        assert sidecar.list_persons() == []


class TestSetPersonFolder:
    def test_set_folder_scopes_person(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Alex")
        sidecar.set_person_folder(person_id, "shoot-a")
        assert sidecar.get_person(person_id)["folder"] == "shoot-a"

    def test_set_folder_none_promotes_to_global(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Alex", folder="shoot-a")
        sidecar.set_person_folder(person_id, None)
        assert sidecar.get_person(person_id)["folder"] is None


class TestMergePersons:
    def _two_persons(self, sidecar):
        target_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(target_id, b"target-ref-1")
        sidecar.set_person_reference(target_id, embedding=b"target-mean", crop=b"target-crop")
        source_id = sidecar.create_person("Cordi Duplicate")
        sidecar.add_person_photo(source_id, b"source-ref-1")
        sidecar.add_person_photo(source_id, b"source-ref-2")
        sidecar.set_person_reference(source_id, embedding=b"source-mean", crop=b"source-crop")
        return target_id, source_id

    def test_photo_references_move_to_target(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id, source_id = self._two_persons(sidecar)
        sidecar.merge_persons(source_id, into_id=target_id)
        embeddings = sidecar.person_photo_embeddings(target_id)
        assert set(embeddings) == {b"target-ref-1", b"source-ref-1", b"source-ref-2"}

    def test_source_is_deleted(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id, source_id = self._two_persons(sidecar)
        sidecar.merge_persons(source_id, into_id=target_id)
        assert sidecar.get_person(source_id) is None
        assert sidecar.person_photo_embeddings(source_id) == []

    def test_target_keeps_name_and_crop(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id, source_id = self._two_persons(sidecar)
        sidecar.merge_persons(source_id, into_id=target_id)
        person = sidecar.get_person(target_id)
        assert person["name"] == "Cordillia Tan"
        assert person["crop"] == b"target-crop"

    def test_cropless_target_backfills_from_source(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id = sidecar.create_person("Cordillia Tan")
        source_id = sidecar.create_person("Cordi Duplicate")
        sidecar.set_person_reference(source_id, embedding=b"source-mean", crop=b"source-crop")
        sidecar.merge_persons(source_id, into_id=target_id)
        assert sidecar.get_person(target_id)["crop"] == b"source-crop"

    def test_merge_never_touches_faces_table(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_face(
            "/videos/a.mp4", t=0.0, x=0.1, y=0.1, w=0.2, h=0.2,
            det_score=0.9, embedding=b"\x01",
        )
        target_id, source_id = self._two_persons(sidecar)
        sidecar.merge_persons(source_id, into_id=target_id)
        faces = sidecar.all_faces()
        assert len(faces) == 1
        assert faces[0]["embedding"] == b"\x01"

    def test_self_merge_raises(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        with pytest.raises(ValueError):
            sidecar.merge_persons(person_id, into_id=person_id)

    def test_unknown_source_raises(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id = sidecar.create_person("Cordillia Tan")
        with pytest.raises(ValueError):
            sidecar.merge_persons(9999, into_id=target_id)

    def test_unknown_target_raises(self, isolated_data_dir):
        """Moving photo rows onto a nonexistent person would strand them on
        a dangling person_id; the storage layer must refuse."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        source_id = sidecar.create_person("Cordi Duplicate")
        with pytest.raises(ValueError):
            sidecar.merge_persons(source_id, into_id=9999)
        assert sidecar.get_person(source_id) is not None  # nothing deleted


class TestListPersonsFolderScope:
    def test_no_folder_lists_only_global_persons(self, isolated_data_dir):
        """A folder-scoped person is visible when their folder is active,
        and not elsewhere; no active folder means global persons only."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Global Greta")
        sidecar.create_person("Scoped Sam", folder="shoot-a")
        names = [p["name"] for p in sidecar.list_persons()]
        assert names == ["Global Greta"]

    def test_folder_lists_global_plus_matching_scoped(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Global Greta")
        sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.create_person("Other Olly", folder="shoot-b")
        names = {p["name"] for p in sidecar.list_persons(folder="shoot-a")}
        assert names == {"Global Greta", "Scoped Sam"}

    def test_nested_folder_person_visible_under_parent_scope(self, isolated_data_dir):
        """Same in-scope rule as clips: filtering to shoot-a shows clips in
        shoot-a/day1, so a person scoped to shoot-a/day1 is visible too."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Nested Nia", folder="shoot-a/day1")
        names = {p["name"] for p in sidecar.list_persons(folder="shoot-a")}
        assert names == {"Nested Nia"}

    def test_parent_folder_person_not_visible_under_child_scope(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Parent Pat", folder="shoot-a")
        assert sidecar.list_persons(folder="shoot-a/day1") == []

    def test_sibling_prefix_folder_not_matched(self, isolated_data_dir):
        """shoot-a must not match a person scoped to sibling shoot-ab."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Sibling Sue", folder="shoot-ab")
        assert sidecar.list_persons(folder="shoot-a") == []

    def test_listing_rows_include_folder(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Scoped Sam", folder="shoot-a")
        rows = sidecar.list_persons(folder="shoot-a")
        assert rows[0]["folder"] == "shoot-a"
        assert "embedding" not in rows[0]
        assert "crop" not in rows[0]


def _add_face_at(sidecar, file: str, t: float, emb: bytes = b"\x01") -> None:
    _register(sidecar, file)
    sidecar.add_face(file, t=t, x=0.1, y=0.1, w=0.2, h=0.2, det_score=0.9, embedding=emb)


class TestFacesForFiles:
    def test_returns_only_requested_files_detections(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0, b"\x01")
        _add_face_at(sidecar, "/videos/a.mp4", 2.0, b"\x02")
        _add_face_at(sidecar, "/videos/b.mp4", 0.0, b"\x03")
        faces = sidecar.faces_for_files(["/videos/a.mp4"])
        assert len(faces) == 2
        assert {f["file"] for f in faces} == {"/videos/a.mp4"}

    def test_ids_are_stable_across_reads(self, isolated_data_dir):
        """Detection ids are the durable handle everything else references
        (enrollment posts them, crops are fetched by them), so repeat reads
        must return the same ids for the same rows."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0)
        _add_face_at(sidecar, "/videos/a.mp4", 2.0)
        first = [f["id"] for f in sidecar.faces_for_files(["/videos/a.mp4"])]
        second = [f["id"] for f in sidecar.faces_for_files(["/videos/a.mp4"])]
        assert first == second
        assert first == sorted(first)

    def test_rows_carry_all_detection_fields(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _register(sidecar, "/videos/a.mp4")
        sidecar.add_face(
            "/videos/a.mp4", t=4.0, x=0.25, y=0.1, w=0.2, h=0.3,
            det_score=0.87, embedding=b"emb-bytes",
        )
        face = sidecar.faces_for_files(["/videos/a.mp4"])[0]
        assert face["file"] == "/videos/a.mp4"
        assert face["t"] == 4.0
        assert (face["x"], face["y"], face["w"], face["h"]) == (0.25, 0.1, 0.2, 0.3)
        assert face["det_score"] == 0.87
        assert face["embedding"] == b"emb-bytes"

    def test_empty_file_list_returns_empty(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0)
        assert sidecar.faces_for_files([]) == []

    def test_many_files_beyond_one_in_clause_chunk(self, isolated_data_dir):
        """More paths than one SQL IN chunk holds must still return every
        matching row exactly once (the helper chunks its queries)."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        paths = [f"/videos/clip{i:04d}.mp4" for i in range(1200)]
        for path in paths[:3]:
            _add_face_at(sidecar, path, 0.0)  # registers the path too
        faces = sidecar.faces_for_files(paths)
        assert len(faces) == 3
        assert [f["id"] for f in faces] == sorted(f["id"] for f in faces)


class TestFacesByIds:
    def test_returns_rows_for_known_ids_in_id_order(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0, b"\x01")
        _add_face_at(sidecar, "/videos/a.mp4", 2.0, b"\x02")
        _add_face_at(sidecar, "/videos/b.mp4", 0.0, b"\x03")
        all_ids = [f["id"] for f in sidecar.all_faces()]
        picked = [all_ids[2], all_ids[0]]
        rows = sidecar.faces_by_ids(picked)
        assert [r["id"] for r in rows] == sorted(picked)
        assert rows[0]["embedding"] == b"\x01"

    def test_unknown_ids_are_simply_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0)
        known = sidecar.all_faces()[0]["id"]
        rows = sidecar.faces_by_ids([known, 9999])
        assert [r["id"] for r in rows] == [known]

    def test_empty_ids_returns_empty(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.faces_by_ids([]) == []


class TestFilesInFolder:
    def test_exact_and_nested_folders_in_scope(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/shoot-a/day1/a2.mp4", folder="shoot-a/day1")
        sidecar.upsert_file("/videos/shoot-b/b1.mp4", folder="shoot-b")
        files = sidecar.files_in_folder("shoot-a")
        assert set(files) == {"/videos/shoot-a/a1.mp4", "/videos/shoot-a/day1/a2.mp4"}

    def test_sibling_prefix_folder_excluded(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/shoot-ab/x.mp4", folder="shoot-ab")
        assert sidecar.files_in_folder("shoot-a") == []

    def test_none_folder_returns_all_files(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        sidecar.upsert_file("/videos/unfoldered.mp4", folder=None)
        files = sidecar.files_in_folder(None)
        assert set(files) == {"/videos/shoot-a/a1.mp4", "/videos/unfoldered.mp4"}

    def test_unknown_folder_returns_empty(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/shoot-a/a1.mp4", folder="shoot-a")
        assert sidecar.files_in_folder("never-shot") == []


class TestMergePersonsContractDetails:
    """Contract details surfaced by the M1 review: the target's own scope
    survives a merge, the stale mean embedding is deliberately left for the
    caller to recompute (opaque BLOBs at this layer), and duplicate ids
    never double-read across chunk boundaries."""

    def test_merge_keeps_target_scope_and_leaves_mean_for_caller(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        target_id = sidecar.create_person("Cordillia Tan", folder="shoot-a")
        sidecar.set_person_reference(target_id, embedding=b"target-mean", crop=b"crop")
        source_id = sidecar.create_person("Cordi Duplicate")
        sidecar.add_person_photo(source_id, b"source-ref")
        sidecar.merge_persons(source_id, into_id=target_id)
        person = sidecar.get_person(target_id)
        assert person["folder"] == "shoot-a"
        assert person["embedding"] == b"target-mean"  # recompute is the caller's job

    def test_faces_by_ids_deduplicates_across_chunk_boundaries(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        _add_face_at(sidecar, "/videos/a.mp4", 0.0)
        face_id = sidecar.all_faces()[0]["id"]
        # The duplicate id sits more than one chunk after its first
        # occurrence, so without de-dup it would be read once per chunk.
        ids = [face_id] + [9000 + i for i in range(sidecar._IN_CLAUSE_CHUNK)] + [face_id]
        rows = sidecar.faces_by_ids(ids)
        assert [r["id"] for r in rows] == [face_id]


class TestGetPersonByName:
    """The scope-blind existence probe enrollment endpoints need: names are
    globally UNIQUE, so probing by name must see folder-scoped persons that
    a scope-filtered listing hides (else same-name enrollment would
    misclassify an existing scoped person as brand new)."""

    def test_finds_person_regardless_of_scope(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.set_person_reference(person_id, embedding=b"mean", crop=b"crop")
        found = sidecar.get_person_by_name("Scoped Sam")
        assert found is not None
        assert found["id"] == person_id
        assert found["folder"] == "shoot-a"
        assert found["crop"] == b"crop"

    def test_unknown_name_returns_none(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.get_person_by_name("Nobody") is None


class TestAllPersonReferences:
    """Cluster labeling matches against every enrolled person regardless of
    scope (matching is scope-blind, design D6), one row per reference
    embedding, falling back to the stored mean for a person with no photo
    rows, exactly like person search does."""

    def test_one_row_per_photo_reference(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Cordillia Tan")
        sidecar.add_person_photo(person_id, b"ref-1")
        sidecar.add_person_photo(person_id, b"ref-2")
        rows = sidecar.all_person_references()
        assert len(rows) == 2
        assert {r["embedding"] for r in rows} == {b"ref-1", b"ref-2"}
        assert all(r["person_id"] == person_id for r in rows)
        assert all(r["name"] == "Cordillia Tan" for r in rows)

    def test_includes_scoped_persons(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Scoped Sam", folder="shoot-a")
        sidecar.add_person_photo(person_id, b"ref-1")
        assert len(sidecar.all_person_references()) == 1

    def test_photoless_person_falls_back_to_stored_mean(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        person_id = sidecar.create_person("Mean Only")
        sidecar.set_person_reference(person_id, embedding=b"stored-mean")
        rows = sidecar.all_person_references()
        assert len(rows) == 1
        assert rows[0]["embedding"] == b"stored-mean"

    def test_person_with_neither_is_omitted(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.create_person("Empty Shell")
        assert sidecar.all_person_references() == []


# ---------------------------------------------------------------------------
# Content fingerprints and move-aware rename (heal flow)
# ---------------------------------------------------------------------------
#
# files.fingerprint is a nullable content-hash column (webui.fingerprint) added
# by the same PRAGMA-checked additive migration as the per-pass flags, plus a
# supporting index. rename_file re-keys a moved clip across every path-keyed
# table in one transaction, the storage half of detecting a rename rather than
# re-indexing footage that only moved on disk.


class TestFingerprintMigration:
    def test_init_db_adds_fingerprint_column_and_index(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        try:
            columns = {row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()}
            unique_columns = set()
            for idx in con.execute("PRAGMA index_list(assets)").fetchall():
                if idx["unique"]:
                    for col in con.execute(f"PRAGMA index_info({idx['name']})").fetchall():
                        unique_columns.add(col["name"])
        finally:
            con.close()
        assert "fingerprint" in columns
        # One asset per set of bytes: the fingerprint is UNIQUE, which is
        # what lets ensure_asset find-or-create with ON CONFLICT DO NOTHING.
        assert "fingerprint" in unique_columns

    def test_new_rows_default_fingerprint_to_null(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        assert sidecar.get_fingerprint("/videos/a.mp4") is None

    def test_migration_adds_fingerprint_to_older_db_without_losing_rows(self, isolated_data_dir):
        """Simulate a database from before fingerprints: a files table that
        already has the per-pass flags but no fingerprint column, holding a
        fully indexed row. init_db() must add only the missing column, leave
        the row intact, and default its fingerprint to NULL so the metadata
        pass backfills it on a later run rather than treating it as done."""
        sidecar, data_dir = isolated_data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        con = sidecar.connect()
        con.execute(
            """
            CREATE TABLE files (
                path TEXT PRIMARY KEY,
                folder TEXT,
                duration REAL,
                captured_at TEXT,
                captured_approx INTEGER,
                width INTEGER,
                height INTEGER,
                phash TEXT,
                indexed_at TEXT,
                ocr_done INTEGER DEFAULT 0,
                speech_done INTEGER DEFAULT 0,
                faces_done INTEGER DEFAULT 0
            )
            """
        )
        con.execute(
            "INSERT INTO files(path, duration, phash, indexed_at) VALUES (?, ?, ?, ?)",
            ("/videos/old.mp4", 7.5, "abc123", "2026-01-01T00:00:00"),
        )
        con.commit()
        con.close()

        sidecar.init_db()

        row = sidecar.get_file("/videos/old.mp4")
        assert row is not None
        assert row["duration"] == 7.5
        assert row["phash"] == "abc123"
        assert row["indexed_at"] == "2026-01-01T00:00:00"
        assert row["fingerprint"] is None
        assert sidecar.get_fingerprint("/videos/old.mp4") is None

    def test_migration_is_idempotent_for_fingerprint(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.init_db()
        con = sidecar.connect()
        columns = [row["name"] for row in con.execute("PRAGMA table_info(assets)").fetchall()]
        con.close()
        assert columns.count("fingerprint") == 1


class TestFingerprintAccessors:
    def test_set_and_get_fingerprint_roundtrip(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.set_fingerprint("/videos/a.mp4", "v1:1024:0011223344556677")
        assert sidecar.get_fingerprint("/videos/a.mp4") == "v1:1024:0011223344556677"

    def test_get_fingerprint_none_when_row_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.get_fingerprint("/videos/missing.mp4") is None

    def test_get_fingerprint_none_when_not_yet_set(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        assert sidecar.get_fingerprint("/videos/a.mp4") is None

    def test_set_fingerprint_on_unknown_path_is_noop(self, isolated_data_dir):
        """An UPDATE with no matching row must not create one (same contract as
        _mark_pass_done): there is nothing to fingerprint, so nothing happens."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.set_fingerprint("/videos/never.mp4", "v1:1:0000000000000000")
        assert sidecar.has_file("/videos/never.mp4") is False
        assert sidecar.get_fingerprint("/videos/never.mp4") is None

    def test_set_fingerprint_overwrites_previous_value(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.set_fingerprint("/videos/a.mp4", "v1:1:aaaaaaaaaaaaaaaa")
        sidecar.set_fingerprint("/videos/a.mp4", "v1:2:bbbbbbbbbbbbbbbb")
        assert sidecar.get_fingerprint("/videos/a.mp4") == "v1:2:bbbbbbbbbbbbbbbb"

    def test_upsert_file_does_not_clear_existing_fingerprint(self, isolated_data_dir):
        """upsert_file never touches the fingerprint column, so a later
        metadata upsert (were one to happen) cannot wipe a fingerprint already
        recorded for that row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.set_fingerprint("/videos/a.mp4", "v1:5:cccccccccccccccc")
        sidecar.upsert_file("/videos/a.mp4", duration=9.0)
        assert sidecar.get_fingerprint("/videos/a.mp4") == "v1:5:cccccccccccccccc"

    def test_files_missing_fingerprint_lists_only_null_rows_sorted(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/has.mp4")
        sidecar.set_fingerprint("/videos/has.mp4", "v1:1:0000000000000000")
        sidecar.upsert_file("/videos/missing_b.mp4")
        sidecar.upsert_file("/videos/missing_a.mp4")
        assert sidecar.files_missing_fingerprint() == [
            "/videos/missing_a.mp4",
            "/videos/missing_b.mp4",
        ]

    def test_files_missing_fingerprint_empty_when_all_set(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.set_fingerprint("/videos/a.mp4", "v1:1:0000000000000000")
        assert sidecar.files_missing_fingerprint() == []

    def test_fingerprint_map_groups_paths_by_fingerprint(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        # Two paths carry one fingerprint (a duplicate/copy); a third is unique.
        sidecar.upsert_file("/videos/a.mp4")
        sidecar.set_fingerprint("/videos/a.mp4", "v1:10:1111111111111111")
        sidecar.upsert_file("/videos/copy_of_a.mp4")
        sidecar.set_fingerprint("/videos/copy_of_a.mp4", "v1:10:1111111111111111")
        sidecar.upsert_file("/videos/b.mp4")
        sidecar.set_fingerprint("/videos/b.mp4", "v1:20:2222222222222222")
        assert sidecar.fingerprint_map() == {
            "v1:10:1111111111111111": ["/videos/a.mp4", "/videos/copy_of_a.mp4"],
            "v1:20:2222222222222222": ["/videos/b.mp4"],
        }

    def test_fingerprint_map_excludes_null_fingerprints(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/fp.mp4")
        sidecar.set_fingerprint("/videos/fp.mp4", "v1:5:abcdefabcdefabcd")
        sidecar.upsert_file("/videos/nofp.mp4")  # left NULL
        assert sidecar.fingerprint_map() == {"v1:5:abcdefabcdefabcd": ["/videos/fp.mp4"]}

    def test_fingerprint_map_empty_on_fresh_db(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.fingerprint_map() == {}


class TestRenameFile:
    """rename_file moves a clip's location row from the old path to the new
    one; segments, favorites, collection_members and faces are keyed by asset
    and follow without being touched, so every reader shows the new path.
    It returns False for an unknown source and refuses (ValueError) to fold a
    move onto a path that is already a location of a different asset."""

    def _populate_all_tables(self, sidecar, path):
        """Give *path* a row in every path-keyed table, returning the id of the
        collection its membership was added under."""
        sidecar.upsert_file(
            path,
            folder="shoot-a",
            duration=12.5,
            phash="phash-xyz",
            width=1920,
            height=1080,
        )
        sidecar.set_fingerprint(path, "v1:12345:0123456789abcdef")
        sidecar.mark_ocr_done(path)
        sidecar.mark_faces_done(path)
        sidecar.add_segment(path, start=1.0, end=2.0, source="ocr", text="Grand Opening")
        sidecar.add_segment(path, start=3.0, end=4.0, source="speech", text="hello there friend")
        sidecar.add_favorite(path)
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, path, timecode=1.5)
        sidecar.add_face(
            path, t=2.0, x=0.1, y=0.1, w=0.2, h=0.3, det_score=0.9, embedding=b"emb-bytes"
        )
        return collection_id

    def test_rename_returns_true_and_moves_files_row(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)

        assert sidecar.rename_file(old, new) is True

        assert sidecar.has_file(old) is False
        assert sidecar.has_file(new) is True

    def test_rename_preserves_every_other_files_column(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)

        sidecar.rename_file(old, new)

        row = sidecar.get_file(new)
        assert row["folder"] == "shoot-a"
        assert row["duration"] == 12.5
        assert row["phash"] == "phash-xyz"
        assert row["width"] == 1920
        assert row["height"] == 1080
        assert row["ocr_done"] == 1
        assert row["faces_done"] == 1
        # The fingerprint is unchanged by a move: same bytes, new path.
        assert row["fingerprint"] == "v1:12345:0123456789abcdef"

    def test_rename_moves_segments_and_search_still_hits_under_new_path(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)

        sidecar.rename_file(old, new)

        ocr_hits = sidecar.search_segments("opening", source="ocr")
        assert len(ocr_hits) == 1
        assert ocr_hits[0]["file"] == new
        assert ocr_hits[0]["start"] == 1.0
        assert ocr_hits[0]["end"] == 2.0
        assert ocr_hits[0]["text"] == "Grand Opening"
        speech_hits = sidecar.search_segments("friend", source="speech")
        assert [h["file"] for h in speech_hits] == [new]
        # Nothing found still points at the old path.
        assert all(h["file"] == new for h in sidecar.search_segments("opening"))

    def test_rename_moves_favorite(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)

        sidecar.rename_file(old, new)

        assert sidecar.is_favorite(new) is True
        assert sidecar.is_favorite(old) is False

    def test_rename_moves_collection_membership_with_timecode(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        collection_id = self._populate_all_tables(sidecar, old)

        sidecar.rename_file(old, new)

        members = sidecar.get_collection_members(collection_id)
        assert [m["file"] for m in members] == [new]
        assert members[0]["timecode"] == 1.5

    def test_rename_moves_face_detections_with_embedding(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)

        sidecar.rename_file(old, new)

        assert sidecar.faces_for_files([old]) == []
        moved = sidecar.faces_for_files([new])
        assert len(moved) == 1
        assert moved[0]["file"] == new
        assert moved[0]["embedding"] == b"emb-bytes"
        assert moved[0]["t"] == 2.0

    def test_rename_leaves_no_table_referencing_the_old_path(self, isolated_data_dir):
        """The atomic guarantee, checked directly: after a successful rename
        the only path-keyed table (locations) has no row under the old path,
        and every derived table still hangs off the SAME asset id: a rename
        no longer re-keys segments/faces/favorites/members at all, because
        they are keyed by asset, not path."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/videos/old_name.mp4", "/videos/new_name.mp4"
        self._populate_all_tables(sidecar, old)
        asset_id = sidecar.asset_for_path(old)

        sidecar.rename_file(old, new)

        assert sidecar.asset_for_path(old) is None
        assert sidecar.asset_for_path(new) == asset_id
        con = sidecar.connect()
        try:
            keyed_to_asset = {
                table: con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE asset_id = ?", (asset_id,)
                ).fetchone()[0]
                for table in ("locations", "segments", "favorites", "collection_members", "faces")
            }
        finally:
            con.close()
        assert keyed_to_asset == {
            "locations": 1,
            "segments": 2,
            "favorites": 1,
            "collection_members": 1,
            "faces": 1,
        }

    def test_rename_returns_false_when_source_absent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.rename_file("/videos/never.mp4", "/videos/wherever.mp4") is False
        # No stray row conjured at the target either.
        assert sidecar.has_file("/videos/wherever.mp4") is False

    def test_rename_onto_occupied_target_raises_and_changes_nothing(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, occupied = "/videos/old_name.mp4", "/videos/occupied.mp4"
        self._populate_all_tables(sidecar, old)
        sidecar.upsert_file(occupied, duration=99.0)

        with pytest.raises(ValueError):
            sidecar.rename_file(old, occupied)

        # The rejected rename left both clips exactly as they were.
        assert sidecar.has_file(old) is True
        assert sidecar.get_file(occupied)["duration"] == 99.0
        assert sidecar.is_favorite(old) is True
        assert [h["file"] for h in sidecar.search_segments("opening")] == [old]


# ---------------------------------------------------------------------------
# Skipped files and force-index (length-limit handling)
# ---------------------------------------------------------------------------


class TestRecordAndListSkipped:
    def test_record_then_is_skipped_true(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.record_skipped("/videos/huge.mp4", "shoot-a", 999.0)
        assert sidecar.is_skipped("/videos/huge.mp4") is True

    def test_list_skipped_returns_folder_and_float_duration(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.record_skipped("/videos/huge.mp4", "shoot-a", 999.0)
        rows = sidecar.list_skipped()
        assert len(rows) == 1
        assert rows[0]["path"] == "/videos/huge.mp4"
        assert rows[0]["folder"] == "shoot-a"
        assert rows[0]["duration"] == 999.0
        assert isinstance(rows[0]["duration"], float)

    def test_unrecord_skipped_clears_is_skipped_and_list(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.record_skipped("/videos/huge.mp4", "shoot-a", 999.0)
        sidecar.unrecord_skipped("/videos/huge.mp4")
        assert sidecar.is_skipped("/videos/huge.mp4") is False
        assert sidecar.list_skipped() == []

    def test_unrecord_skipped_on_absent_path_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.unrecord_skipped("/videos/never-recorded.mp4")  # must not raise

    def test_record_skipped_twice_updates_not_duplicates(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.record_skipped("/videos/huge.mp4", "shoot-a", 999.0)
        sidecar.record_skipped("/videos/huge.mp4", "shoot-b", 1200.0)
        rows = sidecar.list_skipped()
        assert len(rows) == 1
        assert rows[0]["folder"] == "shoot-b"
        assert rows[0]["duration"] == 1200.0

    def test_list_skipped_ordered_by_path(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.record_skipped("/videos/zeta.mp4", "shoot-a", 500.0)
        sidecar.record_skipped("/videos/alpha.mp4", "shoot-a", 600.0)
        sidecar.record_skipped("/videos/mid.mp4", "shoot-a", 700.0)
        paths = [row["path"] for row in sidecar.list_skipped()]
        assert paths == ["/videos/alpha.mp4", "/videos/mid.mp4", "/videos/zeta.mp4"]


class TestForceIndex:
    def test_add_makes_is_force_index_true_and_listed(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_force_index("/videos/huge.mp4")
        assert sidecar.is_force_index("/videos/huge.mp4") is True
        assert sidecar.list_force_index() == ["/videos/huge.mp4"]

    def test_remove_force_index_reverses_add(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_force_index("/videos/huge.mp4")
        sidecar.remove_force_index("/videos/huge.mp4")
        assert sidecar.is_force_index("/videos/huge.mp4") is False
        assert sidecar.list_force_index() == []

    def test_remove_force_index_on_absent_path_does_not_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.remove_force_index("/videos/never-added.mp4")  # must not raise

    def test_list_force_index_ordered_by_path(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_force_index("/videos/zeta.mp4")
        sidecar.add_force_index("/videos/alpha.mp4")
        sidecar.add_force_index("/videos/mid.mp4")
        assert sidecar.list_force_index() == [
            "/videos/alpha.mp4",
            "/videos/mid.mp4",
            "/videos/zeta.mp4",
        ]

    def test_add_force_index_twice_is_idempotent(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_force_index("/videos/huge.mp4")
        sidecar.add_force_index("/videos/huge.mp4")
        assert sidecar.list_force_index() == ["/videos/huge.mp4"]


class TestRemoveFile:
    def test_remove_file_drops_files_row(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.remove_file("/videos/a.mp4")
        assert sidecar.has_file("/videos/a.mp4") is False

    def test_remove_file_drops_related_segment_and_favorite(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.add_segment("/videos/a.mp4", start=0.0, end=1.0, source="ocr", text="hello")
        sidecar.add_favorite("/videos/a.mp4")
        sidecar.remove_file("/videos/a.mp4")
        assert sidecar.has_file("/videos/a.mp4") is False
        assert sidecar.search_segments("hello") == []
        assert sidecar.is_favorite("/videos/a.mp4") is False

    def test_remove_file_does_not_touch_skipped_or_force_index_for_same_path(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.record_skipped("/videos/a.mp4", "shoot-a", 900.0)
        sidecar.add_force_index("/videos/a.mp4")
        sidecar.remove_file("/videos/a.mp4")
        assert sidecar.has_file("/videos/a.mp4") is False
        assert sidecar.is_skipped("/videos/a.mp4") is True
        assert sidecar.is_force_index("/videos/a.mp4") is True

    def test_remove_file_does_not_touch_skipped_or_force_index_for_other_path(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4", duration=5.0)
        sidecar.upsert_file("/videos/b.mp4", duration=5.0)
        sidecar.record_skipped("/videos/b.mp4", "shoot-a", 900.0)
        sidecar.add_force_index("/videos/b.mp4")
        sidecar.remove_file("/videos/a.mp4")
        assert sidecar.has_file("/videos/a.mp4") is False
        assert sidecar.has_file("/videos/b.mp4") is True
        assert sidecar.is_skipped("/videos/b.mp4") is True
        assert sidecar.is_force_index("/videos/b.mp4") is True


class TestFilesOverDuration:
    def test_returns_only_files_strictly_over_the_limit(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/short.mp4", folder="shoot-a", duration=30.0)
        sidecar.upsert_file("/videos/mid.mp4", folder="shoot-a", duration=120.0)
        sidecar.upsert_file("/videos/long.mp4", folder="shoot-b", duration=400.0)
        sidecar.upsert_file("/videos/unprobed.mp4", folder="shoot-a", duration=None)
        rows = sidecar.files_over_duration(180)
        assert len(rows) == 1
        assert rows[0]["path"] == "/videos/long.mp4"
        assert rows[0]["folder"] == "shoot-b"
        assert rows[0]["duration"] == 400.0
        assert isinstance(rows[0]["duration"], float)

    def test_zero_threshold_returns_all_non_null_duration_files(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/short.mp4", folder="shoot-a", duration=30.0)
        sidecar.upsert_file("/videos/mid.mp4", folder="shoot-a", duration=120.0)
        sidecar.upsert_file("/videos/long.mp4", folder="shoot-b", duration=400.0)
        sidecar.upsert_file("/videos/unprobed.mp4", folder="shoot-a", duration=None)
        paths = {row["path"] for row in sidecar.files_over_duration(0)}
        assert paths == {"/videos/short.mp4", "/videos/mid.mp4", "/videos/long.mp4"}

    def test_null_duration_file_never_returned(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/unprobed.mp4", folder="shoot-a", duration=None)
        assert sidecar.files_over_duration(0) == []
        assert sidecar.files_over_duration(-1) == []


class TestRenameFileFolderAware:
    """rename_file re-points one clip across every path-bearing table,
    preserving all derived data -- the sidecar half of rename recovery. This
    is the relink side: the optional new_folder argument relabels the moved
    clip (a move can land it in a different subfolder), and skipped/force-index
    rows follow even when the clip has no files row. The occupied-target guard
    shared with the heal side is covered by TestRenameFile above and by
    test_collision_onto_occupied_target_is_guarded below.

    (Renamed from the origin/main TestRenameFile so it no longer collides with
    the heal-side TestRenameFile that HEAD added; both suites now collect.)"""

    def _seed_clip(self, sidecar, path: str) -> None:
        sidecar.upsert_file(
            path, folder="day 4", duration=12.0, captured_at="2026-07-01T10:00:00",
            width=1920, height=1080, phash="abcd1234abcd1234",
        )
        sidecar.add_segment(path, start=0.0, end=4.0, source="ocr", text="ATTN HSE")
        sidecar.add_face(
            path, t=1.0, x=0.1, y=0.1, w=0.2, h=0.2, det_score=0.9,
            embedding=b"\x00" * 8,
        )
        sidecar.add_favorite(path)
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, path, timecode=2.0)
        sidecar.mark_ocr_done(path)
        sidecar.add_force_index(path)

    def test_every_table_follows_the_rename(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/vids/day 4/C1.MP4", "/vids/day4 final/C1.MP4"
        self._seed_clip(sidecar, old)

        assert sidecar.rename_file(old, new, "day4 final") is True

        assert not sidecar.has_file(old)
        row = sidecar.get_file(new)
        assert row is not None
        assert row["folder"] == "day4 final"
        assert row["duration"] == 12.0
        assert row["phash"] == "abcd1234abcd1234"
        # Per-pass done flags survive, so no pass re-runs on the moved clip.
        assert sidecar.is_ocr_done(new)
        # Segments (FTS5), faces, favorites, collections all follow.
        assert any(s["file"] == new for s in sidecar.search_segments("ATTN"))
        assert [f["file"] for f in sidecar.faces_for_files([new])] == [new]
        assert [f["file"] for f in sidecar.list_favorites()] == [new]
        assert new in sidecar.list_force_index()

    def test_skipped_row_follows_even_without_files_row(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/vids/day 4/LONG.MP4", "/vids/day4 final/LONG.MP4"
        sidecar.record_skipped(old, "day 4", 1800.0)

        sidecar.rename_file(old, new, "day4 final")

        skipped = {s["path"]: s for s in sidecar.list_skipped()}
        assert old not in skipped
        assert skipped[new]["folder"] == "day4 final"

    def test_collision_onto_occupied_target_is_guarded(self, isolated_data_dir):
        """A single-file rename onto a path that already owns a files row is
        refused with ValueError, not silently folded together: the same
        occupied-target guard the vector store's rename_file makes and that
        heal's rollback contract depends on, so the two stores never disagree.

        (origin/main's merge-on-collision behavior was not dropped: it lives on
        the folder-level path, rename_under_root, exercised by
        TestRenameCollisionMerging below. A single-file rename guards instead.)
        """
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/vids/a.mp4", "/vids/b.mp4"
        sidecar.upsert_file(old, folder=".", duration=1.0)
        sidecar.upsert_file(new, folder=".", duration=2.0)

        with pytest.raises(ValueError):
            sidecar.rename_file(old, new)

        # The rejected rename left both clips exactly as they were.
        assert sidecar.has_file(old) is True
        assert sidecar.get_file(new)["duration"] == 2.0


class TestRenameUnderRoot:
    def test_prefix_rewrite_across_tables(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/vol/shootA/day1/C1.MP4", folder="day1", duration=1.0)
        sidecar.upsert_file("/vol/shootA/C2.MP4", folder=".", duration=2.0)
        sidecar.upsert_file("/vol/other/C3.MP4", folder=".", duration=3.0)
        sidecar.add_favorite("/vol/shootA/day1/C1.MP4")
        sidecar.record_skipped("/vol/shootA/day1/LONG.MP4", "day1", 999.0)

        pairs = sidecar.rename_under_root("/vol/shootA", "/vol/shootB")

        assert sorted(pairs) == [
            ("/vol/shootA/C2.MP4", "/vol/shootB/C2.MP4"),
            ("/vol/shootA/day1/C1.MP4", "/vol/shootB/day1/C1.MP4"),
        ]
        assert sidecar.has_file("/vol/shootB/day1/C1.MP4")
        assert not sidecar.has_file("/vol/shootA/day1/C1.MP4")
        # Folder labels are relative to the root, so they must not change.
        assert sidecar.get_file("/vol/shootB/day1/C1.MP4")["folder"] == "day1"
        # A sibling root that merely shares the name prefix is untouched.
        assert sidecar.has_file("/vol/other/C3.MP4")
        assert [f["file"] for f in sidecar.list_favorites()] == ["/vol/shootB/day1/C1.MP4"]
        assert {s["path"] for s in sidecar.list_skipped()} == {"/vol/shootB/day1/LONG.MP4"}

    def test_name_prefix_sibling_root_not_swallowed(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/vol/shootA plus/C9.MP4", folder=".", duration=9.0)

        pairs = sidecar.rename_under_root("/vol/shootA", "/vol/shootB")

        assert pairs == []
        assert sidecar.has_file("/vol/shootA plus/C9.MP4")


class TestRemapPersonFolders:
    def test_exact_labels_follow_a_folder_rename(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        pid = sidecar.create_person("Aiman", folder="day 4")
        other = sidecar.create_person("Ben", folder="day 5")

        changed = sidecar.remap_person_folders({"day 4": "day4 final"})

        assert changed == 1
        assert sidecar.get_person(pid)["folder"] == "day4 final"
        assert sidecar.get_person(other)["folder"] == "day 5"


class TestRenameCollisionMerging:
    def test_colliding_folder_move_never_duplicates_derived_rows(self, isolated_data_dir):
        """A folder move (rename_under_root) whose target path already got
        indexed on its own must not double its OCR text, faces, or collection
        memberships -- the target's rows win, favorites and memberships merge.

        This is where the merge-on-collision behavior lives after the merge:
        the single-file rename_file guards an occupied target with ValueError
        (heal's rollback contract, see TestRenameFileFolderAware), while the
        folder-level rename_under_root -- which legitimately re-homes a whole
        renamed folder the user may have re-added by hand -- folds a colliding
        target in. Same clip, same assertions, exercised through the caller
        that actually merges rather than through the guarded single-file path."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        old, new = "/vol/shootA/C1.MP4", "/vol/shootB/C1.MP4"
        sidecar.upsert_file(old, folder=".", duration=1.0)
        sidecar.add_segment(old, start=0.0, end=2.0, source="ocr", text="OLD PASS")
        sidecar.add_face(
            old, t=1.0, x=0.1, y=0.1, w=0.2, h=0.2, det_score=0.9,
            embedding=b"\x00" * 8,
        )
        sidecar.add_favorite(old)
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, old, timecode=1.0)
        # The target got indexed independently, with its own derived rows.
        sidecar.upsert_file(new, folder=".", duration=1.0)
        sidecar.add_segment(new, start=0.0, end=2.0, source="ocr", text="NEW PASS")
        sidecar.add_face(
            new, t=1.0, x=0.3, y=0.3, w=0.2, h=0.2, det_score=0.8,
            embedding=b"\x01" * 8,
        )
        sidecar.add_to_collection(cid, new, timecode=2.0)

        sidecar.rename_under_root("/vol/shootA", "/vol/shootB")

        assert not sidecar.has_file(old)
        # Exactly the target's own rows survive -- no doubling.
        segs = [s for s in sidecar.search_segments("PASS") if s["file"] == new]
        assert [s["text"] for s in segs] == ["NEW PASS"]
        assert len(sidecar.faces_for_files([new])) == 1
        members = sidecar.get_collection_members(cid)
        assert [m["file"] for m in members] == [new]
        # The old clip's favorite merged in rather than vanishing.
        assert [f["file"] for f in sidecar.list_favorites()] == [new]

    def test_shift_rename_of_person_scopes_never_cascades(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        p1 = sidecar.create_person("A", folder="day1")
        p2 = sidecar.create_person("B", folder="day2")

        changed = sidecar.remap_person_folders({"day1": "day2", "day2": "day3"})

        assert changed == 2
        assert sidecar.get_person(p1)["folder"] == "day2"
        assert sidecar.get_person(p2)["folder"] == "day3"


# ---------------------------------------------------------------------------
# Assets and locations (identity model)
# ---------------------------------------------------------------------------
#
# A clip's identity is its bytes (assets, keyed by uuid + fingerprint), a path
# is only a location. These suites cover the migration from the path-keyed
# schema, the registration rules ensure_asset applies, the identity API the
# reconcile pass builds on, and the D-rules that changed a compatibility
# function's semantics. Fingerprint tests use real files under tmp_path, at
# least MIN_FINGERPRINT_SIZE bytes of distinct content each.

import os
import random
import shutil
import sqlite3
import threading


def _write_clip(directory, name: str, seed: int, size: int = 70000) -> str:
    """Write *size* deterministic pseudo-random bytes (distinct per *seed*)
    and return the resolved path string, the form the indexer stores."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    target.write_bytes(random.Random(seed).randbytes(size))
    return str(target.resolve())


# The pre-assets schema, copied verbatim from the last path-keyed sidecar
# (git show HEAD:webui/sidecar.py), so the migration is exercised against the
# exact tables a real user's database holds.
_LEGACY_SCHEMA = [
    """
    CREATE TABLE files (
        path TEXT PRIMARY KEY,
        folder TEXT,
        duration REAL,
        captured_at TEXT,
        captured_approx INTEGER,
        width INTEGER,
        height INTEGER,
        phash TEXT,
        indexed_at TEXT,
        fingerprint TEXT,
        ocr_done INTEGER DEFAULT 0,
        speech_done INTEGER DEFAULT 0,
        faces_done INTEGER DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_files_fingerprint ON files(fingerprint)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS segments USING fts5(
        file, start, "end", source, text
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS collections (
        id INTEGER PRIMARY KEY,
        name TEXT UNIQUE,
        created_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS collection_members (
        collection_id INTEGER,
        file TEXT,
        timecode REAL,
        added_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS favorites (
        file TEXT PRIMARY KEY,
        added_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY,
        file TEXT,
        t REAL,
        x REAL,
        y REAL,
        w REAL,
        h REAL,
        det_score REAL,
        embedding BLOB
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_faces_file ON faces(file)",
    """
    CREATE TABLE IF NOT EXISTS persons (
        id INTEGER PRIMARY KEY,
        name TEXT UNIQUE,
        created_at TEXT,
        embedding BLOB,
        crop BLOB,
        folder TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS skipped_files (
        path TEXT PRIMARY KEY,
        folder TEXT,
        duration REAL,
        updated_at TEXT
    )
    """,
]

_F1 = "v1:1000:1111111111111111"
_F2 = "v1:2000:2222222222222222"


def _build_legacy_db(sidecar, data_dir) -> None:
    """Create a path-keyed database the way the old sidecar left it, with a
    duplicate-fingerprint pair (a + a_copy), a NULL-fingerprint row (b), a
    fingerprint pair whose durations disagree (c + c_other, D4), and
    favorites/members for paths that have no files row (orphans, D5)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(data_dir / "broll.sqlite3"))
    for statement in _LEGACY_SCHEMA:
        con.execute(statement)
    con.executemany(
        "INSERT INTO files(path, folder, duration, width, phash, indexed_at, fingerprint, "
        "ocr_done, speech_done, faces_done) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("/v/a.mp4", "shoot", 10.0, 1920, "ph-a", "2026-01-01", _F1, 1, 0, 0),
            ("/v/a_copy.mp4", "backup", 10.02, 1280, "ph-copy", "2026-01-02", _F1, 0, 1, 1),
            ("/v/b.mp4", "shoot", 5.0, None, None, None, None, 0, 0, 0),
            ("/v/c.mp4", "shoot", 20.0, None, None, None, _F2, 1, 1, 1),
            ("/v/c_other.mp4", "shoot", 30.0, None, None, None, _F2, 0, 0, 0),
        ],
    )
    con.executemany(
        'INSERT INTO segments(file, start, "end", source, text) VALUES (?, ?, ?, ?, ?)',
        [
            ("/v/a.mp4", 0.0, 1.0, "ocr", "A OCR"),
            ("/v/a_copy.mp4", 0.0, 1.0, "ocr", "COPY OCR"),
            ("/v/a_copy.mp4", 2.0, 3.0, "speech", "COPY SPEECH"),
            ("/v/b.mp4", 0.0, 1.0, "ocr", "B OCR"),
            ("/v/ghost.mp4", 0.0, 1.0, "ocr", "GHOST OCR"),
        ],
    )
    con.executemany(
        "INSERT INTO faces(file, t, x, y, w, h, det_score, embedding) "
        "VALUES (?, ?, 0.1, 0.1, 0.2, 0.2, 0.9, ?)",
        [("/v/a.mp4", 1.0, b"\x01"), ("/v/a_copy.mp4", 1.0, b"\x02")],
    )
    con.executemany(
        "INSERT INTO favorites(file, added_at) VALUES (?, ?)",
        [
            ("/v/a.mp4", "2026-02-02T00:00:00+00:00"),
            ("/v/a_copy.mp4", "2026-02-01T00:00:00+00:00"),
            ("/v/orphan.mp4", "2026-02-03T00:00:00+00:00"),
        ],
    )
    con.execute("INSERT INTO collections(id, name, created_at) VALUES (1, 'picks', 'now')")
    con.executemany(
        "INSERT INTO collection_members(collection_id, file, timecode, added_at) "
        "VALUES (?, ?, ?, ?)",
        [
            (1, "/v/a.mp4", 1.0, "2026-03-01"),
            (1, "/v/a_copy.mp4", 2.0, "2026-03-02"),
            (1, "/v/orphan2.mp4", 3.0, "2026-03-03"),
        ],
    )
    con.execute(
        "INSERT INTO persons(name, created_at, folder) VALUES ('Keep Me', 'now', NULL)"
    )
    con.execute(
        "INSERT INTO skipped_files(path, folder, duration, updated_at) "
        "VALUES ('/v/long.mp4', 'shoot', 999.0, 'now')"
    )
    con.commit()
    con.close()


def _table_names(sidecar) -> set:
    con = sidecar.connect()
    try:
        return {
            r["name"]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
    finally:
        con.close()


class TestLegacyMigration:
    """_migrate_to_assets converts the path-keyed schema into assets and
    locations in one transaction, keyed on the schema_meta row (D1), with
    duplicate fingerprints collapsed (D4) and orphan selections kept (D5)."""

    def test_every_legacy_table_renamed_and_new_tables_created(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        names = _table_names(sidecar)
        assert {
            "assets", "locations", "schema_meta", "segments", "faces",
            "favorites", "collection_members",
        } <= names
        assert {
            "legacy_files", "legacy_segments", "legacy_faces",
            "legacy_favorites", "legacy_collection_members",
        } <= names
        assert "files" not in names
        con = sidecar.connect()
        try:
            version = con.execute(
                "SELECT value FROM schema_meta WHERE key = 'assets_version'"
            ).fetchone()["value"]
            # Legacy rows are kept, not dropped (a later release drops them).
            legacy_n = con.execute("SELECT COUNT(*) FROM legacy_files").fetchone()[0]
        finally:
            con.close()
        assert version == sidecar.SCHEMA_VERSION
        assert legacy_n == 5

    def test_duplicate_fingerprint_rows_collapse_into_one_asset_with_two_locations(
        self, isolated_data_dir
    ):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        a = sidecar.asset_for_path("/v/a.mp4")
        assert a is not None
        assert sidecar.asset_for_path("/v/a_copy.mp4") == a
        asset = sidecar.get_asset(a)
        assert asset["fingerprint"] == _F1
        assert [loc["path"] for loc in asset["locations"]] == ["/v/a.mp4", "/v/a_copy.mp4"]
        # Each location keeps its own folder label.
        assert [loc["folder"] for loc in asset["locations"]] == ["shoot", "backup"]
        # Metadata comes from the first path by sort order.
        assert asset["duration"] == 10.0
        assert asset["width"] == 1920
        assert asset["phash"] == "ph-a"
        # Nothing was on disk at migration time: stat columns NULL, and
        # missing_since stays NULL (an absent file may be an offline drive).
        assert asset["locations"][0]["size"] is None
        assert all(loc["missing_since"] is None for loc in asset["locations"])

    def test_per_pass_flags_are_ored_across_the_group(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        asset = sidecar.get_asset(sidecar.asset_for_path("/v/a.mp4"))
        assert (asset["ocr_done"], asset["speech_done"], asset["faces_done"]) == (1, 1, 1)
        assert sidecar.is_ocr_done("/v/a_copy.mp4") is True

    def test_segments_come_from_the_row_whose_pass_finished_per_source(
        self, isolated_data_dir
    ):
        """D4: OCR from a (ocr_done=1 there), speech from a_copy (speech_done=1
        there); a_copy's OCR text is dropped so nothing is doubled."""
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        a = sidecar.asset_for_path("/v/a.mp4")
        ocr = [s for s in sidecar.search_segments("OCR", source="ocr") if s["asset_id"] == a]
        assert [s["text"] for s in ocr] == ["A OCR"]
        speech = sidecar.search_segments("SPEECH", source="speech")
        assert [(s["asset_id"], s["text"]) for s in speech] == [(a, "COPY SPEECH")]

    def test_faces_come_from_the_row_whose_faces_pass_finished(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        faces = sidecar.faces_for_files(["/v/a.mp4"])
        assert [f["embedding"] for f in faces] == [b"\x02"]
        assert faces[0]["asset_id"] == sidecar.asset_for_path("/v/a.mp4")

    def test_favorites_and_members_are_unioned_and_deduped(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        a = sidecar.asset_for_path("/v/a.mp4")
        favorites = {f["asset_id"]: f for f in sidecar.list_favorites()}
        assert len(favorites) == 2  # the pair collapsed, plus the orphan
        assert favorites[a]["added_at"] == "2026-02-01T00:00:00+00:00"  # earliest kept
        members = sidecar.get_collection_members(1)
        assert len(members) == 2
        assert [m["asset_id"] for m in members][0] == a
        assert members[0]["timecode"] == 1.0

    def test_orphan_selection_paths_get_a_null_fingerprint_asset(self, isolated_data_dir):
        """D5: a favorite or member whose path has no files row is kept on a
        new asset with NULL fingerprint and a location row, never dropped."""
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        for path in ("/v/orphan.mp4", "/v/orphan2.mp4", "/v/ghost.mp4"):
            asset_id = sidecar.asset_for_path(path)
            assert asset_id is not None, path
            asset = sidecar.get_asset(asset_id)
            assert asset["fingerprint"] is None
            assert [loc["path"] for loc in asset["locations"]] == [path]
            assert asset["locations"][0]["missing_since"] is None
        assert sidecar.is_favorite("/v/orphan.mp4") is True
        assert any(m["file"] == "/v/orphan2.mp4" for m in sidecar.get_collection_members(1))
        assert [s["file"] for s in sidecar.search_segments("GHOST")] == ["/v/ghost.mp4"]

    def test_null_fingerprint_row_is_its_own_asset(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        b = sidecar.get_file("/v/b.mp4")
        assert b["fingerprint"] is None
        assert b["duration"] == 5.0
        assert [s["file"] for s in sidecar.search_segments("B OCR")] == ["/v/b.mp4"]

    def test_disagreeing_durations_are_not_merged(self, isolated_data_dir):
        """D4: same fingerprint but durations 20 s vs 30 s cannot be one clip,
        so the later row gets its own asset with fingerprint NULL."""
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        c = sidecar.get_file("/v/c.mp4")
        other = sidecar.get_file("/v/c_other.mp4")
        assert c["asset_id"] != other["asset_id"]
        assert c["fingerprint"] == _F2
        assert other["fingerprint"] is None
        assert other["duration"] == 30.0

    def test_untouched_tables_survive_and_counts_reflect_assets(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        assert [p["name"] for p in sidecar.list_persons()] == ["Keep Me"]
        assert [s["path"] for s in sidecar.list_skipped()] == ["/v/long.mp4"]
        # a+a_copy, b, c, c_other, orphan, orphan2, ghost
        assert sidecar.counts()["files"] == 7
        assert len(sidecar.list_paths()) == 8

    def test_second_init_db_is_a_noop(self, isolated_data_dir):
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        before = {p: sidecar.asset_for_path(p) for p in sidecar.list_paths()}
        counts_before = sidecar.counts()
        favorites_before = sidecar.list_favorites()
        sidecar.init_db()
        assert {p: sidecar.asset_for_path(p) for p in sidecar.list_paths()} == before
        assert sidecar.counts() == counts_before
        assert sidecar.list_favorites() == favorites_before
        assert "files" not in _table_names(sidecar)

    def test_failure_before_schema_meta_write_rolls_everything_back(
        self, isolated_data_dir, monkeypatch
    ):
        """D1 crash safety: the migration is one BEGIN IMMEDIATE transaction
        whose last write is the schema_meta row. A failure right before it
        must leave the legacy tables byte-for-byte as they were (still under
        their original names) and a rerun must complete."""
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)

        def boom(con):
            raise RuntimeError("simulated crash before schema_meta")

        # A scoped context: monkeypatch.undo() would also undo the fixture's
        # BROLL_DATA and point the rerun at the real ~/.sentrysearch data dir.
        with monkeypatch.context() as patched:
            patched.setattr(sidecar, "_write_schema_version", boom)
            with pytest.raises(RuntimeError, match="simulated crash"):
                sidecar.init_db()

        names = _table_names(sidecar)
        assert "files" in names
        assert "legacy_files" not in names
        assert "assets" not in names
        con = sidecar.connect()
        try:
            assert con.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 5
            assert con.execute("SELECT COUNT(*) FROM favorites").fetchone()[0] == 3
            assert con.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 5
        finally:
            con.close()

        assert sidecar.data_dir() == data_dir
        sidecar.init_db()
        assert sidecar.asset_for_path("/v/a.mp4") is not None
        assert sidecar.asset_for_path("/v/a_copy.mp4") == sidecar.asset_for_path("/v/a.mp4")
        assert sidecar.counts()["files"] == 7

    def test_stale_legacy_writes_raise_instead_of_losing_rows(self, isolated_data_dir):
        """D1 guard: an older checkout run after the migration recreates a
        path-keyed files table and writes into it; init_db must refuse
        rather than migrate over or ignore those rows. An empty stale table
        is harmless and ignored."""
        sidecar, data_dir = isolated_data_dir
        _build_legacy_db(sidecar, data_dir)
        sidecar.init_db()
        con = sidecar.connect()
        con.execute(_LEGACY_SCHEMA[0])
        con.commit()
        con.close()
        sidecar.init_db()  # empty stale table: no raise
        con = sidecar.connect()
        con.execute("INSERT INTO files(path, duration) VALUES ('/v/new.mp4', 1.0)")
        con.commit()
        con.close()
        with pytest.raises(RuntimeError, match="legacy 'files' table"):
            sidecar.init_db()

    def test_fresh_db_writes_schema_meta_and_never_migrates(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        names = _table_names(sidecar)
        assert "schema_meta" in names
        assert not any(n.startswith("legacy_") for n in names)
        assert "files" not in names


class TestConnectPragmas:
    def test_wal_journal_mode_and_busy_timeout(self, isolated_data_dir):
        """D2: WAL lets the index subprocess and the server interleave; the
        busy timeout makes a writer wait for another writer's transaction
        instead of raising 'database is locked'."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        try:
            assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
            assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        finally:
            con.close()


class TestEnsureAsset:
    def test_readable_file_gets_fingerprint_stat_columns_and_folder(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        root = tmp_path / "footage"
        path = _write_clip(root / "day1", "clip.mp4", seed=1)
        asset_id = sidecar.ensure_asset(path, root=root)
        assert len(asset_id) == 32
        asset = sidecar.get_asset(asset_id)
        from webui import fingerprint

        assert asset["fingerprint"] == fingerprint.compute_fingerprint(path)
        loc = asset["locations"][0]
        st = os.stat(path)
        assert loc["path"] == path
        assert loc["folder"] == "day1"
        assert (loc["size"], loc["mtime_ns"], loc["inode"], loc["dev"]) == (
            st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev,
        )
        assert loc["first_seen_at"] and loc["last_seen_at"]
        assert loc["missing_since"] is None
        # A file directly under the root is labelled "." like the indexer does.
        top = _write_clip(root, "top.mp4", seed=2)
        sidecar.ensure_asset(top, root=root)
        assert sidecar.get_file(top)["folder"] == "."

    def test_identical_copy_attaches_as_second_location_of_same_asset(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        b = str((tmp_path / "b.mp4").resolve())
        shutil.copyfile(a, b)
        assert sidecar.ensure_asset(a) == sidecar.ensure_asset(b)
        assert [loc["path"] for loc in sidecar.locations_for(sidecar.asset_for_path(a))] == [a, b]
        assert sidecar.counts()["files"] == 1

    def test_different_bytes_are_different_assets(self, isolated_data_dir, tmp_path):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        b = _write_clip(tmp_path, "b.mp4", seed=2)
        assert sidecar.ensure_asset(a) != sidecar.ensure_asset(b)

    def test_unreadable_path_gets_null_fingerprint_asset_and_null_stat(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        asset_id = sidecar.ensure_asset("/Volumes/Offline/clip.mp4")
        asset = sidecar.get_asset(asset_id)
        assert asset["fingerprint"] is None
        loc = asset["locations"][0]
        assert (loc["size"], loc["mtime_ns"], loc["inode"], loc["dev"]) == (None,) * 4
        assert loc["missing_since"] is None
        # Calling again returns the same id without creating anything.
        assert sidecar.ensure_asset("/Volumes/Offline/clip.mp4") == asset_id
        assert sidecar.counts()["files"] == 1

    def test_file_under_size_floor_is_never_fingerprinted(self, isolated_data_dir, tmp_path):
        """D6: a 0-byte export or a copy in its first instant looks like a
        tiny file; fingerprinting it would identify the wrong bytes."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        tiny = _write_clip(tmp_path, "tiny.mp4", seed=1, size=65535)
        asset = sidecar.get_asset(sidecar.ensure_asset(tiny))
        assert asset["fingerprint"] is None
        assert asset["locations"][0]["size"] is None
        exact = _write_clip(tmp_path, "exact.mp4", seed=2, size=65536)
        assert sidecar.get_asset(sidecar.ensure_asset(exact))["fingerprint"] is not None

    def test_existing_unchanged_location_does_no_fingerprint_io(
        self, isolated_data_dir, tmp_path, monkeypatch
    ):
        """D8: with a location row whose (size, mtime_ns) match the live
        stat, ensure_asset returns the id without reading the file."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        asset_id = sidecar.ensure_asset(a)

        def boom(_path):
            raise AssertionError("fingerprint must not be recomputed")

        monkeypatch.setattr(sidecar._fingerprint, "compute_fingerprint", boom)
        assert sidecar.ensure_asset_ex(a) == (asset_id, None)

    def test_changed_mtime_same_bytes_refreshes_stat_columns(self, isolated_data_dir, tmp_path):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        asset_id = sidecar.ensure_asset(a)
        old_mtime = sidecar.locations_for(asset_id)[0]["mtime_ns"]
        os.utime(a, ns=(old_mtime + 5_000_000_000, old_mtime + 5_000_000_000))
        assert sidecar.ensure_asset_ex(a) == (asset_id, None)
        loc = sidecar.locations_for(asset_id)[0]
        assert loc["mtime_ns"] == old_mtime + 5_000_000_000
        assert sidecar.counts()["files"] == 1

    def test_replaced_in_place_repoints_location_and_carries_selections(
        self, isolated_data_dir, tmp_path
    ):
        """D8: different bytes at the same path. The location re-points to
        the asset for the new bytes; the old asset, left with no location,
        hands its favorite and membership over and is deleted, and its id is
        reported so the caller can remove its chunks."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        old_id = sidecar.ensure_asset(a)
        sidecar.add_favorite(a)
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, a, timecode=4.0)
        sidecar.add_segment(a, start=0.0, end=1.0, source="ocr", text="old bytes")

        _write_clip(tmp_path, "a.mp4", seed=99)
        os.utime(a, ns=(1, 1))  # make sure the mtime differs even on a coarse FS
        new_id, replaced = sidecar.ensure_asset_ex(a)

        assert replaced == old_id
        assert new_id != old_id
        assert sidecar.get_asset(old_id) is None
        assert sidecar.asset_for_path(a) == new_id
        assert sidecar.is_favorite(a) is True
        assert [m["asset_id"] for m in sidecar.get_collection_members(cid)] == [new_id]
        assert sidecar.get_collection_members(cid)[0]["timecode"] == 4.0
        # Derived text described the OLD bytes and goes with the old asset.
        assert sidecar.search_segments("old") == []
        from webui import fingerprint

        assert sidecar.get_asset(new_id)["fingerprint"] == fingerprint.compute_fingerprint(a)

    def test_replaced_in_place_keeps_old_asset_when_a_copy_remains(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        copy = str((tmp_path / "copy.mp4").resolve())
        shutil.copyfile(a, copy)
        old_id = sidecar.ensure_asset(a)
        sidecar.ensure_asset(copy)
        sidecar.add_favorite(a)

        _write_clip(tmp_path, "a.mp4", seed=42)
        os.utime(a, ns=(1, 1))
        new_id, replaced = sidecar.ensure_asset_ex(a)

        assert replaced is None
        assert new_id != old_id
        assert [loc["path"] for loc in sidecar.locations_for(old_id)] == [copy]
        assert sidecar.is_favorite(copy) is True
        assert sidecar.is_favorite(a) is False

    def test_null_fingerprint_asset_claims_fingerprint_when_file_appears(
        self, isolated_data_dir, tmp_path
    ):
        """A path registered while unreadable (offline drive) keeps its asset
        and simply gains the fingerprint once the bytes can be read."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        path = str((tmp_path / "later.mp4").resolve())
        asset_id = sidecar.ensure_asset(path)
        assert sidecar.get_asset(asset_id)["fingerprint"] is None
        _write_clip(tmp_path, "later.mp4", seed=7)
        assert sidecar.ensure_asset_ex(path) == (asset_id, None)
        asset = sidecar.get_asset(asset_id)
        assert asset["fingerprint"] is not None
        assert asset["locations"][0]["size"] == 70000

    def test_null_fingerprint_duplicate_merges_into_the_owner_of_the_bytes(
        self, isolated_data_dir, tmp_path
    ):
        """The offline registration turns out to be a copy of an asset we
        already know: the D11 rule, the duplicate merges and its id is
        reported as replaced so its chunks can be re-keyed."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        owner = sidecar.ensure_asset(a)
        late = str((tmp_path / "late.mp4").resolve())
        dup = sidecar.ensure_asset(late)
        sidecar.add_favorite(late)
        shutil.copyfile(a, late)
        assert sidecar.ensure_asset_ex(late) == (owner, dup)
        assert sidecar.get_asset(dup) is None
        assert [loc["path"] for loc in sidecar.locations_for(owner)] == [a, late]
        assert sidecar.is_favorite(a) is True

    def test_moved_file_drops_the_missing_location_it_left_behind(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        asset_id = sidecar.ensure_asset(a)
        b = str((tmp_path / "moved" / "a.mp4").resolve())
        os.makedirs(os.path.dirname(b))
        os.rename(a, b)
        sidecar.mark_missing([a], at="2026-09-01T00:00:00+00:00")
        assert sidecar.ensure_asset(b) == asset_id
        assert [loc["path"] for loc in sidecar.locations_for(asset_id)] == [b]
        assert sidecar.missing_locations() == []

    def test_present_locations_are_kept_when_a_copy_appears(self, isolated_data_dir, tmp_path):
        """Only locations flagged missing are dropped on a new sighting: a
        present copy elsewhere is a legitimate second location."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        asset_id = sidecar.ensure_asset(a)
        b = str((tmp_path / "b.mp4").resolve())
        shutil.copyfile(a, b)
        sidecar.ensure_asset(b)
        assert len(sidecar.locations_for(asset_id)) == 2

    def test_case_only_rename_respells_the_existing_location(self, isolated_data_dir, tmp_path):
        """D10: on a case-insensitive filesystem the same file under a new
        case is one location, re-spelled, not a second row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        original = _write_clip(tmp_path, "Clip.MP4", seed=1)
        respelled = str(tmp_path.resolve() / "clip.mp4")
        try:
            same = os.path.samefile(original, respelled)
        except OSError:
            same = False
        if not same:
            pytest.skip("case-sensitive filesystem: no case-only alias to test")
        asset_id = sidecar.ensure_asset(original)
        assert sidecar.ensure_asset(respelled) == asset_id
        assert [loc["path"] for loc in sidecar.locations_for(asset_id)] == [respelled]

    def test_hard_link_is_a_legitimate_second_location(self, isolated_data_dir, tmp_path):
        """D10: never dedupe on inode alone. A hard link shares the inode
        but is a distinct path the user can see, so it stays its own row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        link = str((tmp_path / "link.mp4").resolve())
        os.link(a, link)
        asset_id = sidecar.ensure_asset(a)
        assert sidecar.ensure_asset(link) == asset_id
        assert len(sidecar.locations_for(asset_id)) == 2

    def test_upsert_file_registers_via_ensure_asset_and_labels_folder_from_root(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        root = tmp_path / "footage"
        path = _write_clip(root / "shoot", "clip.mp4", seed=3)
        sidecar.upsert_file(path, duration=8.0, root=root)
        clip = sidecar.get_file(path)
        assert clip["folder"] == "shoot"
        assert clip["duration"] == 8.0
        assert clip["fingerprint"] is not None
        assert clip["asset_id"] == sidecar.asset_for_path(path)
        # An explicit folder wins over the root-derived label.
        sidecar.upsert_file(path, folder="custom", duration=8.0, root=root)
        assert sidecar.get_file(path)["folder"] == "custom"

    def test_folder_for(self, isolated_data_dir, tmp_path):
        sidecar, _ = isolated_data_dir
        root = tmp_path / "root"
        root.mkdir()
        assert sidecar.folder_for(str(root / "a" / "b" / "c.mp4"), root) == "a/b"
        assert sidecar.folder_for(str(root / "c.mp4"), root) == "."
        assert sidecar.folder_for("/elsewhere/c.mp4", root) is None
        assert sidecar.folder_for(str(root / "c.mp4"), None) is None

    def test_stat_location(self, isolated_data_dir, tmp_path):
        sidecar, _ = isolated_data_dir
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        st = os.stat(a)
        assert sidecar.stat_location(a) == {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "inode": st.st_ino,
            "dev": st.st_dev,
        }
        assert sidecar.stat_location(str(tmp_path / "nope.mp4")) is None


class TestConcurrentEnsureAsset:
    """D2: two writers racing on the same fingerprint (or the same path)
    must both succeed and agree, never raise on the UNIQUE constraints."""

    def _race(self, sidecar, paths, workers=6):
        barrier = threading.Barrier(workers)
        results = [None] * workers
        errors = []

        def run(i):
            try:
                barrier.wait()
                results[i] = sidecar.ensure_asset(paths[i % len(paths)])
            except Exception as exc:  # pragma: no cover - reported via assert
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        return results

    def test_two_copies_registered_concurrently_share_one_asset(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        b = str((tmp_path / "b.mp4").resolve())
        shutil.copyfile(a, b)
        results = self._race(sidecar, [a, b])
        assert len(set(results)) == 1
        assert sidecar.counts()["files"] == 1
        assert len(sidecar.locations_for(results[0])) == 2

    def test_same_path_registered_concurrently_yields_one_location(
        self, isolated_data_dir, tmp_path
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        a = _write_clip(tmp_path, "a.mp4", seed=1)
        results = self._race(sidecar, [a])
        assert len(set(results)) == 1
        assert len(sidecar.list_paths()) == 1
        con = sidecar.connect()
        try:
            assert con.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
        finally:
            con.close()


class TestIdentityApi:
    def test_asset_for_path_and_get_asset(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.asset_for_path("/v/none.mp4") is None
        assert sidecar.get_asset("f" * 32) is None
        sidecar.upsert_file("/v/a.mp4", folder="s", duration=3.0)
        asset_id = sidecar.asset_for_path("/v/a.mp4")
        asset = sidecar.get_asset(asset_id)
        assert asset["id"] == asset["asset_id"] == asset_id
        assert asset["duration"] == 3.0
        assert asset["created_at"]
        assert [loc["path"] for loc in asset["locations"]] == ["/v/a.mp4"]
        assert sidecar.locations_for(asset_id) == asset["locations"]
        assert sidecar.locations_for("f" * 32) == []

    def test_primary_path_default_prefers_a_location_not_flagged_missing(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        asset_id = sidecar.asset_for_path("/v/a.mp4")
        sidecar.attach_location(asset_id, "/v/z.mp4")
        assert sidecar.primary_path(asset_id) == "/v/a.mp4"  # path sort
        sidecar.mark_missing(["/v/a.mp4"], at="2026-09-01T00:00:00+00:00")
        assert sidecar.primary_path(asset_id) == "/v/z.mp4"
        sidecar.mark_missing(["/v/z.mp4"], at="2026-09-01T00:00:00+00:00")
        assert sidecar.primary_path(asset_id) == "/v/a.mp4"  # all missing: first by path
        assert sidecar.primary_path("f" * 32) is None

    def test_primary_path_honours_prefer_ranking(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        asset_id = sidecar.asset_for_path("/v/a.mp4")
        sidecar.attach_location(asset_id, "/v/z.mp4")
        rank = {"/v/a.mp4": 2, "/v/z.mp4": 0}.__getitem__
        assert sidecar.primary_path(asset_id, prefer=rank) == "/v/z.mp4"
        assert sidecar.paths_for_assets([asset_id], prefer=rank) == {asset_id: "/v/z.mp4"}

    def test_paths_for_assets_is_batched_and_maps_unknown_to_none(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        paths = [f"/v/clip{i:04d}.mp4" for i in range(1100)]
        for p in paths:
            sidecar.upsert_file(p)
        ids = [sidecar.asset_for_path(p) for p in paths]
        result = sidecar.paths_for_assets(ids + ["f" * 32])
        assert [result[i] for i in ids] == paths
        assert result["f" * 32] is None
        assert sidecar.paths_for_assets([]) == {}

    def test_attach_location_rules(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.upsert_file("/v/other.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.attach_location(
            a, "/v/copy.mp4", folder="bk", size=10, mtime_ns=20, inode=30, dev=40
        )
        loc = {l["path"]: l for l in sidecar.locations_for(a)}["/v/copy.mp4"]
        assert (loc["folder"], loc["size"], loc["mtime_ns"], loc["inode"], loc["dev"]) == (
            "bk", 10, 20, 30, 40,
        )
        # Same asset again: refresh, no duplicate.
        sidecar.attach_location(a, "/v/copy.mp4", size=11)
        assert len(sidecar.locations_for(a)) == 2
        assert {l["path"]: l for l in sidecar.locations_for(a)}["/v/copy.mp4"]["size"] == 11
        with pytest.raises(ValueError):
            sidecar.attach_location(a, "/v/other.mp4")
        with pytest.raises(ValueError):
            sidecar.attach_location("f" * 32, "/v/new.mp4")

    def test_detach_location_leaves_an_unlocated_asset(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.add_favorite("/v/a.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.detach_location("/v/a.mp4")
        assert sidecar.asset_for_path("/v/a.mp4") is None
        assert sidecar.get_asset(a) is not None
        assert sidecar.unlocated_assets() == [a]
        # Readers still return the row, with file None.
        assert sidecar.list_favorites() == [
            {"asset_id": a, "added_at": sidecar.list_favorites()[0]["added_at"], "file": None}
        ]
        assert sidecar.counts()["files"] == 0
        sidecar.detach_location("/v/never.mp4")  # must not raise

    def test_relocate(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4", folder="old")
        sidecar.upsert_file("/v/other.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        assert sidecar.relocate("/v/a.mp4", "/v/b.mp4", "new") is True
        assert sidecar.asset_for_path("/v/b.mp4") == a
        assert sidecar.get_file("/v/b.mp4")["folder"] == "new"
        assert sidecar.relocate("/v/b.mp4", "/v/c.mp4") is True
        assert sidecar.get_file("/v/c.mp4")["folder"] == "new"  # None keeps the label
        assert sidecar.relocate("/v/never.mp4", "/v/x.mp4") is False
        with pytest.raises(ValueError):
            sidecar.relocate("/v/c.mp4", "/v/other.mp4")
        assert sidecar.asset_for_path("/v/c.mp4") == a  # nothing written
        # Same asset already at the target: the old row is redundant.
        sidecar.attach_location(a, "/v/dup.mp4")
        assert sidecar.relocate("/v/c.mp4", "/v/dup.mp4") is True
        assert [l["path"] for l in sidecar.locations_for(a)] == ["/v/dup.mp4"]

    def test_mark_missing_and_present(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.upsert_file("/v/b.mp4")
        sidecar.mark_missing(["/v/a.mp4"], at="2026-09-01T00:00:00+00:00")
        sidecar.mark_missing(["/v/a.mp4"], at="2026-09-05T00:00:00+00:00")  # keeps first
        missing = sidecar.missing_locations()
        assert [m["path"] for m in missing] == ["/v/a.mp4"]
        assert missing[0]["missing_since"] == "2026-09-01T00:00:00+00:00"
        sidecar.mark_present(
            "/v/a.mp4", size=5, mtime_ns=6, inode=7, dev=8, at="2026-09-06T00:00:00+00:00"
        )
        assert sidecar.missing_locations() == []
        loc = sidecar.locations_for(sidecar.asset_for_path("/v/a.mp4"))[0]
        assert (loc["size"], loc["mtime_ns"], loc["inode"], loc["dev"]) == (5, 6, 7, 8)
        assert loc["last_seen_at"] == "2026-09-06T00:00:00+00:00"
        # None keeps stored stat columns; a list of paths is accepted too.
        sidecar.mark_present(["/v/a.mp4", "/v/b.mp4"])
        loc = sidecar.locations_for(sidecar.asset_for_path("/v/a.mp4"))[0]
        assert loc["size"] == 5
        sidecar.mark_missing([], at="x")  # must not raise

    def test_locations_under_uses_separator_boundary(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/vol/shoot/a.mp4")
        sidecar.upsert_file("/vol/shoot/day/b.mp4")
        sidecar.upsert_file("/vol/shoot-2/c.mp4")
        assert [l["path"] for l in sidecar.locations_under("/vol/shoot")] == [
            "/vol/shoot/a.mp4",
            "/vol/shoot/day/b.mp4",
        ]
        assert sidecar.locations_under("/vol/shoot")[0]["asset_id"] == sidecar.asset_for_path(
            "/vol/shoot/a.mp4"
        )

    def test_orphan_assets_uses_the_predicate_and_includes_unlocated(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/gone/a.mp4")
        sidecar.upsert_file("/gone/b.mp4")
        sidecar.upsert_file("/here/c.mp4")
        b = sidecar.asset_for_path("/gone/b.mp4")
        sidecar.attach_location(b, "/offline/b.mp4")  # protects the asset
        sidecar.upsert_file("/v/d.mp4")
        d = sidecar.asset_for_path("/v/d.mp4")
        sidecar.detach_location("/v/d.mp4")
        orphans = sidecar.orphan_assets(lambda p: p.startswith("/gone/"))
        assert set(orphans) == {sidecar.asset_for_path("/gone/a.mp4"), d}

    def test_delete_asset_cascades_every_keyed_table(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.add_segment("/v/a.mp4", start=0.0, end=1.0, source="ocr", text="gone text")
        _add_face_at(sidecar, "/v/a.mp4", 1.0)
        sidecar.add_favorite("/v/a.mp4")
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, "/v/a.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.delete_asset(a)
        assert sidecar.get_asset(a) is None
        assert sidecar.asset_for_path("/v/a.mp4") is None
        assert sidecar.search_segments("gone") == []
        assert sidecar.all_faces() == []
        assert sidecar.list_favorites() == []
        assert sidecar.get_collection_members(cid) == []
        sidecar.delete_asset("f" * 32)  # must not raise

    def test_assets_in_folder(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/shoot-a/a.mp4", folder="shoot-a")
        sidecar.upsert_file("/v/shoot-a/day1/b.mp4", folder="shoot-a/day1")
        sidecar.upsert_file("/v/shoot-ab/c.mp4", folder="shoot-ab")
        a = sidecar.asset_for_path("/v/shoot-a/a.mp4")
        b = sidecar.asset_for_path("/v/shoot-a/day1/b.mp4")
        c = sidecar.asset_for_path("/v/shoot-ab/c.mp4")
        assert sidecar.assets_in_folder("shoot-a") == {a, b}
        assert sidecar.assets_in_folder(None) == {a, b, c}
        # Any location's label puts the asset in scope (D16).
        sidecar.attach_location(c, "/v/shoot-a/copy.mp4", folder="shoot-a")
        assert sidecar.assets_in_folder("shoot-a") == {a, b, c}


class TestMergeAssets:
    """D3: merge_assets folds src into dst and returns nothing; the caller
    re-keys or removes src's Chroma chunks."""

    def _pair(self, sidecar):
        sidecar.upsert_file("/v/src.mp4", duration=1.0, width=100)
        sidecar.upsert_file("/v/dst.mp4", duration=2.0)
        return sidecar.asset_for_path("/v/src.mp4"), sidecar.asset_for_path("/v/dst.mp4")

    def test_locations_move_flags_or_and_src_is_deleted(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        sidecar.mark_ocr_done("/v/src.mp4")
        sidecar.mark_faces_done("/v/dst.mp4")
        assert sidecar.merge_assets(src, dst) is None
        assert sidecar.get_asset(src) is None
        asset = sidecar.get_asset(dst)
        assert [l["path"] for l in asset["locations"]] == ["/v/dst.mp4", "/v/src.mp4"]
        assert (asset["ocr_done"], asset["speech_done"], asset["faces_done"]) == (1, 0, 1)
        # dst keeps its metadata; NULL columns backfill from src.
        assert asset["duration"] == 2.0
        assert asset["width"] == 100

    def test_dst_keeps_its_segments_per_source_and_takes_src_where_it_has_none(
        self, isolated_data_dir
    ):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        sidecar.add_segment("/v/src.mp4", start=0, end=1, source="ocr", text="src ocr")
        sidecar.add_segment("/v/src.mp4", start=0, end=1, source="speech", text="src speech")
        sidecar.add_segment("/v/dst.mp4", start=0, end=1, source="ocr", text="dst ocr")
        sidecar.merge_assets(src, dst)
        assert [s["text"] for s in sidecar.search_segments("ocr")] == ["dst ocr"]
        speech = sidecar.search_segments("speech")
        assert [(s["asset_id"], s["text"]) for s in speech] == [(dst, "src speech")]

    def test_faces_follow_the_same_rule(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        _add_face_at(sidecar, "/v/src.mp4", 1.0, b"src")
        sidecar.merge_assets(src, dst)
        assert [f["embedding"] for f in sidecar.all_faces()] == [b"src"]
        assert sidecar.all_faces()[0]["asset_id"] == dst
        # Now dst has faces: a second merge drops the incoming ones.
        sidecar.upsert_file("/v/third.mp4")
        _add_face_at(sidecar, "/v/third.mp4", 1.0, b"third")
        sidecar.merge_assets(sidecar.asset_for_path("/v/third.mp4"), dst)
        assert [f["embedding"] for f in sidecar.all_faces()] == [b"src"]

    def test_favorites_and_memberships_union_and_dedupe(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        sidecar.add_favorite("/v/src.mp4")
        picks = sidecar.create_collection("picks")
        other = sidecar.create_collection("other")
        sidecar.add_to_collection(picks, "/v/src.mp4", timecode=1.0)
        sidecar.add_to_collection(picks, "/v/dst.mp4", timecode=2.0)
        sidecar.add_to_collection(other, "/v/src.mp4", timecode=3.0)
        sidecar.merge_assets(src, dst)
        assert [f["asset_id"] for f in sidecar.list_favorites()] == [dst]
        picks_members = sidecar.get_collection_members(picks)
        assert [(m["asset_id"], m["timecode"]) for m in picks_members] == [(dst, 2.0)]
        assert [(m["asset_id"], m["timecode"]) for m in sidecar.get_collection_members(other)] == [
            (dst, 3.0)
        ]

    def test_dst_without_fingerprint_adopts_src_fingerprint(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        sidecar.set_fingerprint("/v/src.mp4", "v1:9:9999999999999999")
        sidecar.merge_assets(src, dst)
        assert sidecar.get_asset(dst)["fingerprint"] == "v1:9:9999999999999999"

    def test_self_merge_and_unknown_ids_raise(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        src, dst = self._pair(sidecar)
        with pytest.raises(ValueError):
            sidecar.merge_assets(src, src)
        with pytest.raises(ValueError):
            sidecar.merge_assets(src, "f" * 32)
        with pytest.raises(ValueError):
            sidecar.merge_assets("f" * 32, dst)
        assert sidecar.get_asset(src) is not None


class TestSetFingerprintMerges:
    def test_fingerprint_owned_by_another_asset_merges_this_one_into_it(
        self, isolated_data_dir
    ):
        """D11: two registrations turning out to be the same bytes are one
        asset; set_fingerprint returns the survivor's id."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.upsert_file("/v/b.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        b = sidecar.asset_for_path("/v/b.mp4")
        sidecar.add_favorite("/v/b.mp4")
        assert sidecar.set_fingerprint("/v/a.mp4", "v1:1:aaaaaaaaaaaaaaaa") == a
        assert sidecar.set_fingerprint("/v/b.mp4", "v1:1:aaaaaaaaaaaaaaaa") == a
        assert sidecar.get_asset(b) is None
        assert sidecar.asset_for_path("/v/b.mp4") == a
        assert sidecar.is_favorite("/v/a.mp4") is True
        assert sidecar.set_fingerprint("/v/never.mp4", "v1:1:bbbbbbbbbbbbbbbb") is None


class TestRenameUnderRootAssets:
    def test_target_already_a_location_of_the_same_asset_drops_the_old_row(
        self, isolated_data_dir
    ):
        """D12: never raise on the path PK; a same-asset collision is a
        redundant row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/vol/A/c.mp4")
        a = sidecar.asset_for_path("/vol/A/c.mp4")
        sidecar.attach_location(a, "/vol/B/c.mp4")
        result = sidecar.rename_under_root_ex("/vol/A", "/vol/B")
        assert result == {"pairs": [("/vol/A/c.mp4", "/vol/B/c.mp4")], "merged": []}
        assert [l["path"] for l in sidecar.locations_for(a)] == ["/vol/B/c.mp4"]

    def test_target_of_a_different_asset_merges_and_reports_it(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/vol/A/c.mp4")
        sidecar.upsert_file("/vol/A/d.mp4")
        sidecar.upsert_file("/vol/B/c.mp4")
        old_c = sidecar.asset_for_path("/vol/A/c.mp4")
        d = sidecar.asset_for_path("/vol/A/d.mp4")
        new_c = sidecar.asset_for_path("/vol/B/c.mp4")
        result = sidecar.rename_under_root_ex("/vol/A", "/vol/B")
        assert result["merged"] == [(old_c, new_c)]
        assert sorted(result["pairs"]) == [
            ("/vol/A/c.mp4", "/vol/B/c.mp4"),
            ("/vol/A/d.mp4", "/vol/B/d.mp4"),
        ]
        assert sidecar.get_asset(old_c) is None
        assert sidecar.asset_for_path("/vol/B/c.mp4") == new_c
        assert sidecar.asset_for_path("/vol/B/d.mp4") == d
        assert sidecar.asset_for_path("/vol/A/c.mp4") is None


class TestRemoveFolderAndClear:
    def test_remove_folder_returns_only_assets_left_with_no_location(
        self, isolated_data_dir, tmp_path
    ):
        """D14: an asset with a copy outside the removed folder survives; the
        ids returned are exactly the assets deleted (vectors to drop)."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        root = tmp_path / "shoot"
        root.mkdir()
        sidecar.upsert_file(str(root / "only.mp4"))
        sidecar.upsert_file(str(root / "copied.mp4"))
        only = sidecar.asset_for_path(str(root / "only.mp4"))
        copied = sidecar.asset_for_path(str(root / "copied.mp4"))
        sidecar.attach_location(copied, "/elsewhere/copied.mp4")
        sidecar.add_favorite(str(root / "copied.mp4"))
        deleted = sidecar.remove_folder(str(root))
        assert deleted == [only]
        assert sidecar.get_asset(only) is None
        assert [l["path"] for l in sidecar.locations_for(copied)] == ["/elsewhere/copied.mp4"]
        assert sidecar.is_favorite("/elsewhere/copied.mp4") is True
        assert sidecar.remove_folder(str(root)) == []

    def test_remove_file_returns_id_only_when_the_asset_is_deleted(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.attach_location(a, "/v/copy.mp4")
        assert sidecar.remove_file("/v/a.mp4") is None
        assert sidecar.get_asset(a) is not None
        assert sidecar.remove_file("/v/copy.mp4") == a
        assert sidecar.get_asset(a) is None
        assert sidecar.remove_file("/v/never.mp4") is None

    def test_clear_footage_data_wipes_assets_and_keeps_library(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.add_segment("/v/a.mp4", start=0, end=1, source="ocr", text="text")
        _add_face_at(sidecar, "/v/a.mp4", 0.0)
        sidecar.add_favorite("/v/a.mp4")
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, "/v/a.mp4")
        sidecar.create_person("Keep")
        sidecar.record_skipped("/v/long.mp4", ".", 900.0)
        sidecar.clear_footage_data()
        con = sidecar.connect()
        try:
            for table in ("assets", "locations", "segments", "faces", "favorites", "collection_members"):
                assert con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
        finally:
            con.close()
        assert [c["name"] for c in sidecar.list_collections()] == ["picks"]
        assert [p["name"] for p in sidecar.list_persons()] == ["Keep"]
        assert sidecar.is_skipped("/v/long.mp4") is True


class TestReaderRowsCarryAssetIdAndFile:
    def test_segments_faces_favorites_members(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.add_segment("/v/a.mp4", start=0, end=1, source="ocr", text="hello")
        _add_face_at(sidecar, "/v/a.mp4", 0.0)
        sidecar.add_favorite("/v/a.mp4")
        cid = sidecar.create_collection("picks")
        sidecar.add_to_collection(cid, "/v/a.mp4")
        for rows in (
            sidecar.search_segments("hello"),
            sidecar.all_faces(),
            sidecar.faces_for_files(["/v/a.mp4"]),
            sidecar.faces_by_ids([sidecar.all_faces()[0]["id"]]),
            sidecar.list_favorites(),
            sidecar.get_collection_members(cid),
        ):
            assert len(rows) == 1
            assert rows[0]["asset_id"] == a
            assert rows[0]["file"] == "/v/a.mp4"
        # A copy shares the rows; file stays the primary (first by path).
        sidecar.attach_location(a, "/v/z.mp4")
        assert sidecar.faces_for_files(["/v/z.mp4"])[0]["file"] == "/v/a.mp4"
        assert sidecar.is_favorite("/v/z.mp4") is True
        assert sidecar.files_over_duration(-1) == []
        sidecar.upsert_file("/v/a.mp4", duration=5.0)
        rows = sidecar.files_over_duration(1)
        assert rows == [{"asset_id": a, "path": "/v/a.mp4", "folder": None, "duration": 5.0}]

    def test_counts_files_is_assets_not_locations(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/v/a.mp4")
        sidecar.attach_location(sidecar.asset_for_path("/v/a.mp4"), "/v/copy.mp4")
        assert sidecar.counts()["files"] == 1
        assert sorted(sidecar.list_paths()) == ["/v/a.mp4", "/v/copy.mp4"]
        assert sidecar.fingerprint_map() == {}


class TestWritersRefuseUnregisteredPaths:
    """Security decision: attaching derived data never registers a path, so
    a user-facing route cannot create an asset from arbitrary input."""

    def test_path_writers_raise_value_error(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        cid = sidecar.create_collection("picks")
        with pytest.raises(ValueError):
            sidecar.add_segment("/v/x.mp4", start=0, end=1, source="ocr", text="t")
        with pytest.raises(ValueError):
            sidecar.add_face(
                "/v/x.mp4", t=0, x=0, y=0, w=1, h=1, det_score=1.0, embedding=b"\x00"
            )
        with pytest.raises(ValueError):
            sidecar.add_favorite("/v/x.mp4")
        with pytest.raises(ValueError):
            sidecar.add_to_collection(cid, "/v/x.mp4")
        assert sidecar.counts()["files"] == 0
        assert sidecar.list_favorites() == []
        assert sidecar.get_collection_members(cid) == []
        # Removers and readers are no-ops / falsy for the same path.
        sidecar.remove_favorite("/v/x.mp4")
        sidecar.remove_from_collection(cid, "/v/x.mp4")
        assert sidecar.is_favorite("/v/x.mp4") is False

    def test_asset_keyed_writers_require_an_existing_asset(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        cid = sidecar.create_collection("picks")
        with pytest.raises(ValueError):
            sidecar.add_favorite_asset("f" * 32)
        with pytest.raises(ValueError):
            sidecar.add_asset_to_collection(cid, "f" * 32)
        sidecar.upsert_file("/v/a.mp4")
        a = sidecar.asset_for_path("/v/a.mp4")
        sidecar.add_favorite_asset(a)
        sidecar.add_favorite_asset(a)
        assert sidecar.is_favorite_asset(a) is True
        assert len(sidecar.list_favorites()) == 1
        sidecar.add_asset_to_collection(cid, a, timecode=2.0)
        sidecar.add_asset_to_collection(cid, a, timecode=9.0)  # idempotent, first wins
        assert [(m["asset_id"], m["timecode"]) for m in sidecar.get_collection_members(cid)] == [
            (a, 2.0)
        ]
        sidecar.remove_asset_from_collection(cid, a)
        sidecar.remove_favorite_asset(a)
        assert sidecar.get_collection_members(cid) == []
        assert sidecar.is_favorite_asset(a) is False
