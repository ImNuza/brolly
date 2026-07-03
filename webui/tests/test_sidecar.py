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
        columns = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
        con.close()
        assert "ocr_done" in columns
        assert "speech_done" in columns

    def test_new_rows_default_ocr_and_speech_done_to_zero(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        con = sidecar.connect()
        row = con.execute(
            "SELECT ocr_done, speech_done FROM files WHERE path = ?", ("/videos/a.mp4",)
        ).fetchone()
        con.close()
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
        columns = [row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()]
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
        sidecar.add_segment("/videos/a.mp4", start=0.0, end=2.0, source="ocr", text="hello world")
        assert sidecar.search_segments("nonexistentword") == []

    def test_search_segments_two_word_query_is_and(self, isolated_data_dir):
        """A two-word query must require both tokens (FTS5 implicit AND),
        not match a segment containing only one of them."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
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
            "INSERT INTO files(path, indexed_at) VALUES (?, ?)", ("/videos/x.mp4", "now")
        )
        con1.commit()
        row = con2.execute("SELECT path FROM files WHERE path = ?", ("/videos/x.mp4",)).fetchone()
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
        con.execute(
            "INSERT INTO collection_members(collection_id, file, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, "/videos/a.mp4", 3.5, "now"),
        )
        con.commit()
        row = con.execute(
            "SELECT file, timecode FROM collection_members WHERE collection_id = ?",
            (collection_id,),
        ).fetchone()
        assert tuple(row) == ("/videos/a.mp4", 3.5)
        con.close()

    def test_favorites_table_usable(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        con = sidecar.connect()
        con.execute("INSERT INTO favorites(file, added_at) VALUES (?, ?)", ("/videos/a.mp4", "now"))
        con.commit()
        row = con.execute(
            "SELECT file FROM favorites WHERE file = ?", ("/videos/a.mp4",)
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
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.delete_collection(collection_id)
        assert sidecar.get_collection_members(collection_id) == []

    def test_delete_collection_does_not_affect_other_collections(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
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
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        members = sidecar.get_collection_members(collection_id)
        assert members[0]["timecode"] is None

    def test_add_to_collection_is_idempotent(self, isolated_data_dir):
        """Adding the same file to the same collection twice must not create
        a duplicate row."""
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=1.0)
        sidecar.add_to_collection(collection_id, "/videos/a.mp4", timecode=1.0)
        members = sidecar.get_collection_members(collection_id)
        assert len(members) == 1

    def test_same_file_can_belong_to_different_collections(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        first_id = sidecar.create_collection("First")
        second_id = sidecar.create_collection("Second")
        sidecar.add_to_collection(first_id, "/videos/a.mp4")
        sidecar.add_to_collection(second_id, "/videos/a.mp4")
        assert len(sidecar.get_collection_members(first_id)) == 1
        assert len(sidecar.get_collection_members(second_id)) == 1

    def test_remove_from_collection_deletes_member(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        collection_id = sidecar.create_collection("My Picks")
        sidecar.add_to_collection(collection_id, "/videos/a.mp4")
        sidecar.remove_from_collection(collection_id, "/videos/a.mp4")
        assert sidecar.get_collection_members(collection_id) == []

    def test_remove_from_collection_only_removes_matching_file(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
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
        con = sidecar.connect()
        con.execute(
            "INSERT INTO collection_members(collection_id, file, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, "/videos/later.mp4", None, "2026-01-02T00:00:00+00:00"),
        )
        con.execute(
            "INSERT INTO collection_members(collection_id, file, timecode, added_at) "
            "VALUES (?, ?, ?, ?)",
            (collection_id, "/videos/earlier.mp4", None, "2026-01-01T00:00:00+00:00"),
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
        sidecar.add_favorite("/videos/a.mp4")
        assert sidecar.is_favorite("/videos/a.mp4") is True

    def test_is_favorite_false_before_adding(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        assert sidecar.is_favorite("/videos/a.mp4") is False

    def test_add_favorite_sets_server_side_timestamp(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_favorite("/videos/a.mp4")
        favorites = sidecar.list_favorites()
        assert favorites[0]["added_at"]  # non-empty, server-generated

    def test_add_favorite_twice_does_not_duplicate(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.add_favorite("/videos/a.mp4")
        sidecar.add_favorite("/videos/a.mp4")
        assert len(sidecar.list_favorites()) == 1

    def test_remove_favorite_then_is_favorite_false(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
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
        columns = {row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()}
        con.close()
        assert "faces_done" in columns

    def test_new_rows_default_faces_done_to_zero(self, isolated_data_dir):
        sidecar, _ = isolated_data_dir
        sidecar.init_db()
        sidecar.upsert_file("/videos/a.mp4")
        con = sidecar.connect()
        row = con.execute(
            "SELECT faces_done FROM files WHERE path = ?", ("/videos/a.mp4",)
        ).fetchone()
        con.close()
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
        columns = [row["name"] for row in con.execute("PRAGMA table_info(files)").fetchall()]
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
