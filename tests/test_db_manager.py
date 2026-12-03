"""
Unit tests for DBManager (User Authentication and DuckDB Dataset Persistence).
"""
from collections.abc import Generator
from pathlib import Path

import pandas as pd
import pytest

import utils.data_paths as dp
from manage.db_manager import DBManager


@pytest.fixture
def isolated_db_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[DBManager]:
    """Provides a DBManager instance configured within an isolated temporary directory."""
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    manager = DBManager()
    yield manager


class TestDBManagerDatasetPersistence:
    """Test suite for Parquet dataset versioning and DuckDB persistence."""

    def test_save_and_load_dataframe(self, isolated_db_manager: DBManager) -> None:
        """Saves and reloads a pandas DataFrame via DuckDB parquet copy."""
        test_df = pd.DataFrame({
            "patient_id": [101, 102, 103],
            "measurement": [12.5, 14.8, 11.2],
        })

        ok, msg = isolated_db_manager.save_dataframe(test_df, "test_cohort")
        assert ok is True
        assert "test_cohort.parquet" in msg

        loaded_df, load_msg = isolated_db_manager.load_dataframe("test_cohort")
        assert loaded_df is not None
        assert len(loaded_df) == 3
        assert list(loaded_df["patient_id"]) == [101, 102, 103]

    def test_save_dataset_versioning(self, isolated_db_manager: DBManager) -> None:
        """Sequential saves increment the version number automatically."""
        df1 = pd.DataFrame({"col": [1, 2]})
        df2 = pd.DataFrame({"col": [1, 2, 3]})

        ok1, _, v1_name = isolated_db_manager.save_dataset(df1, "clinical_study")
        assert ok1 is True
        assert v1_name == "clinical_study_v1"

        ok2, _, v2_name = isolated_db_manager.save_dataset(df2, "clinical_study")
        assert ok2 is True
        assert v2_name == "clinical_study_v2"

        available = isolated_db_manager.get_available_datasets()
        assert "clinical_study_v1" in available
        assert "clinical_study_v2" in available

    def test_stats_caching_and_clearing(self, isolated_db_manager: DBManager) -> None:
        """A cached table of statistics comes back with its rows named by the variables (the dates' table by its
        index "Feature"), and clearing a dataset's statistics clears every table, the dates' one included."""
        numerical = pd.DataFrame({"mean": [50.0, 1.7], "std": [10.0, 0.1]}, index=["age", "height"])
        dates = pd.DataFrame(
            {"Min Date": pd.to_datetime(["2024-01-02"]), "Unique Values": [12]},
            index=pd.Index(["enrol_date"], name="Feature"),
        )
        assert isolated_db_manager.save_stats(numerical, "test_set", "numerical")[0] is True
        assert isolated_db_manager.save_stats(dates, "test_set", "date")[0] is True

        loaded_stats, _ = isolated_db_manager.load_stats("test_set", "numerical")
        pd.testing.assert_frame_equal(loaded_stats, numerical)
        loaded_dates, _ = isolated_db_manager.load_stats("test_set", "date")
        pd.testing.assert_frame_equal(loaded_dates, dates)

        clear_ok, _ = isolated_db_manager.clear_stats("test_set")
        assert clear_ok is True
        for stats_type in ("numerical", "date"):
            assert isolated_db_manager.load_stats("test_set", stats_type)[0] is None
        assert not list(Path(isolated_db_manager.stats_dir).iterdir())

    def test_statistics_cached_without_their_names_are_not_read(self, isolated_db_manager: DBManager) -> None:
        """The first format wrote the tables through DuckDB, which drops the index: a table read back named its rows
        0, 1, 2, on the page and in its Excel file. Such a file is never read again; the table written in its place
        removes it, and clearing removes it too."""
        manager = isolated_db_manager
        first_format = pd.DataFrame({"mean": [50.0]}, index=["age"])
        for name in ("test_set", "other_set"):
            assert manager.save_dataframe(first_format, f"stats_numerical_{name}", folder=manager.stats_dir)[0] is True
        assert manager.load_stats("test_set", "numerical")[0] is None
        assert manager.save_stats(first_format, "test_set", "numerical")[0] is True
        assert sorted(p.name for p in Path(manager.stats_dir).iterdir()) == [
            "stats_numerical_other_set.parquet",
            Path(manager._stats_path("test_set", "numerical")).name,
        ]
        assert manager.clear_stats("other_set") == (True, "Cleared 1 cached statistics file(s).")
        assert manager.clear_stats("test_set") == (True, "Cleared 1 cached statistics file(s).")
        assert not list(Path(manager.stats_dir).iterdir())

    def test_the_saved_statistics_follow_the_software_that_computed_them(
        self, isolated_db_manager: DBManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The files were named by the dataset, the frame and the settings only: after an update that changes a
        number, the next visit showed and exported the numbers the former version computed, until Reset Cache."""
        manager = isolated_db_manager
        stats = pd.DataFrame({"mean": [50.0]}, index=["age"])
        monkeypatch.setattr("manage.db_manager._software_key", lambda: "0a0a0a0a")
        assert manager.save_stats(stats, "test_set", "numerical")[0] is True
        monkeypatch.setattr("manage.db_manager._software_key", lambda: "1b1b1b1b")
        assert manager.load_stats("test_set", "numerical")[0] is None  # computed again
        assert manager.save_stats(stats, "test_set", "numerical")[0] is True
        # the former software's file goes when the table is written again
        assert [p.name for p in Path(manager.stats_dir).iterdir()] == ["stats_numerical_test_set.v2.1b1b1b1b.parquet"]
        pd.testing.assert_frame_equal(manager.load_stats("test_set", "numerical")[0], stats)

    def test_clearing_a_dataset_clears_it_under_every_fingerprint_and_settings(self, isolated_db_manager: DBManager) -> None:
        """The page saves a dataset's tables under its name, the frame's fingerprint and its settings: clearing the
        dataset removed only the files named by the dataset alone, none of the page's, and reported success. A write
        that stopped leaves a temporary file, which holds the same statistics: every clearing removes it."""
        manager = isolated_db_manager
        stats = pd.DataFrame({"mean": [50.0]}, index=["age"])
        for name in ("trial_v1__0123456789ab__0a1b2c3d", "trial_v1__ba9876543210__d3c2b1a0"):
            for kind in ("numerical", "categorical", "date"):
                assert manager.save_stats(stats, name, kind)[0] is True
        for name in ("cohort_trial_v1__0123456789ab__0a1b2c3d", "trial_v1x__0123456789ab__0a1b2c3d"):
            assert manager.save_stats(stats, name, "numerical")[0] is True  # other datasets
        stopped = Path(manager._stats_path("trial_v1__0123456789ab__0a1b2c3d", "date") + ".k3j9x2qa.tmp")
        stopped.write_bytes(b"PAR1")
        assert manager.clear_stats("trial_v1") == (True, "Cleared 7 cached statistics file(s).")
        left = sorted(p.name.split(".")[0] for p in Path(manager.stats_dir).iterdir())
        assert left == ["stats_numerical_cohort_trial_v1__0123456789ab__0a1b2c3d", "stats_numerical_trial_v1x__0123456789ab__0a1b2c3d"]
        Path(manager._stats_path("trial_v1x__0123456789ab__0a1b2c3d", "numerical") + ".a1b2c3d4.tmp").write_bytes(b"")
        assert manager.clear_all_stats() == (True, "Cleared 3 cached statistics file(s).")
        assert not list(Path(manager.stats_dir).iterdir())

    def test_a_bracket_in_the_data_folders_name_is_no_pattern(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The statistics folder's path was part of the glob patterns: under a data folder named "data [eu]", glob read
        "[eu]" as "e or u", so that a save left the former software's file, and Reset Cache and Settings' clearing
        removed nothing ("Cleared 0") while the files were there."""
        monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path / "data [eu]"))
        manager = DBManager()
        name = "trial_v1__0123456789ab__0a1b2c3d"
        stats = pd.DataFrame({"mean": [50.0]}, index=["age"])
        monkeypatch.setattr("manage.db_manager._software_key", lambda: "0a0a0a0a")
        assert manager.save_stats(stats, name, "numerical")[0] is True
        monkeypatch.setattr("manage.db_manager._software_key", lambda: "1b1b1b1b")
        for kind in ("numerical", "date"):
            assert manager.save_stats(stats, name, kind)[0] is True
        # the former software's file went when its table was written again
        assert sorted(p.name for p in Path(manager.stats_dir).iterdir()) == [
            f"stats_date_{name}.v2.1b1b1b1b.parquet",
            f"stats_numerical_{name}.v2.1b1b1b1b.parquet",
        ]
        assert manager.clear_stats("trial_v1") == (True, "Cleared 2 cached statistics file(s).")
        assert manager.save_stats(stats, "other_set", "numerical")[0] is True
        assert manager.clear_all_stats() == (True, "Cleared 1 cached statistics file(s).")
        assert not list(Path(manager.stats_dir).iterdir())

    def test_a_table_of_statistics_pyarrow_cannot_write_is_not_cached(
        self, isolated_db_manager: DBManager, caplog: pytest.LogCaptureFixture, plain_log_records: None
    ) -> None:
        """pyarrow refuses an index that mixes numbers and text (variables named 2020 and enrol_date: the tables'
        rows are the variables, and the page makes the columns text, not the index), and its error quotes the name:
        the table is not cached, no file is left half written, and the log names the error's kind only."""
        import logging

        stats = pd.DataFrame({"Unique Values": [3, 12]}, index=pd.Index([2020, "zq_enrol_55"], dtype=object))
        with caplog.at_level(logging.DEBUG):
            ok, _ = isolated_db_manager.save_stats(stats, "test_set", "date")
        assert ok is False
        assert "Statistics not cached (ArrowInvalid)" in caplog.text
        assert "zq_enrol_55" not in caplog.text
        assert isolated_db_manager.load_stats("test_set", "date")[0] is None
        assert not list(Path(isolated_db_manager.stats_dir).iterdir())


class TestDatasetRowIds:
    """Saved versions keep the row ids and dtypes, so traces and populations name the same rows after a reload."""

    def test_a_version_reloads_with_the_same_ids_and_fingerprint(self, isolated_db_manager: DBManager) -> None:
        from core.fingerprint import ROW_ID, ensure_row_ids, frame_fingerprint

        df = ensure_row_ids(
            pd.DataFrame(
                {
                    "age": [61, 72, 55, 48],
                    "arm": ["A", "B", None, "A"],
                    "enrolled": pd.to_datetime(["2024-01-02", None, "2024-03-01", "2024-03-09"]),
                    "visits": pd.array([1, None, 3, 2], dtype="Int64"),
                }
            )
        ).iloc[[0, 2, 3]]  # a filtered table: ids 0, 2, 3
        ok, _, name = isolated_db_manager.save_dataset(df, "ids")
        loaded, _ = isolated_db_manager.load_dataset(name)
        assert ok and loaded.index.name == ROW_ID and list(loaded.index) == [0, 2, 3]
        assert frame_fingerprint(loaded) == frame_fingerprint(df)

    def test_an_older_version_without_ids_gets_positional_ids(self, isolated_db_manager: DBManager) -> None:
        from core.fingerprint import ensure_row_ids

        ok, _ = isolated_db_manager.save_dataframe(pd.DataFrame({"x": [1, 2]}), name="legacy_v1")
        loaded, _ = isolated_db_manager.load_dataset("legacy_v1")
        assert ok and list(ensure_row_ids(loaded).index) == [0, 1]

    def test_a_missing_version_is_reported(self, isolated_db_manager: DBManager) -> None:
        loaded, message = isolated_db_manager.load_dataset("nothing_v9")
        assert loaded is None and "not found" in message


def test_saving_a_version_writes_no_cell_in_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, plain_log_records: None
) -> None:
    """pyarrow's error quotes the cell it could not convert (a text in a column of numbers, as a workbook gives
    one): the log names the error's kind, and the version is written all the same (by DuckDB)."""
    import logging

    from manage.db_manager import write_parquet

    frame = pd.DataFrame({"crp": [12, 7.5, "zq-lab-55", 3.5]})
    target = tmp_path / "labs_v1.parquet"
    with caplog.at_level(logging.DEBUG):
        write_parquet(frame, str(target))
    assert "pyarrow could not write labs_v1.parquet (ArrowInvalid)" in caplog.text
    assert "zq-lab-55" not in caplog.text
    assert pd.read_parquet(target)["crp"].tolist() == ["12", "7.5", "zq-lab-55", "3.5"]
