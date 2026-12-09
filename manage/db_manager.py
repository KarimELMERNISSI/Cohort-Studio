"""
The workspace's saved datasets (a Parquet file per version, beside its lineage sidecar) and the cache of the tables of
*Explore > Statistics & correlations*.

**The statistics cache.** The page saves its three tables of a dataset (numerical, categorical, dates) together, so
that a later visit with the same table and the same settings reads them rather than computing them again; it reads
them only when all three are there. A table is saved as ``stats_<type>_<name>.v<format>.<software>.parquet``:

- ``<name>`` is the page's: the dataset's name, a fingerprint of the frame and a hash of the settings that shape the
  tables (``app_pages/home.py``);
- ``<format>`` is ``STATS_FORMAT``. Format 2 keeps each table's index, the names of the variables. The files of format
  1 (``stats_<type>_<name>.parquet``) were written through DuckDB, which drops it, so that a table read back named its
  rows 0, 1, 2: they are never read again;
- ``<software>`` names what computed the table (``utils.environment.environment``: CohortStudio's version, commit and
  code fingerprint, the lock file, Python and the key libraries), so that after an update a table is computed again
  rather than read as the former software computed it.

A table is written whole or not at all, and writing it removes the files of the same name it supersedes (format 1,
another software). *Reset Cache* (on the page) and *Settings > Clear my cached statistics* remove every file of the
cache, with the temporary files of a write that stopped.

The software is named once per process, the first time a table is cached or read. A session open across a change of
the code keeps the store the former code built, and can show the tables the former code computed until the
application is restarted: restart it after a change (with Streamlit's reloading on, a new session also takes it).
Two versions of the application on one workspace (a server of each) compute the tables again at every visit, as each
save removes the other's files.
"""

import contextlib
import glob
import hashlib
import io
import json
import logging
import os
import re
from functools import cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from core.workspace import UserScope, write_atomic
from utils.data_paths import get_datasets_dir, get_stats_dir
from utils.environment import environment
from utils.logging_config import exception_said


def _sql_literal(value: str) -> str:
    """Escape a string for use inside a single-quoted DuckDB literal (COPY ... TO does not bind parameters)."""
    return value.replace("'", "''")


logger = logging.getLogger(__name__)

#: The format of the files that cache Statistics & correlations' tables (the module's text). Format 2 keeps each
#: table's index, the names of the variables; the files of format 1 (no format in their name) were written through
#: DuckDB, which drops it, so a table read back named its rows 0, 1, 2. They are never read again.
STATS_FORMAT = 2
#: The tables of statistics cached for a dataset, in the order the page returns them.
STATS_TYPES = ("numerical", "categorical", "date")


@cache
def _software_key() -> str:
    """Eight hexadecimal digits naming the software that computes the cached tables (the module's text); the same for
    the whole process."""
    described = json.dumps(environment(), sort_keys=True)
    return hashlib.sha256(described.encode("utf-8")).hexdigest()[:8]


def write_parquet(df: pd.DataFrame, path: str) -> None:
    """Write a dataset version: pyarrow keeps the dtypes and the row ids (the ``__row_id`` index); DuckDB
    is the fallback for the rare column pyarrow refuses (the ids then travel as a ``__row_id`` column)."""
    frame = df.copy(deep=False)
    frame.columns = [str(c) for c in frame.columns]
    try:
        frame.to_parquet(path, index=frame.index.name is not None)
        return
    except Exception as exc:
        # the kind alone: pyarrow's text quotes the cell it could not convert
        logger.warning("pyarrow could not write %s (%s); writing it with DuckDB", os.path.basename(path), type(exc).__name__)
    flat = frame.reset_index() if frame.index.name else frame
    con = duckdb.connect()
    try:
        con.register("flat_frame", flat)
        con.execute(f"COPY (SELECT * FROM flat_frame) TO '{_sql_literal(path)}' (FORMAT PARQUET)")
    finally:
        con.close()


class DBManager:
    """Helper class to manage DuckDB connections and data persistence using Parquet with versioning"""
    def __init__(self, db_path: str = ":memory:", scope: UserScope | None = None) -> None:
        # Per-user workspace (audit E4): datasets and statistics live under <DATA_ROOT>/users/<username>/. The
        # session's services pass its user's scope (manage.services); without one (tests, scripts, the command line)
        # the shared directories are used.
        self.scope: UserScope | None = scope
        shared_dir = get_datasets_dir()
        if self.scope is not None:
            self.dataset_dir: str = str(self.scope.datasets_dir())
            self.stats_dir: str = str(self.scope.stats_dir())
        else:
            self.dataset_dir = shared_dir
            self.stats_dir = get_stats_dir()
        # The DuckDB catalog is shared by design (the accounts are manage.iam's).
        self.db_path: str = os.path.join(shared_dir, "cohort_data.duckdb")

        # Don't keep a persistent connection - open/close as needed

    def _get_connection(self):
        """Get a new DuckDB connection."""
        try:
            return duckdb.connect(self.db_path)
        except Exception as e:
            logging.error("Failed to connect to DuckDB: %s", exception_said(e))
            return None

    def _get_next_version(self, base_name: str) -> int:
        """Determines the next version number for a given base name."""
        files = glob.glob(os.path.join(self.dataset_dir, f"{base_name}_v*.parquet"))
        if not files:
            return 1
        versions = []
        for f in files:
            try:
                # Extract version number assuming format name_vX.parquet
                match = re.search(rf"{base_name}_v(\d+)\.parquet", f)
                if match:
                    versions.append(int(match.group(1)))
            except Exception:
                continue
        return max(versions) + 1 if versions else 1

    def save_dataframe(self, df: pd.DataFrame, name: str = "main_data", folder: str | None = None) -> tuple[bool, str]:
        """Persists a pandas DataFrame to a Parquet file via DuckDB (Low level)."""
        con = self._get_connection()
        if con is None:
            return False, "Database connection not available"
        try:
            target_folder = folder if folder else self.dataset_dir
            file_path = os.path.join(target_folder, f"{name}.parquet")
            con.execute(f"COPY (SELECT * FROM df) TO '{_sql_literal(file_path)}' (FORMAT PARQUET)")
            return True, f"Data saved to '{file_path}'"
        except Exception as e:
            return False, str(e)
        finally:
            con.close()

    def save_dataset(self, df: pd.DataFrame, base_name: str = "dataset") -> tuple[bool, str, str | None]:
        """Persists a pandas DataFrame to a versioned Parquet file (row ids and dtypes are kept), in the workspace."""
        try:
            version = self._get_next_version(base_name)
            file_name = f"{base_name}_v{version}"
            file_path = os.path.join(self.dataset_dir, f"{file_name}.parquet")
            write_parquet(df, file_path)
            return True, f"Data saved as '{file_name}'", file_name
        except Exception as e:
            return False, str(e), None

    def load_dataframe(self, name: str = "main_data", folder: str | None = None) -> tuple[pd.DataFrame | None, str]:
        """Loads a Parquet file into a pandas DataFrame via DuckDB (Low level)."""
        con = self._get_connection()
        if con is None:
            return None, "Database connection not available"
        try:
            target_folder = folder if folder else self.dataset_dir
            file_path = os.path.join(target_folder, f"{name}.parquet")
            df = con.execute("SELECT * FROM read_parquet(?)", [file_path]).df()
            return df, f"Data loaded from '{file_path}'"
        except Exception as e:
            return None, f"Failed to load '{name}': {e!s}"
        finally:
            con.close()

    def load_dataset(self, file_name: str) -> tuple[pd.DataFrame | None, str]:
        """
        Loads a Parquet file into a pandas DataFrame via DuckDB.
        
        Parameters:
        -----------
        file_name : str
            The name of the file to load (without extension)
            
        Returns:
        --------
        tuple
            (DataFrame, message) - The loaded DataFrame and a success/error message
        """
        path = os.path.join(self.dataset_dir, f"{file_name}.parquet")
        try:
            return pd.read_parquet(path), f"Data loaded from '{path}'"  # row ids come back as the index
        except FileNotFoundError:
            return None, f"Failed to load '{file_name}': file not found"
        except Exception:
            return self.load_dataframe(file_name)  # files pandas cannot read (DuckDB fallback)
            
    def lineage_path(self, file_name: str) -> str:
        return os.path.join(self.dataset_dir, f"{file_name}.lineage.json")

    def save_lineage(self, file_name: str, lineage: dict[str, Any]) -> None:
        """The lineage sidecar of a saved version (where it comes from: trace, fingerprint, population)."""
        from core.lineage import canonical_json

        path = self.lineage_path(file_name)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(canonical_json(lineage))
        os.replace(tmp, path)

    def load_lineage(self, file_name: str) -> dict[str, Any] | None:
        path = self.lineage_path(file_name)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            logger.warning("Unreadable lineage sidecar: %s", os.path.basename(path))
            return None

    def get_available_datasets(self) -> list[str]:
        """The saved versions of the workspace's datasets, the newest first."""
        files = glob.glob(os.path.join(self.dataset_dir, "*.parquet"))
        # Filter out stats files, temp files, and User DB
        dataset_files = [f for f in files if not os.path.basename(f).startswith("stats_") and not os.path.basename(f).startswith("tmp_") and not os.path.basename(f) == "users.parquet" and not os.path.basename(f) == "users.duckdb"]
        
        # Sort by modification time (newest first)
        dataset_files.sort(key=os.path.getmtime, reverse=True)
        
        return [os.path.basename(f).replace(".parquet", "") for f in dataset_files]

    def _stats_path(self, dataset_name: str, stats_type: str) -> str:
        """Where a table of statistics is cached: its name holds the format and the software (the module's text)."""
        return os.path.join(
            self.stats_dir, f"stats_{stats_type}_{dataset_name}.v{STATS_FORMAT}.{_software_key()}.parquet"
        )

    def save_stats(self, df: pd.DataFrame, dataset_name: str, stats_type: str) -> tuple[bool, str]:
        """Cache a table of statistics with its index, the names of the variables, whole or not at all (another
        session of the user may be reading it), then remove the files of the same name it supersedes. A table that
        cannot be written (pyarrow refuses it, or the file stays held) is not cached: the page, which reads the three
        tables only together, computes them again on the next visit."""
        path = self._stats_path(dataset_name, stats_type)
        frame = df.copy(deep=False)
        frame.columns = [str(c) for c in frame.columns]
        try:
            buffer = io.BytesIO()
            frame.to_parquet(buffer, index=True)
            write_atomic(Path(path), buffer.getvalue(), prefix=f"{os.path.basename(path)}.")
        except Exception as exc:
            # the kind alone: pyarrow's text quotes the cell it could not convert, an OSError's the path
            logger.warning("Statistics not cached (%s)", type(exc).__name__)
            return False, f"Statistics not cached ({type(exc).__name__})"
        current = os.path.basename(path)
        # matched inside the folder, never through its path, whose name may hold a bracket (read as a pattern)
        for older in glob.glob(f"stats_{stats_type}_{glob.escape(dataset_name)}.*", root_dir=self.stats_dir):
            # format 1, or another software's; never a write in progress (its .tmp)
            if older != current and older.endswith(".parquet"):
                with contextlib.suppress(OSError):  # held by a reader: the next clearing removes it
                    os.remove(os.path.join(self.stats_dir, older))
        return True, f"Statistics saved to '{path}'"

    def load_stats(self, dataset_name: str, stats_type: str) -> tuple[pd.DataFrame | None, str]:
        """A cached table of statistics, with its index; None when there is none or it cannot be read."""
        path = self._stats_path(dataset_name, stats_type)
        if not os.path.exists(path):
            return None, f"No cached statistics at '{path}'"
        try:
            return pd.read_parquet(path), f"Statistics loaded from '{path}'"
        except Exception as exc:
            return None, f"Failed to read '{path}' ({type(exc).__name__})"

    def remove_cached_stats(self, dataset_name: str | None = None) -> int:
        """Delete files of the statistics cache, the temporary files of a write that stopped included: a dataset's,
        every table under every fingerprint and settings the page named it with, in every format; or, without a
        name, every one. Returns how many were removed: a file in use or already gone is left out of the count (the
        cache is rebuilt on demand).

        A dataset's name also takes the files of a dataset whose name continues it with a dot or a double underscore
        (``trial_v1.5``, ``trial_v1__sub``) and, on Windows, of one that differs from it only by case: cache files,
        computed again at the next visit. A stricter match would miss the files named before the settings were part
        of the page's names (``<dataset>__<fingerprint>``)."""
        if dataset_name is None:
            patterns = ["stats_*.parquet", "stats_*.tmp"]
        else:
            name = glob.escape(dataset_name)
            # the type spelled out: "stats_*_x__*" would also take the files of a dataset named "cohort_x"
            patterns = [f"stats_{kind}_{name}{rest}" for kind in STATS_TYPES for rest in ("__*", ".*")]
        removed = 0
        for pattern in patterns:
            # matched inside the folder, never through its path, whose name may hold a bracket (read as a pattern)
            for found in glob.glob(pattern, root_dir=self.stats_dir):
                try:
                    os.remove(os.path.join(self.stats_dir, found))
                    removed += 1
                except OSError:
                    pass  # in use, or already gone
        return removed

    def clear_stats(self, dataset_name: str) -> tuple[bool, str]:
        """Delete a dataset's cached statistics (``remove_cached_stats``), to force recalculation."""
        return True, f"Cleared {self.remove_cached_stats(dataset_name)} cached statistics file(s)."

    def clear_all_stats(self) -> tuple[bool, str]:
        """Delete every file of the statistics cache (``remove_cached_stats``)."""
        return True, f"Cleared {self.remove_cached_stats()} cached statistics file(s)."
