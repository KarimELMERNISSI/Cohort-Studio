import html
import io
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import pyplot as plt
from rapidfuzz import fuzz

import biostats.reduction as rd
import enrich.external_data as eed
from app_pages.enrichment_derived import render_derived_variables
from app_pages.enrichment_mi import render_multiple_imputation
from core.expressions import WorkerUnavailable
from core.population import PopulationResult, catalogue
from core.registry import as_code
from enrich.derived import recomputed
from enrich.formulas import (
    CARET_IS_NOT_A_POWER,
    NOT_ROW_WISE,
    FormulaTrial,
    evaluate_formula_safely,
    extract_constant_value,
    far_outside,
    formula_from_model,
    numeric_summary,
    other_rows,
    read_formula,
    try_formula,
    validate_and_extract_columns_ast,
    validate_variable_name,
)
from enrich.imputation_service import (
    describe_formula_fill,
    fill_with_formula,
    formula_inputs,
    left_missing,
)
from enrich.transformation_logic import (
    LOG_PLUS_ONE,
    RANDOM_STATE,
    apply_variable_transformation,
    transformation_label,
)
from graph.builders.formula import build_formula_graph
from graph.model import RenderOptions
from graph.renderers.graphviz import GraphvizGraphRenderer
from ingest.analyzer import DataAnalyzer
from ingest.dates import detect, recorded_formats
from ingest.loaders import UPLOAD_TYPES
from manage.ai_payload import column_kinds, column_profile
from manage.rag_computed_vars import LIBRARY_NOT_SEARCHED
from manage.snapshots import folders as snapshot_folders
from manage.snapshots import save as save_snapshot_to
from ui.components import error_card, linked_tabs, no_dataset
from ui.components.csv_options import csv_options
from ui.components.staging import render_draft_banner
from ui.components.text import plain
from ui.graph_view import current_theme, render_graph
from ui.preferences import import_dayfirst
from ui.session_scope import get_current_scope
from ui.state import get_state
from ui.waiting import computing
from utils.data_paths import get_traces_dir
from utils.export_utils import to_excel
from utils.multipage import _load_excel_with_selection, get_file_hash, load_bytes, load_dataframe
from utils.optional import available_methods, method_available, missing_methods_message


def _workspace_path(path_text: str) -> str:
    """Only files inside the signed-in user's workspace may be referenced by path (audit E4)."""
    scope = get_current_scope()
    if scope is None:  # pages are behind sign-in: without a user there is no workspace to read from
        raise ValueError("Sign in to reference a file of your workspace by its path.")
    return str(scope.resolve_within(path_text))


def _artifact_dir(session_id: str) -> str:
    scope = get_current_scope()
    path = str(scope.artifacts_dir(session_id)) if scope else os.path.join(get_traces_dir(), "artifacts", session_id)
    os.makedirs(path, exist_ok=True)
    return path


logger = logging.getLogger(__name__)

# Note: DataTransformationEngine class was removed (dead code)
# See git history if needed

def _handle_multisheet_inline(uploaded_file, key_prefix: str) -> pd.DataFrame | None:
    """Handle multi-sheet Excel files inline with a selection UI.
    
    Persists the loaded DataFrame in session state so it survives Streamlit re-runs.
    Returns the loaded DataFrame, or None if the user hasn't made a selection yet.
    """
    # Check if we already loaded data for this prefix — return it immediately
    cache_key = f"{key_prefix}_loaded_df"
    if cache_key in st.session_state and st.session_state[cache_key] is not None:
        st.success(f"Multi-sheet data loaded ({st.session_state[cache_key].shape[0]} rows × {st.session_state[cache_key].shape[1]} columns)")
        return st.session_state[cache_key]
    
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()
    uploaded_file.seek(0)
    
    xls = pd.ExcelFile(io.BytesIO(file_bytes), engine='openpyxl')
    sheet_names = xls.sheet_names
    
    st.markdown(f"**{len(sheet_names)} sheets detected:** {', '.join(sheet_names)}")
    
    load_mode = st.radio(
        "How would you like to load this file?",
        ["Load a single sheet", "Merge multiple sheets"],
        key=f"{key_prefix}_load_mode",
        horizontal=True
    )
    
    if load_mode == "Load a single sheet":
        selected_sheet = st.selectbox(
            "Select sheet to load",
            sheet_names,
            key=f"{key_prefix}_single_sheet"
        )
        if st.button("Load Sheet", key=f"{key_prefix}_btn_load_single"):
            df = _load_excel_with_selection(file_bytes, sheet_names, [selected_sheet])
            if df is not None:
                st.session_state[cache_key] = df
            return df
    else:
        selected_sheets = st.multiselect(
            "Select sheets to merge",
            sheet_names,
            default=sheet_names,
            key=f"{key_prefix}_multi_sheet"
        )
        if len(selected_sheets) >= 2:
            # Find common columns across selected sheets
            try:
                common_cols = None
                for s in selected_sheets:
                    cols = set(pd.read_excel(io.BytesIO(file_bytes), sheet_name=s, nrows=0, engine='openpyxl').columns)
                    common_cols = cols if common_cols is None else common_cols & cols
                common_cols = sorted(common_cols) if common_cols else []
            except Exception:
                common_cols = []
            
            if common_cols:
                merge_key = st.selectbox(
                    "Select merge key (row ID column)",
                    common_cols,
                    key=f"{key_prefix}_merge_key"
                )
            else:
                st.warning("No common columns found. Sheets will be concatenated vertically.")
                merge_key = None
            
            if st.button("Merge & Load Sheets", key=f"{key_prefix}_btn_merge"):
                df = _load_excel_with_selection(file_bytes, sheet_names, selected_sheets, merge_key)
                if df is not None:
                    st.session_state[cache_key] = df
                return df
        elif len(selected_sheets) == 1:
            st.info("Select at least 2 sheets to merge, or switch to single-sheet mode.")
        else:
            st.info("Please select at least one sheet.")
    return None


def handle_main_data_upload() -> pd.DataFrame | None:
    """The main dataset of the enrichment: the session dataset with the Enrich draft applied.

    Datasets are loaded from Data > Import or the sidebar (AppState.set_dataset), so every load starts a
    trace; this page no longer reads files of its own.
    """
    frame = get_state().draft_frame()
    if frame is None:
        no_dataset()
        return None
    st.success("Main dataset: the current dataset, with the changes of the Enrich draft.")
    return frame

def handle_enrichment_data_upload() -> pd.DataFrame | str | None:
    """Handle the upload or path input for the enrichment dataset."""
    upload_method = st.radio("Choose upload method for Enrichment Dataset:", ["Upload File", "Enter File Path"], key='enrichment_data_method')
    
    if upload_method == "Upload File":
        uploaded_file = st.file_uploader(
            "Drag and drop your enrichment dataset here",
            type=UPLOAD_TYPES,
            key='enrichment_data_uploader'
        )
        if uploaded_file is not None:
            try:
                st.write(f"file_name: {uploaded_file.name}")
                file_path = uploaded_file.name
                
                # Save to artifacts if session is active
                if 'transformation_manager' in st.session_state and st.session_state.transformation_manager.session_id:
                    session_id = st.session_state.transformation_manager.session_id
                    artifact_dir = _artifact_dir(session_id)
                    
                    # Create a safe filename
                    safe_name = "".join([c for c in uploaded_file.name if c.isalnum() or c in (' ', '.', '_', '-')]).strip()
                    saved_path = os.path.join(artifact_dir, safe_name)
                    
                    # Save the file
                    uploaded_file.seek(0)
                    with open(saved_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Use the saved path as the file_path for the trace
                    file_path = saved_path
                    uploaded_file.seek(0) # Reset for loading

                # a text file: the delimiter and decimal separator, detected and changeable (recorded for the replay)
                options = csv_options(uploaded_file.getvalue(), uploaded_file.name, key="enrichment_upload_read")
                result = load_dataframe(uploaded_file, options)
                
                # Handle multi-sheet Excel
                if isinstance(result, dict) and result.get("__multi_sheet__"):
                    df = _handle_multisheet_inline(uploaded_file, "enrichment_data")
                    if df is None:
                        return None, None  # User hasn't selected yet
                else:
                    df = result
                
                if df is not None:
                    _record_checksum(df, uploaded_file.getvalue())
                    current_file_hash = get_file_hash(uploaded_file)
                    
                    if 'last_enrichment_file_hash' not in st.session_state or \
                       current_file_hash != st.session_state['last_enrichment_file_hash']:
                        st.session_state['last_enrichment_file_hash'] = current_file_hash
                        # Clear any stale multi-sheet cache from a previous file
                        st.session_state.pop('enrichment_data_loaded_df', None)
                        st.success("Enrichment dataset successfully loaded from upload.")
                    return df, file_path
            except Exception as e:
                st.error(f"Error loading file: {plain(e, limit=500)}")
                return None, None
    else:
        # Get folder path and file name from user input
        folder_path = st.text_input("Enter folder path for the enrichment dataset:", key='enrichment_folder_path')
        file_name = st.text_input("Enter file name for the enrichment dataset:", key='enrichment_data_name')

        # Dynamically set file_path based on folder_path and file_name
        file_path = os.path.join(folder_path, file_name) if folder_path and file_name else ""

        # Display file path input field with computed value
        file_path_input = st.text_input("Enter file path for the enrichment dataset:", value=file_path, key='enrichment_data_path')
        if file_path_input:
            try:
                path = _workspace_path(file_path_input)
                with open(path, "rb") as handle:
                    data = handle.read()
                options = csv_options(data, path, key="enrichment_path_read")
                # the bytes checksummed are the ones parsed; the step records the file read, not the name box
                df = _record_checksum(load_bytes(data, os.path.basename(path), options), data)
                st.success("Enrichment dataset successfully loaded from provided path.")
                return df, path
            except Exception as e:
                st.error(f"Error loading file: {plain(e, limit=500)}")
                return None, None
    return None, None


_FILE_ROWS_WORDS = {
    "first": "One row each: the first the file holds for it",
    "last": "One row each: the last the file holds for it",
    "all": "Every matching row: the row of the dataset repeated once per row of the file (a long table)",
}


def file_rows_choice(main_df: pd.DataFrame, enrichment_df: pd.DataFrame, left_ids, right_ids, strategy: str) -> str | None:
    """
    How many rows of the file each row of the dataset takes (enrich.external_data.FILE_ROWS). When the file repeats
    an identifier, the merge would repeat rows of the dataset, which the analyses would count as participants: the
    page says how many and asks; None until the user chooses. A file with one row per identifier merges as "unique"
    (checked by the merge); one that repeats only identifiers no row of the dataset holds merges as "all", which
    takes one row of the file for each row of the dataset all the same: the merge's check covers every identifier of
    the file, so "unique" would refuse it.
    """
    if strategy not in ("left", "right", "outer", "inner") or not left_ids:
        return "all"
    check = eed.key_check(main_df, enrichment_df, left_ids, right_ids)
    if check is None:  # the identifiers cannot be compared: the merge says why
        return "all"
    if check.rows_without_key:
        n = check.rows_without_key
        st.info(
            f"{'1 row' if n == 1 else f'{n:,} rows'} of the dataset {'has' if n == 1 else 'have'} no identifier: "
            f"{'it takes' if n == 1 else 'they take'} nothing from the file (a missing identifier matches no other).",
            icon=":material/info:",
        )
    if not check.repeats:
        return "unique" if check.file_keys_repeated == 0 else "all"
    rows, keys, more = check.rows_repeated, check.file_keys_repeated, check.rows_added
    st.warning(
        f"{'1 row' if rows == 1 else f'{rows:,} rows'} of the dataset "
        f"{'matches' if rows == 1 else 'match'} more than one row of the file "
        f"({'1 identifier' if keys == 1 else f'{keys:,} identifiers'} repeated in the file). Merged as they are, "
        f"the file's repeats would add {'1 row' if more == 1 else f'{more:,} rows'}, which the analyses would count "
        "as participants."
    )
    st.caption(
        "Repeated measurements usually need one value per participant defined against the index date (the last "
        "before inclusion, say) or a summary of them, not a row picked by its place in the file."
    )
    return st.radio(
        "Rows of the file for each row of the dataset",
        options=list(_FILE_ROWS_WORDS),
        format_func=_FILE_ROWS_WORDS.__getitem__,
        index=None,
        key="enrich_file_rows",
        help="The first and the last follow the order of the file's rows, unless a column of dates orders them "
        "(asked below when the file holds dates).",
    )


def _file_dates(enrichment_df: pd.DataFrame) -> dict[str, dict]:
    """
    The file's columns of dates, and how each is read: its date cells as they are; a text column whose values decide
    its format and the order of day and month (Date checks' detection; none with two-digit years or Excel serials).
    """
    dayfirst = bool((enrichment_df.attrs.get("parse_options") or {}).get("dayfirst"))
    found: dict[str, dict] = {}
    for column in enrichment_df.columns:
        values = enrichment_df[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            if getattr(values.dt, "tz", None) is None:
                found[str(column)] = {"format": None}
            continue
        if not (pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values)):
            continue
        how = detect(values, dayfirst=dayfirst, name=str(column))
        if (
            how.decided
            and how.format not in (None, "excel_serial")
            and not how.two_digit_years
            and how.order_source in ("", "data")
        ):
            found[str(column)] = {"format": how.format}
    return found


def file_rows_order(enrichment_df: pd.DataFrame, file_rows: str | None) -> dict | None:
    """
    Which of a participant's rows of the file is the first or the last: by its place in the file (None, as before), or
    by a column of dates of the file, the earliest or the latest ({"column", "format"}, recorded with the merge).
    """
    if file_rows not in ("first", "last"):
        return None
    dated = _file_dates(enrichment_df)
    if not dated:
        return None
    word = "earliest" if file_rows == "first" else "latest"
    column = st.selectbox(
        f"Which row is the {file_rows}",
        [None, *dated],
        format_func=lambda c: "By its place in the file" if c is None else f"The {word} {c}",
        key="enrich_file_rows_order",
        help=f"Each row of the dataset takes the row of the file with the {word} date in this column; rows on the "
        "same date in the file's order, a row without a date only when none has one. Recorded with the merge.",
    )
    return None if column is None else {"column": column, **dated[column]}


def _merged(enriched_df: pd.DataFrame | None, main_df: pd.DataFrame, file_df: pd.DataFrame | None = None) -> bool:
    """Whether the merge ran (it returns the dataset unchanged when it could not), said on the page either way."""
    if enriched_df is None or enriched_df is main_df:
        if file_df is not None and file_df.empty:
            st.error("The merge could not be done: the file holds no rows.")
        else:
            st.error(
                "The merge could not be done: check that the identifiers hold the same kind of values in both files "
                "(numbers in one and text in the other never match)."
            )
        return False
    counts = enriched_df.attrs.get("join_counts") or {}
    said = [f"{counts['rows_before']:,} rows before, {counts['rows_after']:,} after"] if counts else []
    words = {
        "main_rows_repeated": "rows of the dataset repeated",
        "rows_added": "rows added from the file",
        "main_rows_dropped": "rows of the dataset left out",
        "file_rows_left_out": "rows of the file left out (one per identifier)",
        "main_rows_without_key": "rows of the dataset without an identifier (nothing from the file)",
        "main_rows_unmatched": "rows of the dataset matched no row of the file (nothing from it)",
    }
    if counts.get("main_rows_dropped"):  # an inner or right merge left them out: said once, as left out
        words.pop("main_rows_unmatched")
    said += [f"{counts[key]:,} {text}" for key, text in words.items() if counts.get(key)]
    keyed = counts.get("rows_before", 0) - counts.get("main_rows_without_key", 0)
    if keyed and counts.get("main_rows_unmatched", 0) >= keyed:
        st.warning(
            f"No row of the dataset matched a row of the file ({'; '.join(said)}): check that the identifiers are "
            "written the same way in both files (the same codes, dates in the same order). Discard the draft to undo."
        )
        return True
    st.success("Enrichment completed" + (f": {'; '.join(said)}." if said else "."))
    return True


def _date_formats(main_df: pd.DataFrame, enrichment_df: pd.DataFrame) -> dict:
    """
    How the file's columns named as the dataset's date columns are read (enrich.external_data.date_key_formats): the
    shape of their own values, the order of day and month from the format Date checks recorded for the dataset's
    column, else the import's setting. Date checks commits its conversions: the trace holds them, the draft never.
    """
    state = get_state()
    ref = state.dataset
    dayfirst = (
        bool(ref.parse.dayfirst)
        if ref is not None and ref.parse is not None
        else import_dayfirst()
    )
    recorded = recorded_formats(state.transformation_manager.history)
    return eed.date_key_formats(main_df, enrichment_df, recorded, dayfirst=dayfirst)


FILE_HASH = "file_hash"  # an enrichment table's attrs: the checksum of the bytes it was read from


def _record_checksum(df, data: bytes):
    """
    The checksum of the bytes an enrichment table was read from (``sha256:<hex>``: an upload, or the file entered by
    its path), carried by the table (its attrs, as its parse options) into the merge's params: a file found later
    under the recorded name that holds other bytes (a corrected export uploaded since) is then named by the replay,
    never merged silently.
    """
    from core.state import file_checksum

    if isinstance(df, pd.DataFrame):
        df.attrs[FILE_HASH] = file_checksum(data)
    return df


def configure_enrichment(main_df: pd.DataFrame, enrichment_df: pd.DataFrame, enrichment_file_path: str) -> pd.DataFrame | None:
    """Configure and perform the data enrichment."""
    st.subheader("Enrichment Configuration")
    
    # Configuration form
    enrichment_name = st.text_input(
        "Enrichment Name", 
        "New Enrichment",
        help="Give a name to this enrichment configuration"
    )

    input_file_folder = st.text_input(
        "Input File Folder", 
        "./data/enrichment/",
        help="Give the path of the folder containing the data file"
    )

    input_file = st.text_input(
        "Input File Name", 
        enrichment_file_path,
        help="Give the name of the data file"
    )
    
    add_choice = st.radio(
        "What do you want to add?",
        ["Columns", "Rows"],
        help="Choose how to augment the datasets",
        horizontal=True
    )
    if add_choice == 'Columns':
        strategy = st.selectbox(
            "Join Strategy",
            ["left", "right", "outer", "inner", "cross"],
            help="Select how to join the datasets"
        )
    else:
        strategy = "rows"
    
    # Display strategy explanation
    strategy_explanations = {
        "left": ":grey_question: Keep all rows from main dataset, only matching rows from enrichment dataset",
        "right": ":grey_question: Keep all rows from enrichment dataset, only matching rows from main dataset",
        "outer": ":grey_question: Keep all rows from both datasets",
        "inner": ":grey_question: Keep only rows that match in both datasets",
        "cross": ":grey_question: Create all possible combinations of rows",
        "rows": ":grey_question: Stack the rows from both datasets"
    }
    st.info(strategy_explanations[strategy])

    # Select conflict resolution strategy
    conflict_resolution = st.selectbox(
        "Conflict Resolution",
        ['keep', 'replace', 'ignore'],
        index=0,
        help="Choose how to handle columns with the same name in the datasets: \
            'keep' to append suffixes to duplicates, 'replace' to overwrite with enrichment data, \
            'ignore' to keep original data columns."
    )
    
    row_id_approach = st.radio(
        "Row Identifier Approach",
        ["Common Row Identifier", "Distinct Row Identifiers"],
        help="Choose how to match rows between datasets",
        horizontal=True
    )
    
    enriched_df = None
    
    if row_id_approach == "Common Row Identifier":
        common_columns = list(set(main_df.columns) & set(enrichment_df.columns))
        if not common_columns:
            st.warning("No common columns found between datasets!")
            return None
        
        # date keys read as Date checks read the dataset's (the replay of the step does the same)
        enrichment_df = eed.align_date_keys(main_df, enrichment_df, _date_formats(main_df, enrichment_df))

        identifier = st.multiselect(
            "Select Common Row Identifier",
            options=common_columns,
            help="Choose the column that exists in both datasets"
        )
        file_rows = file_rows_choice(main_df, enrichment_df, identifier, identifier, strategy)
        order_by = file_rows_order(enrichment_df, file_rows)

        if st.button("Perform Enrichment", disabled=file_rows is None):
            try:
                # Ensure right_identifier is a set for compatibility with the subtraction operation
                identifier_set = {identifier} if isinstance(identifier, str) else set(identifier)

                # Compute additional columns, in the enrichment table's order (as the replay does)
                additional_columns = [c for c in enrichment_df.columns if c not in identifier_set]

                enriched_df = eed.add_data(
                    df=main_df, additional_df=enrichment_df,
                    left_id_names=identifier, right_id_names=identifier,
                    additional_cols=additional_columns,
                    strategy=strategy,
                    conflict_resolution=conflict_resolution,
                    file_rows=file_rows, missing_keys="never", order_by=order_by)

                if _merged(enriched_df, main_df, enrichment_df):
                    # Save snapshot
                    snapshot_path = save_snapshot(enriched_df, "enrichment")
                    params = {
                        "enrichment_file_path": get_state().recorded_path(enrichment_file_path),
                        "file_hash": enrichment_df.attrs.get(FILE_HASH),
                        "parse_options": enrichment_df.attrs.get("parse_options"),
                        "strategy": strategy,
                        "conflict_resolution": conflict_resolution,
                        "identifier": identifier,
                        "add_choice": add_choice,
                        "file_rows": file_rows,
                        "order_by": order_by,
                        "missing_keys": "never",
                        "date_formats": enrichment_df.attrs.get("date_formats") or {},
                        "retained_main_columns": [str(c) for c in main_df.columns],
                        "retained_enrichment_columns": [str(c) for c in enrichment_df.columns],
                        "join_counts": enriched_df.attrs.get("join_counts"),
                    }
                    # Into the Enrich draft; traced when the draft is applied (AppState, audit E10)
                    get_state().stage(enriched_df, "enrichment", params, "Enriched with external data",
                                      output_dataset_path=snapshot_path)
                else:
                    enriched_df = None
            except Exception as e:
                st.error(f"Error performing enrichment: {plain(e, limit=500)}")
    else:
        col1, col2 = st.columns(2)
        
        # date keys read as Date checks read the dataset's (the replay of the step does the same)
        enrichment_df = eed.align_date_keys(main_df, enrichment_df, _date_formats(main_df, enrichment_df))

        with col1:
            left_identifier = st.multiselect(
                "Select Main Dataset Row Identifier",
                options=main_df.columns,
                help="Choose the column from main dataset"
            )
        with col2:
            right_identifier = st.multiselect(
                "Select Enrichment Dataset Row Identifier",
                options=enrichment_df.columns,
                help="Choose the column from enrichment dataset"
            )
        file_rows = file_rows_choice(main_df, enrichment_df, left_identifier, right_identifier, strategy)
        order_by = file_rows_order(enrichment_df, file_rows)

        if st.button("Perform Enrichment", disabled=file_rows is None):
            try:
                # Ensure right_identifier is a set for compatibility with the subtraction operation
                right_identifier_set = {right_identifier} if isinstance(right_identifier, str) else set(right_identifier)

                # Compute additional columns, in the enrichment table's order (as the replay does)
                additional_columns = [c for c in enrichment_df.columns if c not in right_identifier_set]

                enriched_df = eed.add_data(
                    df=main_df, additional_df=enrichment_df,
                    left_id_names=left_identifier, right_id_names=right_identifier,
                    additional_cols=additional_columns,
                    strategy=strategy,
                    conflict_resolution=conflict_resolution,
                    file_rows=file_rows, missing_keys="never", order_by=order_by)

                save_enrichment_config(enrichment_name=enrichment_name,
                                       strategy=strategy,
                                       input_file_folder=input_file_folder,
                                       input_file=input_file,
                                       left_identifier=left_identifier,
                                       right_identifier=right_identifier,
                                       additional_columns=additional_columns,
                                       conflict_resolution=conflict_resolution
                                       )
                if _merged(enriched_df, main_df, enrichment_df):
                    snapshot_path = save_snapshot(enriched_df, "enrichment")
                    params = {
                        "enrichment_file_path": get_state().recorded_path(enrichment_file_path),
                        "file_hash": enrichment_df.attrs.get(FILE_HASH),
                        "parse_options": enrichment_df.attrs.get("parse_options"),
                        "strategy": strategy,
                        "conflict_resolution": conflict_resolution,
                        "left_id_names": left_identifier,
                        "right_id_names": right_identifier,
                        "add_choice": add_choice,
                        "file_rows": file_rows,
                        "order_by": order_by,
                        "missing_keys": "never",
                        "date_formats": enrichment_df.attrs.get("date_formats") or {},
                        "retained_main_columns": [str(c) for c in main_df.columns],
                        "retained_enrichment_columns": [str(c) for c in enrichment_df.columns],
                        "join_counts": enriched_df.attrs.get("join_counts"),
                    }
                    get_state().stage(enriched_df, "enrichment", params, "Enriched with external data",
                                      output_dataset_path=snapshot_path)
                else:
                    enriched_df = None
            except Exception as e:
                st.error(f"Error performing enrichment: {plain(e, limit=500)}")
    
    return enriched_df


def display_category_box(title, columns):
    """
    Display a box containing column names for a specific category.

    Parameters:
    -----------
    title : str
        The title of the category box.
    columns : list
        List of column names to display.
    """
    if len(columns)>0:
        st.markdown(
            f"""
            <div style="border: 1px solid #ccc; padding: 10px; border-radius: 5px; margin-bottom: 10px;">
                <h4 style="margin: 0; padding: 0; color: #333;">{html.escape(str(title))} ({len(columns)} column(s))</h4>
                <p style="margin: 0; color: #666;">{html.escape(', '.join(map(str, columns)))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def display_results(enriched_df: pd.DataFrame, title: str=None ,key_base='k'):
    """Display the results of the enrichment process."""

    # Preview the enriched dataset
    if title is not None:
        st.subheader(title)
    st.dataframe(enriched_df.head(), width='stretch')
    
    # Column information
    st.subheader("Columns Information")
    # Analyze the dataset using DataAnalyzer
    enr_analyzer = DataAnalyzer(enriched_df)
    column_categories = {
                "Quantitative: Columns with numerical quantitative data": sorted(enr_analyzer.numeric_cols),
                "Binary: Columns with 2 unique values (e.g., 0/1 or Yes/No)": sorted(enr_analyzer.binary_cols),
                "Non Binary Low-Cardinality Numeric: Numerical columns with few distinct values": sorted(enr_analyzer.non_binary_low_cardinality_numeric_cols),
                "Categorical: Columns with non-numerical data": sorted(enr_analyzer.categorical_cols),
                "High-Cardinality Categorical: Categorical columns with many unique values (e.g., id)": sorted(enr_analyzer.high_cardinality_cat_cols),
                "Date: Columns containing date or time data": sorted(enr_analyzer.date_cols),
                "Time Delta: Columns containing time interval data (e.g., age or period)": sorted(enr_analyzer.timedelta_cols)
            }
    for category, columns in column_categories.items():
        display_category_box(category, columns)

    col1, col2 = st.columns(2)
    with col1:
        # Download button
        st.download_button(
            label="Download Enriched Dataset",
            key= f"{key_base}_dl_bt",
            data=to_excel(enriched_df),
            file_name=f"{key_base}_dataset.xlsx",
            mime="text/xlsx",
            width='stretch'
        )
    
    with col2:
        # Save to session state and persist automatically
        if st.button("Use This Dataset for Further Analysis", width='stretch', key=f"{key_base}_save_bt",):
            state = get_state()
            applied, apply_msg = state.commit_staging()  # the Enrich draft becomes the dataset (traced)
            if not applied:
                st.warning(apply_msg)
                return
            st.success(apply_msg)

            # Automatic persistence
            if 'db_manager' in st.session_state:
                # Determine a base name based on context
                base_name = "cohort_data" 
                if "external" in key_base: base_name = "enriched_data"
                elif "imputation" in key_base: base_name = "imputed_data"
                elif "new_variables" in key_base: base_name = "calculated_data"
                
                success, msg, saved_name = state.save_version(base_name)
                if success:
                    
                    # Save a copy of the transformation trace next to the session traces (in the user's workspace)
                    if 'transformation_manager' in st.session_state:
                        saved, trace_msg = st.session_state.transformation_manager.save_trace(f"{saved_name}_trace.json")
                        if saved:
                            st.info(trace_msg)
                        else:
                            st.warning(f"The transformation trace could not be saved: {trace_msg}")

                    st.success(f"Dataset saved as {saved_name}: the analyses now read it.")
                else:
                    st.error(f"Failed to save dataset: {msg}")
            else:
                 st.success("Dataset loaded to session (Persistence unavailable)!")


def display_external_data_results(enriched_df: pd.DataFrame, filtered_main_data: pd.DataFrame):
    """Display the results of the enrichment process."""
    st.subheader("Enrichment Results")
    
    # Display metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Total Rows", value=len(enriched_df), delta=len(enriched_df)-len(filtered_main_data))
    with col2:
        st.metric("Total Columns", len(enriched_df.columns), delta=len(enriched_df.columns)-len(filtered_main_data.columns))
    # Preview the enriched dataset
    display_results(enriched_df=enriched_df, title="Enriched Dataset Preview", key_base="external_data")


def display_new_variables_results(enriched_df: pd.DataFrame, main_data: pd.DataFrame):
    """Display the results of the enrichment process."""
    st.subheader("Enrichment Results")
    
    # Display metrics
    col1, col2 = st.columns([1,3],vertical_alignment='center')
    with col1:
        st.metric(label="Total Columns", value=len(enriched_df.columns), delta=len(enriched_df.columns)-len(main_data.columns))
    with col2:
        st.write(list(set(enriched_df.columns) - set(main_data.columns)))
        
    # Preview the enriched dataset
    display_results(enriched_df=enriched_df, title="Enriched Dataset Preview", key_base="new_variables")


def display_imputation_results(imputed_data: pd.DataFrame, main_data: pd.DataFrame, cols_per_row: int = 8):
    """Display the results of the enrichment process."""
    st.subheader("Imputation Results")
    
    # List to hold column metrics
    columns = imputed_data.columns.tolist()

    # Iterate over columns in chunks based on the number of columns per row
    for i in range(0, len(columns), cols_per_row):
        # Create a row of columns
        cols = st.columns(cols_per_row)
        
        # Fill each column in the row with a metric
        for j, column in enumerate(columns[i:i + cols_per_row]):
            # Calculate non-null counts for the column
            total_non_null_imputed = int(imputed_data[column].notna().sum())
            total_non_null_main = int(main_data[column].notna().sum()) if column in main_data.columns else 0
            delta_non_null = total_non_null_imputed - total_non_null_main

            # Display metric
            cols[j].metric(
                label=f"{column} Non-Null",
                value=total_non_null_imputed,
                delta=delta_non_null  # Conversion handled by int()
            )
        
    # Preview the enriched dataset
    display_results(enriched_df=imputed_data, title="Imputed Dataset Preview", key_base="imputation")


def save_enrichment_config(enrichment_name: str, strategy: str, 
                         input_file_folder: str = "./data/enrichment/",
                         input_file: str = None,
                         identifier: str = None, 
                         left_identifier: str = None, 
                         right_identifier: str = None,
                         additional_columns: str = None,
                         conflict_resolution: str = None
                         ):
    """Save the enrichment configuration to session state."""
    if 'config' not in st.session_state:
        st.session_state.config = {'data_enrichments': {}}
    
    enrichment_config = {
        "STRATEGY": strategy,
        "INPUT_FILES_FOLDER": input_file_folder,
        "INPUT_FILE": input_file,
        "CONFLICT_RESOLUTION": conflict_resolution
    }

    if additional_columns is not None:
        enrichment_config["ADDITIONAL_COLUMNS"] = additional_columns
    
    if identifier:
        enrichment_config["COMMON_ROW_IDENTIFIER"] = identifier
    else:
        enrichment_config["LEFT_ROW_IDENTIFIER"] = left_identifier
        enrichment_config["RIGHT_ROW_IDENTIFIER"] = right_identifier
    
    st.session_state.config['data_enrichments'][enrichment_name] = enrichment_config


# Convert DataFrame to Excel for download using openpyxl


def calculate_prefix_score(input_token: str, column_name: str) -> float:
    """
    Calculate a score based on how well the input matches the beginning of the column name.
    
    Parameters:
    -----------
    input_token : str
        The user's input token
    column_name : str
        The column name to compare against
        
    Returns:
    --------
    float
        Prefix matching score between 0 and 1
    """
    input_lower = input_token.lower()
    col_lower = column_name.lower()
    
    # Perfect prefix match
    if col_lower.startswith(input_lower):
        return 1.0
    
    # Calculate longest common prefix
    common_prefix_length = 0
    for i in range(min(len(input_lower), len(col_lower))):
        if input_lower[i] == col_lower[i]:
            common_prefix_length += 1
        else:
            break
    
    # Return score based on prefix match quality
    if common_prefix_length == 0:
        return 0.0
    return common_prefix_length / len(input_lower)


def calculate_similarity_score(input_token: str, column_name: str) -> int:
    """
    Calculate a similarity score between input token and column name with
    prefix-weighted scoring and length-aware adjustments.
    
    Parameters:
    -----------
    input_token : str
        The user's input token
    column_name : str
        The column name to compare against
        
    Returns:
    --------
    int
        Adjusted similarity score
    """
    input_len = len(input_token)
    col_len = len(column_name)
    
    # Convert both to lowercase for comparison
    input_lower = input_token.lower()
    col_lower = column_name.lower()
    
    # Calculate base similarity scores
    ratio = fuzz.ratio(input_lower, col_lower)
    partial_ratio = fuzz.partial_ratio(input_lower, col_lower)
    token_sort_ratio = fuzz.token_sort_ratio(input_lower, col_lower)
    
    # Calculate prefix score (0 to 1)
    prefix_score = calculate_prefix_score(input_lower, col_lower)
    
    # Weight the scores (giving more weight to prefix matches)
    prefix_weight = 0.4  # 40% of the score comes from prefix matching
    fuzzy_weight = 0.6   # 60% from fuzzy matching
    
    # Calculate weighted fuzzy score
    fuzzy_score = max(ratio, partial_ratio, token_sort_ratio)
    
    # Combine scores with weights
    base_score = (prefix_score * 100 * prefix_weight) + (fuzzy_score * fuzzy_weight)
    
    # Apply length-based adjustments
    if col_len < input_len:
        # Penalize columns shorter than input unless it's an exact match
        if input_lower.startswith(col_lower):
            base_score = base_score * 0.9  # Small penalty for exact prefix match
        else:
            base_score = base_score * 0.5  # Heavy penalty for shorter non-matching columns
    
    # Penalize very short column names (less than 2 characters)
    if col_len <= 2:
        if not (input_lower == col_lower):  # Don't penalize exact matches
            base_score = base_score * 0.6
    
    # Additional penalty for single-character columns that don't exactly match
    if col_len == 1 and input_lower != col_lower:
        base_score = base_score * 0.3
    
    # Bonus for exact word beginnings in multi-word columns
    if "_" in col_lower or " " in col_lower:
        words = col_lower.replace("_", " ").split()
        if any(word.startswith(input_lower) for word in words):
            base_score = min(base_score * 1.2, 100)  # 20% bonus, capped at 100
    
    return int(base_score)


def tokenize_formula(formula: str) -> list[str]:
    """
    Tokenizes the formula, treating quoted variables as single tokens and splitting others by operators.
    
    Parameters:
    ----------
    formula : str
        The formula input by the user.
        
    Returns:
    -------
    List[str]
        The list of tokens extracted from the formula.
    """
    # Remove leading and trailing spaces from the formula
    formula = formula.strip()

    # Regex to capture anything within double quotes as a single token
    quoted_tokens = re.findall(r'\"\"[^\"]+\"\"', formula)
    
    # Replace quoted tokens in the formula with placeholders
    for idx, token in enumerate(quoted_tokens):
        placeholder = f"__quoted_{idx}__"
        formula = formula.replace(token, placeholder)
    
    # Now split the remaining formula by spaces and operators
    #tokens = re.findall(r'\S+', formula)
    tokens = (
        formula.replace(' + ', ' ; ').replace(' - ', ' ; ').replace(' * ', ' ; ').replace(' / ', ' ; ').replace(' ** ', ' ; ') # arithmetic operators
              .replace(' == ', ' ; ').replace(' >= ', ' ; ').replace(' <= ', ' ; ').replace(' < ', ' ; ').replace(' > ', ' ; ') # comparison operators
              .replace(' | ', ' ; ').replace(' & ', ' ; ') # logical operators
              .replace('( ', '').replace(' )', '') # priority operators
              .split(sep=" ; ")
              )
    tokens = [token.strip() for token in tokens]
    logger.debug("formula tokens: %d", len(tokens))  # their number, never their text (a token can be a value)
    
    # Replace placeholders with the original quoted tokens
    for idx, token in enumerate(quoted_tokens):
        placeholder = f"__quoted_{idx}__"
        stripped_token = token[2:-2].strip()
        tokens = [stripped_token if t.strip() == placeholder else t.strip() for t in tokens]
    return tokens


def suggest_columns(computation_formula: str, column_names: list[str], threshold: int = 40, max_suggestions: int = 6) -> list[tuple[str, int]]:
    """
    Suggest column names based on similarity to the input formula with enhanced
    prefix matching, including handling quoted variable names as unique tokens.
    
    Parameters:
    -----------
    computation_formula : str
        The formula input by the user.
    column_names : List[str]
        List of available column names in the dataset.
    threshold : int, optional
        Minimum similarity score to include in suggestions (default: 60).
    max_suggestions : int, optional
        Maximum number of suggestions to return (default: 5).
        
    Returns:
    --------
    List[Tuple[str, int]]
        List of tuples containing (column_name, similarity_score).
    """
    if not computation_formula or not column_names:
        return []
    
    # Tokenize the formula while treating quoted variables as single tokens
    tokens = tokenize_formula(computation_formula)
    
    last_token = tokens[-1] if tokens else ''
    
    # Skip suggestions if the last token is too short (unless it's the only token)
    if len(last_token) < 2 and len(tokens) > 1:
        return []
    
    # Calculate adjusted similarity scores for each column name
    suggestions = []
    for col in column_names:
        score = calculate_similarity_score(last_token, col)
        if score > threshold:
            suggestions.append((col, score))
    
    # Sort by score, prefix match, and length
    ranked_suggestions = sorted(
        suggestions,
        key=lambda x: (
            -x[1],  # Score (descending)
            -x[0].lower().startswith(last_token.lower()),  # Prefix match (True first)
            len(x[0])  # Length (ascending)
        )
    )
    
    # Return only the top N suggestions (max_suggestions)
    return ranked_suggestions[:max_suggestions]


def update_formula_callback(col, formula_key):
    """Callback to update formula when a suggestion is clicked."""
    if formula_key not in st.session_state:
        return

    current_formula = st.session_state[formula_key]
    
    # 1. format proper column string (quote if needed)
    if not re.match(r'^[a-zA-Z0-9_]+$', col):
        new_val = f'""{col}""'
    else:
        new_val = col

    # 2. Get the last token to replace
    tokens = tokenize_formula(current_formula)
    
    if tokens:
        last_token = tokens[-1]
        
        # 3. Replace the last occurrence of the token at the end of the string
        pattern = re.escape(last_token) + r"\s*$"
        
        if re.search(pattern, current_formula):
            new_formula = re.sub(pattern, new_val, current_formula)
            st.session_state[formula_key] = new_formula
        else:
            # Fallback
            st.session_state[formula_key] = current_formula + new_val
    else:
        # Empty formula case
        st.session_state[formula_key] = new_val

def display_column_suggestions(suggestions, formula_key="formula_input"):
    """
    Displays column suggestions as buttons. Clicking a button replaces the last token
    in the formula input with the selected column name.
    """
    # Dynamic CSS Generation for Score "Gradient"
    # We create a style rule for each range of scores (0-9, 10-19, ... 90-100)
    # Mapping 0->Red (Hue 0) to 100->Green (Hue 120) with pastel lightness
    
    gradient_css = """
    <style>
    /* Base Button Style */
    div.stButton > button[title*="Match Info]"] {
        text-align: left !important;
        display: block !important;
        width: 100% !important;
        height: auto !important;
        padding: 10px 15px !important;
        border: 1px solid rgba(0,0,0,0.1) !important;
        border-radius: 6px !important;
        box-shadow: 0px 1px 2px rgba(0,0,0,0.05) !important;
        color: #2c3e50 !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
        position: relative;
    }
    
    div.stButton > button[title*="Match Info]"]:hover {
        transform: translateY(-1px);
        box-shadow: 0px 3px 6px rgba(0,0,0,0.15) !important;
        filter: brightness(95%);
    }

    /* Target the internal text */
    div.stButton > button[title*="Match Info]"] p {
        font-size: 14px !important;
        line-height: 1.4 !important;
    }
    """
    
    # Generate CSS for each score tier (steps of 10)
    # [Score: 9] covers 90-99, [Score: 10] covers 100
    for i in range(11):
        # Calculate Hue: 0 (Red) -> 120 (Green)
        # i is 0..10. score roughly i*10. hue = i * 12
        hue = i * 12
        
        # Pastel background: Lightness ~90%, Saturation ~80%
        bg_color = f"hsl({hue}, 80%, 90%)"
        border_color = f"hsl({hue}, 60%, 80%)"
        
        # Selector for help text starting with [Score: i]
        # We use a specific tag like [Tier: i]
        gradient_css += f"""
        div.stButton > button[title^="[Tier: {i}]"] {{
            background-color: {bg_color} !important;
            border-color: {border_color} !important;
        }}
        """
        
    gradient_css += "</style>"
    st.markdown(gradient_css, unsafe_allow_html=True)

    if suggestions:
        cols = st.columns(min(3, len(suggestions)))
        
        for idx, (col, score) in enumerate(suggestions):
            # Calculate Tier (0 to 10)
            # 100 -> 10, 95 -> 9, 83 -> 8, ...
            tier = int(score / 10)
            
            # Icons just for the label
            with cols[idx % 3]:
                # Label
                label = f"{col}  \nScore: {score}%"
                
                # Help text starts with [Tier: X] to trigger the CSS
                help_text = f"[Tier: {tier}] [Match Info] Click to insert '{col}' into formula"
                
                # Button
                st.button(
                    label, 
                    key=f"suggest_btn_{idx}_{col}", 
                    help=help_text,
                    on_click=update_formula_callback,
                    args=(col, formula_key),
                    width="stretch"
                )
    else:
        st.info("No matching columns found. Try typing part of a column name.")


# Create a statistics DataFrame based on the type of the column
def generate_stats(temp_main_data, variable_name):
    column_data = temp_main_data[variable_name]
    
    # Determine the column type
    if pd.api.types.is_numeric_dtype(column_data):
        # For numeric columns
        stats_df = pd.DataFrame({
            'Statistic': ['Mean', 'Std', 'Min', 'Max', 'Non-null Count'],
            'Value': [
                f"{column_data.mean():.2f}" if not column_data.isna().all() else "NaN",
                f"{column_data.std():.2f}" if not column_data.isna().all() else "NaN",
                f"{column_data.min():.2f}" if not column_data.isna().all() else "NaN",
                f"{column_data.max():.2f}" if not column_data.isna().all() else "NaN",
                f"{column_data.count()}"
            ]
        })
    elif pd.api.types.is_timedelta64_dtype(column_data):
        # For timedelta columns
        stats_df = pd.DataFrame({
            'Statistic': ['Mean', 'Std', 'Min', 'Max', 'Non-null Count'],
            'Value': [
                str(column_data.mean()) if not column_data.isna().all() else "NaT",
                str(column_data.std()) if not column_data.isna().all() else "NaT",
                str(column_data.min()) if not column_data.isna().all() else "NaT",
                str(column_data.max()) if not column_data.isna().all() else "NaT",
                f"{column_data.count()}"
            ]
        })
    elif pd.api.types.is_string_dtype(column_data):
        # For string columns, only non-null count is relevant
        stats_df = pd.DataFrame({
            'Statistic': ['Unique', 'Most Frequent', 'Non-null Count'],
            'Value': [
                column_data.nunique(),
                column_data.mode().iloc[0] if not column_data.mode().empty else "No Mode",
                f"{column_data.count()}"
            ]
        })
    else:
        # For other types, provide generic information
        stats_df = pd.DataFrame({
            'Statistic': ['Non-null Count'],
            'Value': [f"{column_data.count()}"]
        })
    
    return stats_df
  

def render_new_variable_statistics(temp_data, var_name, used_cols):
    """
    Statistics of a new variable on the analysis population, robust (median, quartiles) and classical (mean, SD),
    and the values far outside the others with their source values: a few entry errors (a height in metres, a
    weight of 0) can move the mean and the SD far from what the median shows.
    """
    state = get_state()
    population = state.population
    rows, scope = temp_data.index, f"all {len(temp_data):,} rows"
    if population is not None and population.ok and population.criteria:
        rows = temp_data.index.intersection(population.included)
        scope = f"the analysis population ({population.label})"
    values = temp_data.loc[rows, var_name]
    st.write(f"Statistics for new variable :blue[{var_name}] on {scope}:")
    if not pd.api.types.is_numeric_dtype(values):
        st.dataframe(generate_stats(temp_data.loc[rows], var_name), width='stretch', hide_index=True)
        return
    st.dataframe(numeric_summary(values), width='stretch', hide_index=True)
    extreme, low, high = far_outside(values)
    if not len(extreme):
        return
    numbers = pd.to_numeric(values, errors="coerce")
    st.warning(
        f"{len(extreme):,} value(s) of {var_name} lie far outside the others (beyond 3 interquartile ranges from the "
        f"quartiles: below {low:.4g} or above {high:.4g}). They move the mean and the SD; the median and the quartiles "
        "show the typical values. Check their source values below: entry errors (for example a height in metres or "
        "a weight of 0) are best excluded with a plausibility rule (Validate).",
        icon=":material/warning:",
    )
    distance = (numbers.loc[extreme] - numbers.median()).abs().sort_values(ascending=False)
    shown = temp_data.loc[distance.index[:10], [*used_cols, var_name]]
    st.dataframe(shown.style.format(precision=2), width='stretch')
    unticked = [c for c in catalogue(state.config) if c.id not in set(state.ticked)]
    if unticked and not (population is not None and population.criteria):
        st.caption(
            "No inclusion or exclusion criterion is ticked: these statistics use every row. Tick the plausibility "
            "rules in the sidebar to leave entry errors out of the analyses."
        )


def define_new_variables(main_data):
    """
    Enhanced version of define_new_variables with improved preview and validation.
    """
    if main_data is None:
        st.warning("Please load data first.")
        return main_data
    
    st.subheader("Define New Variable")

    # AI Suggestions Section
    with st.expander("AI Variable Suggestions (RAG)", expanded=False):
        if 'rag_manager' in st.session_state and st.session_state.rag_manager.initialized:
            
            use_specific = st.toggle("Specific Search", value=True)

            # -- ROW 1: Search & Strategy --
            col_input, col_mode = st.columns([1, 1], gap="medium")
            
            with col_input:
                if use_specific:
                    search_hint = st.text_input("Concept Search:", placeholder="e.g. 'BSA' or 'Diabetes Risk'", help="Enter a medical concept, variable name, or clinical score you want to find.")
                else:
                    search_hint = None
                    st.info("**Exploratory Mode**: The AI will scan your dataset to suggest generally useful medical scores (e.g. BMI, Charlson) based on available variables.")

            with col_mode:
                if use_specific:
                    suggestion_mode = st.selectbox(
                        "Suggestion Strategy",
                        ["Go To Target", "Go From Target", "Around Target"],
                        help="**Go To Target:** Find formulas to compute this concept (Target = Output).\n**Go From Target:** Find scores that use this concept (Target = Input).\n**Around Target:** Find proxies/surrogates."
                    )
                else:
                    suggestion_mode = "Comprehensive"
                    st.write("") # Spacer
                    st.caption("Standard Medical Indices")

            # -- ROW 2: Configuration --
            with st.expander("Advanced Configuration", expanded=True):
                col_conf_1, col_conf_2 = st.columns([1, 1])
                
                with col_conf_1:
                    num_suggestions = st.slider("Number of Suggestions", min_value=1, max_value=10, value=5)
                    restrict_cols = st.multiselect(
                        "Restrict to specific variables (Optional)", 
                        options=list(main_data.columns),
                        help="Force AI to only use these variables."
                    )

                with col_conf_2:
                    st.write("**Analysis Options:**")
                    allow_missing = st.checkbox("Include suggestions with missing variables", value=False)
                    use_taxonomy = st.checkbox("Use Variable Taxonomy (Better understanding)", value=True)
                    debug_mode = st.checkbox("Debug Mode (Show Raw Output)", value=False)

            # -- ROW 3: Action --
            st.write("")
            if st.button("Generate AI Suggestions", type="primary", width="stretch"):
                progress_bar = st.progress(0, text="Starting analysis...")
                
                def update_progress(percent, text):
                    progress_bar.progress(percent, text=text)

                try:
                    # Determine which columns to use
                    cols_to_use = list(main_data.columns)
                    filtering_msg = None
                    
                    if restrict_cols:
                        cols_to_use = restrict_cols
                    elif len(cols_to_use) > 50:
                        # SMART FILTERING (User asked for "lighter treatment")
                        # If dataset is large and no restriction is set, filter out likely IDs/spam
                        try:
                            analyzer = DataAnalyzer(main_data)
                            
                            # Candidates to keep: Numeric, Date, Binary, Low/Mid Cardinality Categorical
                            keep_cols = set(analyzer.numeric_cols + analyzer.date_cols + analyzer.binary_cols + analyzer.low_cardinality_numeric_cols)
                            
                            # Add decent categorical columns (not unique identifiers)
                            for col in analyzer.categorical_cols:
                                if col not in analyzer.high_cardinality_cat_cols:
                                    keep_cols.add(col)
                            
                            filtered_cols = [c for c in cols_to_use if c in keep_cols]
                            
                            # If we filtered out something, use the cleaner list
                            if len(filtered_cols) < len(cols_to_use) and len(filtered_cols) > 5:
                                removed_count = len(cols_to_use) - len(filtered_cols)
                                cols_to_use = filtered_cols
                                filtering_msg = f"Automatically filtered {removed_count} irrelevant columns (IDs, unique strings) to improve AI focus."
                        except Exception:
                            pass # Fallback to all columns if analysis fails

                    if filtering_msg:
                        st.info(filtering_msg)
                    
                    # Use validation method to ensure quality and filter useless suggestions
                    suggestions_text, error = st.session_state.rag_manager.suggest_computed_variables_with_validation(
                        cols_to_use,
                        search_hint=search_hint,
                        num_suggestions=num_suggestions,
                        suggestion_mode=suggestion_mode,
                        allow_missing_variables=allow_missing,
                        use_taxonomy=use_taxonomy,
                        progress_callback=update_progress
                    )
                    progress_bar.empty()
                    # whether these suggestions were drawn without the document library (its search refused or
                    # failed), kept with them for the line under their heading; an engine of older code says nothing
                    unsearched = getattr(st.session_state.rag_manager, "library_searched", None) is False

                    if debug_mode:
                        with st.expander("Debug: Raw LLM Output", expanded=True):
                            st.code(suggestions_text, language="json")

                except TypeError:
                    # a page of newer code than the engine's: with the file watcher off a new session builds its
                    # engine from the same loaded class, so a refresh of the page no longer ends it
                    st.error("The application's code changed while the server ran, and the server needs a restart.")
                    return main_data

                if error:
                    st.error(f"Error: {plain(error, limit=500)}")
                else:
                        try:
                            # Clean up potential markdown code blocks
                            if "```json" in suggestions_text:
                                suggestions_text = suggestions_text.split("```json")[1].split("```")[0]
                            elif "```" in suggestions_text:
                                suggestions_text = suggestions_text.split("```")[1].split("```")[0]
                            
                            response_data = json.loads(suggestions_text)
                            
                            # Handle both new object format and old list format
                            if isinstance(response_data, list):
                                st.session_state['ai_variable_suggestions'] = response_data
                                st.session_state['ai_domain_analysis'] = None
                            else:
                                st.session_state['ai_variable_suggestions'] = response_data.get('suggestions', [])
                                st.session_state['ai_domain_analysis'] = response_data.get('domain_analysis', None)
                            st.session_state['ai_suggestions_unsearched'] = unsearched

                            if st.session_state['ai_variable_suggestions']:
                                st.success("Suggestions received!")
                            else:
                                st.info(
                                    "No suggestion fits the columns of this dataset. Try another concept or "
                                    "strategy, or tick *Include suggestions with missing variables*."
                                )
                                if unsearched:  # no heading stands over an answer that holds none: said here
                                    st.caption(f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}")
                        except Exception as e:
                            st.error(f"Error parsing suggestions: {plain(e, limit=500)}")
                            st.code(str(suggestions_text)[:5000], language="text")  # as written

            # Display Domain Analysis
            if st.session_state.get('ai_domain_analysis'):
                da = st.session_state['ai_domain_analysis']
                # the model's words are shown as written (ui.components.text.plain): never a link, a format or an icon
                st.info(
                    f"**Dataset Domain:** {plain(da.get('dataset_domain', 'N/A'), limit=120)} | "
                    f"**Document Domain:** {plain(da.get('document_domain', 'N/A'), limit=120)}"
                )
                if 'relevant_domains' in da:
                    st.write("**Relevant Domains:** " + ", ".join(as_code(d) for d in da['relevant_domains'] or []))
                st.markdown("---")

            # Display Suggestions
            if st.session_state.get('ai_variable_suggestions'):
                st.write("### Suggestions:")
                # drawn without the document library: the line stays with them, under the mark the application gives
                # a note that something did not happen
                unsearched = bool(st.session_state.get('ai_suggestions_unsearched'))
                if unsearched:
                    st.caption(f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}")
                for i, sugg in enumerate(st.session_state['ai_variable_suggestions']):
                    with st.container(border=True):
                        col_head, col_badge = st.columns([3, 1])
                        with col_head:
                            st.markdown(f"#### {plain(sugg.get('title', sugg.get('name', 'Unknown')), limit=120)}")
                        with col_badge:
                            # Display Category badge if available, otherwise Source Type
                            category = sugg.get('suggestion_category', None)
                            # no passage of the library was sent for these: whatever source the model names, the
                            # suggestion is its own recall, and the card says so
                            source_type = "Model Knowledge" if unsearched else sugg.get('source_type', 'Unknown')

                            if category:
                                st.caption(plain(category, limit=80))
                            
                            color = "green" if source_type == "Document" else "orange" if source_type == "Hybrid" else "blue"
                            st.markdown(f":{color}[**{plain(source_type, limit=40)}**]")
                        
                        st.markdown(f"**Description:** {plain(sugg.get('description', sugg.get('reason', '')), limit=1000)}")
                        
                        # The formula as the application reads and computes it (enrich.formulas): its diagram, what it
                        # gives on the data, and what "Apply to Editor" puts in the editor are the same formula. Earlier
                        # suggestions of the session are read in the application's notation too.
                        formula = formula_from_model(sugg.get('formula', ''), targets=[str(sugg.get('name') or '')])
                        reading = read_formula(formula)
                        trial = _tried(sugg, formula, main_data)

                        # Layout: Visualization (Left) | Formula (Right)
                        col_viz, col_formula = st.columns([1, 4], vertical_alignment="center")

                        with col_viz:
                            # the variables the formula uses, present in the data or missing: never the model's list
                            render_graph(
                                build_formula_graph(
                                    sugg.get('name', 'Target'), reading.names, main_data.columns, theme=current_theme()
                                ),
                                RenderOptions(key=f"suggestion_graph_{i}", show_legend=False),
                                renderer=GraphvizGraphRenderer(),
                            )

                        with col_formula:
                            if sugg.get('markdown_formula'):
                                # Clean formula for st.latex (remove $$ wrappers if present)
                                raw_formula = sugg['markdown_formula']
                                clean_formula = raw_formula.replace('$$', '').replace('$', '').strip()
                                
                                # Heuristic: If it looks like a text explanation rather than a formula, render as markdown
                                if len(clean_formula.split()) > 10 and not any(op in clean_formula for op in ['=', '\\', '^', '_']):
                                    st.warning(plain(clean_formula, limit=1000))
                                else:
                                    # Ensure full equality display: variable = expression
                                    if '=' not in clean_formula:
                                        target_var = sugg.get('name', 'Variable').replace('_', '\\_')
                                        clean_formula = f"\\text{{{target_var}}} = {clean_formula}"
                                    
                                    st.latex(clean_formula)
                            else:
                                st.code(formula, language="python")

                        _show_trial(
                            trial,
                            f"a value for {int(trial.given().sum()):,} of {len(main_data):,} rows"
                            + _from_missing(trial.from_missing(main_data)),
                        )

                        with st.expander("View Computation Details"):
                            st.caption("Computation Formula (for interpreter):")
                            st.code(formula, language="text")

                            # the variables the formula uses that the data do not have (the model's own list only when
                            # the formula cannot be read)
                            if reading.problem is None:
                                missing_vars = [n for n in reading.names if n not in main_data.columns]
                            else:
                                missing_vars = [v for v in (sugg.get('missing_variables') or []) if isinstance(v, str)]
                            if missing_vars:
                                st.error(f"Missing required variables: {', '.join(as_code(v) for v in missing_vars)}")
                                
                                col_fix1, col_fix2 = st.columns(2)
                                with col_fix1:
                                    if st.button(f"Find Proxy for {plain(missing_vars[0], limit=60)}", key=f"proxy_{i}_{missing_vars[0]}"):
                                        with st.spinner(f"Finding proxy for {plain(missing_vars[0], limit=60)}..."):
                                            proxy_res = st.session_state.rag_manager.suggest_proxy_variable(missing_vars[0], list(main_data.columns))
                                            if proxy_res.get('proxy_found'):
                                                st.success(f"Proxy Found: {plain(proxy_res.get('proxy_name'), limit=120)}")
                                                st.info(plain(proxy_res.get('explanation'), limit=1000))
                                                st.code(proxy_res.get('formula'), language="text")
                                            else:
                                                st.warning("No valid proxy found.")
                                                st.caption(plain(proxy_res.get('explanation'), limit=1000))
                                
                                with col_fix2:
                                    if st.button("Find Alternative Formula", key=f"alt_{i}_{sugg.get('name', 'unknown')}"):
                                        with st.spinner(f"Finding alternative for {plain(sugg.get('title'), limit=120)}..."):
                                            alt_res = st.session_state.rag_manager.suggest_alternative_formula(sugg.get('title'), missing_vars[0], list(main_data.columns))
                                            if alt_res.get('alternative_found'):
                                                st.success(f"Alternative Found: {plain(alt_res.get('alternative_name'), limit=120)}")
                                                st.info(plain(alt_res.get('explanation'), limit=1000))
                                                st.code(alt_res.get('formula'), language="text")
                                            else:
                                                st.warning("No alternative formula found.")
                                                st.caption(plain(alt_res.get('explanation'), limit=1000))
                            
                            source_type = "Model Knowledge" if unsearched else sugg.get('source_type', 'Unknown')

                            citation = sugg.get('source_citation', 'N/A')
                            explanation = sugg.get('source_explanation', '')
                            
                            # Fallback for legacy structure (if session state persists)
                            if citation == 'N/A' and 'source_info' in sugg:
                                info = sugg['source_info']
                                if isinstance(info, dict):
                                    doc = info.get('document_name')
                                    page = info.get('page_number')
                                    if doc: citation = f"{doc} (Page {page})"
                                    explanation = info.get('verbatim_extract') or info.get('inference_logic') or ''

                            st.markdown("---")
                            st.markdown("**Source Information**")
                            
                            citation, explanation = plain(citation, limit=300), plain(explanation, limit=1500)
                            named = str(sugg.get('source_type') or '').casefold()
                            if unsearched and ("document" in named or "hybrid" in named):
                                # the model wrote its explanation for the document it cited, and was sent none; the
                                # source's kind is the model's own text, so its spelling is not relied on
                                explanation = (
                                    "the chat model cited a document, but no passage of your library was sent to it."
                                )
                            if source_type == "Document":
                                st.info(f"**Source:** {citation}", icon="")
                                if explanation:
                                    st.caption(explanation)

                            elif source_type == "Hybrid":
                                st.warning(f"**Hybrid Source:** {citation}", icon="")
                                st.markdown(f"**Logic:** {explanation}")

                            elif source_type == "Model Knowledge":
                                st.info(f"**Model Knowledge:** {explanation}", icon="")
                                st.caption(
                                    "Recalled by the language model, not taken from your documents: compare its "
                                    "constants and exponents with the published reference before you use it."
                                )

                            else:
                                st.info(explanation or citation)

                        if st.button("Apply to Editor", key=f"apply_var_{i}_{sugg.get('name', 'unknown')}", width='stretch'):
                            st.session_state.variable_name_input = sugg.get('name', '')
                            st.session_state.formula_input = formula
                            st.rerun()
                st.markdown("---")

        else:
            st.info("The AI engine is not initialised. Initialise it in Settings > AI engine.")
    
    # Get column names
    column_names = main_data.columns.tolist()
    
    # Create two columns for input fields
    col1, col2 = st.columns([1, 2])
    
    with col1:
        variable_name = st.text_input(
            "Enter new variable name",
            help="Variable name must start with a letter or underscore and contain only letters, numbers, and underscores",
            key="variable_name_input"
        ).strip()
        
        # Real-time variable name validation
        if variable_name:
            is_valid, error_msg = validate_variable_name(variable_name, column_names)
            if not is_valid:
                st.error(error_msg)
    
    with col2:
        if st.checkbox("Show available columns"):
            st.write("Available columns:", ", ".join(f"`{col}`" for col in column_names))
    
    # Initialize session state
    if 'formula' not in st.session_state:
        st.session_state.formula = ""
    
    # Formula input with enhanced autocompletion
    computation_formula = st.text_area(
        label="Enter computation formula",
        value=st.session_state.formula,
        help=(
            "Type your formula using column names. For example: `column1 + column2 * 2`. "
            "If a column name contains special characters (e.g., 'Type 2 diabetes diagnosis - Year'), "
            "enclose the column name in double quotes like this: `\"\"Type 2 diabetes diagnosis - Year\"\"`."
            "\n\n"
            "You can use basic operators like `+`, `-`, `*`, `/` for arithmetic operations."
        ),
        key="formula_input",
        height=100
    )
    
    # Show real-time formula validation and preview
    if computation_formula:
        # Show suggestions
        st.markdown("### Column Suggestions")
        suggestions = suggest_columns(computation_formula, column_names, threshold=25)
        display_column_suggestions(suggestions)

        # Retrieve column names from the formula
        formula_valid, error_msg, used_columns, constants = validate_and_extract_columns_ast(computation_formula, column_names)

        if not formula_valid:
            st.error(f"Formula error: {error_msg}")
        elif read_formula(computation_formula).power_caret:
            st.error(CARET_IS_NOT_A_POWER)

        if used_columns or constants:
            st.markdown("### Source Variables and Constants Preview")
        if used_columns:
            preview_data = main_data[used_columns].head()
            styled_preview = (preview_data.style
                            .format(precision=2)
                            .highlight_null(props='color: red;')
                            .set_table_styles([
                                {'selector': 'th', 'props': [('background-color', '#f0f2f6')]},
                                {'selector': 'td', 'props': [('padding', '8px')]}
                            ]))
            st.dataframe(styled_preview, width='stretch', hide_index=True)
        if constants:
            st.write(f"Constants list: {[extract_constant_value(constant) for constant in constants]}")
        
        
    
    # Initialize session state for computed variable preview
    if 'preview_new_variable' not in st.session_state:
        st.session_state.preview_new_variable = None

    # Compute button
    if st.button("Compute & Preview", disabled=not (variable_name and computation_formula)):
        # Final validation
        name_valid, name_error = validate_variable_name(variable_name, column_names)
        formula_valid, formula_error, used_columns, used_constants = validate_and_extract_columns_ast(computation_formula, column_names)
        
        if not name_valid:
            st.error(f"Invalid variable name: {name_error}")
        elif not formula_valid:
            st.error(f"Invalid formula: {formula_error}")
        elif read_formula(computation_formula).power_caret:
            st.error(CARET_IS_NOT_A_POWER)  # a new formula: a recorded one replays as it was computed
        else:
            try:
                # Compute the new variable; a wait is said here, under the button, where the user looks (ui.waiting)
                with computing():
                    succ, e, temp_main_data = evaluate_formula_safely(
                        computation_formula, variable_name, main_data.copy()
                    )
                
                if succ:
                    st.success(f"Variable '{variable_name}' successfully computed! Review the preview below.")
                    
                    # Store preview info in session state
                    st.session_state.preview_new_variable = {
                        'name': variable_name,
                        'formula': computation_formula,
                        'used_columns': used_columns,
                        'temp_data': temp_main_data  # Storing for immediate preview
                    }
                else:
                    st.session_state.preview_new_variable = None  # an earlier preview's warning would follow it
                    st.error(f"Computation failed: {plain(e, limit=500)}")

            except WorkerUnavailable as e:  # no worker computed it: nothing is known of the formula
                st.session_state.preview_new_variable = None
                st.error(plain(e, limit=500))
            except Exception as e:
                st.session_state.preview_new_variable = None
                st.error(f"Error computing variable: {plain(e, limit=500)}")
                st.info("Make sure your formula uses valid column names and operators (+, -, *, /, etc.).")

    # Display Preview and Add Button
    if st.session_state.preview_new_variable:
        preview_info = st.session_state.preview_new_variable
        
        # Check if the current inputs match the preview (optional, but good UX)
        if variable_name != preview_info['name'] or computation_formula != preview_info['formula']:
            st.warning("Inputs have changed since last computation. Please click 'Compute & Preview' again.")
        else:
            st.write("### New Variable Preview")
            
            temp_data = preview_info['temp_data']
            var_name = preview_info['name']
            used_cols = preview_info['used_columns']
            
            # Create preview with source columns and new variable
            preview_columns = used_cols + [var_name]
            preview_df = temp_data[preview_columns].head()
            
            # Display preview with source columns
            st.write("First rows with source columns:")
            styled_preview = (preview_df.style
                            .format(precision=2)
                            .highlight_null(props='color: red;')
                            .set_table_styles([
                                {'selector': 'th', 'props': [('background-color', '#f0f2f6')]},
                                {'selector': 'td', 'props': [('padding', '8px')]}
                            ]))
            st.dataframe(styled_preview, width='stretch', hide_index=True)

            # Statistics on the rows the analyses use (the variable itself is computed for every row)
            render_new_variable_statistics(temp_data, var_name, used_cols)
            
            # Add Variable Button
            if st.button("Confirm & Add Variable to Dataset", type="primary"):
                # Into the Enrich draft; traced when the draft is applied (AppState)
                get_state().stage(
                    main_data.assign(**{var_name: temp_data[var_name]}),
                    "variable_computation",
                    {"variable_name": var_name, "formula": preview_info['formula']},
                    f"Computed new variable: {var_name}",
                )
                
                st.success(f"Variable '{var_name}' successfully added to the dataset!")
                st.session_state.preview_new_variable = None # Reset preview
                st.rerun()
    
    # Display the full dataset preview
    if st.checkbox("Show full dataset preview"):
        styled_df = (main_data.style
                    .format(precision=2)
                    .highlight_null(props='color: red;')
                    .set_table_styles([
                        {'selector': 'th', 'props': [('background-color', '#f0f2f6')]},
                        {'selector': 'td', 'props': [('padding', '8px')]}
                    ]))
        st.dataframe(styled_df, width='stretch')

    return main_data


# Safely merge transformed_data into main_data with replacement or ignoring duplicates
def merge_transformed_columns(main_data, transformed_data, handle_duplicates="replace"):
    """
    Merge transformed_data into main_data securely.

    Parameters:
    - main_data (pd.DataFrame): The original DataFrame.
    - transformed_data (pd.DataFrame): The DataFrame with new columns.
    - handle_duplicates (str): How to handle duplicate column names. 
                               Options: "replace" or "ignore".
    
    Returns:
    - pd.DataFrame: The merged DataFrame.
    """
    if handle_duplicates not in ["replace", "ignore"]:
        raise ValueError("handle_duplicates must be 'replace' or 'ignore'.")

    # Identify duplicate column names
    duplicate_columns = main_data.columns.intersection(transformed_data.columns)

    if not duplicate_columns.empty:
        if handle_duplicates == "replace":
            # Drop duplicate columns from main_data before merging
            main_data = main_data.drop(columns=duplicate_columns)
            st.info(f"Replaced duplicate columns: {list(duplicate_columns)}")
        elif handle_duplicates == "ignore":
            # Drop duplicate columns from transformed_data
            transformed_data = transformed_data.drop(columns=duplicate_columns)
            st.info(f"Ignored duplicate columns: {list(duplicate_columns)}")
    
    # Merge the DataFrames
    merged_data = pd.concat([main_data, transformed_data], axis=1)
    return merged_data



def compute_transformations(dataframe):
    """
    The transformation form. The columns are computed by enrich.transformation_logic.apply_variable_transformation,
    the function the replay of the trace calls with the same parameters, so the replay gives the same columns.
    """
    # prince (PCA, FAMD) and UMAP are in the optional 'ml' extra: when missing, their methods are not offered
    # (utils/optional.py); biostats.reduction imports prince only when it runs
    st.subheader("Transformation and Aggregation")

    # the settings below are recorded in the trace only when the form shows them
    n_components = perplexity = learning_rate = n_neighbors = min_dist = None
    n_clusters = eps = min_samples = category_orders = None

    # Step 1: Transformation Type Selection
    transformation_type = st.selectbox(
        "Choose a transformation type:",
        options=["Statistics", "Dimensionality Reduction", "Scaling", "Clustering", "Encoding"],
        help="Select the type of transformation."
    )

    # Step 2: Transformation Selection (based on transformation type)
    if transformation_type == "Statistics":
        transformation = st.selectbox(
            "Choose a statistical transformation:",
            options=["Mean", "Median", "Summation", "Minimum Value", "Maximum Value", "Standard Deviation"],
            help="Select the statistical transformation to apply."
        )
    elif transformation_type == "Scaling":
        # the options are the names the trace records; the logarithm is shown as what it computes, ln(x + 1)
        transformation = st.selectbox(
            "Choose a scaling method:",
            options=["Min-Max Normalization", "Z-Score Standardization", LOG_PLUS_ONE],
            format_func=transformation_label,
            help="Select the scaling method."
        )
        if transformation == LOG_PLUS_ONE:
            st.caption("Computes ln(x + 1), not ln(x): 0 stays 0. To go back: exp(value) - 1. For ln(x), write the "
                       "formula np.log(x) in Variable Computation.")
    elif transformation_type == "Dimensionality Reduction":
        # Define explanations for each dimensional reduction method
        transformation_explanations = {
            "PCA": ":grey_question: Principal Component Analysis (PCA) reduces dimensions by finding orthogonal directions (principal components) that explain the most variance in the dataset.",
            "t-SNE": ":grey_question: t-Distributed Stochastic Neighbor Embedding (t-SNE) is a non-linear technique that projects high-dimensional data into a lower-dimensional space, optimizing for local similarity.",
            "UMAP": ":grey_question: Uniform Manifold Approximation and Projection (UMAP) is a graph-based method that preserves both local and global structures of high-dimensional data.",
            "FAMD": ":grey_question: Factor Analysis of Mixed Data (FAMD) is designed for datasets containing both categorical and numerical variables, reducing dimensions while preserving mixed-data relationships."
        }
        
        reduction_methods, reduction_missing = available_methods(["PCA", "t-SNE", "UMAP", "FAMD"])
        transformation = st.selectbox(
            "Choose a dimensional reduction method:",
            options=reduction_methods,
            help="Select the dimensional reduction method."
        )
        if reduction_missing:
            st.caption(missing_methods_message(reduction_missing))
        
        # Display explanation for the selected transformation method
        st.info(transformation_explanations[transformation])

    elif transformation_type == "Clustering":
        # Define explanations for each clustering method
        cluster_explanations = {
            "K-Means": ":grey_question: **K-Means** partitions data into K clusters by minimizing within-cluster distances. Creates a categorical variable indicating which cluster each sample belongs to.",
            "DBSCAN": ":grey_question: **DBSCAN** groups densely packed points, leaving sparse points as noise (-1). Good for finding clusters of arbitrary shapes and detecting outliers.",
            "Gaussian Mixture": ":grey_question: **Gaussian Mixture Model (GMM)** fits K Gaussian distributions to the data. Each component = one cluster. Provides soft (probabilistic) cluster assignments."
        }
        
        transformation = st.selectbox(
            "Choose a clustering algorithm:",
            options=["K-Means", "DBSCAN", "Gaussian Mixture"],
            help="Select the clustering algorithm to assign samples to groups."
        )
        # Display explanation for the selected method
        st.info(cluster_explanations[transformation])

    else:
        # Define explanations for each numerization method
        numerization_explanations = {
            "One-Hot Encoding": ":grey_question: One-Hot Encoding creates binary columns for each category in a categorical variable, ensuring no ordinal relationship is implied. Useful for non-ordinal categorical data.",
            "Label Encoding": ":grey_question: Label Encoding assigns a unique integer to each category. Suitable for ordinal or small categorical datasets but may introduce ordinal bias for non-ordinal data.",
            "Ordinal Encoding": ":grey_question: Ordinal Encoding assigns integers to categories based on a meaningful order. Use this for ordinal variables where the order between categories is significant."
        }
        transformation = st.selectbox(
            "Choose a Numerization method:",
            options=["One-Hot Encoding", "Label Encoding", "Ordinal Encoding"],
            help="Select the encoding method for categorical variables."
        )
        # Display explanation for the selected numerization method
        st.info(numerization_explanations[transformation])

    # Step 3: Column Selection based on transformation type
    if transformation_type == "Encoding":
        # keyed: a transformation adds columns to the draft, and an unkeyed list would forget the next choice
        columns = st.multiselect(
            "Choose categorical columns to encode:",
            options=dataframe.select_dtypes(include=['object', 'string', 'category']).columns,
            help="Select one or more categorical columns from the dataset.",
            key="tf_columns_encoding",
        )
        if transformation == "Ordinal Encoding":
            category_orders = {}

            for col in columns:
                st.write(f"Specify the order for column: {col}")
                category_orders[col] = st.multiselect(
                            f"Select the order for {col}:",
                            options=dataframe[col].unique(),
                            default=dataframe[col].unique(),
                            key=f"order_{col}"
                        )
    elif transformation_type == "Dimensionality Reduction" and transformation in (rd.PCA, rd.FAMD):
        # the columns the method can take (biostats.reduction): no dates, identifiers or constant columns
        usable, excluded = rd.reduction_columns(
            dataframe, transformation, date_columns=DataAnalyzer(dataframe).date_cols
        )
        columns = st.multiselect(
            "Choose columns to apply the selected transformation:",
            options=usable,
            help="FAMD takes numbers and categories (numbers as quantitative variables, other columns as "
                 "categories, as in FactoMineR); PCA takes numbers.",
            key="tf_columns_reduction",
        )
        if excluded:
            st.caption(
                "Not offered: " + "; ".join(f"**{col}** ({why})" for col, why in excluded.items())
                + ". Convert a coded category (1, 2, 3) to text to analyse it as categories."
            )
    else:
        columns = st.multiselect(
            "Choose columns to apply the selected transformation:",
            options=dataframe.select_dtypes(include=np.number).columns,
            help="Select one or more columns from the dataset.",
            key="tf_columns_numeric",
        )

    # Step 4: Naming Pattern Customization
    if transformation_type == "Dimensionality Reduction":
        naming_pattern_val = "Name_{method_applied}_Component"
    elif transformation_type == "Encoding":
        naming_pattern_val = "{initial_variable}_{category}"
    elif transformation_type == "Clustering":
        naming_pattern_val = "Cluster_{method_applied}"
    else:
        naming_pattern_val = "{initial_variable}_{method_applied}"
    
    naming_pattern = st.text_input(
        "Enter a naming pattern for the new variables:",
        value=naming_pattern_val,
        help="Use placeholders: `{initial_variable}` for the original column name and `{method_applied}` for the selected transformation."
    )

    # Dimensional Reduction Settings
    if transformation_type == "Dimensionality Reduction" and len(columns) > 1:
        col1, col2, col3 = st.columns([1, 1, 3], vertical_alignment="center")

        with col1:
            st.markdown("### Reduction Settings")
            n_components = st.slider(
                "Select the number of components:",
                min_value=1,
                max_value=max(len(columns)-1, 2), 
                value=min(3, len(columns)-1),
                step=1,
                help="This determines how many dimensions the dataset will be reduced to. "
                    "The number of components should be less than or equal to the number of selected columns."
            )

            if transformation == "t-SNE":
                perplexity = st.slider(
                    "Perplexity:",
                    min_value=5,
                    max_value=50,
                    value=30,
                    help="Perplexity is a key parameter for t-SNE that defines the balance between local and global aspects of the data structure. "
                        "A higher perplexity considers more global patterns."
                )
                learning_rate = st.slider(
                    "Learning rate:",
                    min_value=10,
                    max_value=1000,
                    value=200,
                    help="The learning rate determines how fast the t-SNE optimization algorithm converges."
                )

            elif transformation == "UMAP":
                n_neighbors = st.slider(
                    "Number of neighbors:",
                    min_value=2,
                    max_value=100,
                    value=15,
                    help="Defines the size of the local neighborhood UMAP uses for manifold approximation. "
                        "Larger values emphasize global structure."
                )
                min_dist = st.slider(
                    "Minimum distance:",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.1,
                    step=0.1,
                    help="Controls the spacing of points in the low-dimensional space. "
                        "Smaller values create tighter clusters."
                )

        with col2:
            show_explained_variance = None
            if transformation in ["PCA", "FAMD"]:
                show_explained_variance = st.checkbox(
                    "Show Explained Variance",
                    value=False,
                    help="Display the amount of variance explained by each component. "
                        "Useful for understanding how much information is retained after reduction."
                )

        styled_df = None  # the contributions table, built in column 3 when it is shown
        with col3:
            if show_explained_variance and transformation in ["PCA", "FAMD"]:
                # every dimension of the data (biostats.reduction), in %: the curve reaches 100%
                try:
                    profile = rd.variance_profile(dataframe[columns], transformation, random_state=RANDOM_STATE)
                except ValueError as exc:  # missing values, by column: the names are the data's, shown as text
                    st.warning(plain(str(exc), limit=500))
                    profile = None
                if profile is not None:
                    cumulative = profile.cumulative
                    shown = min(n_components, len(cumulative))
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", linestyle="-", color="b")
                    ax.set_ylim(0, 105)
                    ax.set_xlim(0.5, len(cumulative) + 0.5)
                    ax.vlines(shown, 0, cumulative[shown - 1], color="red", linestyle="--", linewidth=2)
                    ax.hlines(cumulative[shown - 1], 0, shown, color="red", linestyle="--", linewidth=2)
                    ax.text(shown, cumulative[shown - 1], f"{cumulative[shown - 1]:.1f}%", ha="center",
                            va="bottom", fontsize=12, color="red")
                    ax.set_title("Variance explained by the components")
                    ax.set_xlabel("Number of components")
                    ax.set_ylabel("Cumulative variance explained (%)")
                    ax.grid(True)
                    st.pyplot(fig)
                    caption = (f"{shown} component{'s' if shown != 1 else ''} explain {cumulative[shown - 1]:.1f}% "
                               f"of the variance; the data has {profile.n_dimensions} dimensions")
                    if transformation == "FAMD":
                        caption += " (one per numeric column, and per categorical column its categories minus one)"
                    if not profile.complete:
                        caption += f". The curve shows the first {len(cumulative)} components"
                    st.caption(caption + ".")

                    contributions = profile.contributions
                    if contributions is not None:
                        # FAMD: each variable's share of a component (0-1); PCA: correlations (-1 to 1)
                        if transformation == "FAMD":
                            styled_df = (contributions.style
                                         .background_gradient(cmap="Blues", vmin=0, vmax=1)
                                         .format("{:.0%}"))
                        else:
                            styled_df = (contributions.style
                                         .background_gradient(cmap="RdBu", vmin=-1, vmax=1)
                                         .format(precision=2))

        if transformation in ["PCA", "FAMD"] and show_explained_variance:  
            st.subheader("Contributions to components")
            if styled_df is not None:
                st.dataframe(styled_df, width='stretch')
            else:
                st.info(f"Component contributions are not available for {transformation}.")

    # Clustering Settings
    if transformation_type == "Clustering":
        st.markdown("### Clustering Parameters")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if transformation == "K-Means":
                n_clusters = st.slider("Number of Clusters (K)", 2, 20, 3, key="clk_k")
            elif transformation == "DBSCAN":
                eps = st.slider("Epsilon (Neighborhood Size)", 0.1, 5.0, 0.5, 0.1, key="cldb_eps")
            elif transformation == "Gaussian Mixture":
                n_clusters = st.slider("Number of Components", 2, 20, 3, key="clgmm_k")
        with col_c2:
            if transformation == "DBSCAN":
                min_samples = st.slider("Min Samples", 2, 20, 5, key="cldb_min")
        
        st.info("""
        **Methodological Note:**
        - **Standardization**: Input variables will be automatically standardized (Z-score) to ensure equal weight in distance calculations.
        - **Missing Values**: The selected columns must be complete: clustering stops when one of them has a missing value. Impute the missing values first, or choose complete columns.
        """)

    # Apply Transformation Button
    if st.button("Apply Transformation", disabled=not (naming_pattern and columns)):
        if not columns:
            st.warning("Please select at least one column to proceed.")
            return None

        params = {
            "transformation_type": transformation_type,
            "transformation": transformation,
            "columns": columns,
            "naming_pattern": naming_pattern,
        }
        shown = {
            "n_components": n_components,
            "perplexity": perplexity,
            "learning_rate": learning_rate,
            "n_neighbors": n_neighbors,
            "min_dist": min_dist,
            "category_orders": category_orders,
            "n_clusters": n_clusters,
            "eps": eps,
            "min_samples": min_samples,
        }
        params |= {name: value for name, value in shown.items() if value is not None}
        try:
            result_df = apply_variable_transformation(dataframe, params)
        except ValueError as e:  # missing values, too few columns or rows: the message says what to do
            st.error(plain(e, limit=500))
            return None
        except Exception as e:
            st.error(f"Error applying transformation: {plain(e, limit=500)}")
            return None
        if result_df is None:
            st.warning("No transformations were applied.")
            return None
        st.success("Transformations applied successfully!")
        st.dataframe(result_df, width='stretch')
        new_df = pd.concat([dataframe, result_df], axis=1)
        snapshot_path = save_snapshot(new_df, "variable_transformation")
        # Into the Enrich draft; traced when the draft is applied
        # the step's description says what was computed (the logarithm of x + 1); its params keep the recorded name
        get_state().stage(new_df, "variable_transformation", params, f"Applied {transformation_label(transformation)}",
                          output_dataset_path=snapshot_path)
        return result_df
    return None




def save_snapshot(df, step_name, base_dir=None):
    """Saves a snapshot of the dataframe in the user's workspace and returns the path (manage.snapshots.save)."""
    folder = Path(base_dir) if base_dir is not None else snapshot_folders(get_current_scope())[2]
    return save_snapshot_to(df, step_name, folder)


# Helper to extract statistics for context columns (Guided Mode)
def _tried(
    sugg: dict,
    formula: str,
    data: pd.DataFrame,
    target: str | None = None,
    population: PopulationResult | None = None,
) -> FormulaTrial:
    """An AI suggestion's formula tried on the data (enrich.formulas.try_formula), on the rows of ``population`` when
    one is given, kept on the suggestion: tried again only for another formula, target, version of the data or
    population, not at every rerun. The version is the fingerprint of the Enrich data, which the page receives as a
    new frame at every run."""
    rows = None if population is None else population.rows_fingerprint
    key = (formula, target, get_state().session.draft_fp, rows)
    if sugg.get("_tried_on") != key:
        scope = data if population is None else data.loc[data.index.intersection(population.included)]
        try:
            trial = try_formula(formula, scope, target=target)
        except WorkerUnavailable as exc:  # not tried: said on the suggestion, kept nowhere, tried again next run
            return FormulaTrial(problem=str(exc), tried=False)
        sugg["_trial"], sugg["_tried_on"] = trial, key
    return sugg["_trial"]


def _from_missing(counts: list[tuple[str, int]]) -> str:
    """The rows that got a value although an input is missing (a comparison or np.where answers "false" there)."""
    if not counts:
        return ""
    return " (" + ", ".join(f"{n:,} from a missing {as_code(name)}" for name, n in counts[:3]) + ")"


def _show_trial(trial: FormulaTrial, gives: str) -> None:
    """What a suggestion gives on the data, or why it cannot be computed there (its text as code: it quotes values;
    the application's own sentence for a limit of the worker, or for no worker, as text)."""
    if not trial.tried:
        st.caption(f":material/hourglass_empty: Not tried on your data yet. {plain(trial.problem, limit=400)}")
    elif trial.ok:
        st.caption(f":material/check_circle: On your data: {gives}.")
        for warning in trial.warnings:
            st.caption(f":material/warning: {as_code(warning, limit=120)}")
    elif trial.stopped:
        st.caption(f":material/error: Cannot be computed on your data: {plain(trial.problem, limit=400)}")
    else:
        st.caption(f":material/error: Cannot be computed on your data: {as_code(trial.problem, limit=300)}")


def extract_column_stats(df, columns):
    """
    What the AI engine is told about the selected columns for its unit hints: their percentiles, or the frequent
    values that may carry a unit such as "mg/dL" (manage.ai_payload: a summary, never a row or an extreme value).
    """
    return {
        profile["name"]: {key: value for key, value in profile.items() if key != "name"}
        for profile in column_profile(df, columns)
    }


# TBD: Rework the cat of missingforest based on set(binary + cat)
def app():
    """
    Main application function of the Enrich page (Data > Enrich).
    
    Handles:
    1. External Data Upload and Enrichment
    2. Targeted Imputation (Manual/AI-assisted)
    3. Global Imputation (MICE, KNN, etc.)
    4. Dataset Versioning and Persistence
    """

    # The session's dataset store and trace (its services build them); the AI engine is built by Settings, when
    # used
    state = get_state()
    state.db_manager
    state.transformation_manager

    # Dataset versions are managed from the shell sidebar (ui/shell.py).

    # Trace replay and reports live on the Reproduce page (single replay engine, audit E10).

    # The Enrich draft banner sits above the tabs. It is filled at the end of the run, so that it also lists the
    # changes staged by this run (rendered after the tabs, it used to appear at the bottom of the page).
    draft_slot = st.container()

    # Main navigation tabs; a link can open one of them (the Start page's Derived variables: ui.nav.PageDef.tabs)
    main_tab, impute_tab, define_var_tab = linked_tabs("enrich", [
    "Import External Data",
    "Handle Missing Data",
    "Create New Variables"
    ])
    # 1. Add External Data
    with main_tab:
        filtered_main_data = filtered_enrichment_data = None  # set once each file is chosen
        with st.expander("Upload External Data", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Main Dataset")
                main_data = handle_main_data_upload()
                if main_data is not None:
                    st.dataframe(main_data.head(), width='stretch')
                    st.info(f"Rows: {len(main_data)} | Columns: {len(main_data.columns)}")

                    selected_columns_main = st.multiselect(
                        "Select columns to retain in Main Dataset",
                        options=main_data.columns.tolist(),
                        default=main_data.columns.tolist()
                    )
                    filtered_main_data = main_data[selected_columns_main]

            with col2:
                st.subheader("Enrichment Dataset")
                enrichment_data, input_file = handle_enrichment_data_upload()
                if enrichment_data is not None:
                    st.dataframe(enrichment_data.head(), width='stretch')
                    st.info(f"Rows: {len(enrichment_data)} | Columns: {len(enrichment_data.columns)}")

                    selected_columns_enrichment = st.multiselect(
                        "Select columns to retain in Enrichment Dataset",
                        options=enrichment_data.columns.tolist(),
                        default=enrichment_data.columns.tolist()
                    )
                    filtered_enrichment_data = enrichment_data[selected_columns_enrichment]

        with st.expander("Enrichment Configuration", expanded=False):
            if main_data is not None and enrichment_data is not None:
                enriched_df = configure_enrichment(
                    main_df=filtered_main_data,
                    enrichment_df=filtered_enrichment_data,
                    enrichment_file_path=input_file
                )
                if enriched_df is not None:
                    st.success("Enrichment added to the Enrich draft: apply the draft (top of the page) to use it in the "
                               "analyses.")
            else:
                st.warning("Please upload both datasets first.")


        with st.expander("Results", expanded=False):
            if 'enriched_df' in st.session_state and st.session_state['enriched_df'] is not None and filtered_main_data is not None:
                display_external_data_results(st.session_state['enriched_df'], filtered_main_data)
            else:
                st.warning("No enrichment results available. Please complete the enrichment process first.")

    # 2. Handle Missing Values
    # 2. Handle Missing Values
    with impute_tab:
        if st.session_state.get('enriched_df') is None:
            no_dataset()
            with define_var_tab:
                no_dataset()
            return

        # in the order of the handbook: the variables other variables determine, then exact, then statistical
        tab_derived, tab_targeted, tab_global, tab_multiple = linked_tabs("enrich", [
            "Derived variables",
            "Targeted Imputation (Custom Formula)",
            "Global Imputation (single imputation)",
            "Multiple imputation (for inference)",
        ], depth=1)
        with tab_derived:
            render_derived_variables()
        with tab_multiple:
            render_multiple_imputation()
        
        # --- TAB 1: Targeted Imputation ---
        with tab_targeted:
            st.markdown("### Targeted Imputation")
            st.info("Use this mode to manually fix specific columns using formulas or AI suggestions.")
            
            main_data = st.session_state['enriched_df']
            # Computed on, and filling, the rows of the analysis population only, as the global imputation: an
            # aggregate such as a mean sees no excluded patient, and the excluded rows keep their missing values
            # (enrich.imputation_service.fill_with_formula, which the replay uses too)
            target_state = get_state()
            target_scope = target_state.population_scope(main_data)
            target_population = target_scope.population if target_scope.scoped else None
            if target_scope.blocked:
                st.error("The analysis population cannot be evaluated: correct or untick the criterion in the "
                         "sidebar before imputing.")
            if target_population is not None:
                st.info(f"The formula is computed on, and fills, the {len(target_scope.rows):,} rows of the "
                        f"analysis population ({target_population.label}); the excluded rows keep their missing "
                        "values.", icon=":material/filter_alt:")
            in_scope = main_data.loc[target_scope.rows]
            missing_counts = in_scope.isnull().sum()
            cols_with_missing = missing_counts[missing_counts > 0].index.tolist()

            if not cols_with_missing:
                where = "the analysis population" if target_population is not None else "the current dataset"
                st.success(f"No missing values found in {where}.")
            else:
                col_target, col_rag = st.columns([1, 2])
                with col_target:
                    target_var = st.selectbox("Select Variable to Impute", cols_with_missing, key="target_impute_var")
                
                # AI Suggestions
                if 'rag_manager' in st.session_state and st.session_state.rag_manager.initialized:
                    with st.expander("AI Imputation Suggestions (RAG)", expanded=True):
                        
                        # Mode Selection
                        suggestion_mode = st.radio(
                            "Suggestion Mode:",
                            ["Free Thinking (Auto)", "Guided (with Hints)"],
                            horizontal=True,
                            help="Free Thinking scans all columns. Guided allows you to provide a specific clue and limit the context."
                        )
                        
                        search_hint = None
                        context_cols = None
                        
                        if "Guided" in suggestion_mode:
                            st.info("Provide a hint (e.g., 'Unit conversion') and select relevant columns.")
                            col_hint, col_ctx = st.columns([1, 1])
                            with col_hint:
                                search_hint = st.text_input("Clue / Hint", placeholder="e.g. Reverse BMI calculation")
                            with col_ctx:
                                context_cols = st.multiselect(
                                    "Context Columns", 
                                    options=[c for c in main_data.columns if c != target_var],
                                    help="Select columns that are likely related to the target variable."
                                )

                        if st.button("Generate Formula Suggestions", key="gen_impute_sugg"):
                            with st.spinner("Analyzing relationships..."):
                                available_cols = [c for c in main_data.columns if c != target_var]
                                
                                # Prepare context stats for Guided Mode to help with units/ranges
                                context_stats = None
                                if context_cols:
                                    context_stats = extract_column_stats(main_data, context_cols + [target_var])
                                
                                suggestions, error = st.session_state.rag_manager.suggest_imputation_formulas(
                                    target_variable=target_var,
                                    available_columns=available_cols,
                                    search_hint=search_hint,
                                    context_columns=context_cols,
                                    context_stats=context_stats,
                                    # how each column is stored (number, text, date...), so that a text column is
                                    # compared with text: no value is sent
                                    column_kinds=column_kinds(
                                        main_data,
                                        [*available_cols, target_var],
                                        date_columns=DataAnalyzer(main_data).date_cols,
                                    ),
                                )

                                if error:
                                    st.error(f"RAG Error: {plain(error, limit=500)}")
                                elif suggestions:
                                    st.session_state['imputation_suggestions'] = suggestions
                                    st.session_state['imputation_suggestions_for'] = target_var
                                else:
                                    st.warning("No suggestions found.")

                        # the suggestions for the variable shown, each tried on the data before it can be used
                        if st.session_state.get('imputation_suggestions_for', target_var) == target_var:
                            missing_now = in_scope[target_var].isna()  # in the analysis population
                            for i, sugg in enumerate(st.session_state.get('imputation_suggestions', [])):
                                formula = formula_from_model(
                                    sugg.get('formula', ''), targets=[target_var, str(sugg.get('name') or '')]
                                )
                                trial = _tried(
                                    sugg, formula, main_data, target=target_var, population=target_population
                                )
                                st.markdown(f"**Option {i+1}: {plain(sugg.get('name', 'Formula'), limit=120)}**")
                                st.code(formula)
                                st.caption(plain(sugg.get('reasoning', ''), limit=1000))
                                fills = int((missing_now & trial.given()).sum()) if trial.ok else 0
                                _show_trial(
                                    trial,
                                    f"fills {fills:,} of the {int(missing_now.sum()):,} missing values of "
                                    f"{as_code(target_var)}"
                                    + _from_missing(trial.from_missing(in_scope, within=missing_now)),
                                )
                                if st.button(f"Use Formula #{i+1}", key=f"use_imp_sugg_{i}", disabled=not trial.ok):
                                    st.session_state['imputation_formula_input'] = formula
                                    st.rerun()

                # Formula Input
                st.markdown("#### Formula Editor")
                formula_input = st.text_area(
                    "Enter Imputation Formula", 
                    value=st.session_state.get('imputation_formula_input', ''),
                    key="imputation_formula_input",
                    help="Use standard operators (+, -, *, /) and column names. Example, a missing weight: "
                         "bmi * (height_cm / 100) ** 2"
                )
                exact = st.checkbox(
                    "Exact formula: the other variables determine the value",
                    key="imputation_exact",
                    help=(
                        "Tick it when the formula gives the true value, e.g. a weight from the BMI and the height, or "
                        "a total from its parts. The values are then imputed exactly: the analyses and the multiple "
                        "imputation keep them as observed values, without the single-imputation warning. Leave it "
                        "unticked for an approximation or a proxy: the values are then flagged like any single "
                        "imputation. A formula that uses other rows (a mean, a quantile, a rank) cannot be exact. "
                        "An exact formula fills only the rows where every one of its variables has a value, and a "
                        "value it computes from a single-imputed one counts as single-imputed."
                    ),
                )

                if st.button(
                    "Apply Targeted Imputation", type="primary", disabled=not formula_input or target_scope.blocked
                ):
                    try:
                        reading = read_formula(formula_input)
                        # a formula of each row's own values, or of other rows too (an aggregate): recorded, as
                        # the notice about imputations on other rows needs it
                        other = other_rows(formula_input, in_scope)
                        if reading.problem:
                            st.error(f"Formula Error: {reading.problem}")
                        # a new formula: ^ is refused (a recorded one replays as it was computed)
                        elif reading.power_caret:
                            st.error(f"Formula Error: {CARET_IS_NOT_A_POWER}")
                        elif exact and other:
                            st.error(NOT_ROW_WISE.format(reason=other))
                        else:
                            # computed on, and filling, the analysis population (every row when no criterion is
                            # ticked): the session data changes through the draft only. An exact formula fills only
                            # the rows where every variable of it has a value (np.where answers a missing one "false")
                            filled, filled_count = fill_with_formula(
                                main_data,
                                target_var,
                                formula_input,
                                target_scope.rows,
                                complete_inputs=bool(exact),
                                finite_only=bool(exact),
                            )
                            left = (
                                left_missing(main_data, target_var, formula_input, target_scope.rows)
                                if exact
                                else (0, ())
                            )
                            if filled_count > 0:
                                st.success(f"Successfully filled {filled_count} missing values in '{target_var}'!")
                                snapshot_path = save_snapshot(filled, f"impute_{target_var}")
                                target_state.stage(
                                    filled,
                                    "targeted_imputation",
                                    {
                                        "target_variable": target_var,
                                        "formula": formula_input,
                                        "filled_count": int(filled_count),
                                        "exact": bool(exact),
                                        "row_wise": other is None,
                                        "complete_inputs": bool(exact),
                                        "finite_only": bool(exact),  # an infinity is no exact value
                                        # a value computed from a single-imputed one is single-imputed
                                        "inputs": formula_inputs(formula_input, target_var, main_data),
                                    },
                                    describe_formula_fill(
                                        target_var,
                                        filled_count,
                                        exact=bool(exact),
                                        n_rows=len(target_scope.rows) if target_scope.scoped else None,
                                        left=left,
                                    ),
                                    # also with no criterion ticked: the draft then knows when one is ticked later
                                    population=target_scope.population,
                                    output_dataset_path=snapshot_path,
                                )
                                st.rerun()
                            elif left[0]:
                                st.warning(
                                    f"No missing value of {as_code(target_var)} was filled: where it is missing, "
                                    f"{' or '.join(as_code(c) for c in left[1])} has no value, and an exact formula "
                                    "needs every one of its variables."
                                )
                            else:
                                st.warning("Formula computed successfully but didn't fill any missing values (check data overlap).")
                    except ValueError as e:  # the formula cannot be computed on the data (fill_with_formula)
                        st.error(f"Formula Error: {plain(e, limit=500)}")
                    except Exception as e:
                        st.error(f"Execution Error: {plain(e, limit=500)}")


        # --- TAB 2: Global Imputation ---
        with tab_global:
            st.markdown("### Global & Automated Imputation")
            st.info("Use this mode to fill all missing values at once with a single imputation (mean, median, KNN, chained equations or tree-based).")
            st.warning(
                "Single imputation fills each missing cell once. P-values and confidence intervals computed on the "
                "imputed dataset will be too narrow because the uncertainty of the imputation is ignored. Use it for "
                "exploration and visualisation; for inference prefer complete-case analysis with a sensitivity check "
                "or multiple imputation (next tab)."
            )

            main_data = st.session_state['enriched_df']

            # The imputation is fitted on, and fills, the rows of the analysis population only: excluded patients
            # neither inform nor receive imputed values (follow-up programme M1)
            state = get_state()
            scope = state.population_scope(main_data)
            population, blocked, scoped, rows = scope.population, scope.blocked, scope.scoped, scope.rows
            if blocked:
                st.error("The analysis population cannot be evaluated: correct or untick the criterion in the "
                         "sidebar before imputing.")
            if scoped and population is not None:
                st.info(f"Imputation is fitted on, and fills, the {len(rows):,} rows of the analysis population "
                        f"({population.label}); the excluded rows keep their missing values.",
                        icon=":material/filter_alt:")

            # --- Missing Data Overview (rows that would be imputed) ---
            missing_counts = main_data.loc[rows].isnull().sum()
            total_cells = np.prod(main_data.loc[rows].shape)
            total_missing = missing_counts.sum()
            missing_percent = (total_missing / total_cells) * 100
            
            col_metrics1, col_metrics2 = st.columns([1, 3])
            with col_metrics1:
                st.metric("Total Missing Values", f"{total_missing}", delta=f"{missing_percent:.2f}%")
            with col_metrics2:
                if missing_percent > 0:
                    st.info("**Tip:** With correlated variables, chained-equation or tree-based imputation usually reproduces the data structure better than mean/median imputation.")
            
            if missing_percent > 0:
                with st.expander("View Missing Values Details"):
                    st.dataframe(missing_counts[missing_counts > 0].rename("Missing Count"), width='stretch')
            else:
                st.success("No missing values detected! You can skip this step unless you want to re-process.")

            # Parameter selection
            st.subheader("Select Imputation Parameters")
            
            col1, col2 = st.columns(2)
            with col1:
                numerical_imputation_method = st.selectbox(
                    "Numerical Imputation Method",
                    available_methods(["Mean", "Median", "KNN", "MICE", "MissForest"])[0],
                    format_func=lambda m: {
                        "KNN": "K-nearest neighbours",
                        "MICE": "Chained equations (IterativeImputer, single imputation)",
                        "MissForest": "Tree-based iterative (missForest algorithm with LightGBM)",
                    }.get(m, m),
                    help="Chained equations: each variable with missing values is predicted from the others "
                         "(scikit-learn IterativeImputer, one deterministic pass). This is single imputation, "
                         "not multiple imputation: no pooled uncertainty.",
                )
            with col2:
                categorical_imputation_method = st.selectbox(
                    "Categorical Imputation Method",
                    available_methods(["Most_Frequent", "MissForest"])[0],
                    format_func=lambda m: {
                        "Most_Frequent": "Most frequent value",
                        "MissForest": "Tree-based iterative (missForest algorithm with LightGBM)",
                    }.get(m, m),
                )
            
            if not method_available("MissForest"):
                st.caption(missing_methods_message(["MissForest"]))
            if categorical_imputation_method == numerical_imputation_method:
                st.info(f"{categorical_imputation_method} has been chosen for both numerical and categorical columns, a unified approach will be used.")
            
            col3, col4 = st.columns(2)
            column_changing_help = ("Changes the columns of the table, so it is only available when every row is "
                                    "imputed (no criterion ticked).") if scoped else None
            with col3:
                cat_encoder = st.checkbox("Apply One-Hot Encoding to Categorical Columns?", value=False,
                                          disabled=scoped, help=column_changing_help)
            with col4:
                num_scaler = st.checkbox("Scale Numerical Columns?", value=False, disabled=scoped,
                                         help=column_changing_help)

            # --- Advanced Settings ---
            with st.expander("Advanced Settings (Remainder Columns)"):
                remainder_option = st.radio(
                    "Handle Remainder Columns",
                    options=["Auto-detect", "Specify", "None"],
                    index=0
                )

                remainder_columns = None
                if remainder_option == "Specify":
                    remainder_columns = st.multiselect(
                        "Select Remainder Columns",
                        options=main_data.columns.tolist()
                    )
                elif remainder_option == "Auto-detect":
                    remainder_columns = "auto"

                remainder_strategy = st.selectbox(
                    "Remainder Strategy",
                    ["passthrough"] if scoped else ["passthrough", "drop"],
                    help="Dropping remainder columns changes the table: only when every row is imputed."
                )
                remainder_threshold = st.slider(
                    "Remainder Threshold for Auto-detection",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.3,
                    step=0.05,
                    help="Filter out non-numeric columns having a ratio distinct modalities / non empty rows higher than the fixed threshold"
                )

            # The declared derived variables (Derived variables tab): kept out of the imputation and computed
            # afterwards from the imputed values, so that each keeps its formula (enrich.derived.recomputed)
            usable = [
                d
                for d, _ in recomputed(state.derived_variables, state.derived_check)
                if d.target in main_data.columns
            ]
            recompute = False
            if usable:
                transformed = bool(cat_encoder or num_scaler or remainder_strategy == "drop")
                recompute = st.checkbox(
                    "Compute the declared derived variables' missing values from the imputed values",
                    value=True,
                    key="global_recompute_derived",
                    disabled=transformed,
                    help="A derived variable imputed as a variable of its own no longer follows its formula (an "
                    "imputed BMI is not the weight over the height squared); with chained equations or missForest, "
                    "the height and the BMI then predict each other, so that they barely move from their first "
                    "guesses. Ticked, what "
                    "the formulas give exactly is filled first; each derived variable still missing is then kept "
                    "out of the imputation, neither imputed nor used to impute any other variable, and its missing "
                    "values are computed by its formula from the imputed values. Its recorded values are kept; they "
                    "help recover a variable of the formula only through an inverse.",
                ) and not transformed
                names = ", ".join(as_code(d.target) for d in usable)
                st.caption(
                    f"{names}: their missing values are computed from the imputed values after the imputation; a "
                    "value computed from an imputed one is single-imputed."
                    if not transformed
                    else f"{names}: imputed as the others. Computing them is unavailable with one-hot encoding, "
                    "scaling or dropped columns: a formula of transformed values would give wrong values."
                )

            # Apply imputation
            if st.button("Apply Imputer", type="primary", disabled=blocked):
                try:
                    # Define a placeholder for the progress bar
                    progress_placeholder = st.empty()
                    # Fitted on the analysis population (every row when no criterion is ticked); with the derived
                    # variables recomputed, three parts that reach the draft together or not at all
                    result = state.impute_single(
                        {
                            "numerical": numerical_imputation_method,
                            "categorical": categorical_imputation_method,
                            "cat_encoder": cat_encoder,
                            "num_scaler": num_scaler,
                            "remainder_columns": remainder_columns,
                            "remainder_strategy": remainder_strategy,
                            "remainder_threshold": remainder_threshold,
                        },
                        recompute=recompute,
                        progress_placeholder=progress_placeholder,
                    )
                    df_imputed = result.outcome.frame
                    imputed_mask = result.outcome.mask.reindex(index=df_imputed.index, columns=df_imputed.columns,
                                                               fill_value=False)
                    if result.staged:
                        st.success("Imputation added to the Enrich draft: apply the draft (top of the page) to use "
                                   "it in the analyses.")
                    else:
                        st.info("Nothing to impute: the draft is unchanged.")
                    if recompute:
                        st.success(
                            f"Derived variables: {result.exact_first:,} values computed by their formulas before the "
                            f"imputation, {result.derived:,} from the imputed values after it; all in the draft."
                        )
                    if result.left:
                        st.warning(
                            "Still missing, as a variable of their formula has no value there even after the "
                            "imputation (a date or an identifier is not imputed): "
                            + ", ".join(f"{as_code(name)} {n:,}" for name, n in result.left.items())
                            + "."
                        )
                    if result.contradicted:
                        st.warning(
                            "Rows where a recorded derived variable no longer matches its imputed variables: "
                            + ", ".join(f"{as_code(name)} {n:,}" for name, n in result.contradicted.items())
                            + ". Declare an inverse of its definition to recover such a variable exactly from it."
                        )
                    if result.staged:
                        # Highlight imputed values
                        def highlight_imputed(data, mask):
                            """Apply highlighting to DataFrame based on imputed mask."""
                            styled = pd.DataFrame('', index=data.index, columns=data.columns)
                            styled[mask] = 'background-color: yellow'
                            return styled

                        styled_df = df_imputed.style.apply(highlight_imputed, mask=imputed_mask, axis=None)
                        st.write("Preview of Imputed Data:")
                        st.dataframe(styled_df, width="stretch")
                except Exception as e:
                    error_card(
                        "Imputation failed, and nothing of it was added to the draft. Check the columns listed under "
                        "Advanced settings.",
                        e,
                    )
        
        with st.expander("Results", expanded=False):
            if 'enriched_df' in st.session_state and st.session_state['enriched_df'] is not None:
                display_imputation_results(st.session_state['enriched_df'], main_data=st.session_state['working_df'])

    # 3. Define New Variables
    with define_var_tab:
        with st.expander("Apply Common Transformations to Multiple Selected Variables", expanded=True):
            
            transformed_data = compute_transformations(st.session_state['enriched_df'])
            # If transformations were successfully applied, merge the data
            if transformed_data is not None:
                if 'enriched_df' in st.session_state and st.session_state['enriched_df'] is not None:
                    # Add transformed columns to main_data
                    main_data = st.session_state['enriched_df']
                    st.success("Transformed data has been successfully added to the main dataset.")
                    st.subheader("Show Updated Dataset")
                    st.dataframe(main_data, width="stretch") #st.session_state['enriched_df'])
            else:
                st.warning("No transformation to apply.")
            

        with st.expander("Variable Computation", expanded=True):
            if 'enriched_df' in st.session_state and st.session_state['enriched_df'] is not None:
                # the Enrich data as they are now: a tab above may have added a change to the draft in this run
                main_data = define_new_variables(st.session_state['enriched_df'])
            else:
                st.warning("No enriched dataset")
            
        with st.expander("Results", expanded=False):
            if 'enriched_df' in st.session_state and st.session_state['enriched_df'] is not None and main_data is not None:
                display_new_variables_results(main_data, main_data=st.session_state['working_df']) #st.session_state['enriched_df'] st.session_state['data']
            else:
                no_dataset()

    with draft_slot:
        render_draft_banner()
