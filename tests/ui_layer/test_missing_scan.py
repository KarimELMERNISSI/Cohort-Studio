"""
The scan of missing data on Validate's dashboard says what it did. Its sentence read "Found N significant dependencies
(Adjusted p < 0.05)" whatever the correction chosen, "None" included; the page computed the correction again on the
engine's table; and "Auto-Detect" chose each test by a Shapiro-Wilk test, another rule than on the analysis pages.
It compares the dates Data > Clean > Dates converts without asking as times, and its note names what it read as dates,
the tables given a Monte Carlo p-value and what it did not test. The single-variable mode runs the same engine with the
scan's words: it crossed a date by day and headlined it as the "Top Influencer".
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from app_pages.data_quality_dashboard import (
    _WHY_NOT,
    DATES_WHERE,
    GROUPS,
    LEVELS_PER_SECOND,
    LONG_DRAWS,
    MAR_LINE,
    MAR_MODES,
    MONTE_CARLO_SHOWN,
    MOST_BARS,
    NO_PROOF,
    RESULT_BELOW,
    RUN_STOPPED,
    SCAN_CORRECTIONS,
    SCAN_RULES,
    SCAN_TESTS,
    SCAN_TESTS_HELP,
    SCAN_TESTS_NOTE,
    SHARE_LABEL,
    SINGLE_INTRO,
    SLOW_DRAWS,
    STOP_RUN,
    UNDER,
    KeptRun,
    _how_long,
    _p_cell,
    _smallest,
    asked_of,
    dates_for_scan,
    dates_said,
    draw_seconds,
    drawn,
    draws_said,
    last_said,
    left_out,
    list_shown,
    not_tested_said,
    progress_said,
    scan_shown,
    sparse_said,
    value_shares,
    values_figure,
)
from app_pages.validate_dates import detections
from biostats import RANDOM_STATE
from biostats.missing import (
    _PREFERENCE_ALIASES,
    GAPS,
    MONTE_CARLO_REACHED,
    MONTE_CARLO_TEST,
    NOT_TESTED_REASONS,
    VALUES,
    DrawnTable,
    NotTested,
    ScanResult,
    drawn_tables,
    scan_missingness_dependencies,
    with_correction,
)
from biostats.multiplicity import normalize_method
from core.fingerprint import ensure_row_ids
from core.state import ParseOptions
from ingest.loaders import read_table
from ui import nav

ROOT = Path(__file__).resolve().parents[2]
MAIN = str(ROOT / "main.py")


def _frame(predictors: int = 10) -> pd.DataFrame:
    """A laboratory value missing when the first variable is high, and variables that have nothing to do with it."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(1, predictors + 1)})
    lab = rng.normal(size=300)
    lab[frame["x1"] > 0.5] = np.nan
    return frame.assign(lab=lab)


def _scan(frame: pd.DataFrame, correction: str) -> pd.DataFrame:
    return scan_missingness_dependencies(
        frame, ["lab"], correction=SCAN_CORRECTIONS[correction]
    ).table


def test_the_choices_are_those_the_engine_reads() -> None:
    """The selector shows what each choice runs; the values kept in the session are the engine's names."""
    assert all(key.lower() in _PREFERENCE_ALIASES for key in SCAN_TESTS)
    assert all(normalize_method(value) == value for value in SCAN_CORRECTIONS.values())
    assert (
        "Welch" in SCAN_TESTS["Force Parametric"]
        and "Mann-Whitney" in SCAN_TESTS["Force Non-Parametric"]
    )
    assert "fewer than 15 values" in SCAN_TESTS_NOTE and "pre-test" in SCAN_TESTS_NOTE
    # the modes: the values the session keeps, each shown as the page names it
    assert MAR_MODES == {
        "Single Variable Analysis": "Single variable analysis",
        "Global Dependency Scan": "Scan of the whole dataset",
    }


def test_the_panel_says_what_an_association_shows() -> None:
    """It called any association evidence against MCAR: gaps in the same rows are not (a visit missed by chance)."""
    assert "associated with the values, or the missingness, of other variables" in MAR_LINE
    assert (
        "An association with the values of another variable is evidence against MCAR." in MAR_LINE
    )
    assert "Gaps that fall in the same rows are not" in MAR_LINE
    assert "Neither shows MAR" in MAR_LINE and "influenced" not in MAR_LINE


@pytest.mark.parametrize("correction", ["Bonferroni", "Benjamini-Hochberg (FDR)"])
def test_an_adjusted_scan_says_how_it_was_adjusted(correction: str) -> None:
    table = _scan(_frame(), correction)
    shown, sentence, note = scan_shown(table, correction)
    under = int(table["Significant"].sum())
    name = correction.replace(" (FDR)", "")
    verb = "has" if under == 1 else "have"
    assert (
        sentence
        == f"{under} of 10 tests {verb} an adjusted p-value under 0.05 ({name} over the 10 tests)."
    )
    assert list(shown[UNDER]) == ["Yes" if value else "No" for value in table["Significant"]]
    # one paragraph a subject: what the table holds, then the caution
    assert note == "Every test performed is listed.\n\nAn association is not a cause."
    assert "Significant" in table.columns  # the engine's table is left as it was


def test_a_scan_of_one_test_is_said_in_the_singular() -> None:
    """It read "1 of 1 test has an adjusted p-value under 0.05 (Bonferroni over the 1 tests)."."""
    sentence = scan_shown(_scan(_frame(1), "Bonferroni"), "Bonferroni")[1]
    assert sentence.startswith(("0 of 1 test have ", "1 of 1 test has "))
    assert sentence.endswith("an adjusted p-value under 0.05 (Bonferroni over the 1 test).")


def test_a_scan_without_correction_says_unadjusted_and_what_chance_gives() -> None:
    table = _scan(_frame(40), "None")
    shown, sentence, note = scan_shown(table, "None")
    under = int((table["P-Value"] < 0.05).sum())
    assert "P-Value (Adj)" not in shown.columns
    assert list(shown[UNDER]).count("Yes") == under >= 1
    assert sentence.startswith(f"{under} of 40 tests ")
    assert "p < 0.05, unadjusted: about 2 are expected by chance alone" in sentence
    assert "adjusted p-value" not in sentence
    assert "No adjustment was asked for" in note and "not a cause" in note
    # few tests: chance gives less than one, and the sentence does not say "about 0"
    few = scan_shown(_scan(_frame(4), "None"), "None")[1]
    assert "of 4 tests " in few and "fewer than 1 is expected by chance alone" in few
    # the engine's own table: without a correction, its adjusted column (the raw p-value) is neither shown nor saved
    engine = scan_missingness_dependencies(_frame(4), targets=["lab"], correction="none").table
    assert "P-Value (Adj)" not in scan_shown(engine, "None")[0].columns


@pytest.mark.parametrize(
    ("correction", "made"),
    [
        ("None", "None ({})"),
        ("Bonferroni", "Bonferroni over {}"),
        ("Benjamini-Hochberg (FDR)", "Benjamini-Hochberg over {}"),
    ],
)
def test_the_downloaded_file_is_read_alone(correction: str, made: str) -> None:
    """
    The column that says whether a p-value is under 0.05 was named by the correction chosen, so that a script reading
    the file found it or not, and nothing in the file said which correction was made, over how many tests.
    """
    for predictors, tests in ((10, "10 tests"), (1, "1 test")):
        shown = scan_shown(_scan(_frame(predictors), correction), correction)[0]
        file = pd.read_csv(io.StringIO(shown.to_csv(index=False)))
        adjusted = [] if correction == "None" else ["P-Value (Adj)"]
        assert list(file.columns) == [
            *["Target Variable", "Predictor Variable", "Dependency Type", "Test Used", "P-Value"],
            *[*adjusted, "Under 0.05", "Correction"],
            *["Effect", "Direction", "n_missing", "n_recorded", "Compared"],
        ]
        # on every row, and words to pandas too, which reads "None" alone as a missing value
        assert set(file["Correction"]) == {made.format(tests)}
        under = file[(adjusted or ["P-Value"])[0]] < 0.05
        assert list(file["Under 0.05"]) == ["Yes" if value else "No" for value in under]
        assert file["Compared"].str.endswith("rows with lab missing vs recorded").all()


def test_a_row_of_gaps_is_read_alone_too() -> None:
    """
    a is missing in 5 rows of 100, and b in one of them. The test is one table of the two gaps: "b missing vs a missing"
    read as two groups. Its p-value, 5 in 100, is a hair under 0.05 as SciPy computes it: the file keeps that number,
    beside "No".
    """
    index = np.arange(100)
    frame = pd.DataFrame(
        {
            "a": np.where(index < 5, np.nan, 1.0 + index),
            "b": np.where(index == 0, np.nan, 2.0 + index % 7),
        }
    )
    table = scan_missingness_dependencies(frame, ["a"], ["b"], correction="none").table
    shown, sentence, _ = scan_shown(table, "None")
    [row] = pd.read_csv(io.StringIO(shown.to_csv(index=False))).to_dict("records")
    assert row["Compared"] == "whether b is missing: rows with a missing vs recorded"
    assert (row["n_missing"], row["n_recorded"]) == (5, 95)
    assert row["Direction"].startswith("1 row missing both (")
    assert row["P-Value"] == table["P-Value"].iloc[0] == pytest.approx(0.05, rel=1e-12)
    assert (row["Under 0.05"], row["Correction"]) == ("No", "None (1 test)")
    assert sentence.startswith("0 of 1 test have p < 0.05, unadjusted")


def test_nothing_under_005_is_said_to_be_no_proof_of_mcar() -> None:
    """With no p-value under 0.05 the note says what that does not show; with one, it does not."""
    rng = np.random.default_rng(11)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(1, 4)})
    lab = rng.normal(size=300)
    lab[rng.random(300) < 0.2] = np.nan  # missing completely at random
    table = _scan(frame.assign(lab=lab), "Bonferroni")
    shown, sentence, note = scan_shown(table, "Bonferroni")
    assert sentence.startswith("0 of 3 tests have"), sentence
    caution = f"{NO_PROOF.format('an adjusted')} An association is not a cause."
    assert note.split("\n\n")[-1] == caution
    assert caution.startswith(
        "No test of the values has an adjusted p-value under 0.05, which is no proof of MCAR"
    )
    assert "cannot be tested" in caution
    assert "no proof of MCAR" not in scan_shown(_scan(_frame(), "Bonferroni"), "Bonferroni")[2]
    # without a correction, a p-value: "None under 0.05" pointed back to the box, beside a correction named "None"
    raw = scan_shown(_scan(frame.assign(lab=lab), "None"), "None")[2]
    assert raw.split("\n\n")[-1].startswith(
        "No test of the values has a p-value under 0.05, which is no proof"
    )


def test_gaps_in_the_same_rows_do_not_lift_the_caution() -> None:
    """
    A visit missed by chance leaves two measures missing together: missing completely at random, their gaps in the same
    rows. That row under 0.05 is no evidence against MCAR (the panel's line), so the note still says that no test of
    the values is under 0.05, where it ended on "An association is not a cause." alone.
    """
    rng = np.random.default_rng(5)
    missed = rng.random(300) < 0.2
    sbp, ldl = rng.normal(size=300), rng.normal(size=300)
    sbp[missed] = np.nan
    ldl[missed] = np.nan
    frame = pd.DataFrame(
        {"x1": rng.normal(size=300), "x2": rng.normal(size=300), "sbp": sbp, "ldl": ldl}
    )
    for correction, which in (("Benjamini-Hochberg (FDR)", "an adjusted"), ("None", "a")):
        table = scan_missingness_dependencies(
            frame, ["sbp"], correction=SCAN_CORRECTIONS[correction]
        ).table
        shown, _, note = scan_shown(table, correction)
        assert list(table.loc[shown[UNDER] == "Yes", "Dependency Type"]) == [GAPS], table
        assert note.split("\n\n")[-1] == f"{NO_PROOF.format(which)} An association is not a cause."


def test_the_rules_are_declared_beside_the_choices() -> None:
    assert all(
        SCAN_TESTS[key].endswith("for every numeric variable and date")
        for key in ("Force Parametric", "Force Non-Parametric")
    )
    assert "or a date" in SCAN_TESTS_NOTE and SCAN_TESTS_NOTE.endswith(
        "You can ask for one test for every numeric variable and date instead; each row of the result names the "
        "test it ran."
    )
    assert SCAN_TESTS_HELP.startswith("This choice is for the numeric variables and the dates.")
    assert "Monte Carlo p-value" in SCAN_TESTS_HELP
    assert "more than a fifth of the expected counts below 5" in SCAN_TESTS_HELP
    assert "compared as a time" in SCAN_RULES and SCAN_RULES.endswith(
        "such as an identifier, is not tested: the note above the table names it."
    )
    # the single-variable mode runs the scan's engine: it says what it tests, and the rules
    assert "by its values only" in SINGLE_INTRO and SINGLE_INTRO.endswith(SCAN_RULES)
    assert "is tested by the scan of the whole dataset" in SINGLE_INTRO


def test_a_monte_carlo_p_value_is_said_in_the_note() -> None:
    rng = np.random.default_rng(4)
    site = np.array(["north"] * 96 + ["south"] * 96 + [f"r{i}" for i in range(1, 9)])
    lab = rng.normal(size=200)
    lab[rng.random(200) < 0.25] = np.nan
    table = scan_missingness_dependencies(
        pd.DataFrame({"site": site, "lab": lab}), targets=["lab"]
    ).table
    assert int((table["Test Used"] == MONTE_CARLO_TEST).sum()) == 1
    shown, _, note = scan_shown(table, "Benjamini-Hochberg (FDR)")
    assert sparse_said(1) in note.split("\n\n")  # a paragraph of its own
    # how its test reads, the p-value's floor, then what it rests on: all 9,999 tables under 0.05, fewer above
    assert sparse_said(1) == (
        "1 table larger than 2x2 is sparse (an expected count below 1, or more than a fifth of the expected counts "
        f'below 5). Its test reads "{MONTE_CARLO_SHOWN}": a p-value drawn from random tables with the same margins, '
        "never below 0.0001. Under 0.05 it rests on all 9,999 tables; above 0.05 it rests on fewer and is less "
        "precise, as the drawing stops once 500 of them reach the table's chi-square. Its Cramer's V is imprecise."
    )
    assert sparse_said(2).startswith("2 tables larger than 2x2 are sparse")
    assert "). Their test reads" in sparse_said(2) and "Their Cramer's V" in sparse_said(2)
    # the seed is in the downloaded file's name of the test, no longer on screen
    assert "seed" not in sparse_said(2) and f"seed {RANDOM_STATE} with" in MONTE_CARLO_TEST
    assert sparse_said(0) == ""
    assert note.endswith("An association is not a cause.")
    # the table keeps the engine's name, which the downloaded file holds; the screen shows the short one
    assert MONTE_CARLO_TEST in set(shown["Test Used"]) and MONTE_CARLO_TEST.startswith(
        MONTE_CARLO_SHOWN
    )
    assert "Monte Carlo" not in scan_shown(_scan(_frame(), "Bonferroni"), "Bonferroni")[2]


def test_a_long_drawing_is_said_before_the_run() -> None:
    """
    A text of thousands of values that is no identifier is crossed with each target, and up to 9,999 random tables are
    drawn for each table: 13 seconds a table of 7,000 levels, and the page said nothing before the run. The line says
    first how long the run can take at most, then the work by its counts (names and counts, never a value), then what
    ends the run. It gave an order of magnitude, read as an estimate: "this can take minutes" for a scan of 12 seconds.
    """
    plan = [DrawnTable(target, "postcode", 6_839) for target in ("hba1c", "ldl", "egfr")]
    assert draws_said(plan) == (
        "This scan can take up to two minutes, for the Monte Carlo p-values of its 3 sparse tables: `postcode` (6,839 "
        "different values) with 3 targets. Up to 9,999 random tables are drawn for each, fewer when its p-value is "
        "above 0.05. While it runs, *Stop the scan* ends it, and so does any other choice on the page, or opening "
        "another page."
    )
    # one target, as the analysis of one variable has: not counted, and the run named as the page names it
    assert draws_said(plan[:1], "analysis") == (
        "This analysis can take up to half a minute, for the Monte Carlo p-value of its sparse table: `postcode` "
        "(6,839 different values). Up to 9,999 random tables are drawn for it, fewer when its p-value is above 0.05. "
        "While it runs, *Stop the analysis* ends it, and so does any other choice on the page, or opening another "
        "page."
    )
    # the longest to draw first, three variables named, the others counted
    more = [
        *plan,
        DrawnTable("hba1c", "ward", 400),
        *(DrawnTable(target, "gp_practice", 9_000) for target in ("hba1c", "ldl")),
        DrawnTable("ldl", "employer", 2_500),
        DrawnTable("ldl", "village", 120),
    ]
    assert draws_said(more).startswith(
        "This scan can take up to five minutes, for the Monte Carlo p-values of its 8 sparse tables: `postcode` (6,839 "
        "different values) with 3 targets, `gp_practice` (9,000 different values) with 2 targets, `employer` (2,500 "
        "different values) with 1 target and 2 more variables. "
    )
    # a ceiling, never a figure: every table drawn to its end at 250 levels a second (4 ms a level), slower than the
    # laptop measured, and the first limit that holds the time counted
    assert LEVELS_PER_SECOND == 250 and SLOW_DRAWS == 20 and LONG_DRAWS == 120
    assert draw_seconds(plan) == pytest.approx(3 * 6_839 / 250)
    assert [
        _how_long(seconds) for seconds in (20, 30, 30.1, 60, 120, 120.1, 300, 600, 1_800, 3_600)
    ] == [
        "up to half a minute",
        "up to half a minute",
        "up to a minute",
        "up to a minute",
        "up to two minutes",
        "up to five minutes",
        "up to five minutes",
        "up to ten minutes",
        "up to half an hour",
        "up to an hour",
    ]
    assert _how_long(3_600.1) == "more than an hour"
    assert "can take up to half an hour" in draws_said(
        [DrawnTable(f"t{i}", "code", 20_000) for i in range(12)]
    )
    assert "can take more than an hour" in draws_said(
        [DrawnTable(f"t{i}", "code", 50_000) for i in range(30)]
    )
    # most scans draw nothing long: nothing is said under 20 seconds (the tutorial's 16 tables of 8 and 10 levels)
    assert draws_said([]) == ""
    assert draws_said([DrawnTable(f"t{i}", "site", 8) for i in range(16)]) == ""
    assert draws_said([DrawnTable("lab", "code", 4_999)]) == ""
    assert draws_said([DrawnTable("lab", "code", 5_000)]).startswith(
        "This scan can take up to half a minute, for the Monte Carlo p-value of its sparse table: `code` (5,000 "
    )
    # a name is the user's text: as code, without its backticks, a line break as a space
    assert "`post code` (" in draws_said([DrawnTable("lab", "po`st\ncode", 5_000)])


def test_p_values_are_written_as_elsewhere_in_the_application() -> None:
    """The table read "0.0000" for a p-value under 0.00005."""
    assert _p_cell(3e-7) == "< 0.001"
    assert _p_cell(0.0172) == "0.017"
    assert _p_cell(0.0499) == "0.0499"


def _said(not_tested: list[NotTested], targets: list, dated=()) -> str:
    return not_tested_said(left_out(not_tested, targets, dated))


def test_what_was_not_tested_is_named_with_its_targets() -> None:
    targets = [f"t{i}" for i in range(1, 9)]
    every = [NotTested(t, "patient_id", VALUES, "identifier", 1206, 1200) for t in targets]
    assert _said(every, targets) == (
        "Not tested: `patient_id` with the 8 targets (1,200 different values among 1,206 recorded: an identifier, "
        "free text, or numbers written as text)."
    )
    some = [
        NotTested(t, "visit", VALUES, "small_group", 40, n_missing=3, n_recorded=37)
        for t in ("t1", "t2")
    ]
    assert _said(some, targets) == (
        "Not tested: `visit` with `t1` and `t2` (fewer than 5 rows where the target is missing, or where it is "
        "recorded)."
    )
    # a test of two variables' gaps
    gaps = [NotTested("t1", "visit", GAPS, "no_p_value", n_missing=3, n_recorded=37)]
    assert _said(gaps, ["t1", "t2"]) == (
        "Not tested: the gaps of `visit` with `t1` (the test gave no p-value)."
    )
    # one target asked about: the variable chosen just above is not named again
    one = [NotTested("t1", "patient_id", VALUES, "identifier", 1206, 1200)]
    assert _said(one, ["t1"]) == (
        "Not tested: `patient_id` (1,200 different values among 1,206 recorded: an identifier, free text, or numbers "
        "written as text)."
    )
    # a text written as dates that Data > Clean > Dates converts only once asked: where to convert it
    assert DATES_WHERE == "Data > Clean > Dates"
    dated = _said(
        [NotTested("t1", "visit_date", VALUES, "identifier", 160, 160)], ["t1"], ["visit_date"]
    )
    assert dated == (
        "Not tested: `visit_date` (160 different values among 160 recorded, written as dates that *Data > Clean > "
        "Dates* converts only once you choose how to read them, such as the order of day and month: convert them "
        "there to compare them as times)."
    )
    # a target's own reason, once; the other variables' clauses count only the targets they were crossed with
    empty = [NotTested("t2", p, VALUES, "target_all_missing") for p in ("a", "b")]
    few = [NotTested("t1", "a", VALUES, "few_recorded", 8)]
    assert _said(empty + few, ["t1", "t2"]) == (
        "Not tested: `t2` as a target (missing in every row); `a` with `t1` (8 values recorded, fewer than 10)."
    )
    assert _said([], targets) == ""


def _rows(clauses: list) -> list[dict]:
    return [row for clause in clauses for row in clause.rows()]


def test_the_note_names_three_and_the_list_names_every_one() -> None:
    """At 10 clauses, a frame of 13 variables the scan cannot test gave a part of 149 words, the last 3 named nowhere."""
    apart = [NotTested("t1", f"v{i}", VALUES, "few_recorded", i + 1) for i in range(9)]
    clauses = left_out(apart, ["t1"])
    said = not_tested_said(clauses)
    assert said.startswith(
        "Not tested: `v0` (1 value recorded, fewer than 10); `v1` (2 values recorded"
    )
    assert said.endswith(
        "`v2` (3 values recorded, fewer than 10); and 6 more, listed under *Tests not run* below."
    )
    assert list_shown(clauses)
    rows = _rows(clauses)
    assert len(rows) == 9 and rows[8] == {
        "Variable": "v8",
        "With": "t1",
        "Way": "Values",
        "Why": "9 values recorded, fewer than 10",
    }
    # in the list, a target's own reason, a test of gaps, and a place without its italics
    others = left_out(
        [
            NotTested("t2", "a", VALUES, "target_all_missing"),
            NotTested("t1", "b", GAPS, "no_p_value"),
            NotTested("t1", "visit_date", VALUES, "identifier", 160, 160),
        ],
        ["t1", "t2"],
        ["visit_date"],
    )
    assert _rows(others)[:2] == [
        {"Variable": "t2 as a target", "With": "", "Way": "Neither", "Why": "missing in every row"},
        {"Variable": "b", "With": "t1", "Way": "Missingness", "Why": "the test gave no p-value"},
    ]
    assert "that Data > Clean > Dates converts only once" in _rows(others)[2]["Why"]
    # three clauses, each name said: no list
    assert not list_shown(others)


def test_the_variables_of_one_reason_are_named_once() -> None:
    """
    Four identifiers repeated the same 15 words three times, then "and 1 more": the variables that share a reason, a
    way and targets are one clause, at the place of the first, and the note names five of them.
    """
    mixed = [
        NotTested("t1", "k1", VALUES, "single_value", 20),
        NotTested("t1", "a", VALUES, "few_recorded", 8),
        NotTested("t1", "k2", VALUES, "single_value", 20),
    ]
    clauses = left_out(mixed, ["t1"])
    assert not_tested_said(clauses) == (
        "Not tested: `k1` and `k2` (a single value wherever it is recorded); `a` (8 values recorded, fewer than 10)."
    )
    assert not list_shown(clauses)
    same = [NotTested("t1", f"k{i}", VALUES, "single_value", 20) for i in range(8)]
    clauses = left_out(same, ["t1"])
    assert not_tested_said(clauses) == (
        "Not tested: `k0`, `k1`, `k2`, `k3`, `k4` and 3 more (a single value wherever it is recorded); every one is "
        "listed under *Tests not run* below."
    )
    # a name the note leaves out is in the list
    assert list_shown(clauses) and [row["Variable"] for row in _rows(clauses)] == [
        f"k{i}" for i in range(8)
    ]
    # two targets of the same reason; the same words with other targets stay apart
    empty = [NotTested(t, "a", VALUES, "target_all_missing") for t in ("t2", "t3")]
    assert (
        _said(empty, ["t1", "t2", "t3"])
        == "Not tested: `t2` and `t3` as targets (missing in every row)."
    )
    small = [
        NotTested("t1", "x", VALUES, "small_group", 40, n_missing=3, n_recorded=37),
        NotTested("t2", "y", VALUES, "small_group", 40, n_missing=3, n_recorded=37),
    ]
    assert _said(small, ["t1", "t2"]) == (
        "Not tested: `x` with `t1` (fewer than 5 rows where the target is missing, or where it is recorded); `y` with "
        "`t2` (fewer than 5 rows where the target is missing, or where it is recorded)."
    )
    # the same words in another way stay apart
    ways = [NotTested("t1", "x", VALUES, "no_p_value"), NotTested("t1", "y", GAPS, "no_p_value")]
    assert len(left_out(ways, ["t1", "t2"])) == 2
    # the list's title counts the tests its clauses say, merged or not: one per target a variable was not tested with
    many = [NotTested(t, p, VALUES, "single_value", 20) for p in ("k1", "k2") for t in ("t1", "t2")]
    empty = [
        NotTested(t, p, VALUES, "target_all_missing")
        for t in ("t3", "t4")
        for p in ("k1", "k2", "x")
    ]
    clauses = left_out(many + empty + ways, ["t1", "t2", "t3", "t4"])
    assert (
        len(clauses) == 4
        and sum(clause.tests for clause in clauses) == len(many + empty + ways) == 12
    )


def _list_under_the_table() -> None:
    from app_pages.data_quality_dashboard import left_out, tests_not_run
    from biostats.missing import VALUES, NotTested

    same = [NotTested("t1", f"v{i}", VALUES, "single_value", 20) for i in range(13)]
    tests_not_run(left_out(same, ["t1"]))  # one reason: the note names five of the 13
    tests_not_run(left_out(same[:5], ["t1"]))  # five: the note names each, and no list is shown
    apart = [NotTested("t1", f"v{i}", VALUES, "few_recorded", i + 1) for i in range(4)]
    tests_not_run(left_out(apart, ["t1"]), one_target=True)  # four reasons: the note says three


def test_the_list_under_the_table_names_every_test_not_run() -> None:
    # the time given to the file's other scripts: under AppTest's own 3 seconds this one, of just under 3 seconds
    # alone, failed on a loaded machine
    at = AppTest.from_function(_list_under_the_table).run(timeout=60)
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    labels = [expander.label for expander in at.expander]
    assert (
        labels == ["Tests not run (13 tests)", "Tests not run (4 tests)"] and len(at.dataframe) == 2
    )
    every_row = at.dataframe[0].value
    assert list(every_row.columns) == ["Variable", "With", "Way", "Why"] and len(every_row) == 13
    # the analysis of one variable: the target and the way are the same on every row, and left out
    alone = at.dataframe[1].value
    assert list(alone.columns) == ["Variable", "Why"]
    assert alone["Variable"].tolist() == ["v0", "v1", "v2", "v3"]


def _one_variable_with_four_reasons(tested: bool) -> None:
    """One analysis a script, as on the page (its Stop button is one widget): with a variable that is tested, or none."""
    import numpy as np
    import pandas as pd
    import streamlit as st

    from app_pages.data_quality_dashboard import RUN_ROW, run_shown, run_tests

    rng = np.random.default_rng(7)
    x1 = rng.normal(size=200)
    lab = rng.normal(size=200)
    lab[x1 > 0.5] = np.nan
    few, fewer = np.full(200, np.nan), np.full(200, np.nan)
    few[:8], fewer[:6] = 1.0, 2.0
    frame = pd.DataFrame(
        {
            "lab": lab,
            "x1": x1,
            "few": few + np.arange(200),  # 8 values recorded
            "fewer": fewer + np.arange(200),  # 6
            "same": 1.0,  # a single value
            "code": [f"C{i:03d}" for i in range(200)],  # an identifier
        }
    )
    untested = ["few", "fewer", "same", "code"]
    predictors = ["x1", *untested] if tested else untested
    _, beside = st.columns(RUN_ROW)
    choices = ["lab"], predictors, "Auto-Detect"
    run_tests(frame, "analysis", *choices, beside)
    run_shown(frame, "analysis", *choices, "Benjamini-Hochberg (FDR)", st.empty())


def test_the_one_variable_list_comes_after_the_reading_of_its_table() -> None:
    """
    Four reasons, so the note says three: the list, without the columns that say the same on every row, follows the
    heading and figure that read the table (between them, once opened, its rows pushed them down), and stands under the
    note when nothing could be tested.
    """
    ran = {
        tested: AppTest.from_function(
            _one_variable_with_four_reasons, kwargs={"tested": tested}
        ).run(timeout=60)  # a scan, and a figure when a variable is tested
        for tested in (True, False)
    }
    for at in ran.values():
        assert not at.exception, [str(e.value)[:300] for e in at.exception]
        assert [expander.label for expander in at.expander] == ["Tests not run (4 tests)"]
        lists = [
            frame.value
            for frame in at.dataframe
            if list(frame.value.columns) == ["Variable", "Why"]
        ]
        assert [listed["Variable"].tolist() for listed in lists] == [
            ["few", "fewer", "same", "code"]
        ]
    at = ran[True]
    nodes = list(at.main)
    heading = next(
        i
        for i, node in enumerate(nodes)
        if node.type == "markdown" and "Smallest adjusted p-value: `x1`" in str(node.value)
    )
    figure = next(i for i, node in enumerate(nodes) if node.type == "plotly_chart")
    first_list = next(i for i, node in enumerate(nodes) if node.type == "expander")
    assert heading < figure < first_list
    assert "None of the selected variables could be tested." in [
        str(info.value) for info in ran[False].info
    ]


def _a_scan_larger_than_the_stylers_cells() -> None:
    import numpy as np
    import pandas as pd

    from app_pages.data_quality_dashboard import scan_shown, scan_table
    from biostats.missing import scan_missingness_dependencies

    rng = np.random.default_rng(7)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(1, 5)})
    lab = rng.normal(size=300)
    lab[frame["x1"] > 0.5] = np.nan
    table = scan_missingness_dependencies(
        frame.assign(lab=lab), targets=["lab"], correction="bonferroni"
    ).table
    shown = scan_shown(table, "Bonferroni")[0]
    with pd.option_context("styler.render.max_elements", shown.size - 1):
        scan_table(shown)  # one cell over the limit: shown without the Styler
    scan_table(shown)


def test_a_table_beyond_the_stylers_cells_is_shown_and_sorted_by_value() -> None:
    """
    A Styler draws at most pandas' "styler.render.max_elements" cells (262,144 unless set): beyond them, the table
    raised and the download under it was lost. Beyond them, its p-values are numbers given to three significant
    figures.
    """
    at = AppTest.from_function(_a_scan_larger_than_the_stylers_cells).run(timeout=60)
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    plain, styled = (json.loads(frame.proto.columns) for frame in at.dataframe)
    assert plain["P-Value"]["type_config"]["format"] == "%.3g"
    assert plain["P-Value (Adj)"]["type_config"]["format"] == "%.3g"
    assert "P-Value" not in styled  # formatted by the Styler: "< 0.001"
    assert plain["Dependency Type"]["label"] == styled["Dependency Type"]["label"] == "Way"
    assert pd.api.types.is_float_dtype(at.dataframe[0].value["P-Value"])


def test_every_reason_not_to_test_has_its_words() -> None:
    """The note says each reason the engine gives, from its counts: a reason added there is said here."""
    assert set(_WHY_NOT) == set(NOT_TESTED_REASONS)
    counted = NotTested("t", "p", VALUES, "identifier", 1206, 1200, n_missing=3, n_recorded=1203)
    assert all(_WHY_NOT[reason](counted) for reason in NOT_TESTED_REASONS)


def _dated_frame() -> pd.DataFrame:
    days = pd.Series(pd.date_range("2023-01-01", periods=300, freq="D"))
    low = days[days.dt.day <= 12].to_numpy()
    unread = days.dt.strftime("%d/%m/%Y")
    unread[:30] = "unknown"
    rng = np.random.default_rng(2)
    lab = rng.normal(size=300)
    lab[rng.random(300) < 0.3] = np.nan
    return pd.DataFrame(
        {
            "visit": days.dt.strftime("%d/%m/%Y"),  # days above 12: the data say day first
            "low": pd.Series(np.resize(low, 300)).dt.strftime("%d/%m/%Y"),  # every day 12 or under
            "unread": unread,  # 10 % that are not dates
            "lab": lab,
        }
    )


def test_the_scan_reads_as_dates_what_clean_dates_converts_without_asking() -> None:
    df = _dated_frame()
    found = detections(df, dayfirst=True)
    read = dates_for_scan(df, found, ["visit", "low", "unread", "lab"])
    assert list(read) == ["visit"] and pd.api.types.is_datetime64_any_dtype(read["visit"])
    assert not pd.api.types.is_datetime64_any_dtype(df["visit"])  # a reading on the side
    assert dates_said(df, read, found) == (
        "Read as dates for these tests only, as *Data > Clean > Dates* would convert them: `visit` (day first). A "
        "date is compared as a time; convert the column on *Data > Clean > Dates* to keep it as dates."
    )
    result = scan_missingness_dependencies(df, ["lab"], ["visit"], dates=read)
    assert "mean of visit, by " in result.table.iloc[0]["Direction"]
    # values that are not dates, under 5 %: counted, and left out of the value tests; a blank is missing, not left out
    df.loc[:9, "visit"] = "31/02/2023"
    df.loc[10:14, "visit"] = "  "
    found = detections(df, dayfirst=True)
    read = dates_for_scan(df, found, ["visit"])
    assert dates_said(df, read, found).endswith(
        "Of `visit`, 10 values that *Data > Clean > Dates* would set to missing (not dates, or placeholder dates) "
        "are left out of its value tests."
    )
    # counted on the frame scanned, whatever frame the detection was made on: read, and nothing left out
    later = df.iloc[20:]
    read_later = dates_for_scan(later, found, ["visit"])
    assert list(read_later) == ["visit"] and read_later["visit"].notna().all()
    assert dates_said(later, read_later, found).startswith("Read as dates for these tests only")
    assert "values that" not in dates_said(later, read_later, found)
    # two columns read: said in the plural
    df["visit2"] = df["visit"]
    found = detections(df, dayfirst=True)
    both = dates_said(df, dates_for_scan(df, found, ["visit", "visit2"]), found)
    assert "convert the columns on *Data > Clean > Dates* to keep them as dates." in both
    assert dates_said(df, {}, found) == ""


def test_the_date_of_the_smallest_p_value_is_drawn_as_it_was_compared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The figure is drawn when the result is shown, long after its run: a date held as text is read again, or it would
    be given as a table of its 300 days."""
    df = _dated_frame().assign(lab=np.where(np.arange(300) > 200, np.nan, 1.0))  # the last days
    found = detections(df, dayfirst=True)
    given: list[pd.Series] = []
    page = "app_pages.data_quality_dashboard"
    monkeypatch.setattr(f"{page}.st", MagicMock())
    monkeypatch.setattr(f"{page}.get_state", lambda: None)
    monkeypatch.setattr(f"{page}.detected_dates", lambda state: found)
    monkeypatch.setattr(f"{page}.values_figure", lambda values, *names: given.append(values))
    read = dates_for_scan(df, found, ["visit"])
    result = scan_missingness_dependencies(
        df, ["lab"], ["visit"], correction="none", dates=read, cooccurrence=False
    )
    _smallest(df, scan_shown(result.table, "None")[0], "lab", "None")
    pd.testing.assert_series_equal(*given, read["visit"])


def _trace_totals(figure) -> dict:
    totals: dict = {}
    for trace in figure.data:
        for group, share in zip(trace.x, trace.y, strict=True):
            totals[group] = totals.get(group, 0.0) + share
    return totals


def test_the_values_with_the_smallest_p_value_are_drawn_by_group() -> None:
    """
    A date as a box of its dates by group: it was drawn as one bar per day (727 colours on the tutorial). No title, which
    only repeated the heading and under which the legend's title was drawn; the groups named by the target, "Missing"
    first; no legend on the box, whose colours repeat its axis.
    """
    df = _dated_frame()
    gaps = df["lab"].isna()
    dates = pd.to_datetime(df["visit"], format="%d/%m/%Y")
    box = values_figure(dates, gaps, "visit", "lab")
    assert {trace.type for trace in box.data} == {"box"}
    assert [trace.name for trace in box.data] == list(GROUPS) == ["Missing", "Recorded"]
    assert box.layout.title.text is None and box.layout.showlegend is False
    assert (box.layout.xaxis.title.text, box.layout.yaxis.title.text) == ("lab", "visit")
    # a duration, in days
    stay = values_figure(dates - dates.min(), gaps, "stay", "lab")
    assert {trace.type for trace in stay.data} == {"box"}
    assert stay.layout.yaxis.title.text == "stay (days)"
    assert max(max(trace.y) for trace in stay.data) == (dates.max() - dates.min()).days
    # a category: each value's share of its group, its rows in the hover (the bars counted rows)
    site = pd.Series(np.where(np.arange(300) % 3 == 0, "north", "south"))
    bars = values_figure(site, gaps, "site", "lab")
    assert {trace.type for trace in bars.data} == {"bar"}
    assert bars.layout.title.text is None and bars.layout.legend.title.text == "site"
    assert (bars.layout.xaxis.title.text, bars.layout.yaxis.title.text) == ("lab", SHARE_LABEL)
    assert list(bars.layout.xaxis.categoryarray) == list(GROUPS)
    assert _trace_totals(bars) == pytest.approx({"Missing": 100.0, "Recorded": 100.0})
    assert all("Rows" in trace.hovertemplate for trace in bars.data)
    # names that are the figure's own columns are drawn as any other
    named = values_figure(site, gaps, "Rows", "Share")
    assert (named.layout.xaxis.title.text, named.layout.legend.title.text) == ("Share", "Rows")
    assert _trace_totals(named) == pytest.approx({"Missing": 100.0, "Recorded": 100.0})
    # a gap of the variable is no value of it: the shares are of the rows where it is recorded, as the test's table
    with_gaps = site.where(np.arange(300) % 10 != 0)
    shared = values_figure(with_gaps, gaps, "site", "lab")
    assert sorted(trace.name for trace in shared.data) == ["north", "south"]
    assert _trace_totals(shared) == pytest.approx({"Missing": 100.0, "Recorded": 100.0})


def test_a_category_of_many_values_is_given_as_a_table_of_shares() -> None:
    """40 values drew 40 bars a group in the template's 8 colours, repeated, under a legend of 40 entries."""
    assert MOST_BARS == 8
    # drawn: a category of 8 values, and a number, a date or a duration whatever their values
    assert drawn(pd.Series(list("abcdefgh") * 5)) and not drawn(pd.Series(list("abcdefghi") * 5))
    numbers = pd.Series(np.arange(100.0))
    assert (
        drawn(numbers)
        and drawn(pd.to_datetime(numbers, unit="D"))
        and drawn(pd.to_timedelta(numbers, unit="D"))
    )
    assert not drawn(numbers.astype(str))
    gaps = pd.Series(np.arange(300) % 4 == 0)
    clinic = pd.Series(["a"] * 100 + ["b"] * 60 + [f"c{i:02d}" for i in range(140)])
    shares = value_shares(clinic, gaps, "clinic", "lab")
    # each column is a group, said as such: "Where lab is missing (%)" read as the share of a value's rows
    assert list(shares.columns) == [
        "clinic",
        "Share of the rows where lab is missing (%)",
        "Share of the rows where lab is recorded (%)",
    ]
    assert len(shares) == 142
    # the commonest first; a share of the group's rows where the variable is recorded (75 missing, 225 recorded), and
    # 0 where a value is absent from a group
    rows = shares.set_index("clinic")
    assert list(rows.index[:2]) == ["a", "b"]
    assert rows.loc["a"].tolist() == [33.3, 33.3] and rows.loc["b"].tolist() == [20.0, 20.0]
    assert rows.loc["c00"].tolist() == [1.3, 0.0] and rows.loc["c01"].tolist() == [0.0, 0.4]


def _tutorial_frame() -> pd.DataFrame:
    """The tutorial cohort as Start loads it (day first): 1,206 rows."""
    path = ROOT / "assets" / "tutorial" / "tutorial_cohort.csv"
    return ensure_row_ids(read_table(path.read_bytes(), path.name, ParseOptions(dayfirst=True)).df)


def test_the_tutorial_numbers_hold_through_the_pages_functions() -> None:
    """
    The CHANGELOG's numbers, with the page's defaults (the targets by their gaps, the first 20 columns, the dates
    Data > Clean > Dates converts without asking): 8, 5 and 25 of 167 tests under 0.05 (Benjamini-Hochberg,
    Bonferroni, none), 16 tables drawn, and the same table on a second run. The drawing of a table stops at its 500th
    random table that reaches the statistic: the one p-value under 0.05 among the 16 rests on all 9,999 tables, the
    15 others on 18,133 tables in all where they rested on 149,985, and the counts under 0.05 are those of a scan that
    draws every table.
    """
    df = _tutorial_frame()
    counts = df.isnull().sum()
    targets = counts[counts > 0].sort_values(ascending=False).index.tolist()
    predictors = df.columns.tolist()[:20]
    found = detections(df, dayfirst=True)
    read = dates_for_scan(df, found, predictors)
    tables = {}
    for correction, under in (("Benjamini-Hochberg (FDR)", 8), ("Bonferroni", 5), ("None", 25)):
        tables[correction] = scan_missingness_dependencies(
            df, targets, predictors, correction=SCAN_CORRECTIONS[correction], dates=read
        ).table
        sentence = scan_shown(tables[correction], correction)[1]
        assert sentence.startswith(f"{under} of 167 tests "), sentence
    drawn_rows = tables["None"][tables["None"]["Test Used"] == MONTE_CARLO_TEST]
    assert len(drawn_rows) == 16
    again = scan_missingness_dependencies(
        df, targets, predictors, correction="fdr_bh", dates=dates_for_scan(df, found, predictors)
    ).table
    pd.testing.assert_frame_equal(again, tables["Benjamini-Hochberg (FDR)"])
    # the plan the page makes before the run names those 16 tables, of sex and site, and the page says nothing: their
    # drawing is short
    plan = drawn_tables(df, targets, predictors, dates=read)
    assert sorted((t.target, t.predictor) for t in plan) == sorted(
        zip(drawn_rows["Target Variable"], drawn_rows["Predictor Variable"], strict=True)
    )
    assert {(t.predictor, t.levels) for t in plan} == {("sex", 10), ("site", 8)}
    assert draws_said(plan) == ""
    # the p-values the CHANGELOG gives
    p = {
        (row["Target Variable"], row["Predictor Variable"]): row["P-Value"]
        for _, row in drawn_rows.iterrows()
    }
    assert p["nt_probnp_pg_ml", "site"] == pytest.approx(0.0220, abs=1e-12)
    assert round(p["egfr_ml_min_1_73m2", "sex"], 4) == 0.5938
    under = [value for value in p.values() if value < 0.05]
    assert under == [p["nt_probnp_pg_ml", "site"]]
    stopped = [round(MONTE_CARLO_REACHED / value) for value in p.values() if value >= 0.05]
    assert len(stopped) == 15 and sum(stopped) == 18_133


def _signed_in(cohort: str) -> AppTest:
    """The application signed in, with the cohort that Start's button `cohort` loads."""
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "scan_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    at.switch_page(nav.page_path("start")).run()
    at.button(key=cohort).click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory):
    # the data folder restored whatever happens: a failure in the set-up left later modules in this one's folder
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dp, "DATA_ROOT", str(tmp_path_factory.mktemp("data")))
        yield _signed_in("start_sample")


@pytest.fixture(scope="module")
def tutorial_session(tmp_path_factory: pytest.TempPathFactory):
    """The tutorial cohort as Start loads it (day first; its criteria loaded, none ticked): 1,206 rows."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dp, "DATA_ROOT", str(tmp_path_factory.mktemp("tutorial")))
        yield _signed_in("start_tutorial")


@pytest.fixture
def tutorial(tutorial_session: AppTest) -> AppTest:
    """That session, with no result of the test before: the page's words on a stopped run speak of the one it keeps."""
    tutorial_session.session_state["dq_kept_runs"] = {}
    return tutorial_session


def _run_scan(app: AppTest) -> list[str]:
    next(button for button in app.button if button.label == "Run the scan").click().run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    return [str(info.value) for info in app.info]


def test_the_page_says_adjusted_only_when_it_adjusted(app: AppTest) -> None:
    app.switch_page(nav.page_path("validate")).run()
    assert any(MAR_LINE in str(text.value) for text in app.markdown)
    mode = app.radio(key="dq_mar_mode")
    assert list(mode.options) == list(MAR_MODES.values())
    mode.set_value("Global Dependency Scan").run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    tests = app.selectbox(key="scan_test_pref")
    assert tests.value == "Auto-Detect" and list(tests.options) == list(SCAN_TESTS.values())
    assert any(SCAN_TESTS_NOTE in str(caption.value) for caption in app.caption)
    adjusted = _run_scan(app)  # Benjamini-Hochberg, the choice the page opens on
    assert any(
        "adjusted p-value under 0.05 (Benjamini-Hochberg over the" in text for text in adjusted
    ), adjusted
    app.selectbox(key="scan_correction").select("None").run()
    plain = _run_scan(app)
    assert any("p < 0.05, unadjusted:" in text for text in plain), plain
    assert not any("adjusted p-value" in text for text in plain), plain
    # the header says which p-value is under 0.05: the file's one name says it with the correction beside it
    element = _scan_element(app)
    assert json.loads(element.proto.columns)["Under 0.05"]["label"] == "p < 0.05"
    assert "Correction" in element.value.columns and "Correction" not in element.proto.column_order
    shown = [str(s.value) for s in app.success] + plain
    assert not any("significant dependencies" in text for text in shown), shown
    # another dataset takes the result away and leaves the correction, a choice of the reader's and not of the data's
    assert len(_result(app)[1]) == 1
    app.switch_page(nav.page_path("start")).run()
    app.button(key="start_tutorial").click().run()
    app.switch_page(nav.page_path("validate")).run()
    assert _result(app) == ([], []) and _last_result(app) == []
    assert app.selectbox(key="scan_correction").value == "None"


def _scan_element(app: AppTest):
    return next(
        frame
        for frame in app.dataframe
        if "Predictor Variable" in frame.value.columns and "Compared" in frame.value.columns
    )


def test_the_tutorial_scan_compares_its_dates_as_times(tutorial: AppTest) -> None:
    """
    enrol_date was crossed as 727 levels, most of one or two rows: hf_phenotype by enrol_date read p < 0.0001, one of
    the 10 rows under 0.05. Compared as a time it reads p = 0.94; patient_id (1,200 values among 1,206) is no longer
    tested; 16 tables, of site and sex, take a Monte Carlo p-value. 167 tests, 8 under 0.05 after Benjamini-Hochberg.
    """
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    assert any(SCAN_RULES in str(text.value) for text in tutorial.markdown)
    tutorial.selectbox(key="scan_correction").select("Benjamini-Hochberg (FDR)").run()
    infos = _run_scan(tutorial)
    assert (
        "8 of 167 tests have an adjusted p-value under 0.05 (Benjamini-Hochberg over the 167 tests)."
        in infos
    ), infos
    notes = [str(caption.value) for caption in tutorial.caption]
    assert any(
        "`enrol_date` (day first)" in note
        and "Not tested: `patient_id` with the 8 targets" in note
        and sparse_said(16) in note
        for note in notes
    ), notes
    element = _scan_element(tutorial)
    table = element.value
    assert len(table) == 167 and "patient_id" not in set(table["Predictor Variable"])
    # in the order a row is read, "Compared" and "Correction" in the file only (the effect of 87 rows was cut on a
    # 1,440-px screen); the ways in the introduction's words, the counts by what they count, the long texts given room
    assert list(element.proto.column_order) == [
        "Target Variable",
        "Predictor Variable",
        "Dependency Type",
        "P-Value",
        "P-Value (Adj)",
        "Under 0.05",
        "Effect",
        "Direction",
        "Test Used",
        "n_missing",
        "n_recorded",
    ]
    assert set(table["Dependency Type"]) == {"Values", "Missingness"}
    assert set(table["Correction"]) == {"Benjamini-Hochberg over 167 tests"}
    on_screen = json.loads(element.proto.columns)
    assert on_screen["Dependency Type"]["label"] == "Way"
    assert on_screen["Under 0.05"]["label"] == "Adjusted p < 0.05"
    assert (on_screen["n_missing"]["label"], on_screen["n_recorded"]["label"]) == (
        "Rows, target missing",
        "Rows, target recorded",
    )
    assert [on_screen[c]["width"] for c in ("Test Used", "Effect", "Direction")] == [
        "medium",
        250,
        "large",
    ]
    # on screen, a drawn p-value's test by its short name
    assert int((table["Test Used"] == MONTE_CARLO_SHOWN).sum()) == 16
    assert MONTE_CARLO_TEST not in set(table["Test Used"])
    dated = table[
        (table["Predictor Variable"] == "enrol_date") & (table["Target Variable"] == "hf_phenotype")
    ].iloc[0]
    assert dated["Test Used"] == "Welch's t-test" and dated["P-Value"] > 0.5
    assert dated["Direction"].startswith("earlier mean of enrol_date")
    # one clause: the note names it, and no list is needed
    assert not any(expander.label.startswith("Tests not run") for expander in tutorial.expander)


def _shares_figures(app: AppTest) -> list[dict]:
    """The page's figures of shares by group: the panel's, among the dashboard's other figures."""
    figures = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    return [
        figure
        for figure in figures
        if figure["layout"].get("yaxis", {}).get("title", {}).get("text") == SHARE_LABEL
    ]


def test_the_single_variable_mode_runs_the_scans_engine(tutorial: AppTest) -> None:
    """
    hf_phenotype with the five first columns: the page headlined "Top Influencer: enrol_date" (a chi-square over 727
    days, p = 6 x 10^-7). Compared as a time it is p = 0.94, and patient_id is named as not tested.
    """
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Single Variable Analysis").run()
    assert any(SINGLE_INTRO in str(text.value) for text in tutorial.markdown)
    tests = tutorial.selectbox(key="dq_mar_test_preference")
    assert list(tests.options) == list(SCAN_TESTS.values()) and tests.help == SCAN_TESTS_HELP
    assert any(SCAN_TESTS_NOTE in str(caption.value) for caption in tutorial.caption)
    # the scan's default, where it was the first 5 (a later target keeps the choice, less the target itself)
    assert len(tutorial.multiselect(key="dq_mar_predictors").value) == 20
    tutorial.selectbox(key="mar_target").set_value("hf_phenotype").run()
    predictors = tutorial.multiselect(key="dq_mar_predictors")
    predictors.set_value(list(predictors.options[:5])).run()
    tutorial.selectbox(key="dq_mar_correction").set_value("Benjamini-Hochberg (FDR)").run()
    _run_analysis(tutorial)
    infos = [str(info.value) for info in tutorial.info]
    assert (
        "0 of 4 tests have an adjusted p-value under 0.05 (Benjamini-Hochberg over the 4 tests)."
        in infos
    ), infos
    captions = [str(caption.value) for caption in tutorial.caption]
    assert any("Not tested: `patient_id` (1,200 different values" in text for text in captions)
    assert not any(
        "with `hf_phenotype`" in text for text in captions
    )  # the target, chosen just above
    assert any(NO_PROOF.format("an adjusted") in text for text in captions)
    table = next(
        frame.value for frame in tutorial.dataframe if "Predictor Variable" in frame.value.columns
    )
    assert not {"Target Variable", "Dependency Type", "Correction", "Compared"} & set(table.columns)
    headings = [str(text.value) for text in tutorial.markdown]
    assert not any("Top Influencer" in text or "Smallest" in text for text in headings)
    # a variable under 0.05: named by its p-value, never as an influence. ldl_mmol_l has gaps of its own: whether
    # they fall in hba1c_pct's is the scan's question, not this mode's (4 tests with it)
    tutorial.selectbox(key="mar_target").set_value("hba1c_pct").run()
    tutorial.multiselect(key="dq_mar_predictors").set_value(
        ["diabetes", "enrol_date", "ldl_mmol_l"]
    ).run()
    _run_analysis(tutorial)
    infos = [str(info.value) for info in tutorial.info]
    assert (
        "1 of 3 tests has an adjusted p-value under 0.05 (Benjamini-Hochberg over the 3 tests)."
        in infos
    ), infos
    headings = [str(text.value) for text in tutorial.markdown]
    assert "##### Smallest adjusted p-value: `diabetes`" in headings, headings
    assert any(
        "differ most clearly between the rows where `hba1c_pct` is missing" in str(caption.value)
        and "the clearest evidence, not necessarily the strongest association" in str(caption.value)
        and "An association is not a cause." in str(caption.value)
        for caption in tutorial.caption
    )
    # the shares of diabetes's values in each group, without a title
    figures = _shares_figures(tutorial)
    assert len(figures) == 1, len(figures)
    layout = figures[0]["layout"]
    assert "text" not in layout.get("title", {})
    assert layout["xaxis"]["title"]["text"] == "hba1c_pct"
    assert layout["legend"]["title"]["text"] == "diabetes"


def _run_analysis(app: AppTest) -> None:
    next(button for button in app.button if button.label == "Run the analysis").click().run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]


def _long_draws(app: AppTest, box: bool = False) -> list[str]:
    """The page's lines on tables that are slow to test, above the button of the mode shown: captions, or boxes."""
    shown = app.info if box else app.caption
    return [str(one.value) for one in shown if " can take " in str(one.value)]


def test_the_page_says_the_drawing_before_the_run_when_it_is_long(
    tutorial: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Above the button of each mode, from the engine's plan for the variables chosen. The tutorial's tables are short to
    draw, and nothing is said; with the threshold at 0 seconds, the line names them, and follows the variables chosen.
    """
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert _long_draws(tutorial) == []
    monkeypatch.setattr("app_pages.data_quality_dashboard.SLOW_DRAWS", 0)
    tutorial.run()
    assert _long_draws(tutorial) == [
        "This scan can take up to half a minute, for the Monte Carlo p-values of its 16 sparse tables: `sex` (10 "
        "different values) with 8 targets and `site` (8 different values) with 8 targets. Up to 9,999 random tables "
        "are drawn for each, fewer when its p-value is above 0.05. While it runs, *Stop the scan* ends it, and so "
        "does any other choice on the page, or opening another page."
    ]
    assert _long_draws(tutorial, box=True) == []
    # the line stands before the run: no table of results on the page yet
    assert not any("Compared" in frame.value.columns for frame in tutorial.dataframe)
    targets = tutorial.multiselect(key="dq_scan_targets")
    chosen = list(targets.value)
    targets.set_value(["hba1c_pct", "sbp_6m"]).run()
    assert _long_draws(tutorial)[0].startswith(
        "This scan can take up to half a minute, for the Monte Carlo p-values of its 4 sparse tables: `sex` (10 "
        "different values) with 2 targets and `site` (8 different values) with 2 targets. "
    )
    tutorial.multiselect(key="dq_scan_targets").set_value(chosen).run()
    # the analysis of one variable: its target is not counted, and the run is named as that mode names it
    tutorial.radio(key="dq_mar_mode").set_value("Single Variable Analysis").run()
    tutorial.selectbox(key="mar_target").set_value("hf_phenotype").run()
    predictors = tutorial.multiselect(key="dq_mar_predictors")
    predictors.set_value(list(predictors.options[:20])).run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert _long_draws(tutorial) == [
        "This analysis can take up to half a minute, for the Monte Carlo p-values of its 2 sparse tables: `sex` (10 "
        "different values) and `site` (8 different values). Up to 9,999 random tables are drawn for each, fewer when "
        "its p-value is above 0.05. While it runs, *Stop the analysis* ends it, and so does any other choice on the "
        "page, or opening another page."
    ]
    # beyond two minutes counted, starting the run is a decision: the line stands in a box, no longer a caption
    # (here the 18 levels of the two tables counted at a level every 7 seconds)
    monkeypatch.setattr("app_pages.data_quality_dashboard.LEVELS_PER_SECOND", 1 / 7)
    tutorial.run()
    assert _long_draws(tutorial) == []
    (box,) = [info for info in tutorial.info if " can take " in str(info.value)]
    assert str(box.value).startswith(
        "This analysis can take up to five minutes, for the Monte Carlo p-values"
    )
    assert box.icon == ":material/hourglass_top:"
    monkeypatch.setattr("app_pages.data_quality_dashboard.LEVELS_PER_SECOND", LEVELS_PER_SECOND)
    tutorial.run()
    assert len(_long_draws(tutorial)) == 1 and _long_draws(tutorial, box=True) == []
    predictors = tutorial.multiselect(key="dq_mar_predictors")
    predictors.set_value([name for name in predictors.value if name not in ("sex", "site")]).run()
    assert _long_draws(tutorial) == []


def _progress(app: AppTest) -> list[tuple[int, str]]:
    """The progress bars on the page: the share shown, in hundredths, and the text."""
    return [(bar.proto.value, bar.proto.text) for bar in app.get("progress")]


def test_the_progress_and_the_button_of_a_run_are_named_by_the_run() -> None:
    assert progress_said("scan", 0.0) == "Scanning... 0%"
    assert progress_said("analysis", 0.429) == "Analysing... 42%"
    assert STOP_RUN.format(run="scan") == "Stop the scan"
    assert (
        RUN_STOPPED.format(run="analysis")
        == "The analysis was stopped before its end: it has no result."
    )
    # the line before a run names the button as the page draws it
    said = draws_said([DrawnTable("lab", "code", 5_000)], "analysis")
    assert (
        "While it runs, *Stop the analysis* ends it, and so does any other choice on the page"
        in said
    )


def _engine_that_stops(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """
    The engine replaced by one that gives a progress and ends the script, as Streamlit's own Stop does from the
    message a progress bar sends: the bar and the button are then left on the page. Returns its calls.
    """
    import streamlit as st

    calls: list[dict] = []

    def ended(*args, progress_callback, **kwargs):
        calls.append(kwargs)
        progress_callback(0.4)
        st.stop()

    monkeypatch.setattr("app_pages.data_quality_dashboard.scan_missingness_dependencies", ended)
    return calls


def _beside_its_button(app: AppTest, label: str, message: str) -> bool:
    """Whether ``message`` stands in the row of the button named ``label``, in the column beside it."""

    def rows(block):
        for child in getattr(block, "children", {}).values():
            columns = list(getattr(child, "children", {}).values())
            if len(columns) == 2 and all(getattr(c, "type", "") == "column" for c in columns):
                yield columns
            yield from rows(child)

    return any(
        any(b.label == label for b in first.button) and any(i.value == message for i in second.info)
        for first, second in rows(app.main)
    )


def _stopped(app: AppTest, run: str) -> int:
    """How many times the page says that the run was stopped."""
    return [str(info.value) for info in app.info].count(RUN_STOPPED.format(run=run))


RUNS = [
    ("Global Dependency Scan", "Run the scan", "scan", "scan_correction"),
    ("Single Variable Analysis", "Run the analysis", "analysis", "dq_mar_correction"),
]


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_run_is_ended_by_its_button_and_the_page_says_so(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """
    While a scan or an analysis runs, the page shows, beside the button that started it, the button that ends it and
    the share of its work done. The click asks for the script to run again: no run of the scan is asked for in it, and
    the page says, once, that the scan was stopped. A spinner turned beside "Scanning the whole dataset..." after a
    stop, with the bar and its text, and nothing said the scan had ended.
    """
    calls = _engine_that_stops(monkeypatch)
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value(mode).run()
    assert _progress(tutorial) == [] and f"dq_stop_{run}" not in tutorial.session_state
    assert "dq_run_under_way" not in tutorial.session_state
    next(b for b in tutorial.button if b.label == button).click().run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert len(calls) == 1
    # the script ended under the bar: the share the engine gave, and the button that ends the run, named by it
    assert _progress(tutorial) == [(40, progress_said(run, 0.4))]
    stop = tutorial.button(key=f"dq_stop_{run}")
    assert stop.label == STOP_RUN.format(run=run) and stop.icon == ":material/stop_circle:"
    # the labels of the row's buttons wrap: in a narrow column a button cuts its label with an ellipsis
    assert stop.proto.wrap and next(b for b in tutorial.button if b.label == button).proto.wrap
    # the session holds the run from its start
    assert tutorial.session_state["dq_run_under_way"] == run
    stop.click().run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    # the click's run: no scan asked for, the page clean, and the stop said
    assert len(calls) == 1 and _progress(tutorial) == []
    assert not any(b.label == STOP_RUN.format(run=run) for b in tutorial.button)
    assert _stopped(tutorial, run) == 1
    # beside the run's button, in its row: under the row, where the result would stand, the words fell below the
    # window's edge when the row stood at its bottom, and nothing in view said what had happened
    assert _beside_its_button(tutorial, button, RUN_STOPPED.format(run=run))
    # said once: gone at the next run
    tutorial.run()
    assert _stopped(tutorial, run) == 0
    assert "dq_run_under_way" not in tutorial.session_state


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_run_ended_by_another_choice_is_said_too(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """
    A run ends at any choice made on the page while it runs, and at Streamlit's own Stop, which draws nothing more.
    Only the page's own button led to the message: after Streamlit's Stop then a change of the correction, or after
    the change alone, the bar was gone, no result stood, and nothing said why. The run the session holds says it,
    once, whatever the click.
    """
    calls = _engine_that_stops(monkeypatch)
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value(mode).run()
    next(b for b in tutorial.button if b.label == button).click().run()
    assert _progress(tutorial) == [(40, progress_said(run, 0.4))] and _stopped(tutorial, run) == 0
    tutorial.selectbox(key=correction).set_value("Bonferroni").run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert len(calls) == 1 and _progress(tutorial) == []
    assert not any(b.label == STOP_RUN.format(run=run) for b in tutorial.button)
    assert _stopped(tutorial, run) == 1
    tutorial.run()
    assert _stopped(tutorial, run) == 0 and "dq_run_under_way" not in tutorial.session_state
    # a run asked for again is a run: nothing of the one before is said
    next(b for b in tutorial.button if b.label == button).click().run()
    assert len(calls) == 2 and _stopped(tutorial, run) == 0


def test_a_run_ended_by_a_change_of_mode_is_said_when_its_mode_is_shown(
    tutorial: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other mode has no place for the scan's result: the stop is said where that result would stand."""
    _engine_that_stops(monkeypatch)
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    next(b for b in tutorial.button if b.label == "Run the scan").click().run()
    tutorial.radio(key="dq_mar_mode").set_value("Single Variable Analysis").run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert _stopped(tutorial, "scan") == 0 and _stopped(tutorial, "analysis") == 0
    assert tutorial.session_state["dq_run_under_way"] == "scan"
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    assert _stopped(tutorial, "scan") == 1
    tutorial.run()
    assert _stopped(tutorial, "scan") == 0


def test_a_scan_asked_for_during_its_stop_is_not_said_to_be_stopped(
    tutorial: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The stop's own run takes a few seconds, the button that runs the scan still on screen: a click on it then runs
    the scan to its result. The news of the stop, written by the Stop button's click and kept until a later run read
    it, was then said after that result, at the next click, the download's among them. The session holds the run
    under way, and a run that reaches its end leaves nothing behind.
    """
    with monkeypatch.context() as patch:
        _engine_that_stops(patch)
        tutorial.switch_page(nav.page_path("validate")).run()
        tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
        next(b for b in tutorial.button if b.label == "Run the scan").click().run()
        assert _progress(tutorial) == [(40, progress_said("scan", 0.4))]
    # the two clicks in one run: the scan's button during the run that the Stop button asked for
    tutorial.button(key="dq_stop_scan").click()
    next(b for b in tutorial.button if b.label == "Run the scan").click().run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    infos = [str(info.value) for info in tutorial.info]
    assert any("tests have" in text for text in infos), infos
    assert _stopped(tutorial, "scan") == 0 and "dq_run_under_way" not in tutorial.session_state
    tutorial.run()
    assert _stopped(tutorial, "scan") == 0


@pytest.mark.parametrize(("mode", "button", "run"), [each[:3] for each in RUNS])
def test_a_run_ended_by_leaving_the_page_is_said_on_the_way_back(
    tutorial: AppTest, monkeypatch: pytest.MonkeyPatch, mode: str, button: str, run: str
) -> None:
    """
    Opening another page ends a run as any other choice does. The page comes back in the mode it was left in (the
    session keeps it), and says the stop there, once, beside the run's button: kept for the page only, the mode came
    back as the analysis, and a scan's stop was not said until the scan's mode was chosen again. The run is held with
    the data it read, so that it is not said over other data.
    """
    from ui.keys import BY_NAME
    from ui.state import DERIVED_KEYS

    _engine_that_stops(monkeypatch)
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value(mode).run()
    next(b for b in tutorial.button if b.label == button).click().run()
    tutorial.switch_page(nav.page_path("start")).run()
    assert not tutorial.exception, [str(e.value)[:300] for e in tutorial.exception]
    assert tutorial.session_state["dq_run_under_way"] == run
    # no choice is made on the way back: the page is read as it comes
    tutorial.switch_page(nav.page_path("validate")).run()
    assert tutorial.radio(key="dq_mar_mode").value == mode
    assert _stopped(tutorial, run) == 1
    assert _beside_its_button(tutorial, button, RUN_STOPPED.format(run=run))
    tutorial.run()
    assert _stopped(tutorial, run) == 0 and "dq_run_under_way" not in tutorial.session_state
    # cleared with any change of the data, and with another dataset
    assert (
        BY_NAME["dq_run_under_way"].lifetime == "data_change" and "dq_run_under_way" in DERIVED_KEYS
    )
    assert "dq_run_stopped" not in BY_NAME


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_run_that_fails_is_not_said_to_be_stopped(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """A failure is shown by Streamlit as a failure: the bar and the button go, and no run is held by the session."""

    def failed(*args, progress_callback, **kwargs):
        progress_callback(0.4)
        raise ArithmeticError("planted")

    monkeypatch.setattr("app_pages.data_quality_dashboard.scan_missingness_dependencies", failed)
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value(mode).run()
    next(b for b in tutorial.button if b.label == button).click().run()
    assert len(tutorial.exception) == 1 and "planted" in str(tutorial.exception[0].value)
    assert _progress(tutorial) == []
    assert not any(b.label == STOP_RUN.format(run=run) for b in tutorial.button)
    assert "dq_run_under_way" not in tutorial.session_state
    tutorial.run()
    assert not tutorial.exception and _stopped(tutorial, run) == 0


def test_a_result_answers_its_variables_and_its_test() -> None:
    """The order the variables are chosen in asks nothing else."""
    asked = asked_of(["lab", "sbp"], ["visit", "x1"], "Auto-Detect")
    assert asked_of(["sbp", "lab"], ["x1", "visit"], "Auto-Detect") == asked
    others = [
        asked_of(["lab"], ["visit", "x1"], "Auto-Detect"),
        asked_of(["lab", "sbp"], ["visit"], "Auto-Detect"),
        asked_of(["lab", "sbp"], ["visit", "x1"], "Force Parametric"),
    ]
    assert asked not in others and len(set(others)) == 3


def test_the_days_place_of_settings_changes_nothing_a_scan_reads() -> None:
    """
    So a kept result does not answer for it. It changes what Clean > Dates proposes for a column whose days are all 12
    or under, and the scan does not read such a column as dates.
    """
    df = _dated_frame()
    columns = ["visit", "low", "unread"]
    day, month = detections(df, dayfirst=True), detections(df, dayfirst=False)
    assert day["low"] != month["low"]
    read, other = dates_for_scan(df, day, columns), dates_for_scan(df, month, columns)
    assert list(read) == list(other) == ["visit"]
    pd.testing.assert_series_equal(read["visit"], other["visit"])
    assert dates_said(df, read, day) == dates_said(df, other, month)


def _line(chosen: tuple[list, list, str], run: str, now: tuple[list, list, str]) -> str:
    """The page's line for a result of the choices ``chosen``, over the choices ``now``."""
    result = ScanResult(pd.DataFrame(), 0, 0, 0, "none", 0.05)
    return last_said(KeptRun(chosen, result, "", [], "10:12"), run, asked_of(*now))


def test_the_line_in_the_place_of_a_result_says_what_it_answers() -> None:
    one = (["lab"], ["x1"], "Auto-Detect")
    assert _line(one, "analysis", (["lab"], ["x1"], "Force Parametric")) == (
        ":material/history: Last result here: `lab` against 1 predictor, Auto-Detect (10:12). Run the analysis to "
        "compute it for the choices above."
    )
    several = (["lab", "sbp"], ["x1", "x2", "x3"], "Force Non-Parametric")
    assert _line(several, "scan", (["lab", "sbp"], ["x3", "x1", "x2"], "Auto-Detect")) == (
        ":material/history: Last result here: 2 targets against 3 predictors, Mann-Whitney U for every numeric variable "
        "and date (10:12). Run the scan to compute it for the choices above."
    )


@pytest.mark.parametrize(
    ("targets", "predictors", "holds"),
    [
        (["lab", "sbp"], ["x1", "x4"], ", with `x2` and without `x4` among the predictors"),
        (["lab"], ["x1", "x2"], ", with `sbp` among the targets"),
        (
            ["lab", "sbp"],
            ["x1", "x2", "x5", "x3", "x4"],
            ", without `x3`, `x4` and `x5` among the predictors",
        ),
        (
            ["lab", "sbp", "x5"],
            ["x1"],
            ", without `x5` among the targets, with `x2` among the predictors",
        ),
        (["sbp", "lab"], ["x3", "x4"], ", for other variables"),
    ],
    ids=["one for another", "one less", "three more", "in both lists", "four"],
)
def test_the_line_names_what_the_last_result_holds(
    targets: list, predictors: list, holds: str
) -> None:
    """One variable in the place of another: "2 targets against 2 predictors" said the very choices on screen."""
    chosen = (["lab", "sbp"], ["x1", "x2"], "Auto-Detect")
    said = _line(chosen, "scan", (targets, predictors, "Auto-Detect"))
    assert f"2 targets against 2 predictors, Auto-Detect (10:12){holds}. Run the scan" in said
    # one target is named: another in its place needs no more words, though its own list of predictors differs
    said = _line(
        (["lab"], ["x1", "sbp"], "Auto-Detect"), "analysis", (["sbp"], ["x1"], "Auto-Detect")
    )
    assert "`lab` against 2 predictors, Auto-Detect (10:12). Run the analysis" in said


def test_the_download_of_the_scan_keeps_its_result(tutorial: AppTest) -> None:
    """The click downloaded the file, then ran the page again: the table, its sentence and its note were gone."""
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    _run_scan(tutorial)
    (download,) = [
        button.proto
        for button in tutorial.get("download_button")
        if button.proto.label == "Download Results CSV"
    ]
    assert download.ignore_rerun


def test_a_run_that_ends_leaves_its_result_alone_and_that_of_the_other_mode(
    tutorial: AppTest,
) -> None:
    tutorial.switch_page(nav.page_path("validate")).run()
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    infos = _run_scan(tutorial)
    assert any("tests have" in text for text in infos), infos
    assert _progress(tutorial) == []
    assert not any(b.label.startswith("Stop the") for b in tutorial.button)
    assert not any(text.startswith("The scan was stopped") for text in infos)
    tutorial.radio(key="dq_mar_mode").set_value("Single Variable Analysis").run()
    _run_analysis(tutorial)
    assert _progress(tutorial) == []
    assert not any(b.label.startswith("Stop the") for b in tutorial.button)
    # the scan's result is where it was
    tutorial.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    assert infos == [str(info.value) for info in tutorial.info]


# of each run: the list its variables are chosen in, those of the run, others, and the list of its test
CHOICES = {
    "scan": ("dq_scan_targets", ["hba1c_pct", "sbp_6m"], ["hba1c_pct"], "scan_test_pref"),
    "analysis": (
        "dq_mar_predictors",
        ["diabetes", "enrol_date", "ldl_mmol_l"],
        ["diabetes", "enrol_date"],
        "dq_mar_test_preference",
    ),
}


TARGET = "nt_probnp_pg_ml"  # not the one the page opens on, so that a target left unchosen is seen


def _chosen(app: AppTest, mode: str, run: str, correction: str) -> None:
    """Validate in the mode of a run, on the choices of CHOICES, as before any run."""
    app.switch_page(nav.page_path("validate")).run()
    app.radio(key="dq_mar_mode").set_value(mode).run()
    if run == "analysis":
        app.selectbox(key="mar_target").set_value(TARGET).run()
    key, chosen, _, test = CHOICES[run]
    app.multiselect(key=key).set_value(chosen)
    app.selectbox(key=test).set_value("Auto-Detect")
    app.selectbox(key=correction).set_value("Benjamini-Hochberg (FDR)").run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]


def _result(app: AppTest) -> tuple[list[str], list[pd.DataFrame]]:
    """What the page shows of a run's result: its sentence and its table, neither when there is none."""
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    return (
        [
            str(info.value)
            for info in app.info
            if " p-value under 0.05 " in str(info.value) or "p < 0.05," in str(info.value)
        ],
        [frame.value for frame in app.dataframe if "Predictor Variable" in frame.value.columns],
    )


def _last_result(app: AppTest) -> list[str]:
    return [
        str(caption.value) for caption in app.caption if "Last result here: " in str(caption.value)
    ]


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_result_stays_on_the_page_for_the_choices_it_answers(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """
    Any other choice on the page cleared the result, and a scan of minutes was run again to be read again. It stays
    for the choices it answers, back from the other mode and from another page. Another correction is made on its
    p-values, as a run with it makes it, no test is run, and the correction is kept too: back from another page, the
    result read with Bonferroni's stood under Benjamini-Hochberg's, which nobody had chosen. For other choices a line
    says what it answers, and choosing its own again, in any order, or one click, brings it back.
    """
    import streamlit as st

    from ui.keys import BY_NAME
    from ui.state import DERIVED_KEYS

    runs: list[ScanResult] = []
    files: list[bytes] = []
    download = st.download_button

    def counted(*args, **kwargs):
        runs.append(scan_missingness_dependencies(*args, **kwargs))
        return runs[-1]

    def given(label, data=None, *args, **kwargs):
        if label == "Download Results CSV":
            files.append(data())  # written at the click
        return download(label, data, *args, **kwargs)

    monkeypatch.setattr("app_pages.data_quality_dashboard.scan_missingness_dependencies", counted)
    monkeypatch.setattr(st, "download_button", given)
    key, chosen, others, test = CHOICES[run]
    _chosen(tutorial, mode, run, correction)
    assert _result(tutorial) == ([], []) and _last_result(tutorial) == []

    def click() -> None:
        next(b for b in tutorial.button if b.label == button).click().run()

    click()
    said, _ = _result(tutorial)
    assert len(runs) == 1 and "Benjamini-Hochberg over the" in said[0]
    (other_mode,) = [each[0] for each in RUNS if each[0] != mode]
    tutorial.radio(key="dq_mar_mode").set_value(other_mode).run()
    assert _result(tutorial) == ([], []) and _last_result(tutorial) == []  # each mode has its own
    tutorial.radio(key="dq_mar_mode").set_value(mode).run()
    assert _result(tutorial)[0] == said
    # another correction: on the page, and in the file
    tutorial.selectbox(key=correction).set_value("Bonferroni").run()
    made, (adjusted,) = _result(tutorial)
    assert len(runs) == 1 and "Bonferroni over the" in made[0]
    engine = with_correction(runs[0], "bonferroni")
    assert made[0].startswith(f"{engine.n_significant} of {engine.n_tests} tests ")
    pd.testing.assert_series_equal(adjusted["P-Value (Adj)"], engine.table["P-Value (Adj)"])
    if run == "scan":
        file = pd.read_csv(io.BytesIO(files[-1]))
        assert file["Correction"].str.startswith("Bonferroni over ").all()
        pd.testing.assert_series_equal(file["P-Value (Adj)"], adjusted["P-Value (Adj)"])
    # back from another page the lists hold what they open with: one click chooses again what the result answers
    tutorial.switch_page(nav.page_path("start")).run()
    tutorial.switch_page(nav.page_path("validate")).run()
    assert _result(tutorial) == ([], []) and len(_last_result(tutorial)) == 1
    tutorial.button(key=f"dq_show_{run}").click().run()
    assert tutorial.multiselect(key=key).value == chosen and _last_result(tutorial) == []
    assert run == "scan" or tutorial.selectbox(key="mar_target").value == TARGET
    again, (kept,) = _result(tutorial)
    assert again == made and tutorial.selectbox(key=correction).value == "Bonferroni"
    pd.testing.assert_frame_equal(kept, adjusted)
    # a run with that correction: the same sentence, the same table
    click()
    ran, (computed,) = _result(tutorial)
    assert len(runs) == 2 and ran == made
    pd.testing.assert_frame_equal(adjusted, computed)
    # other variables, another test: no result of them, and what the last one answers
    tutorial.multiselect(key=key).set_value(others).run()
    assert _result(tutorial) == ([], [])
    (line,) = _last_result(tutorial)
    assert line.endswith(f"Run the {run} to compute it for the choices above.")
    show = tutorial.button(key=f"dq_show_{run}")
    assert show.label == "Show the last result" and "in place of those chosen now" in show.help
    tutorial.multiselect(key=key).set_value(chosen[::-1]).run()
    assert _result(tutorial)[0] == made and _last_result(tutorial) == []
    tutorial.selectbox(key=test).set_value("Force Parametric").run()
    assert _result(tutorial) == ([], []) and len(_last_result(tutorial)) == 1
    tutorial.button(key=f"dq_show_{run}").click().run()  # the test is chosen again too
    assert _result(tutorial)[0] == made and len(runs) == 2
    # one kept by the page's former code (a development server that loads it again) is none
    tutorial.session_state["dq_kept_runs"] = {run: ("another", "page's")}
    tutorial.run()
    assert _result(tutorial) == ([], []) and _last_result(tutorial) == []
    # gone with any change of the data, and with another dataset
    assert BY_NAME["dq_kept_runs"].lifetime == "data_change" and "dq_kept_runs" in DERIVED_KEYS


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_the_click_that_chooses_again_leaves_no_line_in_the_log(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """Streamlit reports, with its stack, a widget given both a default and a value set in the session."""
    from streamlit.elements.lib import policies

    key, chosen, others, _ = CHOICES[run]
    _chosen(tutorial, mode, run, correction)
    next(b for b in tutorial.button if b.label == button).click().run()
    tutorial.multiselect(key=key).set_value(others).run()
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)  # said once per process
    logger = MagicMock()
    monkeypatch.setattr(policies, "_LOGGER", logger)
    tutorial.button(key=f"dq_show_{run}").click().run()
    assert tutorial.multiselect(key=key).value == chosen and len(_result(tutorial)[0]) == 1
    assert not logger.warning.called, logger.warning.call_args


def _placed(block, path: tuple[int, ...] = ()) -> dict[tuple[int, ...], object]:
    """Every element and block of the page, by its place: the indexes that lead to it from the main one."""
    found = {}
    for index, child in getattr(block, "children", {}).items():
        found[(*path, index)] = child
        found.update(_placed(child, (*path, index)))
    return found


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_result_and_the_line_of_the_last_one_keep_their_places(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """
    The browser knows a table by its place on the page: after a run of other choices than the last one's, the result
    moved at the next choice, was drawn anew, and lost the order its reader had sorted it in. And the last result's line
    goes while any run is under way: with the choices it answers put back in the same run of the page as the click that
    runs them, it stayed on screen, and a click on its button ended the run.
    """
    key, chosen, others, _ = CHOICES[run]
    _chosen(tutorial, mode, run, correction)

    def click() -> None:
        next(b for b in tutorial.button if b.label == button).click().run()

    def table() -> tuple[int, ...]:
        (place,) = [
            place
            for place, one in _placed(tutorial.main).items()
            if isinstance(getattr(one, "value", None), pd.DataFrame)
            and "Predictor Variable" in one.value.columns
        ]
        return place

    click()
    tutorial.multiselect(key=key).set_value(others).run()
    click()
    after_the_run = table()
    tutorial.selectbox(key=correction).set_value("Bonferroni").run()
    assert table() == after_the_run
    tutorial.multiselect(key=key).set_value(chosen).run()
    (line,) = [
        place[:-1]
        for place, one in _placed(tutorial.main).items()
        if getattr(one, "key", None) == f"dq_show_{run}"
    ]
    _engine_that_stops(monkeypatch)
    tutorial.multiselect(key=key).set_value(others)
    click()
    assert _progress(tutorial) == [(40, progress_said(run, 0.4))]
    assert line in _placed(tutorial.main) and _placed(tutorial.main)[line].type == "empty"


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_click_while_the_result_is_being_kept_is_said_to_stop_the_run(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """The run was forgotten as under way before its result was kept: a click in between lost it without a word."""
    import streamlit as st

    _chosen(tutorial, mode, run, correction)
    with monkeypatch.context() as patch:
        patch.setattr("app_pages.data_quality_dashboard.left_out", lambda *given: st.stop())
        next(b for b in tutorial.button if b.label == button).click().run()
    tutorial.run()
    assert _result(tutorial) == ([], []) and _stopped(tutorial, run) == 1


@pytest.mark.parametrize(("mode", "button", "run", "correction"), RUNS)
def test_a_run_that_is_stopped_leaves_the_last_result(
    tutorial: AppTest,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    button: str,
    run: str,
    correction: str,
) -> None:
    """
    A scan of minutes run again by mistake, then stopped, took with it the result of the same choices: nothing was left
    to read. The last result stays until a run ends, and the words beside the button say when it stands below. The line
    of one of other choices goes while a run is under way: a click on its button would end that run.
    """
    key, chosen, others, _ = CHOICES[run]
    _chosen(tutorial, mode, run, correction)

    def click() -> None:
        next(b for b in tutorial.button if b.label == button).click().run()

    click()
    said, _ = _result(tutorial)
    assert len(said) == 1
    at = tutorial.session_state["dq_kept_runs"][run].at
    words = RUN_STOPPED.format(run=run) + RESULT_BELOW.format(run=run, at=at)
    (sentence,) = [
        place
        for place, one in _placed(tutorial.main).items()
        if one.type == "info" and one.value == said[0]
    ]
    _engine_that_stops(monkeypatch)
    # the same choices run again, and stopped: in the browser, what a run does not write over stays on screen
    click()
    assert _progress(tutorial) == [(40, progress_said(run, 0.4))]
    assert sentence not in _placed(tutorial.main)
    tutorial.button(key=f"dq_stop_{run}").click().run()
    assert _result(tutorial)[0] == said and _beside_its_button(tutorial, button, words)
    # other choices: no result of them stands below, and the words say of none
    tutorial.multiselect(key=key).set_value(others).run()
    assert _result(tutorial) == ([], []) and len(_last_result(tutorial)) == 1
    (line,) = [
        place[:-1]
        for place, one in _placed(tutorial.main).items()
        if getattr(one, "key", None) == f"dq_show_{run}"
    ]
    click()
    assert _placed(tutorial.main)[line].type == "empty"  # written over the line and its button
    tutorial.button(key=f"dq_stop_{run}").click().run()
    assert _stopped(tutorial, run) == 1 and len(_last_result(tutorial)) == 1
    # the choice that ends a run brings the last result back
    click()
    assert _progress(tutorial) == [(40, progress_said(run, 0.4))]
    tutorial.multiselect(key=key).set_value(chosen).run()
    assert _result(tutorial)[0] == said and _beside_its_button(tutorial, button, words)
