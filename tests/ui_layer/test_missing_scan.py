"""
The scan of missing data on Validate's dashboard says what it did. Its sentence read "Found N significant dependencies
(Adjusted p < 0.05)" whatever the correction chosen, "None" included; the page computed the correction again on the
engine's table; and "Auto-Detect" chose each test by a Shapiro-Wilk test, another rule than on the analysis pages.
It compares the dates Data > Clean > Dates converts without asking as times, and its note names what it read as dates,
the tables given a Monte Carlo p-value and what it did not test. The single-variable mode runs the same engine with the
scan's words: it crossed a date by day and headlined it as the "Top Influencer".
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from app_pages.data_quality_dashboard import (
    _WHY_NOT,
    DATES_WHERE,
    GROUPS,
    MAR_LINE,
    MAR_MODES,
    MONTE_CARLO_SHOWN,
    MOST_BARS,
    NO_PROOF,
    SCAN_CORRECTIONS,
    SCAN_RULES,
    SCAN_TESTS,
    SCAN_TESTS_HELP,
    SCAN_TESTS_NOTE,
    SHARE_LABEL,
    SINGLE_INTRO,
    _p_cell,
    dates_for_scan,
    dates_said,
    drawn,
    left_out,
    list_shown,
    not_tested_said,
    scan_shown,
    sparse_said,
    value_shares,
    values_figure,
)
from app_pages.validate_dates import detections
from biostats import RANDOM_STATE
from biostats.missing import (
    _CORRECTION_ALIASES,
    _PREFERENCE_ALIASES,
    GAPS,
    MONTE_CARLO_TEST,
    NOT_TESTED_REASONS,
    VALUES,
    NotTested,
    scan_missingness_dependencies,
)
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
    assert all(value in _CORRECTION_ALIASES for value in SCAN_CORRECTIONS.values())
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
    assert "Significant" not in shown.columns
    assert list(shown["Adjusted p < 0.05"]) == [
        "Yes" if value else "No" for value in table["Significant"]
    ]
    assert (
        list(shown.columns).index("Adjusted p < 0.05")
        == list(shown.columns).index("P-Value (Adj)") + 1
    )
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
    assert "P-Value (Adj)" not in shown.columns and "Adjusted p < 0.05" not in shown.columns
    assert list(shown["p < 0.05"]).count("Yes") == under >= 1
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
        flag = "p < 0.05" if correction == "None" else "Adjusted p < 0.05"
        assert list(table.loc[shown[flag] == "Yes", "Dependency Type"]) == [GAPS], table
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
    assert sparse_said(1) == (
        "1 table larger than 2x2 is sparse (an expected count below 1, or more than a fifth of the expected counts "
        f'below 5): its test reads "{MONTE_CARLO_SHOWN}", a p-value drawn from 9,999 random tables with the same '
        f"margins (seed {RANDOM_STATE} with the table's counts), never below 0.0001. Its Cramer's V is imprecise."
    )
    assert sparse_said(2).startswith("2 tables larger than 2x2 are sparse")
    assert "their test reads" in sparse_said(2) and "Their Cramer's V" in sparse_said(2)
    assert "(seed 42 with each table's counts)" in sparse_said(2).replace(str(RANDOM_STATE), "42")
    assert sparse_said(0) == ""
    assert note.endswith("An association is not a cause.")
    # the table keeps the engine's name, which the downloaded file holds; the screen shows the short one
    assert MONTE_CARLO_TEST in set(shown["Test Used"]) and MONTE_CARLO_TEST.startswith(
        MONTE_CARLO_SHOWN
    )
    assert "Monte Carlo" not in scan_shown(_scan(_frame(), "Bonferroni"), "Bonferroni")[2]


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
        NotTested(t, "visit", VALUES, "small_group", 40, n_missing=3, n_observed=37)
        for t in ("t1", "t2")
    ]
    assert _said(some, targets) == (
        "Not tested: `visit` with `t1` and `t2` (fewer than 5 rows where the target is missing, or where it is "
        "recorded)."
    )
    # a test of two variables' gaps
    gaps = [NotTested("t1", "visit", GAPS, "no_p_value", n_missing=3, n_observed=37)]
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
        NotTested("t1", "x", VALUES, "small_group", 40, n_missing=3, n_observed=37),
        NotTested("t2", "y", VALUES, "small_group", 40, n_missing=3, n_observed=37),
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
    at = AppTest.from_function(_list_under_the_table).run()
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


def _one_variable_with_four_reasons() -> None:
    import numpy as np
    import pandas as pd

    from app_pages.data_quality_dashboard import _single_variable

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
    _single_variable(frame, "lab", ["x1", *untested], "Auto-Detect", "Benjamini-Hochberg (FDR)")
    _single_variable(
        frame, "lab", untested, "Auto-Detect", "Benjamini-Hochberg (FDR)"
    )  # nothing tested


def test_the_one_variable_list_comes_after_the_reading_of_its_table() -> None:
    """
    Four reasons, so the note says three: the list, without the columns that say the same on every row, follows the
    heading and figure that read the table (between them, once opened, its rows pushed them down), and stands under the
    note when nothing could be tested.
    """
    at = AppTest.from_function(_one_variable_with_four_reasons).run(
        timeout=60
    )  # two scans and a figure
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert [expander.label for expander in at.expander] == ["Tests not run (4 tests)"] * 2
    lists = [
        frame.value for frame in at.dataframe if list(frame.value.columns) == ["Variable", "Why"]
    ]
    assert [listed["Variable"].tolist() for listed in lists] == [
        ["few", "fewer", "same", "code"]
    ] * 2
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
        str(info.value) for info in at.info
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
    counted = NotTested("t", "p", VALUES, "identifier", 1206, 1200, n_missing=3, n_observed=1203)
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
    Bonferroni, none), 16 tables drawn, and the same table on a second run.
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
    assert int((tables["None"]["Test Used"] == MONTE_CARLO_TEST).sum()) == 16
    again = scan_missingness_dependencies(
        df, targets, predictors, correction="fdr_bh", dates=dates_for_scan(df, found, predictors)
    ).table
    pd.testing.assert_frame_equal(again, tables["Benjamini-Hochberg (FDR)"])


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
def tutorial(tmp_path_factory: pytest.TempPathFactory):
    """The tutorial cohort as Start loads it (day first; its criteria loaded, none ticked): 1,206 rows."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dp, "DATA_ROOT", str(tmp_path_factory.mktemp("tutorial")))
        yield _signed_in("start_tutorial")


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
    shown = [str(s.value) for s in app.success] + plain
    assert not any("significant dependencies" in text for text in shown), shown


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
    # in the order a row is read, "Compared" in the file only (the effect of 87 rows was cut on a 1,440-px screen);
    # the ways in the introduction's words, the counts by what they count, the long texts given room
    assert list(element.proto.column_order) == [
        "Target Variable",
        "Predictor Variable",
        "Dependency Type",
        "P-Value",
        "P-Value (Adj)",
        "Adjusted p < 0.05",
        "Effect",
        "Direction",
        "Test Used",
        "n_missing",
        "n_observed",
    ]
    assert set(table["Dependency Type"]) == {"Values", "Missingness"}
    on_screen = json.loads(element.proto.columns)
    assert on_screen["Dependency Type"]["label"] == "Way"
    assert (on_screen["n_missing"]["label"], on_screen["n_observed"]["label"]) == (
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
    assert not {"Target Variable", "Dependency Type", "Compared"} & set(table.columns)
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
