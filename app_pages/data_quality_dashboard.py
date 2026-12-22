import html
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import scipy.cluster.hierarchy as sch
import streamlit as st
from scipy.spatial.distance import squareform

import utils.analysis_utils as au
import utils.visualization_utils as vu
from app_pages.validate_dates import detected_dates
from biostats.missing import (
    GAPS,
    MIN_GROUP,
    MIN_OBSERVED,
    MONTE_CARLO_REACHED,
    MONTE_CARLO_TABLES,
    MONTE_CARLO_TEST,
    VALUES,
    DrawnTable,
    NotTested,
    ScanResult,
    drawn_tables,
    scan_missingness_dependencies,
    with_correction,
)
from biostats.outliers import UNIVARIATE_METHODS, detect_outliers
from core.criteria import criterion_columns
from core.registry import as_code
from explore.data_quality_auditor import (
    CLEAN_AGAIN,
    CLEAN_LINK,
    COPY_KEEPS,
    DERIVED_CATEGORY,
    FORMULA,
    FORMULA_LINK,
    NO_RULE,
    TO_CLEAN,
)
from explore.quality_score import (
    DEFAULT_WEIGHTS,
    DIMENSION_HELP,
    DIMENSIONS,
    OUTLIER_FREE,
    interpretation,
    ordered,
    points_text,
    score_text,
    weighted_score,
)
from ingest.dates import DATE_FORMATS, Detection, read_unasked, recorded
from ui import nav
from ui.components import page_link
from ui.components.criteria import criterion_cards
from ui.components.levels import CLEAN_WHERE
from ui.components.text import plain
from ui.guidance.numbers import p_text
from ui.progress import mark_step, record_quality_check
from ui.quality_charts import (
    chart_config,
    dimension_color,
    history_figure,
    loss_figure,
    ring_figure,
)
from ui.state import get_state


def _selected_dimension(event) -> str | None:
    """Dimension of the bar clicked in the "points lost" chart, if any."""
    try:
        points = event.selection.points  # type: ignore[union-attr]
    except AttributeError:
        try:
            points = event["selection"]["points"]
        except (KeyError, TypeError):
            return None
    if not points:
        return None
    point = points[0]
    custom = point.get("customdata") if isinstance(point, dict) else None
    if isinstance(custom, (list, tuple)) and custom:
        return str(custom[0])
    label = point.get("y") if isinstance(point, dict) else None
    return str(label) if label is not None else None


# where a text column that Clean does not list (free text, an identifier) is corrected: a formula
FORMULA_WHERE = nav.where("enrich", "variables")


def _uniformity_links(auditor) -> None:
    """Where the text columns Uniformity flags are corrected: Data > Clean for those it lists (and for a variable whose
    copy needs cleaning again), a formula on Enrich for free text and identifiers."""
    kinds = getattr(auditor, "uniformity_kinds", None) or {}
    if any(kinds.get(kind) for kind in (TO_CLEAN, CLEAN_AGAIN, COPY_KEEPS)):
        page_link("clean", CLEAN_LINK, icon=":material/cleaning_services:", tab="categories")
    if kinds.get(FORMULA):
        page_link("enrich", FORMULA_LINK, icon=":material/calculate:", tab="variables")


def _uniformity_cleaned(auditor) -> None:
    """The variables left out of the Uniformity score: each is cleaned into a copy that follows it, scored in its
    place."""
    cleaned = getattr(auditor, "uniformity_cleaned", None) or []
    if cleaned:
        pairs = ", ".join(f"{as_code(column)} into {as_code(copy)}" for column, copy in cleaned)
        st.caption(
            f"Scored through their clean copies, the originals kept beside them: {pairs}."
            if len(cleaned) > 1
            else f"Scored through its clean copy, the original kept beside it: {pairs}."
        )


@st.fragment
def _score_breakdown(quality, details, checks, weights) -> None:
    """Where the score loses points (click a bar to see the columns or rules) and the score across checks."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Where the score loses points**")
        fig = loss_figure(quality)
        if fig is None:
            st.success("No point lost: every dimension scores 100%.", icon=":material/verified:")
        else:
            event = st.plotly_chart(
                fig, key="dq_loss", on_select="rerun", selection_mode="points", config=chart_config()
            )
            names = [d.name for d in quality.by_loss() if d.lost > 0]
            chosen = _selected_dimension(event)
            name = chosen if chosen in names else names[0]
            dim = next(d for d in quality.dimensions if d.name == name)
            st.markdown(f"**{name}** · score {score_text(dim.score)}% · loses {points_text(dim.lost)} points")
            st.caption(
                DIMENSION_HELP.get(name, "")
                + ("" if chosen else " Click a bar to see another dimension.")
            )
            table = details.get(name)
            if table is None or table.empty:
                st.caption("No single column or rule to point at for this dimension.")
            else:
                st.dataframe(
                    table,
                    hide_index=True,
                    width="stretch",
                    height=min(38 + 35 * len(table), 260),
                    column_config={
                        "Count": st.column_config.NumberColumn(format="%d"),
                        "Share": st.column_config.NumberColumn(format="percent", help="Share of the rows or values concerned."),
                    },
                )
    with right:
        st.markdown("**Score across the checks of this dataset**")
        if len(checks) >= 2:
            st.plotly_chart(history_figure(checks, weights), key="dq_history", config=chart_config())
            st.caption("One point per version of the data (each enrichment, imputation or filter); "
                       "click a dimension in the legend to add its line.")
        else:
            st.caption(
                "One check so far. After a change to the data (enrichment, imputation, applied filter), "
                "come back to this page: the score is checked again and a point is added here."
            )


# The parameters of each detection method in the Outliers tab's settings: the widget key and the default
VALIDITY_PARAMS = {
    "iqr": {"multiplier": ("validity_iqr_mult", 1.5)},
    "zscore": {"threshold": ("validity_zscore_thresh", 3.0)},
    "quantile": {"lower": ("validity_q_lower", 0.01), "upper": ("validity_q_upper", 0.99)},
}


def _validity_control(method: str, name: str) -> tuple[str, float]:
    """The key of a detection parameter's control, and its start: the stored setting, or the default."""
    key, default = VALIDITY_PARAMS[method][name]
    return key, float((st.session_state.get("validity_outlier_params") or {}).get(name, default))


def _sync_validity_settings() -> None:
    """
    The scorecard at the top of the dashboard is computed before the detection settings further down run, so it
    used the settings of the run before: it followed a change one click late, and fell back to the defaults for a
    run after each change of the data. Streamlit updates a widget's value before the rerun: the settings are read
    from the widgets here.
    """
    ss = st.session_state
    method = ss.get("validity_detection_method")
    if method is None:
        return  # the settings have not been shown yet: the stored settings, or their defaults, stand
    same = ss.get("validity_outlier_method") == method
    stored = (ss.get("validity_outlier_params") or {}) if same else {}
    ss["validity_outlier_method"] = method
    ss["validity_outlier_params"] = {
        name: ss.get(key, stored.get(name, default))
        for name, (key, default) in VALIDITY_PARAMS.get(method, {}).items()
    }


def anomaly_columns(rules) -> dict[str, set[str]]:
    """
    The columns each plausibility rule reads (core.criteria.criterion_columns), whose cells the report highlights
    where the rule fired: a rule named like a column was the only one highlighted, so an expression's cells never were.
    """
    return {str(name): set(criterion_columns(str(name), spec)) for name, spec in rules.items() if name != "operator"}


def missingness_linkage(corr_matrix: pd.DataFrame) -> np.ndarray:
    """
    The average-linkage clustering of the columns, at the distance 1 - |r| between their missingness indicators. A
    column whose missingness never varies (complete, or empty) has no correlation, not even with itself: it is 1
    from every other column and 0 from itself, where the 1 on the diagonal made SciPy refuse the matrix.
    """
    distances = (1 - corr_matrix.fillna(0).abs()).to_numpy(copy=True)
    np.fill_diagonal(distances, 0)
    return sch.linkage(squareform(distances), method="average")


def _domain_notes(auditor) -> dict[str, str]:
    """Beside the Domain Validity score, the rows it pools: a rule that never fails raises the score, so the rows tell
    how much of the table a failing rule touches."""
    domain = getattr(auditor, "domain_checks", None)
    if not domain or not domain[0]:
        return {}
    rows = domain[2]
    return {"Domain Validity": f"{rows:,} row{'s' if rows != 1 else ''} break{'s' if rows == 1 else ''} a rule"}


# The panel's line above its two modes. It read "Checks if the missingness of a specific variable is influenced by the
# values of other variables.", then called any association evidence against MCAR: only one with the values is. Gaps in
# the same rows are not (data missing completely at random by construction, a visit missed by coin flip, gave the two
# measures' gaps p = 1.4 x 10^-145 and Little's test p = 0.28), and neither shows MAR
MAR_LINE = (
    "Tests whether the missingness of a variable is associated with the values, or the missingness, of other "
    "variables. An association with the values of another variable is evidence against MCAR. Gaps that fall in the "
    "same rows are not: a visit missed by chance leaves all its measures missing together. Neither shows MAR: a "
    "dependence on the unobserved values can never be tested."
)
# where the note sends a column of dates held as text: the place Clean > Dates has in the navigation, renamed with it
DATES_WHERE = nav.where("clean", "date_checks")

# The scan's choice of test. The keys are the values the session keeps (and biostats.missing reads); each is shown as
# what it runs. "Auto-Detect" is the rule of the group comparisons (biostats.inference.recommend), which the note
# under the selector gives with its reason: the scan once chose by a Shapiro-Wilk test in each group.
SCAN_TESTS = {
    "Auto-Detect": "Auto-Detect (the rule of the group comparisons)",
    "Force Parametric": "Welch's t-test for every numeric variable and date",
    "Force Non-Parametric": "Mann-Whitney U for every numeric variable and date",
}
SCAN_TESTS_NOTE = (
    "Auto-Detect runs Welch's t-test on a numeric variable or a date, and the Mann-Whitney test only when a group has "
    "fewer than 15 values and one is strongly skewed. No normality test chooses: a test chosen by a pre-test on the "
    "same data no longer has the error rate it states. You can ask for one test for every numeric variable and date "
    "instead; each row of the result names the test it ran."
)
SCAN_TESTS_HELP = (
    "This choice is for the numeric variables and the dates. Whatever is chosen, a categorical variable is tested by "
    "Pearson's chi-square test; a variable of two categories (a 2x2 table) with an expected count below 5 by Fisher's "
    "exact test; a larger table with an expected count below 1, or more than a fifth of the expected counts below 5, "
    "by the chi-square test with a Monte Carlo p-value."
)
# the rules of both modes, declared above their choices
SCAN_RULES = (
    "A date is compared as a time, earlier or later. A text variable with more different values than half its "
    "recorded values, such as an identifier, is not tested: the note above the table names it."
)
# The single-variable mode runs the scan's value tests only (cooccurrence=False): said, as the line above both modes
# speaks of the missingness of other variables too
SINGLE_INTRO = (
    "**Single variable analysis**\n\n"
    "Each selected variable is tested against the variable chosen (the target), by its values only: do they differ "
    "between the rows where the target is missing and those where it is recorded? Whether two variables are missing "
    "in the same rows is tested by the scan of the whole dataset.\n\n"
    f"{SCAN_RULES}"
)
# The panel's two modes: the values the session keeps, and each as the page names it. The options read "Single
# Variable Analysis", in Title Case, and "Global Dependency Scan", a mode whose heading and button say "scan"
MAR_MODES = {
    "Single Variable Analysis": "Single variable analysis",
    "Global Dependency Scan": "Scan of the whole dataset",
}
# the corrections offered, and the names biostats.missing knows them by
SCAN_CORRECTIONS = {"None": "none", "Bonferroni": "bonferroni", "Benjamini-Hochberg (FDR)": "fdr_bh"}
SCAN_CORRECTIONS_HELP = (
    "Adjusts all the p-values of a result together. Choose it before you read them, not for the number it leaves under "
    "0.05. Changed after a run, it is applied to that result at once, without running the tests again; changed during a "
    "run, it ends the run."
)
# A Monte Carlo row's test on screen. The engine's name, kept in the downloaded file, gives the tables and the seed: the
# grid sized the column on its first rows and cut it to "Chi-square test, Mo", the words every chi-square row has
MONTE_CARLO_SHOWN = "Chi-square test, Monte Carlo"
# Said when no test of the values is under 0.05, in both modes ("a" p-value without a correction, "an adjusted" one
# with), the single-variable mode's "No strong statistical evidence" line gone with its own tests. A row of two
# variables' gaps under 0.05 does not lift it: gaps in the same rows are no evidence against MCAR (MAR_LINE), and data
# missing completely at random by construction, a visit missed by chance, gave the two measures' gaps the one p-value
# under 0.05 and the note ended without it. It read "None under 0.05", which pointed back three paragraphs, beside a
# correction named "None"
NO_PROOF = (
    "No test of the values has {} p-value under 0.05, which is no proof of MCAR: with few gaps the tests have little "
    "power, and a dependence on the unobserved values cannot be tested."
)
# Why a test was not run, for the note: each reason's words, from the engine's counts (never a value)
_WHY_NOT = {
    "few_recorded": lambda n: f"{n.n_values:,} value{'s' if n.n_values != 1 else ''} recorded, fewer than {MIN_OBSERVED}",
    "single_value": lambda n: "a single value wherever it is recorded",
    "identifier": lambda n: (
        f"{n.distinct:,} different values among {n.n_values:,} recorded: an identifier, free text, or numbers written "
        "as text"
    ),
    "small_group": lambda n: f"fewer than {MIN_GROUP} rows where the target is missing, or where it is recorded",
    "no_p_value": lambda n: "the test gave no p-value",
    "error": lambda n: "the test could not be computed",
    "target_all_missing": lambda n: "missing in every row",
    "target_complete": lambda n: "recorded in every row: no gap to compare",
}
_TARGET_REASONS = ("target_all_missing", "target_complete")
# The note's clauses on what was not tested, before "and N more, listed under *Tests not run* below": at 10, a frame of
# 13 variables the scan cannot test gave a part of 149 words, and the 3 left over were named nowhere
_CLAUSES = 3
TESTS_NOT_RUN = "Tests not run"  # the list under the table, which names every one
# the way a test was not run, as the scan's introduction names its two ways
_WAYS = {VALUES: "Values", GAPS: "Missingness", "": "Neither"}


def dates_for_scan(df: pd.DataFrame, found: dict[str, Detection], columns) -> dict:
    """
    The ``columns`` held as text that Clean > Dates converts without asking (``found``: its detections), each read as
    that conversion reads it, to be compared as times. A reading for the scan, on the side: the data do not change,
    and the conversion stays Clean > Dates'.
    """
    read = {}
    for column in columns:
        detection = found.get(str(column))
        if detection is None or pd.api.types.is_datetime64_any_dtype(df[column]):
            continue
        dates = read_unasked(df[column], detection)
        if dates is not None:
            read[column] = dates
    return read


def _way(format_id: str) -> str:
    """A way of writing dates as the note says it: "day first", "year first", "eight digits, day first"."""
    label = DATE_FORMATS.get(format_id).label.split(" (")[0]
    return label[:1].lower() + label[1:]


def dates_said(df: pd.DataFrame, read: dict, found: dict[str, Detection]) -> str:
    """
    The note's part on the columns read as dates for the scan, and the values each leaves out (counts only), counted
    on ``df``'s column: the detection's count was another frame's when ``found`` came from one (-606 values left out).
    """
    if not read:
        return ""
    names = ", ".join(f"{as_code(column)} ({_way(found[str(column)].format)})" for column in read)
    several = len(read) > 1
    said = [
        f"Read as dates for these tests only, as *{DATES_WHERE}* would convert them: {names}. A date is compared as a "
        f"time; convert the column{'s' if several else ''} on *{DATES_WHERE}* to keep {'them' if several else 'it'} "
        "as dates."
    ]
    for column, dates in read.items():
        left = int((recorded(df[column]) & dates.isna()).sum())
        if left:
            said.append(
                f"Of {as_code(column)}, {left:,} value{'s' if left != 1 else ''} that *{DATES_WHERE}* would set to "
                f"missing (not dates, or placeholder dates) {'are' if left != 1 else 'is'} left out of its value tests."
            )
    return " ".join(said)


def _names(names: list, show=as_code) -> str:
    shown = [show(name) for name in names]
    return shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} and {shown[-1]}"


# The names a clause says before "and N more". The variables of one reason are said once (four identifiers repeated
# the same 15 words three times, then "and 1 more"), and forty constant columns would then make one clause of forty
# names: the list under the table names every one
_CLAUSE_NAMES = 5


@dataclass(frozen=True)
class LeftOut:
    """
    One clause of what was not tested: its variables, one reason said once; the targets they concern; the way (""
    for a target's own reason: neither way) and why, in words of counts and names only. The note says the first
    clauses and the first names of each, the list under the table every variable.
    """

    variables: tuple
    way: str  # VALUES, GAPS, or "" (a target's own reason)
    why: str  # Markdown: a place may be named in italics
    targets: tuple = ()
    every: int = 0  # the number of targets, when the clause concerns every target crossed with its variables
    alone: bool = False  # one target was asked about: the note does not name it again
    tests: int = 1  # the tests not run that it says (a variable not tested with 8 targets: 8)

    @property
    def whole(self) -> bool:
        """The note names each of its variables."""
        return len(self.variables) <= _CLAUSE_NAMES

    def with_whom(self, show=as_code) -> str:
        if self.every:
            return f"the {self.every} targets"
        return _names(list(self.targets), show) if self.targets else ""

    def said(self) -> str:
        more = len(self.variables) - _CLAUSE_NAMES
        names = (
            f"{', '.join(as_code(v) for v in self.variables[:_CLAUSE_NAMES])} and {more:,} more"
            if more > 0
            else _names(list(self.variables))
        )
        if not self.way:
            return f"{names} as {'a target' if len(self.variables) == 1 else 'targets'} ({self.why})"
        whom = "" if self.alone else self.with_whom()
        named = f"{names}{f' with {whom}' if whom else ''} ({self.why})"
        return f"the gaps of {named}" if self.way == GAPS else named

    def rows(self) -> list[dict]:
        """The clause in the list under the table, a row a variable: plain text, a place's italics left out."""
        return [
            {
                "Variable": f"{variable}{'' if self.way else ' as a target'}",
                "With": self.with_whom(str),
                "Way": _WAYS[self.way],
                "Why": self.why.replace("*", ""),
            }
            for variable in self.variables
        ]


def left_out(not_tested: list[NotTested], targets: list, dated=()) -> list[LeftOut]:
    """
    What was not tested, one clause per reason in the order met, its variables named together when they share its
    words and its targets ("`k1` and `k2` (a single value wherever it is recorded)"), its targets named unless it holds
    every target its variables were crossed with ("`patient_id` with the 8 targets (1,200 different values among 1,206
    recorded: an identifier, free text, or numbers written as text)"), or one target was asked about. ``dated``: the
    text variables that look like dates and are not read as dates (Clean > Dates would ask first).
    """
    unasked = {n.target for n in not_tested if n.reason in _TARGET_REASONS}
    groups: dict[tuple, list] = {}
    for item in not_tested:
        # a target's own reason once; a predictor's with the targets it concerns (few values, one value or an
        # identifier concern every target alike)
        if item.reason in _TARGET_REASONS:
            key = (item.target, item.reason, "")
        else:
            key = (item.predictor, item.reason, item.dependency)
        groups.setdefault(key, []).append(item)
    clauses = []
    for (name, reason, dependency), items in groups.items():
        why = _WHY_NOT[reason](items[0])
        if reason in _TARGET_REASONS:
            clauses.append(LeftOut((name,), "", why, tests=len(items)))
            continue
        if reason == "identifier" and name in dated:
            why = (
                f"{items[0].distinct:,} different values among {items[0].n_values:,} recorded, written as dates that "
                f"*{DATES_WHERE}* converts only once you choose how to read them, such as the order of day and month: "
                "convert them there to compare them as times"
            )
        targets_here = tuple(dict.fromkeys(item.target for item in items))
        crossed = [t for t in targets if t != name and t not in unasked]
        every = len(crossed) if set(targets_here) == set(crossed) and len(crossed) > 1 else 0
        # one target asked about: the variable chosen just above, which the note does not name again
        clauses.append(
            LeftOut((name,), dependency, why, targets_here, every, alone=len(targets) == 1, tests=len(items))
        )
    # the variables of the same words, way and targets: one clause, at the place of the first
    merged: dict[tuple, LeftOut] = {}
    for clause in clauses:
        key = (clause.way, clause.why, clause.targets, clause.every, clause.alone)
        held = merged.get(key)
        merged[key] = (
            clause
            if held is None
            else replace(held, variables=held.variables + clause.variables, tests=held.tests + clause.tests)
        )
    return list(merged.values())


def list_shown(clauses: list[LeftOut]) -> bool:
    """Whether the list under the table is shown: the note leaves a clause, or a name, unsaid."""
    return len(clauses) > _CLAUSES or not all(clause.whole for clause in clauses)


def not_tested_said(clauses: list[LeftOut]) -> str:
    """
    The note's part on what was not tested: its first clauses, then how many more variables the list under the table
    names ("Not tested: `patient_id` with the 8 targets (...)."). Names and counts only.
    """
    if not clauses:
        return ""
    said = [clause.said() for clause in clauses[:_CLAUSES]]
    if len(clauses) > _CLAUSES:
        rest = sum(len(clause.variables) for clause in clauses[_CLAUSES:])
        said.append(f"and {rest:,} more, listed under *{TESTS_NOT_RUN}* below")
    elif list_shown(clauses):
        said.append(f"every one is listed under *{TESTS_NOT_RUN}* below")
    return f"Not tested: {'; '.join(said)}."


def tests_not_run(clauses: list[LeftOut], one_target: bool = False) -> None:
    """
    Under the table, when the note leaves a clause or a name unsaid: every test not run, one row a variable. For the
    analysis of one variable (``one_target``), "With" and "Way" said the same on every row (the target, its values),
    and are left out as its table leaves out its constant columns.
    """
    if not list_shown(clauses):
        return
    rows = pd.DataFrame([row for clause in clauses for row in clause.rows()])
    if one_target:
        rows = rows.drop(columns=["With", "Way"])
    # the tests, not the rows: in the scan, "patient_id with the 8 targets" is one row and 8 tests
    count = sum(clause.tests for clause in clauses)
    with st.expander(f"{TESTS_NOT_RUN} ({count:,} test{'' if count == 1 else 's'})"):
        st.dataframe(rows, width="stretch", hide_index=True)


def sparse_said(count: int) -> str:
    """
    The note's part on the tables given a Monte Carlo p-value: how many, how their test reads, and what a p-value
    rests on under and above 0.05, in the order a reader of the table needs them. The seed is in the test's name in
    the downloaded file, and no longer here: one sentence of 74 words held two colons, and the p-value's floor after
    a semicolon, far from the p-value.
    """
    if not count:
        return ""
    one = count == 1
    return (
        f"{count:,} table{'' if one else 's'} larger than 2x2 {'is' if one else 'are'} sparse (an expected count "
        f"below 1, or more than a fifth of the expected counts below 5). {'Its' if one else 'Their'} test reads "
        f'"{MONTE_CARLO_SHOWN}": a p-value drawn from random tables with the same margins, never below '
        f"{1 / (MONTE_CARLO_TABLES + 1):.4f}. Under 0.05 it rests on all {MONTE_CARLO_TABLES:,} tables; above 0.05 it "
        f"rests on fewer and is less precise, as the drawing stops once {MONTE_CARLO_REACHED:,} of them reach the "
        f"table's chi-square. {'Its' if one else 'Their'} Cramer's V is imprecise."
    )


# The time of the tables a run will draw, said before it as a ceiling. A drawing of all 9,999 tables follows the
# levels of its variable, not the rows: 1.0 to 2.3 ms per level on a laptop (500 to 8,000 levels among 5,000 to
# 320,000 rows, 2% to 30% of them missing; 1.4 to 2.9 ms in the biostatistician's runs), and 2.6 to 2.9 ms once the
# laptop had worked for a minute, from the page as from the engine alone. The page counts every table as drawn to its
# end at 4 ms a level, 250 levels a second, slower than the laptop: its line says what a run can take at most, and a
# drawing whose p-value is above 0.05 stops early (where the gaps follow nothing, about a fifth of the tables are
# drawn on average). An order of magnitude read as an estimate: "this can take minutes" stood above a scan of 12
# seconds. Under SLOW_DRAWS seconds counted the line says nothing (the tutorial's 16 tables of 8 and 10 levels: under
# a second; 5,000 levels: 5 to 15 seconds on the laptop); beyond LONG_DRAWS it stands in a box, as starting the run is
# then a decision
LEVELS_PER_SECOND = 250
SLOW_DRAWS = 20
LONG_DRAWS = 120
_NAMED_DRAWS = 3  # the variables the line names, the longest to draw first
_CEILINGS = (
    (30, "half a minute"), (60, "a minute"), (120, "two minutes"), (300, "five minutes"),
    (600, "ten minutes"), (1800, "half an hour"), (3600, "an hour"),
)


def draw_seconds(tables: list[DrawnTable]) -> float:
    """The time counted for the tables a run will draw: each drawn to its end, at LEVELS_PER_SECOND."""
    return sum(table.levels for table in tables) / LEVELS_PER_SECOND


def _how_long(seconds: float) -> str:
    """The first ceiling that holds the time counted: "up to two minutes", never a figure."""
    return next((f"up to {said}" for limit, said in _CEILINGS if seconds <= limit), "more than an hour")


def draws_said(tables: list[DrawnTable], run: str = "scan") -> str:
    """
    The line before a run (``run``: "scan" or "analysis") whose sparse tables are slow to test, from the engine's plan
    (``biostats.missing.drawn_tables``): first how long the run can take at most, then why (how many tables, which
    variables with how many different values, how many random tables at most), then what ends the run. Names and
    counts, never a value. Empty when the time counted is under SLOW_DRAWS seconds: most scans draw nothing long.
    """
    seconds = draw_seconds(tables)
    if seconds < SLOW_DRAWS:
        return ""
    levels: dict[str, int] = {}
    targets: dict[str, int] = {}
    for table in tables:
        levels[table.predictor] = table.levels
        targets[table.predictor] = targets.get(table.predictor, 0) + 1
    # the longest to draw first: a variable's levels by its tables
    by_work = sorted(levels, key=lambda name: (-levels[name] * targets[name], name))
    one_target = len({table.target for table in tables}) == 1
    named = [
        f"{as_code(name)} ({levels[name]:,} different values)"
        + ("" if one_target else f" with {targets[name]:,} target{'' if targets[name] == 1 else 's'}")
        for name in by_work[:_NAMED_DRAWS]
    ]
    more = len(by_work) - len(named)
    if more:
        named.append(f"{more:,} more variable{'' if more == 1 else 's'}")
    one = len(tables) == 1
    return (
        f"This {run} can take {_how_long(seconds)}, for the Monte Carlo p-value{'' if one else 's'} of "
        f"{'its sparse table' if one else f'its {len(tables):,} sparse tables'}: {_names(named, str)}. Up to "
        f"{MONTE_CARLO_TABLES:,} random tables are drawn for {'it' if one else 'each'}, fewer when its p-value is above "
        f"0.05. While it runs, *{STOP_RUN.format(run=run)}* ends it, and so does any other choice on the page, or "
        "opening another page."
    )


def draws_line(tables: list[DrawnTable], run: str) -> None:
    """
    Above the button of a run, the line of :func:`draws_said` when it has one: a caption up to a ceiling of LONG_DRAWS
    seconds, a box beyond. As a caption under the configuration's own caption, a run of an hour read as a footnote.
    """
    said = draws_said(tables, run)
    if said and draw_seconds(tables) > LONG_DRAWS:
        st.info(said, icon=":material/hourglass_top:")
    elif said:
        st.caption(said)


def draws_planned(df: pd.DataFrame, targets, predictors, slot: str) -> list[DrawnTable]:
    """
    The tables a run of these targets and predictors will draw, by the engine's own rules (``drawn_tables``), with the
    dates the run will read; kept in the session's ``slot`` until the data, the variables chosen or the dates detected
    change, so that the page says the work before the run without counting it again at every rerun.
    """
    if not len(targets) or not len(predictors):
        return []
    state = get_state()
    found = detected_dates(state)
    key = (tuple(targets), tuple(predictors), tuple(found.items()))
    return state.session.memo(
        slot,
        key,
        lambda: drawn_tables(
            df, list(targets), list(predictors), dates=dates_for_scan(df, found, predictors)
        ),
    )


# A run under way (the scan of the whole dataset, or the analysis of one variable): its button to end it, what the
# page says once it did not reach its end, and the session's key that holds the run from its start to its end (ui.keys)
STOP_RUN = "Stop the {run}"
RUN_STOPPED = "The {run} was stopped before its end: it has no result."
RESULT_BELOW = " The result below is from an earlier {run}, at {at}."  # when one answers the same choices
SHOW_LAST_HELP = "Puts its variables and its test back in the lists above, in place of those chosen now."
RUN_VERBS = {"scan": "Scanning", "analysis": "Analysing"}
RUN_ROW = (1, 4)  # the row of a run: its button, and beside it what the run shows, or that it was stopped
RUN_BESIDE = (1, 3)  # beside the button while it runs: the button that ends it, the share of its work done
# The row's columns are shares of the page's width, and a button cuts a label wider than its column with an
# ellipsis: "Stop the analysis" under a window of about 1,180 px with the sidebar open (a laptop zoomed to 125%,
# half of a wide screen). The labels of the row's buttons wrap instead (``wrap=True``)


def progress_said(run: str, share: float) -> str:
    return f"{RUN_VERBS[run]}... {int(share * 100)}%"


@contextmanager
def running(run: str, beside) -> Iterator[Callable[[float], None]]:
    """
    What the page shows while a scan or an analysis runs (``run``): the button that ends it and the share of its work
    done, beside the button that started it (``beside``, the second column of its row); both are gone when it ends.
    Yields the callback the engine is given. Drawn under the button that started the run, they fell below the
    window's edge when that button stood at its bottom, and Streamlit's own *Stop*, at the top right of the page,
    was the one in view.

    The button ends the run as any widget does in Streamlit: its click asks for the script to run again, which the
    script running meets at the next message it sends, here the progress that the engine gives from between two tests
    and from within the draws of a sparse table. Any other choice on the page ends the run the same way, and so does
    Streamlit's own *Stop*, which draws nothing more: the progress and the button stay on screen as they were until
    the next click. The session holds the run from its start to its end (``dq_run_under_way``): a run of the page that
    finds it there knows that the run before it did not reach its end, whatever ended it, and says so
    (:func:`stopped_said`). Written by the button's click alone, the news was lost for every other end.
    """
    slot = beside.empty()

    def ended() -> None:
        st.session_state.pop("dq_run_under_way", None)
        slot.empty()

    st.session_state["dq_run_under_way"] = run
    try:
        stop_place, bar_place = slot.container().columns(RUN_BESIDE, vertical_alignment="center")
        stop_place.button(
            STOP_RUN.format(run=run), key=f"dq_stop_{run}", icon=":material/stop_circle:", wrap=True
        )
        bar = bar_place.progress(0.0, text=progress_said(run, 0.0))

        def progress(share: float) -> None:
            bar.progress(share, text=progress_said(run, share))

        yield progress
    except Exception:
        # a failure of the run, which Streamlit shows: not a stop. Streamlit's stop and rerun are not ``Exception``:
        # the run stays held by the session, and nothing more can be sent to the page
        ended()
        raise
    ended()


def stopped_said(run: str, beside, asked: tuple) -> None:
    """
    Beside the run's button (``beside``, where its progress stood), once, after a run that did not reach its end:
    by its own button, by Streamlit's *Stop*, or by any other choice made while it ran. A run of the other mode
    stays held until its mode is shown. Under the row, where the result would stand, the words fell below the
    window's edge when the row stood at its bottom: the button that ended the run went, and nothing in view said
    what had happened. The words are written before the run is forgotten: a click between the two leaves it to be
    said by the next run of the page.

    ``asked``: the choices of the page (:func:`asked_of`). When an earlier result answers them, it stands under the
    row, and "it has no result" alone would be read as said of that one.
    """
    if st.session_state.get("dq_run_under_way") == run:
        last = _kept(run)
        below = RESULT_BELOW.format(run=run, at=last.at) if last is not None and last.asked == asked else ""
        beside.info(RUN_STOPPED.format(run=run) + below)
        del st.session_state["dq_run_under_way"]


# Whether a row's p-value, adjusted when a correction was asked for, is under 0.05. One name in the downloaded file
# whatever the correction: named "Adjusted p < 0.05" or "p < 0.05" by the correction chosen, a script reading the file
# found the column or not. On screen it is headed so still, beside the p-value it speaks of (scan_table)
UNDER = "Under 0.05"


def scan_shown(
    table: pd.DataFrame, correction: str, *, dates: str = "", not_tested: str = ""
) -> tuple[pd.DataFrame, str, str]:
    """
    The scan's table as the page shows it and the downloaded file holds it, with the sentence and the note above it.
    ``correction`` is the choice of ``SCAN_CORRECTIONS``. The engine's "Significant" becomes ``UNDER``, and a column
    "Correction" says on every row which correction was made, over how many tests: the file is read without the page's
    sentence. The sentence says it too: it read "significant dependencies (Adjusted p < 0.05)" whatever the choice,
    "None" included. Without a correction it also says how many tests fall under 0.05 by chance alone.
    The note gives one paragraph a subject (it was one of five subjects, 108 words on the tutorial, what was left out
    fourth): what the table holds and what was not tested (``not_tested``, from :func:`not_tested_said`); the columns
    read as dates (``dates``, from :func:`dates_said`); how many tables have a Monte Carlo p-value; and the caution,
    with ``NO_PROOF`` when no test of the values is under 0.05 (a row of gaps under 0.05 does not count).
    """
    shown = table.copy()
    n = len(shown)
    tests = f"{n:,} test{'' if n == 1 else 's'}"
    under = [bool(value) for value in shown.pop("Significant")]
    if correction == "None":
        # the engine's adjusted column equals the raw one without a correction: not shown, nor in the file
        shown = shown.drop(columns="P-Value (Adj)")
        after, made = "P-Value", f"None ({tests})"
        by_chance = f"about {n * 0.05:,.0f}" if n >= 20 else "fewer than 1"
        verb = "is" if by_chance in ("about 1", "fewer than 1") else "are"
        said = (
            f"p < 0.05, unadjusted: {by_chance} {verb} expected by chance alone if the missingness depends on "
            "nothing."
        )
        first = "Every test performed is listed. No adjustment was asked for: read these p-values as a screen."
    else:
        method = correction.replace(" (FDR)", "")
        after, made = "P-Value (Adj)", f"{method} over {tests}"
        said = f"an adjusted p-value under 0.05 ({method} over the {tests})."
        first = "Every test performed is listed."
    k = sum(under)
    place = list(shown.columns).index(after) + 1
    shown.insert(place, UNDER, ["Yes" if value else "No" for value in under])
    shown.insert(place + 1, "Correction", made)
    sentence = f"{k:,} of {tests} {'has' if k == 1 else 'have'} {said}"
    sparse = sparse_said(int((shown["Test Used"] == MONTE_CARLO_TEST).sum()))
    caution = "An association is not a cause."
    if not any(u for u, way in zip(under, shown["Dependency Type"], strict=True) if way == VALUES):
        caution = f"{NO_PROOF.format('a' if correction == 'None' else 'an adjusted')} {caution}"
    parts = (f"{first} {not_tested}".strip(), dates, sparse, caution)
    return shown, sentence, "\n\n".join(part for part in parts if part)


# The scan's columns on screen, in the order a row is read: the pair and the way, the p-values, then the effect and its
# direction; the test and the counts after them. In the engine's order, the effect of 87 of the tutorial's 167 rows was
# cut on a 1,440-px screen's first view, and the direction was off it. "Compared" restates the pair and the way, and
# "Correction" the sentence above the table: in the downloaded file only, which holds every column in the engine's order
SCAN_SHOWN = (
    "Target Variable", "Predictor Variable", "Dependency Type", "P-Value", "P-Value (Adj)", UNDER, "Effect",
    "Direction", "Test Used", "n_missing", "n_recorded",
)
WAY_HELP = (
    "Values: do the predictor's values differ between the rows where the target is missing and those where it is "
    "recorded? Missingness: are the two missing in the same rows more often, or less often, than chance would give?"
)


def scan_table(shown: pd.DataFrame) -> None:
    """
    The scan's table on screen, in the order of ``SCAN_SHOWN``: a Monte Carlo row's test by its short name (the note
    gives its tables and seed, the downloaded file the engine's name), the way in the introduction's words (the table
    said "Value association" where the introduction and the list say "Values"), the counts by what they count, the
    p-value it speaks of in the header of ``UNDER``, p-values as the house writes them ("< 0.001" where "0.0000"
    stood), "Test Used", "Effect" and "Direction" given
    room (the grid sized them on their first rows and cut them: "Cramer's V (bias-corrected) = 0.33" lost its value
    under a first row's "phi = 0.54"), no index. The p-values are formatted, not turned into text, so that a click on
    their header still sorts them by value. A Styler draws at most pandas' "styler.render.max_elements" cells (262,144
    unless set: about 21,800 tests of the scan), and beyond them raised, the download under the table lost with it: a
    larger table gives its p-values to three significant figures, still sorted by value.
    """
    on_screen = shown.replace(
        {
            "Test Used": {MONTE_CARLO_TEST: MONTE_CARLO_SHOWN},
            "Dependency Type": {VALUES: _WAYS[VALUES], GAPS: _WAYS[GAPS]},
        }
    )
    p_columns = [column for column in ("P-Value", "P-Value (Adj)") if column in on_screen.columns]
    styled = on_screen.size <= pd.get_option("styler.render.max_elements")
    plain = {column: st.column_config.NumberColumn(column, format="%.3g") for column in p_columns}
    st.dataframe(
        on_screen.style.format(dict.fromkeys(p_columns, _p_cell)) if styled else on_screen,
        width="stretch",
        hide_index=True,
        column_order=[column for column in SCAN_SHOWN if column in on_screen.columns],
        column_config={
            **({} if styled else plain),
            "Dependency Type": st.column_config.TextColumn("Way", help=WAY_HELP),
            UNDER: st.column_config.TextColumn(
                "Adjusted p < 0.05" if "P-Value (Adj)" in on_screen.columns else "p < 0.05"
            ),
            "Test Used": st.column_config.TextColumn("Test Used", width="medium"),
            "Effect": st.column_config.TextColumn("Effect", width=250),
            "Direction": st.column_config.TextColumn("Direction", width="large"),
            "n_missing": st.column_config.NumberColumn(
                "Rows, target missing",
                format="%d",
                help=(
                    "Of the rows the test compares, those where the target is missing. A test of values compares the "
                    "rows where the predictor is recorded."
                ),
            ),
            "n_recorded": st.column_config.NumberColumn(
                "Rows, target recorded",
                format="%d",
                help="Of the rows the test compares, those where the target is recorded.",
            ),
        },
    )


def _p_cell(p) -> str:
    return p_text(p).removeprefix("= ")


@dataclass(frozen=True)
class KeptRun:
    """
    The last result of a run, kept by the session until the data change (``dq_kept_runs``), with the choices it
    answers and what its note says of the dates and of the tests not run. It was gone at the next click on the page:
    a scan of minutes was run again to be read again. It is not one of ``ui.results``, whose stamp holds the analysis
    population: this page reads every row.
    """

    chosen: tuple[list, list, str]  # the choices it answers: the targets, the other variables, the test
    result: ScanResult  # without a correction: run_shown makes the one chosen
    dates: str
    clauses: list[LeftOut]
    at: str  # when it ended: hours and minutes

    @property
    def asked(self) -> tuple:
        return asked_of(*self.chosen)


def asked_of(targets, predictors, preference: str) -> tuple:
    """
    The choices a run answers: the variables, whatever the order they are chosen in, and the test. Not the correction,
    which is made on the p-values when the result is shown. Nor the day's place of Settings: a column of text is
    compared as dates only when its own values show their order (``ingest.dates.read_unasked``).
    """
    return frozenset(targets), frozenset(predictors), preference


# the lists the choices of a run are made in, in the order of KeptRun.chosen; the analysis has one target
RUN_LISTS = {
    "scan": ("dq_scan_targets", "dq_scan_predictors", "scan_test_pref"),
    "analysis": ("mar_target", "dq_mar_predictors", "dq_mar_test_preference"),
}


def _opens_with(key: str, columns: list) -> dict[str, list]:
    """A list's ``default``, given only while its key holds nothing: *Show the last result* sets the key, and Streamlit
    reports in the log a widget given both (as ``app_pages.analysis_layout._start``)."""
    return {} if key in st.session_state else {"default": columns}


def _kept(run: str) -> KeptRun | None:
    kept = (st.session_state.get("dq_kept_runs") or {}).get(run)
    # not one of the page's former code, which a development server that loads it again leaves in the session
    return kept if isinstance(kept, KeptRun) else None


def run_tests(df: pd.DataFrame, run: str, targets: list, predictors: list, preference: str, beside) -> None:
    """
    A run of the panel (``run``): the scan of the whole dataset, or the analysis of one variable, which is the same
    engine by the same rules on the values alone. Its progress and the button that ends it stand ``beside`` the one
    that started it (:func:`running`), and its result is kept (:class:`KeptRun`) for :func:`run_shown`.

    The last result stays until this run ends: a run that is stopped loses nothing.
    """
    # the text columns Clean > Dates converts without asking, read as it reads them, to be compared as times
    found = detected_dates(get_state())
    read = dates_for_scan(df, found, predictors)
    # the progress and the button that ends the run, in place of a spinner: after a stop it went on turning beside
    # "Scanning the whole dataset..."
    with running(run, beside) as progress:
        result = scan_missingness_dependencies(
            df,
            list(targets),
            list(predictors),
            test_preference=preference,
            correction="none",
            progress_callback=progress,
            dates=read,
            cooccurrence=run == "scan",
        )
        dated = [c for c in predictors if str(c) in found and c not in read]
        # kept while the run is still held as under way: a click met in between is then said to have stopped it, where a
        # scan of some minutes was lost without a word
        st.session_state["dq_kept_runs"] = {
            **(st.session_state.get("dq_kept_runs") or {}),
            run: KeptRun(
                (list(targets), list(predictors), preference),
                result,
                dates_said(df, read, found),
                left_out(result.not_tested, list(targets), dated),
                datetime.now().strftime("%H:%M"),
            ),
        }


def _with_and_without(kept: KeptRun, asked: tuple) -> str:
    """
    How the last result's variables differ from those chosen now, by name up to three: with one variable in the place of
    another, the counts of its line are those of the choices on screen. Said of the result, not of what was done since:
    back from another page the lists open on the page's own choices, and "before `patient_id` was added to the
    predictors" was read by someone who had taken it out. Nothing when the line names the target, and it is another.
    """
    (targets, predictors, _), (targets_now, predictors_now, _) = kept.asked, asked
    if len(targets) == 1 and targets != targets_now:
        return ""
    if len(targets ^ targets_now) + len(predictors ^ predictors_now) > 3:
        return ", for other variables"
    said = ""
    for held, now, which in ((targets, targets_now, "targets"), (predictors, predictors_now, "predictors")):
        differ = (("with", held - now), ("without", now - held))
        words = [f"{word} {_names(sorted(names, key=str))}" for word, names in differ if names]
        if words:
            said += f", {' and '.join(words)} among the {which}"
    return said


def last_said(kept: KeptRun, run: str, asked: tuple) -> str:
    """In the place of a result, when the last one answers other choices than those made now (``asked``): what it
    answers, in the words of the analysis pages (``app_pages.analysis_layout.result_place``). It did not vanish."""
    targets, predictors, preference = kept.chosen
    of = as_code(targets[0]) if len(targets) == 1 else f"{len(targets):,} targets"
    against = f"{len(predictors):,} predictor{'' if len(predictors) == 1 else 's'}"
    test = SCAN_TESTS[preference].split(" (")[0]
    return (
        f":material/history: Last result here: {of} against {against}, {test} ({kept.at})"
        f"{_with_and_without(kept, asked)}. Run the {run} to compute it for the choices above."
    )


def _choose_again(run: str) -> None:
    """The click of *Show the last result*: the lists take back its choices, and it then stands under them."""
    kept = _kept(run)
    if kept is not None:
        targets, predictors, preference = kept.chosen
        target = targets[0] if run == "analysis" else targets
        for key, value in zip(RUN_LISTS[run], (target, predictors, preference), strict=True):
            st.session_state[key] = value


def run_shown(
    df: pd.DataFrame, run: str, targets: list, predictors: list, preference: str, correction: str, last_line
) -> None:
    """
    Under the row of a run, its last result while the choices above are those it answers, with the correction chosen
    now, made on its p-values: another correction cost a run of its own. For other choices, a line says what the last
    result answers (:func:`last_said`), with a button that chooses it again: on the way back from another page the lists
    hold what they open with, and no one remembers which of thirty variables they had chosen.

    That line is drawn in ``last_line``, a place the page keeps under the row and empties at each of its runs. It goes
    while a run is under way, which a click on its button would end, and the result keeps its own place: the browser
    knows a table by its place, and one that moved was drawn anew, without the order its reader had sorted it in.

    The sentence, the note and the table of the scan, and its file; for the analysis of one variable, under the table,
    the variable with the smallest p-value when it is under 0.05, and its values by group.
    """
    kept, one_target = _kept(run), run == "analysis"
    if kept is None:
        return
    asked = asked_of(targets, predictors, preference)
    if kept.asked != asked:
        with last_line.container(horizontal=True, vertical_alignment="center"):
            st.caption(last_said(kept, run, asked), width="content")
            st.button(
                "Show the last result", key=f"dq_show_{run}", type="tertiary", icon=":material/undo:", help=SHOW_LAST_HELP,
                on_click=_choose_again, args=(run,),
            )
        return
    result = with_correction(kept.result, SCAN_CORRECTIONS[correction])
    not_tested = not_tested_said(kept.clauses)
    if result.table.empty:
        st.info(f"None of the selected {'variables' if one_target else 'pairs'} could be tested.")
        caption = "\n\n".join(part for part in (not_tested, kept.dates) if part)
        if caption:
            st.caption(caption)
        tests_not_run(kept.clauses, one_target=one_target)
        return
    shown, sentence, note = scan_shown(result.table, correction, dates=kept.dates, not_tested=not_tested)
    st.info(sentence)
    st.caption(note)
    if one_target:
        # one target, value tests only: the columns that say the same on every row are left out
        scan_table(shown.drop(columns=["Target Variable", "Dependency Type", "Correction", "Compared"]))
        # the list after the table's reading: between them, once opened, its rows pushed the reading down
        _smallest(df, shown, targets[0], correction)
        tests_not_run(kept.clauses, one_target=True)
        return
    scan_table(shown)
    tests_not_run(kept.clauses)
    # the table with the engine's names of the tests and unrounded p-values, written at the click, which has nothing to
    # run again
    st.download_button(
        "Download Results CSV",
        lambda: shown.to_csv(index=False).encode("utf-8"),
        "missingness_dependencies.csv",
        "text/csv",
        key="download-scan",
        on_click="ignore",
    )


def _smallest(df: pd.DataFrame, shown: pd.DataFrame, target, correction: str) -> None:
    """
    Under the one-variable table, when its smallest p-value is under 0.05: the variable that gave it, and its values
    where the target is missing and where it is recorded, drawn or as a table of shares.
    """
    top = shown.iloc[0]
    if top[UNDER] != "Yes":
        return
    variable = top["Predictor Variable"]
    which = "smallest p-value" if correction == "None" else "smallest adjusted p-value"
    # under the panel's own heading (level 4): a level 3 read as a new section
    st.markdown(f"##### {which[:1].upper()}{which[1:]}: {as_code(variable)}")
    st.caption(
        f"The values of {as_code(variable)} differ most clearly between the rows where {as_code(target)} is missing "
        f"and those where it is recorded (the {which}): the clearest evidence, not necessarily the strongest "
        "association, which each row's effect size measures on its own scale. An association is not a cause."
    )
    read = dates_for_scan(df, detected_dates(get_state()), [variable])  # as the run read it
    values, gaps = read.get(variable, df[variable]), df[target].isnull()
    if drawn(values):
        st.plotly_chart(values_figure(values, gaps, variable, target), width="stretch")
        return
    st.caption(
        f"{as_code(variable)} has {values.nunique():,} values, too many to draw: each value's share of the rows where "
        f"{as_code(target)} is missing, and of those where it is recorded (each column adds up to 100)."
    )
    st.dataframe(value_shares(values, gaps, variable, target), width="stretch", hide_index=True)


# the two groups the figure compares, the rows where the target is missing first
GROUPS = ("Missing", "Recorded")
# the template's colours: a category of more values is given as a table of shares (40 values drew 40 bars a group in 8
# colours repeated, under a legend of 40 entries)
MOST_BARS = 8
SHARE_LABEL = "Share of the group's rows (%)"
# The figure's own columns, each named on screen by the variable it holds (Plotly's labels): a variable named "Rows"
# or "Share", or a target and a variable of the same name once written as text, would have met them
_GROUP, _VALUE = "group", "value"


def _measured(values: pd.Series) -> bool:
    """A number, a date or a duration, which the engine compares as numbers: drawn as a box."""
    return (
        pd.api.types.is_datetime64_any_dtype(values)
        or pd.api.types.is_timedelta64_dtype(values)
        or (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values))
    )


def drawn(values: pd.Series) -> bool:
    """Whether a variable is drawn by group (a box, or bars of at most MOST_BARS values), or given as a table of shares."""
    return _measured(values) or values.nunique() <= MOST_BARS


def _shares(values: pd.Series, gaps: pd.Series) -> pd.DataFrame:
    """
    Each value's rows in each group (``gaps``: where the target is missing), and its share of the group's rows where
    the variable is recorded: the rows the engine's table counts.
    """
    chart = pd.DataFrame({_GROUP: gaps.map({True: GROUPS[0], False: GROUPS[1]}), _VALUE: values}).dropna()
    counts = chart.groupby([_GROUP, _VALUE], observed=True).size().reset_index(name="Rows")
    counts["Share"] = 100 * counts["Rows"] / counts.groupby(_GROUP)["Rows"].transform("sum")
    return counts


def values_figure(values: pd.Series, gaps: pd.Series, variable, target) -> go.Figure:
    """
    A variable's values where the target is missing (``gaps``) and where it is recorded, the groups named by the target,
    "Missing" first: a box for a number, a date or a duration (a date was drawn as one bar per day, 727 colours on the
    tutorial; a duration in days), and for a category the share of each value within each group, its rows in the
    hover (counted, the bars showed the groups' sizes: 266 rows against 940). No title: the heading and the caption
    above give it, and the template drew the legend's title over it; no legend on the box, whose colours repeat its
    axis.
    """
    name = str(variable)
    order = {_GROUP: list(GROUPS)}
    if _measured(values):
        if pd.api.types.is_timedelta64_dtype(values):
            values, name = values / pd.Timedelta(days=1), f"{name} (days)"
        chart = pd.DataFrame({_GROUP: gaps.map({True: GROUPS[0], False: GROUPS[1]}), _VALUE: values})
        return px.box(
            chart, x=_GROUP, y=_VALUE, color=_GROUP, category_orders=order, labels={_GROUP: str(target), _VALUE: name}
        ).update_layout(showlegend=False)
    return px.bar(
        _shares(values, gaps),
        x=_GROUP,
        y="Share",
        color=_VALUE,
        barmode="group",
        hover_data=["Rows"],
        category_orders=order,
        labels={_GROUP: str(target), _VALUE: name, "Share": SHARE_LABEL},
    )


def value_shares(values: pd.Series, gaps: pd.Series, variable, target) -> pd.DataFrame:
    """A category of too many values to draw: each value's share of the rows where the target is missing, and of those
    where it is recorded, the commonest first. Each column is a group: its header said "Where lab is missing (%)",
    which reads as the share of a value's rows where lab is missing (19.5 for a ward where lab is missing in 60% of
    its rows)."""
    counts = _shares(values, gaps)
    wide = counts.pivot(index=_VALUE, columns=_GROUP, values="Share").reindex(columns=list(GROUPS)).fillna(0.0)
    wide = wide.loc[counts.groupby(_VALUE, observed=True)["Rows"].sum().sort_values(ascending=False).index]
    wide.columns = [f"Share of the rows where {target} is missing (%)", f"Share of the rows where {target} is recorded (%)"]
    wide.index.name = str(variable)
    return wide.round(1).reset_index()


def render_dashboard(df, config):
    """
    Renders the Data Quality Dashboard of ``df``, the session's dataset (every row) with its ``config``.
    """
    st.markdown("Comprehensive assessment of your dataset's health across key dimensions.")

    # Initialize session state defaults if not set (first render)
    if 'validity_outlier_method' not in st.session_state:
        st.session_state['validity_outlier_method'] = 'iqr'
    if 'validity_outlier_params' not in st.session_state:
        st.session_state['validity_outlier_params'] = {'multiplier': 1.5}
    _sync_validity_settings()

    # Get selected outlier method from session state (set in Tab 2)
    validity_method = st.session_state['validity_outlier_method']
    validity_params = st.session_state['validity_outlier_params']
    

    # The audit of the dataset, kept until the data, the criteria or the validity method change (M5b): a weight
    # slider or another tab no longer runs it again
    auditor, metrics, advice_list = get_state().quality_audit(validity_method, validity_params)


    # --- Global Score Calculation ---
    preferred_order = list(DIMENSIONS)
    with st.expander("Score Weights Configuration", expanded=False):
        st.write("Adjust the importance of each metric for the Global Score:")
        weights = {}
        cols = st.columns(3)
        for i, metric_name in enumerate(ordered(metrics)):
            with cols[i % 3]:
                weights[metric_name] = st.slider(
                    f"{metric_name} Weight", 0.0, 5.0, DEFAULT_WEIGHTS.get(metric_name, 1.0), 0.5,
                    key=f"dq_weight_{metric_name}", persist_state="page",
                )

    quality = weighted_score(metrics, weights)
    global_score = quality.total
    mark_step("validate", f"quality score {score_text(global_score)}/100")
    # one check per revision of the data: the history and the change since the last check
    checks = record_quality_check(metrics)
    previous = weighted_score(checks[-2]["metrics"], weights).total if len(checks) >= 2 else None

    # --- Global Score: interactive ring built from the dimensions ---
    col_gauge, col_kpi = st.columns([1, 2])

    with col_gauge:
        st.markdown("**Global Quality Score**")
        st.plotly_chart(
            ring_figure(quality, previous, notes=_domain_notes(auditor)), key="dq_ring", config=chart_config()
        )
        st.caption(
            "Each coloured segment is one dimension, sized by its weight; the grey gap after it is the points "
            "it loses. Hover a segment for details; change the weights above to see the ring follow."
        )

    with col_kpi:
        st.subheader("Health Scorecard")

        # Reorder metrics for display
        ordered_metrics = {k: metrics[k] for k in preferred_order if k in metrics}
        for k, v in metrics.items():
            if k not in ordered_metrics:
                ordered_metrics[k] = v

        # Display metrics in a grid with containers for better look
        cols = st.columns(3) # 3 columns grid
        for i, (name, value) in enumerate(ordered_metrics.items()):
            with cols[i % 3]:
                with st.container(border=True):
                    # Custom Metric with Red/Orange/Green scale
                    if value >= 80:
                        color = "#21c354" # Green
                    elif value >= 50:
                        color = "#ffa421" # Orange
                    else:
                        color = "#ff4b4b" # Red

                    # how far the score is below 100, to the score's own decimals (99.83 %: 0.17): "↓ -0.2%" read as a
                    # change, down twice, and rounded the score's gap. In the muted body colour (the band's green on
                    # white read at 2.33:1); the band is a dot beside the score, which says it too
                    gap = f"{round(100 - value, 2):g} points below 100" if value < 100 else "Perfect"
                    # under the change, what the score pools: the rows that break a rule, on a muted line of its
                    # own (beside the change it read as its cause); every card has that line, so they keep one height
                    note = _domain_notes(auditor).get(name)
                    note_html = html.escape(note) if note else "&nbsp;"

                    st.markdown(f"""
                        <div style="display: flex; flex-direction: column;">
                            <span style="font-size: 0.875rem; opacity: 0.8;">{name}</span>
                            <span style="font-size: 2rem; font-weight: 600; line-height: 1.2;"><span aria-hidden="true"
                                style="display: inline-block; width: 0.6rem; height: 0.6rem; border-radius: 50%;
                                background: {color}; margin-right: 0.45rem; vertical-align: middle;"></span>{value}%</span>
                            <span style="font-size: 0.875rem; opacity: 0.8;">{gap}</span>
                            <span style="font-size: 0.8rem; opacity: 0.7;">{note_html}</span>
                        </div>
                    """, unsafe_allow_html=True)

        high = any(a.get("severity") == "high" for a in advice_list)
        # "with the weights above": it read "based on your custom weights" when they were the defaults
        st.info(f"**Global Score Interpretation:** Your dataset scores **{score_text(global_score)}/100** "
                f"with the weights above. {interpretation(global_score, high_advice=high)}")

    _score_breakdown(quality, auditor.details, checks, weights)

    st.divider()

    # --- 2. Actionable Advice ---
    if advice_list:
        with st.expander("Recommendations & best practices", expanded=True):
            
            # Split into two columns: Specific Advice vs General Best Practices
            col_advice, col_best_practices = st.columns([1.5, 1])
            
            with col_advice:
                st.markdown("### Recommended Actions")
                for item in advice_list:
                    severity_badge = {
                        "high": ":red[**[HIGH]**]",
                        "medium": ":orange[**[MEDIUM]**]",
                        "low": ":blue[**[LOW]**]",
                        # no advice from the checks: said as that, where a green "[OPTIMAL]" read as a verdict
                        "success": ":gray[**[NO ADVICE]**]"
                    }.get(item['severity'], ":gray[**[INFO]**]")
                    
                    with st.container(border=True):
                        st.markdown(f"{severity_badge} **{item['category']}**")
                        st.markdown(item['message'])
                        if item['category'] == DERIVED_CATEGORY:
                            page_link("enrich", "Open the derived variables", icon=":material/calculate:",
                                      tab="derived_variables")
                        elif item['category'] == "Uniformity":
                            _uniformity_links(auditor)
            
            with col_best_practices:
                st.markdown("### Data Quality Best Practices")
                st.info("""
                **1. Completeness**
                Aim for >95%. Use *MICE* or *MissForest* imputation for critical variables instead of dropping rows.
                
                **2. Outlier-free values**
                Investigate all outliers. Are they errors or rare biological events? Use the *Outlier Detection* module to filter or cap them.
                
                **3. Consistency**
                Ensure dates are actual Date objects and numbers are Numeric. This prevents analysis errors later.
                
                **4. Domain Validity**
                This is your most important metric. Ensure your data respects the plausibility rules declared on *Validate*.
                """)

    st.divider()

    # --- 3. Detailed Analysis Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs([
        "Completeness (Missing)",
        "Outliers",
        "Domain Validity",
        "Conformity"
    ])

    # --- Tab 1: Completeness ---
    with tab1:
        st.subheader("Missing Data Analysis")
        
        # 1. Basic Counts (Existing)
        missing_counts = df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
        
        if not missing_counts.empty:
            col1, col2 = st.columns([2, 1])
            with col1:
                fig = px.bar(
                    x=missing_counts.index, 
                    y=missing_counts.values,
                    labels={'x': 'Column', 'y': 'Missing Count'},
                    title="Missing Values per Column",
                    color=missing_counts.values,
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, width='stretch')
            
            with col2:
                st.dataframe(
                    missing_counts.rename("Count").to_frame().assign(
                        Percentage=lambda x: (x['Count'] / len(df) * 100).round(2)
                    ),
                    width='stretch'
                )
                
            st.divider()
            
            # --- Advanced Analysis ---
            st.markdown("### Advanced Diagnosis")
            
            diag_tabs = st.tabs(["Visual Diagnosis", "Statistical Diagnosis (MCAR & MAR)"])
            
            # A. Visual Diagnosis
            with diag_tabs[0]:
                st.markdown("**1. Nullity Matrix** (Visualizing the pattern of missing data)")
                st.info("This matrix visualizes missing values (black) across rows (samples) and columns (variables).\n"
                        "- **Clustering**: Groups similar samples and variables together to reveal patterns (e.g., blocks of missing data).\n"
                        "- **Interpretation**: Vertical bands indicate variables with high missingness. Horizontal bands indicate incomplete samples.")

                # Options
                c1, c2, c3, c4, c5, c6 = st.columns(6)
                with c1:
                    # Allow user to select a column to use as row identifier
                    id_options = ["Index"] + df.columns.tolist()
                    row_id_col = st.selectbox("Row Label (ID)", key="dq_missing_row_label", persist_state="page", options=id_options, index=0, help="Select a column to use as the row label.")
                with c2:
                    cluster_cols_matrix = st.checkbox("Cluster Variables (Cols)", value=True, persist_state="page", key="nm_cluster_cols")
                with c3:
                    cluster_rows_matrix = st.checkbox("Cluster Samples (Rows)", value=False, persist_state="page", key="nm_cluster_rows")
                with c4:
                    show_dendro_matrix = st.checkbox("Show Dendrograms", value=False, persist_state="page", key="nm_show_dendro")
                with c5:
                    show_row_labels = st.checkbox("Show Row Labels", value=True, persist_state="page", key="nm_show_row_labels")
                with c6:
                    show_col_labels = st.checkbox("Show Column Labels", value=True, persist_state="page", key="nm_show_col_labels")
                
                # Row Filtering
                st.markdown("##### Filter Rows by Missingness")
                row_missing_pct = df.isnull().mean(axis=1) * 100
                min_miss, max_miss = st.slider(
                    "Filter Rows by % Missing",
                    key="dq_missing_range", persist_state="page", min_value=0.0,
                    max_value=100.0,
                    value=(0.0, 100.0),
                    step=1.0,
                    help="Show only rows where the percentage of missing values falls within this range."
                )
                
                # Filter Data
                mask = (row_missing_pct >= min_miss) & (row_missing_pct <= max_miss)
                filtered_df = df[mask]
                
                if filtered_df.empty:
                    st.warning("No rows match the selected missingness range.")
                else:
                    st.caption(f"Showing {len(filtered_df)} out of {len(df)} rows ({len(filtered_df)/len(df)*100:.1f}%).")

                    # --- PLOTTING ---
                    # Use modular function from visualization_utils
                    try:
                        fig_matrix = vu.plot_nullity_matrix(
                            df=filtered_df,
                            row_id_col=row_id_col,
                            cluster_cols=cluster_cols_matrix,
                            cluster_rows=cluster_rows_matrix,
                            show_dendrograms=show_dendro_matrix,
                            show_row_labels=show_row_labels,
                            show_col_labels=show_col_labels,
                            figsize=(18, 12)
                        )
                        st.plotly_chart(fig_matrix, width='stretch')
                    except Exception as e:
                        st.error(f"Error generating Nullity Matrix: {plain(e, limit=500)}")
                        
                    # --- Distribution Plot ---
                    st.markdown("##### Distribution of Row Missingness")
                    # Create a histogram of row missingness
                    # We use the FULL dataframe for context, or filtered? 
                    # User asked for "complement", usually helpful to see where the data lies.
                    # Let's show the filtered distribution but maybe with a reference?
                    # Simple histogram of the filtered data seems most appropriate for "what am I looking at".
                    
                    fig_dist = px.histogram(
                        row_missing_pct[mask],
                        x=row_missing_pct[mask],
                        nbins=20,
                        labels={'x': '% Missing per Row', 'y': 'Count of Rows'},
                        title=f"Distribution of Missingness (Filtered Rows: {min_miss}% - {max_miss}%)",
                        color_discrete_sequence=['#636EFA']
                    )
                    fig_dist.update_layout(bargap=0.1)
                    st.plotly_chart(fig_dist, width='stretch')
                # Compute correlation from the boolean matrix directly
                # This is much faster and more robust
                # Re-calculate nullity_df as it is needed here (was local to plot_nullity_matrix)
                nullity_df = df.isnull().astype(int)
                corr_matrix = nullity_df.corr()
                
                # Filter out columns with no missing values (variance is 0)
                # In the boolean matrix, if a col is all 0s (no missing) or all 1s (all missing), std is 0.
                # corr() returns NaN for these.
                
                # Options
                c1, c2, c3 = st.columns(3)
                with c1:
                    filter_complete = st.checkbox("Filter Complete Columns", key="dq_nullity_filter_complete", persist_state="page", value=True, help="Exclude columns with no missing values.")
                with c2:
                    enable_clustering = st.checkbox("Cluster Variables", key="dq_nullity_cluster", persist_state="page", value=True, help="Group variables with similar missingness patterns.")
                with c3:
                    show_dendrogram = st.checkbox("Show Dendrogram", key="dq_nullity_dendrogram", persist_state="page", value=False, disabled=not enable_clustering, help="Display the hierarchical clustering dendrogram.")

                # Filter logic
                if filter_complete:
                    # Drop columns that are all 0 (no missing values)
                    # We can check the original nullity_df sum
                    cols_with_missing = nullity_df.columns[nullity_df.sum() > 0]
                    if len(cols_with_missing) > 0:
                        corr_matrix = corr_matrix.loc[cols_with_missing, cols_with_missing]
                
                if not corr_matrix.empty and not corr_matrix.isna().all().all():
                    # 1. Clustering for Ordering
                    if enable_clustering and len(corr_matrix) > 2:
                        try:
                            # Hierarchical clustering, at the distance 1 - |r|
                            linkage = missingness_linkage(corr_matrix)
                            
                            # Show Dendrogram if requested
                            if show_dendrogram:
                                fig_dendro = ff.create_dendrogram(corr_matrix, linkagefun=lambda x: linkage, labels=corr_matrix.columns)
                                fig_dendro.update_layout(height=400, title="Hierarchical Clustering Dendrogram", margin=dict(b=100))
                                st.plotly_chart(fig_dendro, width='stretch')

                            # Get sorted indices
                            new_order_idx = sch.leaves_list(linkage)
                            new_order = corr_matrix.columns[new_order_idx]
                            # Reorder matrix
                            corr_matrix = corr_matrix.loc[new_order, new_order]
                        except Exception as e:
                            st.warning(f"Could not cluster variables: {plain(e, limit=500)}")

                    # 2. Triangular Mask
                    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                    masked_corr = corr_matrix.where(~mask, np.nan)
                    
                    # 3. Visualization
                    # Dynamic height based on number of variables
                    heatmap_height = max(400, len(corr_matrix) * 20)
                    
                    fig_corr = go.Figure(data=go.Heatmap(
                        z=masked_corr.values,
                        x=masked_corr.columns,
                        y=masked_corr.index,
                        colorscale='RdBu_r',
                        zmin=-1, zmax=1,
                        xgap=1, ygap=1,
                        hoverongaps=False,
                        hovertemplate='Variable X: %{x}<br>Variable Y: %{y}<br>Correlation: %{z:.2f}<extra></extra>'
                    ))
                    
                    fig_corr.update_layout(
                        title="Nullity Correlation Matrix" + (" (Clustered)" if enable_clustering else ""),
                        height=heatmap_height,
                        xaxis_showgrid=False,
                        yaxis_showgrid=False,
                        yaxis_autorange='reversed', # Match matrix convention
                        plot_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig_corr, width='stretch')
                else:
                    st.info("Not enough missing data variation to compute correlations.")


            # B. Statistical Diagnosis (MCAR)
            with diag_tabs[1]:
                st.markdown("#### Little's MCAR Test")
                st.markdown("""
                **Little's Missing Completely At Random (MCAR) Test** checks if the missingness pattern is random.
                
                - **H0 (Null Hypothesis):** Data is Missing Completely at Random (MCAR).
                - **H1 (Alternative Hypothesis):** Data is Not MCAR (likely MAR or MNAR).
                
                *Note: This test requires numerical data and assumes multivariate normality.*
                """)
                
                # Variable Selection
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                
                if not numeric_cols:
                    st.warning("No numerical variables found in the dataset. Little's MCAR test requires numerical data.")
                else:
                    with st.expander("Test Configuration", expanded=True):
                        mcar_vars = st.multiselect(
                            "Select Variables for MCAR Test",
                            key="dq_mcar_variables", persist_state="page", options=numeric_cols,
                            default=numeric_cols[:min(10, len(numeric_cols))], # Default to top 10 to avoid performance issues
                            help="Select numerical variables to include in the test. Including too many variables may reduce performance."
                        )
                    
                    if st.button("Run Little's MCAR Test"):
                        if not mcar_vars:
                            st.error("Please select at least one variable.")
                        else:
                            with st.spinner("Running Little's MCAR Test..."):
                                # Run Test
                                mcar_result = au.littles_mcar_test(df[mcar_vars])
                                
                                if "error" in mcar_result:
                                    st.error(mcar_result["error"])
                                else:
                                    # Display Results
                                    st.markdown("### Test Results")
                                    
                                    c1, c2, c3 = st.columns(3)
                                    with c1:
                                        st.metric("Chi-Square Statistic", f"{mcar_result['statistic']:.2f}")
                                    with c2:
                                        p_val = mcar_result['p_value']
                                        st.metric("P-Value", f"{p_val:.4f}", delta="Significant" if p_val < 0.05 else "Not Significant", delta_color="inverse")
                                    with c3:
                                        st.metric("Conclusion", mcar_result['result'])
                                    
                                    # Detailed Interpretation
                                    if mcar_result['p_value'] < 0.05:
                                        st.error("""
                                        **Evidence against MCAR** (p < 0.05)

                                        Observed means differ between missingness patterns more than expected under MCAR, so the
                                        mechanism is MAR or MNAR; Little's test cannot tell these two apart. Investigate which
                                        variables predict missingness with the **MAR Indicator** below.
""")
                                    else:
                                        st.success("""
                                        **No evidence against MCAR** (p >= 0.05)

                                        The test does not reject MCAR. This does not prove MCAR (the test has limited power for
                                        small samples or weak dependencies) and it cannot distinguish MAR from MNAR; check the
                                        dependency scan as well. Estimates use the EM mean and covariance (Little 1988).
""")
                st.markdown("#### Missing At Random (MAR) Indicator")
                st.markdown(MAR_LINE)

                # the options are the values the session keeps, each shown as the page names its mode (MAR_MODES).
                # Kept for the session, whatever the page: the page comes back in the mode it was left in, where a
                # run ended by opening another page is said to be stopped. Kept for the page only, it came back in
                # the analysis mode, and a scan's stop was not said until the scan's mode was chosen again
                mar_mode = st.radio(
                    "Analysis Mode", list(MAR_MODES), key="dq_mar_mode",
                    persist_state="session", horizontal=True, format_func=MAR_MODES.get,
                )

                if mar_mode == "Single Variable Analysis":
                    # the scan's engine, so the scan's words: what is tested, its rules, its choice of test
                    st.markdown(SINGLE_INTRO)
                    target_col = st.selectbox("Variable to analyse (the target)", options=missing_counts.index, persist_state="page", key="mar_target")

                    if target_col:
                        # Configuration
                        with st.expander("Analysis Configuration", expanded=True):
                            # Predictors: the first 20, as the scan offers (the first 5 held on the tutorial an
                            # identifier, a date and three variables of one value or a few: every target read "0 of 4")
                            all_cols = [c for c in df.columns if c != target_col]
                            predictors = st.multiselect("Select Predictor Variables", key="dq_mar_predictors", persist_state="page", options=all_cols, **_opens_with("dq_mar_predictors", all_cols[:20]))

                            # Test Preference, as the scan's: the values the session keeps, each shown as what it runs
                            c1, c2 = st.columns(2)
                            with c1:
                                test_pref = st.selectbox("Test Preference", list(SCAN_TESTS), format_func=SCAN_TESTS.get, key="dq_mar_test_preference", persist_state="page", help=SCAN_TESTS_HELP)
                            with c2:
                                correction = st.selectbox("Multiple Testing Correction", list(SCAN_CORRECTIONS), key="dq_mar_correction", persist_state="session", index=2, help=SCAN_CORRECTIONS_HELP)
                            st.caption(SCAN_TESTS_NOTE)

                        # the work of the sparse tables, said before the run when it is long (draws_line)
                        draws_line(draws_planned(df, [target_col], predictors, "missing_single_draws"), "analysis")
                        # the button and its run on one row, where a stop is said too; what the run gives stands under the row
                        run_col, beside = st.columns(RUN_ROW, vertical_alignment="center")
                        last_line = st.empty()  # of the last result (run_shown)
                        if not run_col.button("Run the analysis", wrap=True):
                            stopped_said("analysis", beside, asked_of([target_col], predictors, test_pref))
                        elif not predictors:
                            st.error("Please select at least one predictor.")
                        else:
                            run_tests(df, "analysis", [target_col], predictors, test_pref, beside)
                        run_shown(df, "analysis", [target_col], predictors, test_pref, correction, last_line)

                else: # Global Dependency Scan
                    st.markdown(f"""
                    **Scan of the whole dataset**

                    Each variable with missing values is tested against each selected variable, in two ways:
                    1.  **Values**: do the values of the second variable differ between the rows where the first is missing and those where it is recorded?
                    2.  **Missingness**: are the two variables missing in the same rows more often, or less often, than chance would give?

                    {SCAN_RULES}
                    """)

                    with st.expander("Scan Configuration", expanded=True):
                        # Targets: Variables with missing data. The helps spoke of explaining the missingness, where
                        # the panel tests an association
                        scan_targets = st.multiselect(
                            "Select Target Variables (Missing Data)",
                            key="dq_scan_targets", persist_state="page", options=missing_counts.index,
                            **_opens_with("dq_scan_targets", missing_counts.index.tolist()),
                            help="Variables with missing values, each tested against the variables below."
                        )

                        # Predictors: All variables
                        scan_predictors = st.multiselect(
                            "Select Predictor Variables",
                            key="dq_scan_predictors", persist_state="page", options=df.columns,
                            **_opens_with("dq_scan_predictors", df.columns.tolist()[:20]),  # the first 20, not to overwhelm
                            help="Variables whose values, and whose gaps, are compared with the gaps of each target."
                        )
                        
                        # Test Preference
                        c1, c2 = st.columns(2)
                        with c1:
                            # the values are those the session keeps; each is shown as what it runs, and the first
                            # is the rule of the group comparisons, said with its reason (SCAN_TESTS_HELP)
                            scan_test_pref = st.selectbox("Test Preference", list(SCAN_TESTS), format_func=SCAN_TESTS.get, persist_state="page", key="scan_test_pref", help=SCAN_TESTS_HELP)
                        with c2:
                            scan_correction = st.selectbox("Multiple Testing Correction", list(SCAN_CORRECTIONS), index=2, persist_state="session", key="scan_correction", help=SCAN_CORRECTIONS_HELP)
                        st.caption(SCAN_TESTS_NOTE)

                    # the work of the sparse tables, said before the run when it is long (draws_line)
                    draws_line(draws_planned(df, scan_targets, scan_predictors, "missing_scan_draws"), "scan")
                    # the button and its run on one row, where a stop is said too; what the run gives stands under the row
                    run_col, beside = st.columns(RUN_ROW, vertical_alignment="center")
                    last_line = st.empty()  # of the last result (run_shown)
                    if not run_col.button("Run the scan", wrap=True):
                        stopped_said("scan", beside, asked_of(scan_targets, scan_predictors, scan_test_pref))
                    elif not scan_targets or not scan_predictors:
                        st.error("Please select at least one target and one predictor.")
                    else:
                        run_tests(df, "scan", scan_targets, scan_predictors, scan_test_pref, beside)
                    run_shown(df, "scan", scan_targets, scan_predictors, scan_test_pref, scan_correction, last_line)

        else:
            st.success("No missing values detected in the dataset!")

    # --- Tab 2: Validity (Outliers) ---
    with tab2:
        st.subheader("Numerical Outlier Detection")
        st.markdown(f"Flag outliers by one of six methods. The method chosen here is the one the **{OUTLIER_FREE}** score counts.")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 0:
            # --- Method Selection UI ---
            col1, col2 = st.columns(2)
            with col1:
                detection_method = st.selectbox(
                    "Detection Method",
                    ["iqr", "zscore", "quantile", "Local Outlier Factor", "Isolation Forest", "DBSCAN"],
                    index=["iqr", "zscore", "quantile", "Local Outlier Factor", "Isolation Forest", "DBSCAN"].index(
                        st.session_state.get('validity_outlier_method', 'iqr')
                    ),
                    help="**IQR**: Uses interquartile range (default)\n"
                         "**Z-score**: Uses standard deviations from mean\n"
                         "**Quantile**: Uses percentile thresholds\n"
                         "**LOF/IsoForest/DBSCAN**: Multivariate machine learning methods",
                    persist_state="page", key="validity_detection_method"
                )
            
            # Store selected method in session state for dashboard recalculation
            st.session_state['validity_outlier_method'] = detection_method
            
            # --- Method-Specific Parameters ---
            with col2:
                # each control starts from the stored setting, as the scorecard above reads it (VALIDITY_PARAMS)
                if detection_method == "iqr":
                    key, start = _validity_control("iqr", "multiplier")
                    multiplier = st.slider("IQR Multiplier", 0.5, 3.0, start, 0.1, persist_state="page", key=key,
                                          help="Higher values = fewer outliers detected")
                    params = {"multiplier": multiplier}
                elif detection_method == "zscore":
                    key, start = _validity_control("zscore", "threshold")
                    threshold = st.slider("Z-score Threshold", 1.0, 5.0, start, 0.1, persist_state="page", key=key,
                                         help="Number of standard deviations from mean")
                    params = {"threshold": threshold}
                elif detection_method == "quantile":
                    c1, c2 = st.columns(2)
                    with c1:
                        key, start = _validity_control("quantile", "lower")
                        lower = st.number_input("Lower Percentile", 0.0, 0.5, start, 0.01, persist_state="page", key=key)
                    with c2:
                        key, start = _validity_control("quantile", "upper")
                        upper = st.number_input("Upper Percentile", 0.5, 1.0, start, 0.01, persist_state="page", key=key)
                    params = {"lower": lower, "upper": upper}
                else:
                    # ML methods - show info
                    st.info("Multivariate methods analyze patterns across all selected columns.")
                    params = {}
            
            # Store the parameters in session state for the scorecard recalculation
            st.session_state['validity_outlier_params'] = params
            
            # Show guidance about score synchronization
            st.caption("**Tip:** The health scorecard above will update automatically when you change detection settings.")
            
            # --- Column Selection (for ML methods) ---
            if detection_method in ["Local Outlier Factor", "Isolation Forest", "DBSCAN"]:
                selected_cols = st.multiselect(
                    "Select Columns for Analysis",
                    numeric_cols,
                    default=numeric_cols[:min(5, len(numeric_cols))],
                    persist_state="page", key="validity_ml_cols"
                )
            else:
                selected_cols = numeric_cols
            
            # --- Run Detection: biostats.outliers, the detector of the Validate page and of the health score ---
            outlier_summary = []
            outlier_mask_dict = {}

            if detection_method in UNIVARIATE_METHODS:
                detection = detect_outliers(df, selected_cols, detection_method, params)
                for col in detection.columns:
                    mask = detection.flags[col]
                    outliers = int(mask.sum())
                    outlier_mask_dict[col] = mask
                    if outliers > 0:
                        outlier_summary.append({
                            "Column": col,
                            "Outliers": outliers,
                            "Percentage": round(outliers / int(df[col].notna().sum()) * 100, 2)
                        })
            elif len(selected_cols) < 2:
                st.warning("Please select at least 2 columns for multivariate analysis.")
            else:
                detection = detect_outliers(df, selected_cols, detection_method, params)
                assessed = len(df) - detection.not_assessed
                if assessed > 10:
                    mask = detection.flags["overall"]
                    outliers = int(mask.sum())
                    outlier_mask_dict['overall'] = mask
                    outlier_summary.append({
                        "Column": "Overall (Multivariate)",
                        "Outliers": outliers,
                        "Percentage": round(outliers / assessed * 100, 2)
                    })
                    if detection.not_assessed:
                        st.caption(f"{detection.not_assessed:,} row(s) with a missing value were not assessed.")
                else:
                    st.warning("Not enough complete rows for a multivariate method (more than 10 are needed).")
            
            # --- Display Results ---
            if outlier_summary:
                outlier_df = pd.DataFrame(outlier_summary).sort_values("Outliers", ascending=False)
                
                # Display the scorecard value (same as Health Scorecard above)
                # This ensures alignment between Tab 2 and the scorecard
                # no default of 100: a score that is not there (an audit kept under another name through a reload
                # of the code) read "100.00%"
                scorecard_validity = metrics.get(OUTLIER_FREE)
                st.metric(
                    f"{OUTLIER_FREE} (the scorecard's score)",
                    "not computed" if scorecard_validity is None else f"{scorecard_validity:.2f}%",
                    help=(
                        f"Based on the {detection_method} method, on every numeric column: the value of the Health "
                        "Scorecard above."
                        + ("" if detection_method in UNIVARIATE_METHODS
                           else " The table below counts the outliers of the columns selected.")
                    ),
                )
                
                # Summary chart and table
                col1, col2 = st.columns([2, 1])
                with col1:
                    fig = px.bar(
                        outlier_df, 
                        x='Column', 
                        y='Outliers',
                        title=f"Outliers Count ({detection_method.upper()})",
                        color='Outliers',
                        color_continuous_scale='Oranges'
                    )
                    st.plotly_chart(fig, width="stretch")
                with col2:
                    st.dataframe(outlier_df, width="stretch")
                
                # --- Visualization Options ---
                st.divider()
                st.markdown("### Visual Inspection")
                
                viz_col1, viz_col2 = st.columns(2)
                with viz_col1:
                    viz_type = st.selectbox(
                        "Visualization Type",
                        ["Box Plot", "Violin Plot", "Scatter (with outliers)"],
                        persist_state="page", key="validity_viz_type"
                    )
                with viz_col2:
                    if detection_method in ["iqr", "zscore", "quantile"]:
                        # Multi-select for columns with outliers
                        available_cols = [s["Column"] for s in outlier_summary]
                        viz_columns = st.multiselect(
                            "Select Columns",
                            available_cols,
                            default=available_cols[:min(3, len(available_cols))],
                            persist_state="page", key="validity_viz_cols",
                            help="Select multiple columns to compare"
                        )
                    else:
                        # ML methods - automatically use the analysis columns
                        viz_columns = selected_cols
                        st.info(f"Displaying columns from analysis: {', '.join(selected_cols[:5])}{'...' if len(selected_cols) > 5 else ''}")
                
                # Generate visualization
                if viz_type == "Box Plot" and viz_columns:
                    valid_cols = [c for c in viz_columns if c in df.columns]
                    if valid_cols:
                        # Create faceted subplots - each column with its own y-axis range
                        from plotly.subplots import make_subplots
                        
                        n_cols = len(valid_cols)
                        fig = make_subplots(rows=1, cols=n_cols, subplot_titles=valid_cols)
                        
                        colors = px.colors.qualitative.Plotly
                        for i, col in enumerate(valid_cols):
                            fig.add_trace(
                                go.Box(
                                    y=df[col].dropna(), 
                                    name=col, 
                                    boxpoints='outliers',
                                    marker_color=colors[i % len(colors)]
                                ),
                                row=1, col=i+1
                            )
                        
                        fig.update_layout(
                            title=f"Box Plot Comparison ({n_cols} columns)",
                            showlegend=False,
                            height=450
                        )
                        st.plotly_chart(fig, width="stretch")
                    
                elif viz_type == "Violin Plot" and viz_columns:
                    valid_cols = [c for c in viz_columns if c in df.columns]
                    if valid_cols:
                        # Create faceted subplots - each column with its own y-axis range
                        from plotly.subplots import make_subplots
                        
                        n_cols = len(valid_cols)
                        fig = make_subplots(rows=1, cols=n_cols, subplot_titles=valid_cols)
                        
                        colors = px.colors.qualitative.Plotly
                        for i, col in enumerate(valid_cols):
                            fig.add_trace(
                                go.Violin(
                                    y=df[col].dropna(), 
                                    name=col, 
                                    box_visible=True,
                                    points='outliers',
                                    marker_color=colors[i % len(colors)]
                                ),
                                row=1, col=i+1
                            )
                        
                        fig.update_layout(
                            title=f"Violin Plot Comparison ({n_cols} columns)",
                            showlegend=False,
                            height=450
                        )
                        st.plotly_chart(fig, width="stretch")
                    
                elif viz_type == "Scatter (with outliers)" and viz_columns:
                    valid_cols = [c for c in viz_columns if c in df.columns]
                    if valid_cols:
                        from plotly.subplots import make_subplots
                        
                        n_cols = len(valid_cols)
                        fig = make_subplots(rows=1, cols=n_cols, subplot_titles=valid_cols)
                        
                        # Get outlier mask - either per-column (univariate) or overall (ML methods)
                        if 'overall' in outlier_mask_dict:
                            # ML methods: use same mask for all columns
                            overall_mask = outlier_mask_dict['overall']
                        else:
                            overall_mask = None
                        
                        for i, col in enumerate(valid_cols):
                            col_data = df[[col]].dropna().copy()
                            col_data['Index'] = range(len(col_data))
                            
                            # Get appropriate outlier mask
                            if overall_mask is not None:
                                # ML methods - use overall mask
                                outlier_mask = overall_mask.reindex(col_data.index, fill_value=False)
                            else:
                                # Univariate methods - use per-column mask
                                outlier_mask = outlier_mask_dict.get(col, pd.Series(False, index=col_data.index))
                                outlier_mask = outlier_mask.reindex(col_data.index, fill_value=False)
                            
                            # Non-outliers (blue)
                            non_outliers = col_data[~outlier_mask]
                            fig.add_trace(
                                go.Scatter(
                                    x=non_outliers['Index'], 
                                    y=non_outliers[col],
                                    mode='markers',
                                    marker=dict(color='blue', size=5),
                                    name='Normal',
                                    showlegend=(i == 0)
                                ),
                                row=1, col=i+1
                            )
                            
                            # Outliers (red)
                            outliers_data = col_data[outlier_mask]
                            fig.add_trace(
                                go.Scatter(
                                    x=outliers_data['Index'], 
                                    y=outliers_data[col],
                                    mode='markers',
                                    marker=dict(color='red', size=7),
                                    name='Outlier',
                                    showlegend=(i == 0)
                                ),
                                row=1, col=i+1
                            )
                        
                        method_label = "Multivariate" if overall_mask is not None else "Univariate"
                        fig.update_layout(
                            title=f"Scatter Plot ({n_cols} columns) - {method_label} Outliers in Red",
                            height=450
                        )
                        st.plotly_chart(fig, width="stretch")
            else:
                st.success("No statistical outliers detected with the selected method.")
        else:
            st.info("No numerical columns to analyze.")

    # --- Tab 3: Domain Validity ---
    with tab3:
        st.subheader("Rows That Break the Plausibility Rules")
        domain = getattr(auditor, "domain_checks", None)
        if "Domain Validity" in metrics and domain is not None:
            fails, made, flagged = domain
            imputed = int(getattr(auditor, "domain_imputed_rows", 0) or 0)
            st.metric("Domain Validity Score", f"{metrics['Domain Validity']}%")
            through = (
                f" {imputed:,} {'more ' if flagged else ''}row{'s' if imputed != 1 else ''} "
                f"break{'s' if imputed == 1 else ''} a rule only through an imputed value."
                if imputed
                else ""
            )
            if fails or flagged:
                said = (
                    f"{fails:,} of {made:,} checks fail; {flagged:,} row{'s' if flagged != 1 else ''} "
                    f"break{'s' if flagged == 1 else ''} at least one rule on {'its' if flagged == 1 else 'their'} "
                    "recorded values."
                )
            else:
                said = f"No check fails on the recorded values ({made:,} checks)."
            st.caption(f"{said}{through} A check is one rule on one row holding the values it reads.")
            # never the rounded score: one failing check in 20,000 rounds to 100; nor only the recorded values: an
            # imputed value that breaks a rule flags its row in the population
            if fails or flagged or imputed:
                if hasattr(auditor, 'clinical_anomalies_booleans') and auditor.clinical_anomalies_booleans is not None:
                    # --- Summary Report: the lines the score counts; in an "all" or "at least k" family, the
                    # family's, its rules' apart ---
                    details = auditor.details.get("Domain Validity")
                    lines = details[details["Count"].notna()].copy() if details is not None else pd.DataFrame()
                    combined = bool(getattr(auditor, "domain_combined", False))
                    named = str(getattr(auditor, "domain_family", "") or "")
                    family = lines["Where"] == named if not lines.empty and named else None
                    failing = lines[family] if combined and family is not None else lines
                    members = lines[~family] if combined and family is not None else pd.DataFrame()
                    if not failing.empty:  # the heading only where a line fails
                        st.markdown("### Failing Checks by Rule")
                        failing["Checked"] = [int(round(c / s)) for c, s in zip(failing["Count"], failing["Share"])]
                        failing["Share"] = failing["Share"] * 100
                        # the table the wider: a rule named by what makes it fire is long, and Checked stays in view
                        col1, col2 = st.columns([2, 3], vertical_alignment="center")
                        with col1:
                            # one colour, the dimension's: the bar's length is the count
                            fig = px.bar(
                                failing,
                                y="Where",
                                x="Count",
                                orientation="h",
                                text="Count",
                                labels={"Where": "", "Count": "Failing checks"},
                            )
                            # the count beside its bar, drawn past the plot's edge for the longest bar
                            fig.update_traces(
                                marker_color=dimension_color("Domain Validity"), textposition="outside", cliponaxis=False
                            )
                            fig.update_layout(  # the table's order, the most failing checks on top
                                yaxis={"categoryorder": "array", "categoryarray": list(failing["Where"])[::-1]},
                                margin={"t": 10, "r": 30},
                                showlegend=False,
                            )
                            st.plotly_chart(fig, width="stretch")
                        with col2:
                            st.dataframe(
                                failing[["Where", "Count", "Checked", "Share"]].rename(
                                    columns={"Where": "Rule", "Count": "Failing", "Share": "Failing share"}
                                ),
                                width="stretch",
                                hide_index=True,
                                column_config={  # whole numbers, never in the browser's locale (1.206)
                                    "Rule": st.column_config.TextColumn(width=300),
                                    "Failing": st.column_config.NumberColumn(format="%d", width=65),
                                    "Checked": st.column_config.NumberColumn(format="%d", width=70),
                                    "Failing share": st.column_config.NumberColumn(format="%.2f%%", width=100),
                                },
                            )
                            st.caption(
                                "Each rule's share is of the rows it checks: those holding the values it reads."
                            )
                    if not members.empty:  # in an "all" family, a rule's hits are no failing checks of their own
                        st.caption(f"The rules counted only in the line \u201c{named}\u201d:")
                        st.dataframe(
                            members[["Where", "Issue", "Count"]].rename(columns={"Where": "Rule", "Count": "Fires"}),
                            width="stretch",
                            hide_index=True,
                        )

                    st.divider()

                    st.markdown("### Rows with Implausible Values")
                    st.markdown("The table below shows the rows that break at least one plausibility rule. The cells each broken rule reads are highlighted (where applicable).")
                    
                    anomaly_rules = (auditor.config or {}).get("mask_families", {}).get("clinical_anomalies") or {}
                    reads = anomaly_columns(anomaly_rules)

                    def highlight_anomalies(row):
                        styles = [''] * len(row)
                        booleans = getattr(auditor, 'clinical_anomalies_booleans', None)
                        if booleans is not None and row.name in booleans.index:
                            fired = booleans.loc[row.name]
                            if isinstance(fired, pd.DataFrame):  # duplicate indices: the first match
                                fired = fired.iloc[0]
                            columns = set().union(*(reads.get(rule, ()) for rule in fired.index if fired[rule]))
                            for i, col_name in enumerate(row.index):
                                if col_name in columns:
                                    styles[i] = 'background-color: #ff4b4b; color: white'
                        return styles

                    # the rows, without the columns the app keeps for itself (the row id is the index), each saying
                    # whether it breaks a rule on its recorded values or only through an imputed value (whose remedy is
                    # the imputation model); numbers as recorded, never padded to six decimals nor turned into
                    # exponents (a patient number 1000101 read 1.0001e+06)
                    shown = auditor.clinical_anomalies_df.drop(
                        columns=[c for c in auditor.clinical_anomalies_df.columns if str(c).startswith("__")]
                    ).rename_axis(index="row id")
                    recorded = getattr(auditor, "domain_recorded", None)
                    if recorded is not None:
                        shown.insert(
                            1,
                            "Through",
                            [
                                "recorded values" if recorded.get(i, True) else "an imputed value"
                                for i in shown.index
                            ],
                        )
                    decimals = [c for c in shown.columns if pd.api.types.is_float_dtype(shown[c])]
                    st.dataframe(
                        shown.style.apply(highlight_anomalies, axis=1).format(
                            lambda v: f"{v:.15g}", subset=decimals, na_rep=""
                        ),
                        width="stretch",
                    )

                    # Download button
                    csv = shown.to_csv(index=True).encode('utf-8')
                    st.download_button(
                        label="Download the Rows with Implausible Values",
                        data=csv,
                        file_name='implausible_values.csv',
                        mime='text/csv',
                    )
                
                # Display Criteria List
                if auditor.config and "mask_families" in auditor.config:
                    clinical_config = auditor.config["mask_families"].get("clinical_anomalies", {})
                    if clinical_config:
                        st.divider()
                        st.markdown("### The Plausibility Rules")
                        st.markdown("The rules the rows were checked against:")
                        # the cards of Validate, in the words of the participant flow
                        criterion_cards(clinical_config)

                else:
                    st.info("Open the **Handle Implausible Values** tab to inspect the rows and the rules.")
            else:
                st.success("No check fails: no row breaks the declared plausibility rules, imputed values included.")
        elif getattr(auditor, "domain_na", None) in (None, NO_RULE):
            st.info("No plausibility rule is declared yet. Declare them on the **Handle Implausible Values** tab.")
        else:
            st.info(f"Domain Validity is not scored: {auditor.domain_na}.")
            details = auditor.details.get("Domain Validity")
            if details is not None and not details.empty:
                st.dataframe(details[["Where", "Issue"]], width="stretch", hide_index=True)

    # --- Tab 4: Conformity ---
    with tab4:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Uniqueness")
            duplicates = df.duplicated().sum()
            st.metric("Duplicate Rows", duplicates)
            if duplicates > 0:
                st.warning(f"Found {duplicates} duplicate rows.")
                with st.expander("Show Duplicates"):
                    st.dataframe(df[df.duplicated()].head(50), width="stretch")
            else:
                st.success("No duplicate rows found.")

        with c2:
            st.subheader("Type Consistency")
            object_cols = df.select_dtypes(include=['object', 'string']).columns
            potential_issues = []
            for col in object_cols:
                # Check if numeric
                try:
                    pd.to_numeric(df[col].dropna())
                    potential_issues.append(f"Column {as_code(col)} is type 'Object' but looks Numeric.")
                    continue
                except Exception:
                    pass  # not numeric: try a date next
                # Check if date
                try:
                    pd.to_datetime(df[col].dropna())
                    potential_issues.append(f"Column {as_code(col)} is type 'Object' but looks like a Date.")
                    continue
                except Exception:
                    pass  # not a date either: the column is genuinely text
            
            if potential_issues:
                for issue in potential_issues:
                    st.warning(issue)
            else:
                st.success("Data types appear consistent.")

        with c3:
            st.subheader("Uniformity")
            if "Uniformity" in metrics:
                st.metric("Uniformity Score", f"{metrics['Uniformity']}%")
                if metrics['Uniformity'] < 100:
                    kinds = getattr(auditor, "uniformity_kinds", None) or {}
                    where = []
                    if any(kinds.get(kind) for kind in (TO_CLEAN, CLEAN_AGAIN, COPY_KEEPS)):
                        where.append(f"clean the variables {CLEAN_WHERE} lists, each into a copy beside it")
                    if kinds.get(FORMULA):
                        where.append(f"correct free text and identifiers with a formula on {FORMULA_WHERE}")
                    st.warning("Inconsistent text formatting detected" + (": " + "; ".join(where) if where else "")
                               + ".")
                    _uniformity_links(auditor)

                    if hasattr(auditor, 'uniformity_details') and auditor.uniformity_details:
                        st.markdown("### Uniformity Issues")
                        uniformity_df = pd.DataFrame(auditor.uniformity_details)
                        st.dataframe(uniformity_df, width='stretch', hide_index=True)
                    else:
                        st.markdown("""
                        **Common Issues:**
                        - Trailing/Leading whitespace
                        - Inconsistent capitalization (e.g., 'Male' vs 'male')
                        """)
                else:
                    st.success("Text data is uniform.")
                _uniformity_cleaned(auditor)
