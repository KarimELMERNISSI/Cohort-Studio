"""
Missing-data diagnostics.

Audit finding S3: the global missingness dependency scan kept only tests with p < 0.05 and the
dashboard then "corrected" that already-filtered subset, so the multiplicity correction controlled
nothing and the reported family size was the number of hits. :func:`scan_missingness_dependencies`
returns **every** test it performed with raw and family-adjusted p-values, and names each test of the family it did
not run, with its reason (:class:`NotTested`).

What a predictor is compared by:

- a number, by the rule of the group comparisons (:func:`biostats.inference.recommend`);
- a date, as a time: its values in days, by the same rule, the direction said in days;
- a text, a category or a boolean, by a table: Pearson's chi-square, Fisher's exact test for a 2x2 table with an
  expected count below 5, and the chi-square's Monte Carlo p-value for a larger table that fails Cochran's rule. A text
  with more distinct values than half its recorded values (an identifier) is not tested.

``biostats`` reads no text: a column of dates written as text is compared as dates only when the caller reads it
(``dates``). :func:`drawn_tables` lists the tables a scan will draw before it runs, by the scan's own rules.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

import numpy as np
import pandas as pd
from scipy import stats

from biostats._types import RANDOM_STATE
from biostats.effect_sizes import cramers_v, rank_biserial
from biostats.inference import recommend
from biostats.multiplicity import adjust, normalize_method
from biostats.references import cite

Correction = Literal["none", "bonferroni", "holm", "fdr_bh"]
TestPreference = Literal["auto", "parametric", "nonparametric"]

COLUMNS = [
    "Target Variable",
    "Predictor Variable",
    "Dependency Type",
    "Test Used",
    "P-Value",
    "P-Value (Adj)",
    "Significant",
    "Effect",
    "Direction",
    "n_missing",
    "n_recorded",
    "Compared",
]

# The two kinds of test ("Dependency Type"): a predictor's values where the target is missing against where it is
# recorded, and the gaps of the two variables
VALUES, GAPS = "Value association", "Missingness co-occurrence"

MIN_OBSERVED = 10  # recorded values of a predictor below which its values are not tested
MIN_GROUP = 5  # rows in either group compared below which the values are not tested
# A text, category or boolean predictor with more distinct values than this share of its recorded values has no value
# test: its levels then hold fewer than two rows on average, so the table compares rows rather than levels (with one row
# per level, as an identifier has, its chi-square equals the number of rows whatever the target). Explore's
# high-cardinality rule, counted on the recorded values the test would use
IDENTIFIER_SHARE = 0.5
# A table larger than 2x2 that fails Cochran's rule has the chi-square's Monte Carlo p-value: tables drawn with the
# table's margins, the observed one counted with them, p = (1 + k) / (B + 1), so never below 1 / (B + 1)
MONTE_CARLO_TABLES = 9_999
# The drawing stops at the h-th random table whose statistic reaches the table's own, p = h / L with L the tables drawn
# (Besag and Clifford 1991's sequential p-value; with fewer than h of the B tables reaching it, (1 + k) / (B + 1) as
# above). h is the smallest whole number at or above 0.05 x (B + 1), in whole numbers so that it holds for any B: the
# drawing can stop only where p is above 0.05 (h / L with L <= B), so a p-value under 0.05 rests on every table, the
# value of a drawing without the rule to the bit, and no p-value changes side of 0.05, adjusted or not. Above 0.05 a
# p-value rests on h tables that reach the statistic (a relative standard error of about sqrt((1 - p) / h): 3.2 % at
# 0.5, a standard error of 0.017 at most, where every table gave 0.005 at most). The tables drawn follow the p-value,
# h over it: half of them at 0.1, a tenth at 0.5, and with no association a fifth on average (one such table, of 7,373
# levels among 20,000 rows, took 715 of 9,999)
MONTE_CARLO_REACHED = -(-(MONTE_CARLO_TABLES + 1) // 20)
# The sources of a sparse table's p-value, in full: Cochran's rule; the Monte Carlo test and the algorithm that draws its
# tables; the rule to stop and the p-value it gives; the observed table counted with the random ones
MONTE_CARLO_REFERENCES = cite(
    "cochran1954", "hope1968", "patefield1981", "besag1991", "fay2007", "phipson2010"
)
# The cells of the tables drawn at once, about 1.6 MB of counts: a batch counted in tables held 336 MB for one of 7,335
# levels. A draw holds the interpreter's lock, so a batch is also a pause of the server's other sessions: beside
# batches of 146 tables of 6,839 levels (2,000,000 cells), a Python loop kept 0.23 to 0.39 of its speed; beside
# batches of 14 (200,000), 0.82. The p-value does not depend on it: Patefield's algorithm draws the same tables in any
# batch
MONTE_CARLO_CELLS = 200_000
# the test, then how its p-value was drawn, with the seed, so that a downloaded table says how its tables were drawn:
# the seed alone draws other tables (0.2699 where the engine gave 0.2649, every table drawn), as each table's draws are
# seeded by the application's seed and the table's counts
MONTE_CARLO_TEST = (
    f"Chi-square test, Monte Carlo p-value ({MONTE_CARLO_TABLES:,} tables, or until {MONTE_CARLO_REACHED:,} reach the "
    f"statistic; seed {RANDOM_STATE} with the table's counts)"
)
# The scan's progress is given to the caller at most this often, between two tests and between two batches of a
# drawing: a drawing of thousands of levels runs for seconds between two tests, and the caller's callback is where a
# page can end the scan (Streamlit acts on a request to stop or to run again at the next message the script sends)
PROGRESS_SECONDS = 0.25
# The progress counts work, so that it follows the time: a pair of variables (its test of values, its test of gaps)
# takes a few milliseconds (2 to 5 on a laptop, among 1,206 and 20,000 rows), a drawing of all its tables 1 to 3 ms
# for each level of the predictor, whatever the rows (500 to 8,000 levels among 5,000 to 320,000 rows). A pair counts
# PAIR_WORK, and one more for each level of its table when the table is drawn. Counted in tests, a scan of 28 pairs,
# three of them drawing all their tables for 6,839 levels, stood at 0 to 3 % for 17 seconds, then at 25 %. A drawing
# that stops early goes through its levels in less time than they count for: which one will is not known before.
# A pair's time grows with the rows, a drawing's does not (8 ms a pair among 20,000 rows, 23 ms among 100,000: ten
# levels' time): a pair counts PAIR_WORK for each PAIR_ROWS rows, and PAIR_WORK at least. Counted alike at any
# size, a scan of 30 pairs and two drawings of 1,310 levels among 100,000 rows showed 49 % at a quarter of its time
PAIR_WORK = 2
PAIR_ROWS = 20_000

# Why a test of the family was not run (NotTested.reason). Ids the page writes its texts from: never renamed.
# target_all_missing: the target is missing in every row, no rows where it is recorded; target_complete: the target is
# recorded in every row, no gap to compare; few_recorded: fewer than MIN_OBSERVED values of the predictor recorded;
# single_value: one value wherever the predictor is recorded; identifier: a text with more distinct values than
# IDENTIFIER_SHARE of its recorded values; small_group: fewer than MIN_GROUP rows in a group compared; no_p_value: the
# test gave no p-value; error: the test failed (its kind, never its text)
Reason = Literal[
    "target_all_missing",
    "target_complete",
    "few_recorded",
    "single_value",
    "identifier",
    "small_group",
    "no_p_value",
    "error",
]
NOT_TESTED_REASONS: tuple[str, ...] = get_args(Reason)

_PREFERENCE_ALIASES = {
    "auto": "auto",
    "auto-detect": "auto",
    "parametric": "parametric",
    "force parametric": "parametric",
    "nonparametric": "nonparametric",
    "non-parametric": "nonparametric",
    "force non-parametric": "nonparametric",
}


@dataclass(frozen=True)
class NotTested:
    """A test of the family that was not run, and why: names and counts, never a value of the data."""

    target: str
    predictor: str
    dependency: str  # VALUES or GAPS
    reason: Reason
    n_values: int = 0  # the predictor's recorded values (few_recorded, single_value, identifier)
    distinct: int = 0  # their distinct values (identifier)
    # the rows compared where the target is missing, and where it is recorded (small_group, no_p_value)
    n_missing: int = 0
    n_recorded: int = 0
    error: str = ""  # the kind of the exception (error)

    def __post_init__(self) -> None:
        # the page writes its texts from these ids: an unknown one is refused here, where the type checker only warns
        if self.reason not in NOT_TESTED_REASONS:
            raise ValueError(
                f"unknown reason {self.reason!r}; the reasons: {', '.join(NOT_TESTED_REASONS)}"
            )


@dataclass
class ScanResult:
    table: pd.DataFrame
    n_tests: int
    n_skipped: int  # the tests of the family not run: len(not_tested)
    n_significant: int
    correction: str
    alpha: float
    # each test of the family not run, in the order met (the targets in the order given, then the predictors)
    not_tested: list[NotTested] = field(default_factory=list)

    @property
    def significant(self) -> pd.DataFrame:
        return self.table[self.table["Significant"]]


@dataclass(frozen=True)
class DrawnTable:
    """A table the scan gives a Monte Carlo p-value (:func:`drawn_tables`): names and a count, never a value."""

    target: str
    predictor: str
    levels: int  # the predictor's distinct recorded values: the table's rows, against the target's two groups


class _Progress:
    """
    The scan's progress, ``done`` of ``total`` in units of work (one for a level of a table that is drawn), given to
    the caller at most every PROGRESS_SECONDS: between two tests, and from the draws of a sparse table, whose part
    done counts as a part of its work. ``failed`` keeps what the caller's callback raised: its own failure, which the
    scan does not take for a failure of the test under way.
    """

    def __init__(self, callback: Callable[[float], None] | None, total: float) -> None:
        self.callback, self.total = callback, max(1.0, total)
        self.last = time.monotonic()
        self.failed: BaseException | None = None

    def at(self, done: float) -> None:
        if self.callback is None:
            return
        now = time.monotonic()
        if now - self.last >= PROGRESS_SECONDS:
            self.last = now
            try:
                self.callback(min(1.0, done / self.total))
            except BaseException as error:
                self.failed = error
                raise


def _cohens_d(x: pd.Series, y: pd.Series) -> float:
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float("nan")
    pooled = float(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return float((x.mean() - y.mean()) / np.sqrt(pooled)) if pooled > 0 else float("nan")


def _phi(table: pd.DataFrame) -> float:
    """|phi| of a 2x2 table, sqrt(chi2 / n): the uncorrected Cramer's V, reported under its own name."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / n)) if n > 0 else float("nan")


def _numeric_test(
    g_missing: pd.Series, g_observed: pd.Series, preference: str
) -> tuple[str, float]:
    """
    The test of a numeric variable between the rows where the target is missing and those where it is observed.

    "auto" follows the rule of the group comparisons (:func:`biostats.inference.recommend`): Welch's t-test, and the
    Mann-Whitney test only when a group has fewer than 15 values and one is strongly skewed. It once chose by a
    Shapiro-Wilk test in each group: a test chosen by a pre-test on the same data no longer has the error rate it
    states, and "Auto-Detect" then meant another rule here than on the analysis pages (two mildly skewed groups of
    500 values went to Mann-Whitney every time).
    """
    use_parametric = preference == "parametric"
    if preference == "auto":
        kind, _ = recommend(
            {
                "missing": g_missing.to_numpy(dtype=float),
                "observed": g_observed.to_numpy(dtype=float),
            }
        )
        use_parametric = kind == "welch"
    if use_parametric:
        stat, p = stats.ttest_ind(g_missing, g_observed, equal_var=False, nan_policy="omit")
        return "Welch's t-test", float(p)
    stat, p = stats.mannwhitneyu(g_missing, g_observed)
    return "Mann-Whitney U", float(p)


def _days(values: pd.Series) -> pd.Series:
    """Dates as days after the earliest, a time zone kept: a time, which the numeric rule compares."""
    return (values - values.min()) / pd.Timedelta(days=1)


def _by_days(difference: float) -> str:
    days = round(abs(difference))
    return "by less than a day" if days == 0 else "by 1 day" if days == 1 else f"by {days:,} days"


def _cochran_fails(expected: np.ndarray) -> bool:
    """
    Cochran's rule (1954) for a table larger than 2x2 fails: an expected count below 1, or more than a fifth of them
    below 5. Pearson's statistic then does not follow its chi-square distribution, and the approximation's p-value can
    be much too small or much too large (on the tutorial cohort, a date crossed by day: 6 x 10^-7 by the approximation,
    0.0011 drawn; the missingness of egfr_ml_min_1_73m2 by sex: 0.9991 and 0.5938).
    """
    return bool((expected < 1).any() or (expected < 5).mean() > 0.2)


def _drawn(shape: tuple[int, ...], expected: np.ndarray) -> bool:
    """Whether a table of this shape and these expected counts has the Monte Carlo p-value: for the scan and its plan."""
    return shape != (2, 2) and _cochran_fails(expected)


def _sequential_p(reached: int, drawn: int) -> float:
    """
    The p-value of a drawing that ended with ``reached`` of its ``drawn`` random tables at or beyond the table's
    statistic. Stopped at the MONTE_CARLO_REACHED-th of them: their share of the tables drawn (Besag and Clifford
    1991). At MONTE_CARLO_TABLES tables with fewer: the observed table counted with them (Phipson and Smyth 2010).
    Both are the valid p-value of this rule to stop (Fay, Kim and Hachey 2007): under the null hypothesis a p-value at
    or below a level is no more frequent than that level, at every level.
    """
    if reached >= MONTE_CARLO_REACHED:
        return MONTE_CARLO_REACHED / drawn
    return (reached + 1) / (MONTE_CARLO_TABLES + 1)


def _monte_carlo_p(table: pd.DataFrame, tick: Callable[[float], None] | None = None) -> float:
    """
    The chi-square's p-value from random tables with the table's margins, drawn by Patefield's algorithm (1981):
    MONTE_CARLO_TABLES of them, or until MONTE_CARLO_REACHED of them reach its statistic (:func:`_sequential_p`).
    ``tick`` is given, after each batch, the part of the drawing done: a drawing ends at the first of two counts to be
    full, the tables that reach the statistic (of MONTE_CARLO_REACHED) and the tables drawn (of MONTE_CARLO_TABLES),
    and its part done is the fuller of the two. By the tables drawn alone, a drawing that stops at its 800th table
    stood at 8% of its work, then at its end.

    The algorithm is named: left to choose, SciPy draws a table of many levels by Boyett's, whose tables depend on the
    batch (the batch test's 573 x 2 table, all 9,999 tables drawn, gave 0.666 in batches of 1,000 tables and 0.6593 in
    one; Patefield's gave 0.6728 in both). The rows are put in the order of their counts and the tables seeded by the
    application's seed and those counts: the same table gives the same p-value whatever the names of its levels (a
    level renamed to sort elsewhere moved one from 0.7269 to 0.7185), the order of the rows, the names of the columns
    or the other tests run. The tables that reach the statistic are counted one by one in the order drawn, so that the
    batch plays no part in where the drawing stops either.

    The tables, the statistic and the tolerance for ties are those of SciPy's ``monte_carlo_test``, which has no rule
    to stop: a drawing that runs to its end gives SciPy's p-value to the bit, and one that stops gives
    MONTE_CARLO_REACHED over the place of the MONTE_CARLO_REACHED-th table that reaches the statistic among SciPy's
    (the tests hold both). Never ``fisher_exact`` on a table larger than 2x2: SciPy draws its p-value at random,
    unseeded (two calls on one 4x2 table gave 0.8426 and 0.8548).
    """
    counts = table.to_numpy().astype(np.int64)
    counts = counts[np.lexsort(counts.T[::-1])]
    margins = counts.sum(axis=1), counts.sum(axis=0)
    expected = stats.contingency.expected_freq(counts).ravel()
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_STATE, *counts.ravel().tolist()]))

    def pearson(tables: np.ndarray, axis: int) -> np.ndarray:
        return np.sum((tables - expected) ** 2 / expected, axis=axis)

    observed = pearson(counts.ravel(), axis=-1)
    # SciPy's: a table reaches the statistic within 100 machine epsilons of it, so that a tie counts as one
    tolerance = np.abs(np.finfo(observed.dtype).eps * 100 * observed)
    # no more tables at once than a drawing needs to stop: a table of few levels was drawn 9,999 times in one batch
    # before any was counted, whatever its p-value
    batch = max(1, min(MONTE_CARLO_REACHED, MONTE_CARLO_CELLS // counts.size))
    reached = 0
    for start in range(0, MONTE_CARLO_TABLES, batch):
        size = min(batch, MONTE_CARLO_TABLES - start)
        tables = stats.random_table.rvs(
            *margins, size=size, method="patefield", random_state=rng
        ).reshape(size, counts.size)
        hits = np.flatnonzero(pearson(tables, axis=-1) >= observed - tolerance)
        if reached + len(hits) >= MONTE_CARLO_REACHED:
            # the place, among the tables drawn, of the MONTE_CARLO_REACHED-th that reaches the statistic
            place = start + int(hits[MONTE_CARLO_REACHED - reached - 1]) + 1
            return _sequential_p(MONTE_CARLO_REACHED, place)
        reached += len(hits)
        if tick is not None:
            tick(max(reached / MONTE_CARLO_REACHED, (start + size) / MONTE_CARLO_TABLES))
    return _sequential_p(reached, MONTE_CARLO_TABLES)


def _table_test(
    values: pd.Series, groups: np.ndarray, tick: Callable[[float], None] | None = None
) -> tuple[str, float, str]:
    """
    A text, category or boolean predictor against the target's gaps: (test, p, effect). Pearson's chi-square without
    continuity correction; Fisher's exact test for a 2x2 table with an expected count below 5 (the rule for a 2x2 table
    across the application); a larger table that fails Cochran's rule, the chi-square's Monte Carlo p-value (``tick``:
    the part of its drawing done). No level is merged and no table is left out for being sparse.
    """
    table = pd.crosstab(values.astype(str).to_numpy(), groups)
    _, p, _, expected = stats.chi2_contingency(table, correction=False)
    if table.shape == (2, 2):
        if (expected < 5).any():
            _, p = stats.fisher_exact(table)
            test_name = "Fisher's exact test"
        else:
            test_name = "Chi-square test"
    elif _drawn(table.shape, expected):
        test_name, p = MONTE_CARLO_TEST, _monte_carlo_p(table, tick)
    else:
        test_name = "Chi-square test"
    # the bias-corrected V, as every other Cramer's V the app shows; a sparse table's is imprecise, which the page says.
    # A categorical variable has no direction: the column read "distribution of {pred} differs when {target} is
    # missing" on every row (at p = 0.58)
    effect = cramers_v(table.to_numpy(dtype=float), n_boot=0).estimate
    return (
        test_name,
        float(p),
        f"Cramer's V (bias-corrected) = {effect:.2f}" if np.isfinite(effect) else "",
    )


def _measure_test(
    measured: pd.Series, groups: np.ndarray, *, dated: bool, pred: str, target: str, preference: str
) -> tuple[str, float, str, str]:
    """
    A number, or a date in days, between the rows where the target is missing and those where it is recorded:
    (test, p, effect, direction). The direction is a description, whatever the p-value, its word first so that a
    table that cuts the cell at its width keeps it (it read "higher {pred} when {target} is missing", a finding, on
    every row). Welch's t-test gives the sample means' order and Cohen's d; a date's difference in days too, as a d
    means little for a date. The Mann-Whitney test compares ranks, not means: its row gives the rank-biserial r and
    the side it points to (by the means and d, a row read "higher mean" where the ranks were lower, r = -0.71).
    """
    g_missing, g_observed = measured[groups].dropna(), measured[~groups].dropna()
    test_name, p = _numeric_test(g_missing, g_observed, preference)
    if test_name == "Mann-Whitney U":
        r = rank_biserial(g_missing, g_observed, interval=False).estimate
        higher, lower = (
            ("later dates", "earlier dates") if dated else ("higher values", "lower values")
        )
        direction = (
            f"{higher if r > 0 else lower} of {pred} more often in the rows where {target} is missing"
            if np.isfinite(r) and r != 0
            else ""
        )
        return test_name, p, f"rank-biserial r = {r:.2f}" if np.isfinite(r) else "", direction
    effect = _cohens_d(g_missing, g_observed)
    difference = float(g_missing.mean() - g_observed.mean())
    if dated:
        # the days before the rows: a column that cuts the cell at its width kept the target and lost the days
        direction = (
            f"{'later' if difference > 0 else 'earlier'} mean of {pred}, {_by_days(difference)}, in the rows where "
            f"{target} is missing"
        )
    else:
        direction = f"{'higher' if difference > 0 else 'lower'} mean of {pred} in the rows where {target} is missing"
    return test_name, p, f"d = {effect:.2f}" if np.isfinite(effect) else "", direction


@dataclass(frozen=True)
class _Predictor:
    """A predictor's recorded values and what they are, the same for every target."""

    recorded: np.ndarray  # the rows where it is recorded (by position)
    values: pd.Series  # its values there
    kind: str  # "number", "date" or "text"
    distinct: int


def _kind(series: pd.Series, numeric: bool) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    return "number" if numeric else "text"


def _predictor(series: pd.Series, numeric: bool) -> _Predictor:
    recorded = series.notna().to_numpy()
    values = series[recorded]
    kind = _kind(series, numeric)
    distinct = int((values.astype(str) if kind == "text" else values).nunique())
    return _Predictor(recorded, values, kind, distinct)


def _value_left_out(
    target: str, pred: str, about: _Predictor, groups: np.ndarray
) -> NotTested | None:
    """
    Why the test of a predictor's values is not run, or None when it is: the rules of the scan and of its plan
    (:func:`drawn_tables`), in this order, the predictor's own properties first (the page can then say "with every
    target"). ``groups``: True where the target is missing, among the rows where the predictor is recorded.
    """
    recorded = len(about.values)
    n_missing, n_recorded = int(groups.sum()), int((~groups).sum())
    if recorded < MIN_OBSERVED:
        return NotTested(target, pred, VALUES, "few_recorded", recorded)
    if about.distinct == 1:
        return NotTested(target, pred, VALUES, "single_value", recorded)
    if about.kind == "text" and about.distinct > IDENTIFIER_SHARE * recorded:
        return NotTested(target, pred, VALUES, "identifier", recorded, about.distinct)
    if n_missing < MIN_GROUP or n_recorded < MIN_GROUP:
        return NotTested(
            target,
            pred,
            VALUES,
            "small_group",
            recorded,
            n_missing=n_missing,
            n_recorded=n_recorded,
        )
    return None


def _scanned(
    df: pd.DataFrame,
    targets: list[str] | None,
    predictors: list[str] | None,
    dates: Mapping[str, pd.Series] | None,
) -> tuple[list[str], list[str], dict[str, pd.Series]]:
    """The targets (by default the columns with a gap), the predictors (every column) and the dates read, checked."""
    if targets is None:
        targets = [c for c in df.columns if bool(df[c].isnull().any())]
    if predictors is None:
        predictors = df.columns.tolist()
    read = dict(dates or {})
    for name, series in read.items():
        if not pd.api.types.is_datetime64_any_dtype(series) or not series.index.equals(df.index):
            raise ValueError(f"the dates given for {name!r} are not datetimes on the frame's index")
    return list(targets), list(predictors), read


def drawn_tables(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    predictors: list[str] | None = None,
    *,
    dates: Mapping[str, pd.Series] | None = None,
) -> list[DrawnTable]:
    """
    The tables :func:`scan_missingness_dependencies` with these arguments gives a Monte Carlo p-value (each drawing up
    to MONTE_CARLO_TABLES random tables), in the order it tests them, found by its rules before anything is drawn: a
    page can say the work before the run. Only value tests are drawn (the gaps of two variables are a 2x2 table). The
    counts are taken with NumPy, the levels coded once per predictor (ten tables of 20,000 levels among 100,000 rows:
    0.1 s, where the scan's ``pd.crosstab`` took 2.8 s): the same counts, in another order of the levels, which
    neither Cochran's rule nor ``_drawn`` reads.
    """
    targets, predictors, read = _scanned(df, targets, predictors, dates)
    return [
        DrawnTable(str(target), str(pred), levels)
        for (target, pred), levels in _drawn_levels(df, targets, predictors, read).items()
    ]


def _drawn_levels(
    df: pd.DataFrame, targets: list[str], predictors: list[str], read: Mapping[str, pd.Series]
) -> dict[tuple[str, str], int]:
    """
    The levels of each table the scan will draw, by (target, predictor), in the order it tests them. Cochran's rule
    reads the expected counts, which the table's margins give: each level's rows, counted once per predictor, by the
    rows where the target is recorded and where it is missing, over the rows. No table is split by the target's gaps:
    the same floating-point operations as SciPy's ``expected_freq`` on the same whole numbers, so the same answer,
    two to three times sooner (100,000 rows, 300 targets and ten texts: 2.1 s where the split took 5.8 s).
    """
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    described: dict[str, tuple[_Predictor, np.ndarray]] = {}
    found: dict[tuple[str, str], int] = {}
    for target in targets:
        t_missing = df[target].isnull().to_numpy()
        if int(t_missing.sum()) in (0, len(df)):
            continue
        for pred in predictors:
            series = read.get(pred, df[pred])
            if pred == target or _kind(series, pred in numeric) != "text":
                continue
            if pred not in described:
                about = _predictor(series, False)
                codes = pd.factorize(about.values.astype(str).to_numpy())[0]
                described[pred] = about, np.bincount(codes, minlength=about.distinct).astype(float)
            about, sizes = described[pred]
            groups = t_missing[about.recorded]
            if _value_left_out(target, pred, about, groups) is not None:
                continue
            n_missing = float(groups.sum())
            expected = (
                sizes[:, None] * np.array([[len(groups) - n_missing, n_missing]]) / len(groups)
            )
            if _drawn(expected.shape, expected):
                found[target, pred] = about.distinct
    return found


def _under(p: np.ndarray, alpha: float) -> np.ndarray:
    """
    Which p-values are under the level, as the page says it. statsmodels rejects at the level too, and a p-value can
    be the level itself: 0.0001, the least a drawn table gives, over 500 tests by Bonferroni. The arithmetic often
    gives it a hair under (0.049999999999999996 for 0.0025 over 20 tests by Benjamini-Hochberg, and for a Fisher's
    exact p of 1 in 20): within the rounding of a float, it is the level.
    """
    return p < alpha * (1 - 1e-12)


def _adjusted(rows: pd.DataFrame, method: str, alpha: float) -> pd.DataFrame:
    """
    The tests performed, their p-values adjusted over all of them by ``method`` and the smallest first. Every one has a
    p-value: a test without one is not tested, so that the family is the table's rows.
    """
    p_adj = adjust(rows["P-Value"].to_list(), method)
    adjusted = rows.assign(**{"P-Value (Adj)": p_adj, "Significant": _under(p_adj, alpha)})
    return adjusted[COLUMNS].sort_values(["P-Value (Adj)", "P-Value"]).reset_index(drop=True)


def with_correction(result: ScanResult, correction: str) -> ScanResult:
    """
    ``result`` as a scan with this ``correction`` gives it, no test run again: the same tests, their p-values adjusted
    by another method. A page that keeps a scan's result shows it so by the correction chosen after the scan.
    """
    method = normalize_method(correction)
    if method == result.correction:
        return result
    table = _adjusted(result.table, method, result.alpha)
    return replace(
        result, table=table, n_significant=int(table["Significant"].sum()), correction=method
    )


def scan_missingness_dependencies(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    predictors: list[str] | None = None,
    *,
    test_preference: str = "auto",
    correction: str = "fdr_bh",
    alpha: float = 0.05,
    progress_callback: Callable[[float], None] | None = None,
    dates: Mapping[str, pd.Series] | None = None,
    cooccurrence: bool = True,
) -> ScanResult:
    """Test whether missingness of each target is associated with the values / missingness of predictors.

    Every performed test is returned; ``P-Value (Adj)`` is corrected over the full family with the
    requested method (Bonferroni, Holm or Benjamini-Hochberg). Associations are not causal claims.

    ``dates``: predictors the caller read as dates (datetime64 on the frame's index), compared as times in place of
    the frame's values; their gaps stay the frame's, so that their co-occurrence tests keep the recorded gaps (a value
    that is not a date is missing for the value tests only). ``cooccurrence``: False runs the value tests alone.
    The thresholds are the module's MIN_OBSERVED and MIN_GROUP, so that words written from them hold (as parameters,
    a call with other values left them wrong).

    ``progress_callback`` is given the share of the work done, at most every PROGRESS_SECONDS, also from within the
    draws of a sparse table. The work is counted so that the share follows the time (PAIR_WORK, PAIR_ROWS): the tables
    to draw are found first, by :func:`drawn_tables`'s rules. Whatever the callback raises ends the scan there, with
    no result: how a page ends a scan (Streamlit raises its request to stop, or to run again, from the message a
    progress bar sends).
    """
    preference = _PREFERENCE_ALIASES.get(str(test_preference).strip().lower(), "auto")
    method = normalize_method(correction)
    targets, predictors, read = _scanned(df, targets, predictors, dates)

    missing = {c: df[c].isnull() for c in df.columns}
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    described: dict[str, _Predictor] = {}
    rows: list[dict] = []
    not_tested: list[NotTested] = []
    # the work: every pair, and the levels of the tables that will be drawn (found only when a caller follows it)
    levels = _drawn_levels(df, targets, predictors, read) if progress_callback is not None else {}
    pair_work = PAIR_WORK * max(1.0, len(df) / PAIR_ROWS)
    progress = _Progress(
        progress_callback, pair_work * len(targets) * len(predictors) + sum(levels.values())
    )
    done = 0.0
    # The gaps of two variables are one 2x2 table and one p-value, whichever is the target: a pair met in both orders
    # (both variables targets and predictors) was tested twice, listed twice and counted twice in the correction
    tested_together: set[frozenset[str]] = set()

    for target in targets:
        t_missing = missing[target]
        gaps = int(t_missing.sum())
        if gaps in (0, len(df)):
            reason = "target_complete" if gaps == 0 else "target_all_missing"
            not_tested.extend(
                NotTested(target, p, VALUES, reason) for p in predictors if p != target
            )
            done += pair_work * len(predictors)
            progress.at(done)
            continue
        for pred in predictors:
            # the work finished: the pair begun here counts once it is done, its table by its draws
            progress.at(done)
            before, to_draw = done, levels.get((target, pred), 0)
            done += pair_work + to_draw
            if pred == target:
                continue
            if pred not in described:
                described[pred] = _predictor(read.get(pred, df[pred]), pred in numeric)
            about = described[pred]
            groups = t_missing.to_numpy()[about.recorded]  # True where the target is missing
            n_missing, n_recorded = int(groups.sum()), int((~groups).sum())
            left_out = _value_left_out(target, pred, about, groups)
            if left_out is not None:
                not_tested.append(left_out)
            else:
                try:
                    if about.kind == "text":
                        # the part of a drawing done counts as that part of its table's levels
                        test_name, p, effect_text = _table_test(
                            about.values,
                            groups,
                            lambda part, before=before, to_draw=to_draw: progress.at(
                                before + to_draw * part
                            ),
                        )
                        direction = ""
                    else:
                        measured = (
                            _days(about.values)
                            if about.kind == "date"
                            else pd.to_numeric(about.values, errors="coerce")
                        )
                        test_name, p, effect_text, direction = _measure_test(
                            measured,
                            groups,
                            dated=about.kind == "date",
                            pred=pred,
                            target=target,
                            preference=preference,
                        )
                except Exception as error:
                    if error is progress.failed:
                        raise  # the caller's callback, called from the draws: not a failure of the test
                    not_tested.append(
                        NotTested(target, pred, VALUES, "error", error=type(error).__name__)
                    )
                else:
                    # a test without a p-value is not in the family: it counted as p = 1, so a correction counted
                    # one test more than were run
                    if not np.isfinite(p):
                        not_tested.append(
                            NotTested(
                                target,
                                pred,
                                VALUES,
                                "no_p_value",
                                len(about.values),
                                n_missing=n_missing,
                                n_recorded=n_recorded,
                            )
                        )
                    else:
                        rows.append(
                            {
                                "Target Variable": target,
                                "Predictor Variable": pred,
                                "Dependency Type": VALUES,
                                "Test Used": test_name,
                                "P-Value": p,
                                "Effect": effect_text,
                                "Direction": direction,
                                "n_missing": n_missing,
                                "n_recorded": n_recorded,
                                # what the row tests, not what it found: every test is listed, whatever its p-value
                                "Compared": f"{pred}: rows with {target} missing vs recorded",
                            }
                        )

            if not cooccurrence:
                continue
            p_missing = missing[pred]
            pair = frozenset((target, pred))
            if pair not in tested_together and 0 < int(p_missing.sum()) < len(df):
                tested_together.add(pair)
                try:
                    table = pd.crosstab(t_missing, p_missing)
                    _, p, _, expected = stats.chi2_contingency(table, correction=False)
                    if (expected < 5).any():
                        _, p = stats.fisher_exact(table)
                        test_name = "Fisher's exact test"
                    else:
                        test_name = "Chi-square test"
                    effect_text = f"phi = {_phi(table):.2f}"
                except Exception as error:
                    not_tested.append(
                        NotTested(target, pred, GAPS, "error", error=type(error).__name__)
                    )
                    continue
                if not np.isfinite(p):
                    not_tested.append(
                        NotTested(
                            target,
                            pred,
                            GAPS,
                            "no_p_value",
                            n_missing=gaps,
                            n_recorded=len(df) - gaps,
                        )
                    )
                    continue
                both = int((t_missing & p_missing).sum())
                # the rows the two would share if their gaps were unrelated: the test is two-sided and "Effect" gives
                # |phi|, so a row under 0.05 can be two variables missing apart (two assays never taken together read
                # "missing in the same rows", with phi = 1.00)
                expected_both = float(gaps) * float(p_missing.sum()) / len(df)
                rows.append(
                    {
                        "Target Variable": target,
                        "Predictor Variable": pred,
                        "Dependency Type": GAPS,
                        "Test Used": test_name,
                        "P-Value": float(p),
                        "Effect": effect_text,
                        "Direction": (
                            f"{both} row{'' if both == 1 else 's'} missing both ({expected_both:.1f} expected if "
                            "unrelated)"
                        ),
                        # the two groups the test compares, as on a value row: the target's (they were the
                        # predictor's, so the order kept decided whose counts showed)
                        "n_missing": gaps,
                        "n_recorded": len(df) - gaps,
                        # one table of the two gaps: "b missing vs a missing" read as two groups of rows
                        "Compared": f"whether {pred} is missing: rows with {target} missing vs recorded",
                    }
                )
    if progress_callback:
        progress_callback(1.0)

    performed = pd.DataFrame(
        rows, columns=[c for c in COLUMNS if c not in ("P-Value (Adj)", "Significant")]
    )
    table_out = _adjusted(performed, method, alpha)
    return ScanResult(
        table_out,
        int(len(table_out)),
        len(not_tested),
        int(table_out["Significant"].sum()),
        method,
        alpha,
        not_tested,
    )


__all__ = [
    "COLUMNS",
    "GAPS",
    "IDENTIFIER_SHARE",
    "MIN_GROUP",
    "MIN_OBSERVED",
    "MONTE_CARLO_CELLS",
    "MONTE_CARLO_REACHED",
    "MONTE_CARLO_REFERENCES",
    "MONTE_CARLO_TABLES",
    "MONTE_CARLO_TEST",
    "NOT_TESTED_REASONS",
    "PAIR_ROWS",
    "PAIR_WORK",
    "PROGRESS_SECONDS",
    "VALUES",
    "Correction",
    "DrawnTable",
    "NotTested",
    "Reason",
    "ScanResult",
    "TestPreference",
    "drawn_tables",
    "scan_missingness_dependencies",
    "with_correction",
]
