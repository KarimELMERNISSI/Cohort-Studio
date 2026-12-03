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
(``dates``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from biostats._types import RANDOM_STATE
from biostats.effect_sizes import cramers_v, rank_biserial
from biostats.inference import recommend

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
    "n_observed",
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
# The cells of the tables drawn at once, about 1.6 MB of counts: a batch counted in tables held 336 MB for one of 7,335
# levels. A draw holds the interpreter's lock, so a batch is also a pause of the server's other sessions: beside
# batches of 146 tables of 6,839 levels (2,000,000 cells), a Python loop kept 0.23 to 0.39 of its speed; beside
# batches of 14 (200,000), 0.82. The p-value does not depend on it: Patefield's algorithm draws the same tables in any
# batch
MONTE_CARLO_CELLS = 200_000
# the test, then how its p-value was drawn, with the seed, so that a downloaded table says how its tables were drawn:
# the seed alone draws other tables (0.2699 where the engine's 0.2649 stood), as each table's draws are seeded by the
# application's seed and the table's counts
MONTE_CARLO_TEST = f"Chi-square test, Monte Carlo p-value ({MONTE_CARLO_TABLES:,} tables, seed {RANDOM_STATE} with the table's counts)"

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
_CORRECTION_ALIASES = {
    "none": "none",
    "": "none",
    "bonferroni": "bonferroni",
    "holm": "holm",
    "fdr_bh": "fdr_bh",
    "benjamini-hochberg (fdr)": "fdr_bh",
    "benjamini-hochberg": "fdr_bh",
    "fdr": "fdr_bh",
    "bh": "fdr_bh",
}


@dataclass(frozen=True)
class NotTested:
    """A test of the family that was not run, and why: names and counts, never a value of the data."""

    target: str
    predictor: str
    dependency: str  # VALUES or GAPS
    reason: Reason
    recorded: int = 0  # the predictor's recorded values (few_recorded, single_value, identifier)
    distinct: int = 0  # their distinct values (identifier)
    # the rows compared where the target is missing, and where it is recorded (small_group, no_p_value)
    n_missing: int = 0
    n_observed: int = 0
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
    0.0011 drawn; the missingness of egfr_ml_min_1_73m2 by sex: 0.9991 and 0.6144).
    """
    return bool((expected < 1).any() or (expected < 5).mean() > 0.2)


def _monte_carlo_p(table: pd.DataFrame) -> float:
    """
    The chi-square's p-value from MONTE_CARLO_TABLES random tables with the table's margins, drawn by Patefield's
    algorithm (1981), the observed one counted (Phipson and Smyth 2010). The algorithm is named: left to choose, SciPy
    draws a table of many levels by Boyett's, whose tables depend on the batch (the batch test's 573 x 2 table gave
    0.666 in batches of 1,000 tables and 0.6593 in one; Patefield's gives 0.6728 in both). The rows are put in the
    order of their counts and the tables seeded by the application's seed and those counts: the same table gives the
    same p-value whatever the names of its levels
    (a level renamed to sort elsewhere moved one from 0.7269 to 0.7185), the order of the rows, the names of the
    columns or the other tests run. Never ``fisher_exact`` on a table larger than 2x2: SciPy draws its p-value at
    random, unseeded (two calls on one 4x2 table gave 0.8426 and 0.8548).
    """
    counts = table.to_numpy().astype(np.int64)
    counts = counts[np.lexsort(counts.T[::-1])]
    margins = counts.sum(axis=1), counts.sum(axis=0)
    expected = stats.contingency.expected_freq(counts).ravel()
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_STATE, *counts.ravel().tolist()]))

    def draw(size: tuple[int, ...]) -> np.ndarray:
        tables = stats.random_table.rvs(
            *margins, size=size[0], method="patefield", random_state=rng
        )
        return tables.reshape(size)

    def pearson(tables: np.ndarray, axis: int) -> np.ndarray:
        return np.sum((tables - expected) ** 2 / expected, axis=axis)

    result = stats.monte_carlo_test(
        counts.ravel(),
        draw,
        pearson,
        alternative="greater",
        n_resamples=MONTE_CARLO_TABLES,
        batch=max(1, min(MONTE_CARLO_TABLES, MONTE_CARLO_CELLS // counts.size)),
    )
    return float(result.pvalue)


def _table_test(values: pd.Series, groups: np.ndarray) -> tuple[str, float, str]:
    """
    A text, category or boolean predictor against the target's gaps: (test, p, effect). Pearson's chi-square without
    continuity correction; Fisher's exact test for a 2x2 table with an expected count below 5 (the rule for a 2x2 table
    across the application); a larger table that fails Cochran's rule, the chi-square's Monte Carlo p-value. No level
    is merged and no table is left out for being sparse.
    """
    table = pd.crosstab(values.astype(str).to_numpy(), groups)
    _, p, _, expected = stats.chi2_contingency(table, correction=False)
    if table.shape == (2, 2):
        if (expected < 5).any():
            _, p = stats.fisher_exact(table)
            test_name = "Fisher's exact test"
        else:
            test_name = "Chi-square test"
    elif _cochran_fails(expected):
        test_name, p = MONTE_CARLO_TEST, _monte_carlo_p(table)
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


def _predictor(series: pd.Series, numeric: bool) -> _Predictor:
    recorded = series.notna().to_numpy()
    values = series[recorded]
    if pd.api.types.is_datetime64_any_dtype(series):
        kind = "date"
    elif numeric:
        kind = "number"
    else:
        kind = "text"
    distinct = int((values.astype(str) if kind == "text" else values).nunique())
    return _Predictor(recorded, values, kind, distinct)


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
    """
    preference = _PREFERENCE_ALIASES.get(str(test_preference).strip().lower(), "auto")
    method = _CORRECTION_ALIASES.get(str(correction).strip().lower(), "fdr_bh")
    if targets is None:
        targets = [c for c in df.columns if bool(df[c].isnull().any())]
    if predictors is None:
        predictors = df.columns.tolist()
    read = dict(dates or {})
    for name, series in read.items():
        if not pd.api.types.is_datetime64_any_dtype(series) or not series.index.equals(df.index):
            raise ValueError(f"the dates given for {name!r} are not datetimes on the frame's index")

    missing = {c: df[c].isnull() for c in df.columns}
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    described: dict[str, _Predictor] = {}
    rows: list[dict] = []
    not_tested: list[NotTested] = []
    total = max(1, len(targets) * len(predictors))
    done = 0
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
            done += len(predictors)
            continue
        for pred in predictors:
            done += 1
            if progress_callback and done % 10 == 0:
                progress_callback(done / total)
            if pred == target:
                continue
            if pred not in described:
                described[pred] = _predictor(read.get(pred, df[pred]), pred in numeric)
            about = described[pred]
            n_recorded = len(about.values)
            groups = t_missing.to_numpy()[about.recorded]  # True where the target is missing
            n_missing, n_observed = int(groups.sum()), int((~groups).sum())
            # in this order: properties of the predictor alone first (the page can then say "with every target")
            if n_recorded < MIN_OBSERVED:
                not_tested.append(NotTested(target, pred, VALUES, "few_recorded", n_recorded))
            elif about.distinct == 1:
                not_tested.append(NotTested(target, pred, VALUES, "single_value", n_recorded))
            elif about.kind == "text" and about.distinct > IDENTIFIER_SHARE * n_recorded:
                not_tested.append(
                    NotTested(target, pred, VALUES, "identifier", n_recorded, about.distinct)
                )
            elif n_missing < MIN_GROUP or n_observed < MIN_GROUP:
                not_tested.append(
                    NotTested(
                        target,
                        pred,
                        VALUES,
                        "small_group",
                        n_recorded,
                        n_missing=n_missing,
                        n_observed=n_observed,
                    )
                )
            else:
                try:
                    if about.kind == "text":
                        test_name, p, effect_text = _table_test(about.values, groups)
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
                                n_recorded,
                                n_missing=n_missing,
                                n_observed=n_observed,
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
                                "n_observed": n_observed,
                                # what the row tests, not what it found: every test is listed, whatever its p-value
                                "Compared": f"{pred}: rows with {target} missing vs observed",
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
                            n_observed=len(df) - gaps,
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
                        "Direction": f"{both} rows missing both ({expected_both:.1f} expected if unrelated)",
                        # the two groups the test compares, as on a value row: the target's (they were the
                        # predictor's, so the order kept decided whose counts showed)
                        "n_missing": gaps,
                        "n_observed": len(df) - gaps,
                        "Compared": f"{pred} missing vs {target} missing",
                    }
                )
    if progress_callback:
        progress_callback(1.0)

    table_out = pd.DataFrame(
        rows, columns=[c for c in COLUMNS if c not in ("P-Value (Adj)", "Significant")]
    )
    if table_out.empty:
        table_out["P-Value (Adj)"] = pd.Series(dtype=float)
        table_out["Significant"] = pd.Series(dtype=bool)
        return ScanResult(table_out[COLUMNS], 0, len(not_tested), 0, method, alpha, not_tested)

    # every one a number: a test without one is not tested
    p_raw = table_out["P-Value"].to_numpy(dtype=float)
    if method == "none":
        p_adj, reject = p_raw.copy(), p_raw < alpha
    else:
        reject, p_adj, _, _ = multipletests(p_raw, alpha=alpha, method=method)
    table_out["P-Value (Adj)"] = p_adj
    table_out["Significant"] = reject.astype(bool)
    table_out = table_out[COLUMNS].sort_values(["P-Value (Adj)", "P-Value"]).reset_index(drop=True)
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
    "MONTE_CARLO_TABLES",
    "MONTE_CARLO_TEST",
    "NOT_TESTED_REASONS",
    "VALUES",
    "Correction",
    "NotTested",
    "Reason",
    "ScanResult",
    "TestPreference",
    "scan_missingness_dependencies",
]
