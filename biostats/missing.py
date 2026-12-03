"""
Missing-data diagnostics.

Audit finding S3: the global missingness dependency scan kept only tests with p < 0.05 and the
dashboard then "corrected" that already-filtered subset, so the multiplicity correction controlled
nothing and the reported family size was the number of hits. :func:`scan_missingness_dependencies`
returns **every** test it performed with raw and family-adjusted p-values.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from biostats.effect_sizes import cramers_v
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


@dataclass
class ScanResult:
    table: pd.DataFrame
    n_tests: int
    n_skipped: int
    n_significant: int
    correction: str
    alpha: float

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


def scan_missingness_dependencies(
    df: pd.DataFrame,
    targets: list[str] | None = None,
    predictors: list[str] | None = None,
    *,
    test_preference: str = "auto",
    correction: str = "fdr_bh",
    alpha: float = 0.05,
    min_group: int = 5,
    min_observed: int = 10,
    progress_callback: Callable[[float], None] | None = None,
) -> ScanResult:
    """Test whether missingness of each target is associated with the values / missingness of predictors.

    Every performed test is returned; ``P-Value (Adj)`` is corrected over the full family with the
    requested method (Bonferroni, Holm or Benjamini-Hochberg). Associations are not causal claims.
    """
    preference = _PREFERENCE_ALIASES.get(str(test_preference).strip().lower(), "auto")
    method = _CORRECTION_ALIASES.get(str(correction).strip().lower(), "fdr_bh")
    if targets is None:
        targets = [c for c in df.columns if bool(df[c].isnull().any())]
    if predictors is None:
        predictors = df.columns.tolist()

    missing = {c: df[c].isnull() for c in df.columns}
    numeric = set(df.select_dtypes(include=[np.number]).columns)
    rows: list[dict] = []
    skipped = 0
    total = max(1, len(targets) * len(predictors))
    done = 0
    # The gaps of two variables are one 2x2 table and one p-value, whichever is the target: a pair met in both orders
    # (both variables targets and predictors) was tested twice, listed twice and counted twice in the correction
    tested_together: set[frozenset[str]] = set()

    for target in targets:
        t_missing = missing[target]
        if int(t_missing.sum()) in (0, len(df)):
            done += len(predictors)
            skipped += len(predictors)
            continue
        for pred in predictors:
            done += 1
            if progress_callback and done % 10 == 0:
                progress_callback(done / total)
            if pred == target:
                continue
            observed = ~missing[pred]
            if int(observed.sum()) >= min_observed:
                values = df.loc[observed, pred]
                groups = t_missing.loc[observed]
                n_missing, n_observed = int(groups.sum()), int((~groups).sum())
                if n_missing >= min_group and n_observed >= min_group:
                    try:
                        if pred in numeric:
                            g_missing = pd.to_numeric(values[groups], errors="coerce").dropna()
                            g_observed = pd.to_numeric(values[~groups], errors="coerce").dropna()
                            test_name, p = _numeric_test(g_missing, g_observed, preference)
                            effect = _cohens_d(g_missing, g_observed)
                            # which of the two sample means is the higher, whatever the p-value: a description,
                            # where "higher {pred} when {target} is missing" read as a finding on every row. The
                            # word stands first: a table that cuts the cell at its width keeps it
                            direction = (
                                f"{'higher' if g_missing.mean() > g_observed.mean() else 'lower'} mean of {pred} "
                                f"in the rows where {target} is missing"
                            )
                            effect_text = f"d = {effect:.2f}" if np.isfinite(effect) else ""
                        else:
                            table = pd.crosstab(values.astype(str), groups)
                            if table.shape[0] < 2 or table.shape[1] < 2:
                                raise ValueError("degenerate table")
                            _, p, _, expected = stats.chi2_contingency(table, correction=False)
                            if (expected < 5).any() and table.shape == (2, 2):
                                _, p = stats.fisher_exact(table)
                                test_name = "Fisher's exact test"
                            else:
                                test_name = "Chi-square test"
                            # the bias-corrected V, as every other Cramer's V the app shows
                            effect = cramers_v(table.to_numpy(dtype=float), n_boot=0).estimate
                            # a categorical variable has no direction, and "Effect" gives its V: the column read
                            # "distribution of {pred} differs when {target} is missing" on every row (at p = 0.58)
                            direction = ""
                            effect_text = (
                                f"Cramer's V (bias-corrected) = {effect:.2f}"
                                if np.isfinite(effect)
                                else ""
                            )
                        rows.append(
                            {
                                "Target Variable": target,
                                "Predictor Variable": pred,
                                "Dependency Type": "Value association",
                                "Test Used": test_name,
                                "P-Value": float(p),
                                "Effect": effect_text,
                                "Direction": direction,
                                "n_missing": n_missing,
                                "n_observed": n_observed,
                                # what the row tests, not what it found: every test is listed, whatever its p-value
                                "Compared": f"{pred}: rows with {target} missing vs observed",
                            }
                        )
                    except Exception:
                        skipped += 1
                else:
                    skipped += 1
            else:
                skipped += 1

            p_missing = missing[pred]
            pair = frozenset((target, pred))
            if pair not in tested_together and 0 < int(p_missing.sum()) < len(df):
                tested_together.add(pair)
                try:
                    table = pd.crosstab(t_missing, p_missing)
                    if table.shape == (2, 2):
                        _, p, _, expected = stats.chi2_contingency(table, correction=False)
                        if (expected < 5).any():
                            _, p = stats.fisher_exact(table)
                            test_name = "Fisher's exact test"
                        else:
                            test_name = "Chi-square test"
                        both = int((t_missing & p_missing).sum())
                        # the rows the two would share if their gaps were unrelated: the test is two-sided and
                        # "Effect" gives |phi|, so a row under 0.05 can be two variables missing apart (two assays
                        # never taken together read "missing in the same rows", with phi = 1.00)
                        expected_both = float(t_missing.sum()) * float(p_missing.sum()) / len(df)
                        rows.append(
                            {
                                "Target Variable": target,
                                "Predictor Variable": pred,
                                "Dependency Type": "Missingness co-occurrence",
                                "Test Used": test_name,
                                "P-Value": float(p),
                                "Effect": f"phi = {_phi(table):.2f}",
                                "Direction": f"{both} rows missing both ({expected_both:.1f} expected if unrelated)",
                                "n_missing": int(p_missing.sum()),
                                "n_observed": int((~p_missing).sum()),
                                "Compared": f"{pred} missing vs {target} missing",
                            }
                        )
                except Exception:
                    skipped += 1
    if progress_callback:
        progress_callback(1.0)

    table_out = pd.DataFrame(
        rows, columns=[c for c in COLUMNS if c not in ("P-Value (Adj)", "Significant")]
    )
    if table_out.empty:
        table_out["P-Value (Adj)"] = pd.Series(dtype=float)
        table_out["Significant"] = pd.Series(dtype=bool)
        return ScanResult(table_out[COLUMNS], 0, skipped, 0, method, alpha)

    p_raw = table_out["P-Value"].fillna(1.0).to_numpy()
    if method == "none":
        p_adj, reject = p_raw.copy(), p_raw < alpha
    else:
        reject, p_adj, _, _ = multipletests(p_raw, alpha=alpha, method=method)
    table_out["P-Value (Adj)"] = p_adj
    table_out["Significant"] = reject.astype(bool)
    table_out = table_out[COLUMNS].sort_values(["P-Value (Adj)", "P-Value"]).reset_index(drop=True)
    return ScanResult(
        table_out, int(len(table_out)), skipped, int(table_out["Significant"].sum()), method, alpha
    )


__all__ = ["COLUMNS", "Correction", "ScanResult", "TestPreference", "scan_missingness_dependencies"]
