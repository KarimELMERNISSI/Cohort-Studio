"""
Group comparisons with a Welch-first policy (audit S7): assumptions are reported as diagnostics,
never used to gate the test; every result carries an estimate with a CI before its p-value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

from biostats._types import CI, AssumptionCheck, EffectSize, TestResult
from biostats.effect_sizes import cohens_d, eta_squared, eta_squared_h, rank_biserial
from biostats.multiplicity import adjust
from biostats.normality import normality_check
from biostats.rank_intervals import disagreement, hodges_lehmann
from biostats.references import cite

ArrayLike = Sequence[float] | np.ndarray | pd.Series

KINDS = ("auto", "welch", "student", "mannwhitney", "welch_anova", "anova", "kruskal")
LEGACY_NAMES = {
    "Welch's t-test": "welch",
    "Student's t-test": "student",
    "Mann-Whitney U": "mannwhitney",
    "Welch ANOVA": "welch_anova",
    "ANOVA": "anova",
    "Kruskal-Wallis": "kruskal",
    "Auto-Detect": "auto",
}
DISPLAY_NAMES = {
    "welch": "Welch's t-test",
    "student": "Student's t-test",
    "mannwhitney": "Mann-Whitney U",
    "welch_anova": "Welch ANOVA",
    "anova": "One-way ANOVA",
    "kruskal": "Kruskal-Wallis",
}


def _clean(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(pd.to_numeric(pd.Series(list(x)), errors="coerce"), dtype=float)
    return arr[~np.isnan(arr)]


def groups_from_frame(
    df: pd.DataFrame, group_col: str, value_col: str, *, levels: Sequence | None = None
) -> dict[str, np.ndarray]:
    """Ordered mapping level -> values (missing values dropped), levels in order of first appearance unless given."""
    clean = df[[group_col, value_col]].dropna()
    order = list(levels) if levels is not None else list(pd.unique(clean[group_col]))
    return {str(level): _clean(clean.loc[clean[group_col] == level, value_col]) for level in order}


def _assumptions(groups: Mapping[str, np.ndarray], *, alpha: float) -> list[AssumptionCheck]:
    checks: list[AssumptionCheck] = []
    for label, values in groups.items():
        if len(values) >= 3:
            checks.append(normality_check(values, f"normality ({label})", alpha=alpha))
        else:
            checks.append(
                AssumptionCheck(
                    name=f"normality ({label})",
                    status="na",
                    detail=f"n = {len(values)}: not assessable",
                )
            )
    arrays = [v for v in groups.values() if len(v) >= 2]
    if len(arrays) >= 2:
        try:
            p = float(stats.levene(*arrays, center="median")[1])
            ratio = max(np.var(a, ddof=1) for a in arrays) / max(
                min(np.var(a, ddof=1) for a in arrays), 1e-12
            )
            status = "ok" if p >= alpha else ("caution" if ratio < 4 else "violated")
            checks.append(
                AssumptionCheck(
                    name="equal variances (Levene, median-centred)",
                    status=status,
                    detail=f"p = {p:.3g}; variance ratio {ratio:.2f}",
                    p_value=p,
                )
            )
        except Exception as exc:
            checks.append(AssumptionCheck(name="equal variances", status="na", detail=str(exc)))
    sizes = [len(v) for v in groups.values()]
    if min(sizes) < 15:
        checks.append(
            AssumptionCheck(
                name="sample size",
                status="caution",
                detail=f"smallest group n = {min(sizes)}: asymptotic approximations are rough; consider the rank-based route",
            )
        )
    else:
        checks.append(
            AssumptionCheck(
                name="sample size", status="ok", detail=f"smallest group n = {min(sizes)}"
            )
        )
    return checks


def recommend(
    groups: Mapping[str, np.ndarray], *, nonparametric: bool = False
) -> tuple[str, list[str]]:
    """Welch by default (Delacre 2017 / Welch 1951); rank tests when asked for or when groups are tiny and skewed."""
    k = len(groups)
    reasons: list[str] = []
    sizes = [len(v) for v in groups.values()]
    if nonparametric:
        reasons.append("rank-based route requested")
        return ("mannwhitney" if k == 2 else "kruskal"), reasons
    tiny = min(sizes) < 15
    skewed = any(len(v) >= 3 and abs(stats.skew(v)) > 1 for v in groups.values())
    if tiny and skewed:
        reasons.append("very small and strongly skewed groups: rank-based test recommended")
        return ("mannwhitney" if k == 2 else "kruskal"), reasons
    reasons.append(
        "Welch procedures do not assume equal variances and lose little power when they are equal (Delacre 2017)"
    )
    return ("welch" if k == 2 else "welch_anova"), reasons


def _rank_notes(
    x: np.ndarray,
    y: np.ndarray,
    p_value: float,
    interval: CI | None,
    r: EffectSize,
    checks: Sequence[AssumptionCheck],
    alpha: float,
) -> list[str]:
    """
    What a Mann-Whitney result says beside its numbers: infinite values left out of the shift, a test and an
    interval that part, an r without an interval, and spreads that differ between groups of unequal size (the
    interval then holds 87% for a nominal 95% when the smaller group is the more spread, at any size, and 98% the
    other way round; the rank-biserial interval holds 95%).
    """
    notes: list[str] = []
    infinite = int(np.sum(~np.isfinite(x)) + np.sum(~np.isfinite(y)))
    if infinite:
        one = infinite == 1
        notes.append(
            f"{infinite} infinite value{'' if one else 's'}: the test ranks {'it' if one else 'them'} as the "
            "largest or the smallest, and the Hodges-Lehmann shift and its interval are those of the other values."
        )
    parted = disagreement(p_value, interval, alpha)
    if parted:
        notes.append(parted)
    if r.ci is None and abs(r.estimate) == 1 and min(len(x), len(y)) >= 3:
        notes.append(
            "One group is wholly above the other (r is 1 or -1): no standard error, so no interval for r."
        )
    violated = any(c.name.startswith("equal variances") and c.status == "violated" for c in checks)
    if violated and not infinite and len(x) != len(y):
        small, large = (x, y) if len(x) < len(y) else (y, x)
        narrow = np.var(small, ddof=1) > np.var(large, ddof=1)
        notes.append(
            "The spreads differ and the groups are of unequal size: the Mann-Whitney p-value and the "
            "Hodges-Lehmann interval assume two distributions of the same shape. Here the "
            + (
                "smaller group is the more spread: the p-value is too small and the interval too narrow"
                if narrow
                else "larger group is the more spread: the p-value is too large and the interval too wide"
            )
            + ", the more so the more the sizes differ. The rank-biserial r and its interval do not assume it."
        )
    return notes


def compare_groups(
    groups: Mapping[str, ArrayLike],
    *,
    kind: str = "auto",
    reference: str | None = None,
    alpha: float = 0.05,
    nonparametric: bool = False,
    effect_sizes: bool = True,
) -> TestResult:
    """
    Compare 2 or more independent groups. ``groups`` maps level -> values; ``reference`` names the
    reference level for two-group estimates (default: the first level). ``kind`` is one of KINDS.
    ``effect_sizes=False`` skips the standardised effect sizes of the t-tests; pooled analyses over
    imputed datasets report the mean difference instead. Nothing here is drawn at random: the interval
    of the Hodges-Lehmann shift and that of the rank-biserial r are computed (biostats.rank_intervals,
    biostats.effect_sizes.rank_biserial).
    """
    kind = LEGACY_NAMES.get(kind, kind)
    if kind not in KINDS:
        raise ValueError(f"Unknown test kind {kind!r}; expected one of {KINDS}")
    data = {str(k): _clean(v) for k, v in groups.items()}
    data = {k: v for k, v in data.items() if len(v) > 0}
    labels = list(data)
    sizes = [len(v) for v in data.values()]
    if len(data) < 2 or min(sizes) < 2:
        return TestResult(
            name="not computed",
            p_value=None,
            groups=labels,
            n_per_group=sizes,
            warnings=["at least two groups with two or more observations are required"],
        )

    if kind == "auto":
        kind, reasons = recommend(data, nonparametric=nonparametric)
    else:
        reasons = [f"{DISPLAY_NAMES[kind]} selected manually"]
    if len(data) == 2 and kind in ("welch_anova", "anova", "kruskal"):
        kind = {"welch_anova": "welch", "anova": "student", "kruskal": "mannwhitney"}[kind]
    if len(data) > 2 and kind in ("welch", "student", "mannwhitney"):
        kind = {"welch": "welch_anova", "student": "anova", "mannwhitney": "kruskal"}[kind]

    checks = _assumptions(data, alpha=alpha)
    warnings = list(reasons)
    effects: list[EffectSize] = []
    references: list[str] = []

    if len(data) == 2:
        ref_label = reference if reference in data else labels[0]
        comp_label = next(label for label in labels if label != ref_label)
        x, y = data[comp_label], data[ref_label]
        if kind in ("welch", "student"):
            res = stats.ttest_ind(x, y, equal_var=(kind == "student"))
            ci_obj = res.confidence_interval(1 - alpha)
            df = float(res.df) if hasattr(res, "df") else float(len(x) + len(y) - 2)
            nx, ny, vx, vy = len(x), len(y), float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
            if kind == "welch":
                se = float(np.sqrt(vx / nx + vy / ny))
            else:
                pooled = ((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2)
                se = float(np.sqrt(pooled * (1 / nx + 1 / ny)))
            effects = (
                [
                    cohens_d(x, y, alpha=alpha, hedges=True),
                    rank_biserial(x, y, alpha=alpha),
                ]
                if effect_sizes
                else []
            )
            references = cite("welch1947", "delacre2017") if kind == "welch" else cite("hedges1981")
            return TestResult(
                name=DISPLAY_NAMES[kind],
                family="parametric",
                statistic=float(res.statistic),
                statistic_label="t",
                df=[df],
                p_value=float(res.pvalue),
                estimate=float(np.mean(x) - np.mean(y)),
                estimate_label=f"mean difference ({comp_label} - {ref_label})",
                estimate_ci=CI(
                    lower=float(ci_obj.low),
                    upper=float(ci_obj.high),
                    level=1 - alpha,
                    method="Welch t" if kind == "welch" else "Student t",
                ),
                se=se,
                effect_sizes=effects,
                assumptions=checks,
                warnings=warnings,
                references=references,
                groups=labels,
                n_per_group=sizes,
                reference_group=ref_label,
                comparison_group=comp_label,
                alpha=alpha,
            )
        res = stats.mannwhitneyu(x, y, alternative="two-sided")
        hl, hl_ci = hodges_lehmann(x, y, alpha=alpha)
        effects = [
            rank_biserial(x, y, alpha=alpha),
            cohens_d(x, y, alpha=alpha, hedges=True),
        ]
        warnings += _rank_notes(x, y, float(res.pvalue), hl_ci, effects[0], checks, alpha)
        return TestResult(
            name=DISPLAY_NAMES["mannwhitney"],
            family="nonparametric",
            statistic=float(res.statistic),
            statistic_label="U",
            p_value=float(res.pvalue),
            estimate=hl,
            estimate_label=f"Hodges-Lehmann shift ({comp_label} - {ref_label})",
            estimate_ci=hl_ci,
            effect_sizes=effects,
            assumptions=checks,
            warnings=warnings,
            references=cite("mann1947", "hodges1963", "lehmann1963", "bauer1972"),
            groups=labels,
            n_per_group=sizes,
            reference_group=ref_label,
            comparison_group=comp_label,
            alpha=alpha,
        )

    arrays = list(data.values())
    if kind == "welch_anova":
        res = anova_oneway(arrays, use_var="unequal", welch_correction=True)
        eta, omega = eta_squared(arrays, alpha=alpha)
        return TestResult(
            name=DISPLAY_NAMES[kind],
            family="parametric",
            statistic=float(res.statistic),
            statistic_label="F",
            df=[float(res.df_num), float(res.df_denom)],
            p_value=float(res.pvalue),
            effect_sizes=[eta, omega],
            assumptions=checks,
            warnings=warnings,
            references=cite("welch1951"),
            groups=labels,
            n_per_group=sizes,
            alpha=alpha,
        )
    if kind == "anova":
        res = stats.f_oneway(*arrays)
        eta, omega = eta_squared(arrays, alpha=alpha)
        k, n = len(arrays), sum(sizes)
        return TestResult(
            name=DISPLAY_NAMES[kind],
            family="parametric",
            statistic=float(res.statistic),
            statistic_label="F",
            df=[float(k - 1), float(n - k)],
            p_value=float(res.pvalue),
            effect_sizes=[eta, omega],
            assumptions=checks,
            warnings=warnings,
            references=cite("steiger2004"),
            groups=labels,
            n_per_group=sizes,
            alpha=alpha,
        )
    res = stats.kruskal(*arrays)
    k, n = len(arrays), sum(sizes)
    return TestResult(
        name=DISPLAY_NAMES["kruskal"],
        family="nonparametric",
        statistic=float(res.statistic),
        statistic_label="H",
        df=[float(k - 1)],
        p_value=float(res.pvalue),
        effect_sizes=[eta_squared_h(float(res.statistic), k, n)],
        assumptions=checks,
        warnings=warnings,
        references=cite("kruskal1952", "tomczak2014"),
        groups=labels,
        n_per_group=sizes,
        alpha=alpha,
    )


# A screen of many features: the tests of each family, by the number of groups, as its labels name them
SCREEN_TESTS = {
    "rank": ("Mann-Whitney", "Kruskal-Wallis"),
    "welch": ("Welch t", "Welch ANOVA"),
}
SCREEN_COLUMNS = ["feature", "test", "p_raw", "p_adj", "note"]


def screen_features(
    df: pd.DataFrame,
    features: Sequence[str],
    group_col: str,
    *,
    test: str = "rank",
    correction: str | None = "fdr_bh",
) -> pd.DataFrame:
    """
    One test per feature between the groups of ``group_col``, the p-values adjusted over the features tested: a
    screen of many features (the rows of a heat map), not the analysis of one of them.

    ``test`` is "rank" (Mann-Whitney for two groups, Kruskal-Wallis for more) or "welch" (Welch's t-test, Welch's
    ANOVA); ``correction`` is a method of :mod:`biostats.multiplicity` ("fdr_bh", "holm", "none"...). One row per
    feature, in the order given: its test's name, ``p_raw``, ``p_adj`` and a ``note`` that says why a feature was not
    tested ("one group", "a group of one value", "no variation", "a group with no variation"): it then has no
    p-value and is not part of the family. Each feature is tested on the rows where it and the group are recorded.
    With 200 features and no true difference, about ten raw p-values fall under 0.05.
    """
    if test not in SCREEN_TESTS:
        raise ValueError(f"Unknown screen test {test!r}. Use one of {tuple(SCREEN_TESTS)}.")
    rows: list[dict[str, object]] = []
    for feature in features:
        clean = df[[feature, group_col]].dropna()
        values = pd.to_numeric(clean[feature], errors="coerce")
        arrays = [
            group[~np.isnan(group)]
            for group in (
                values[clean[group_col] == level].to_numpy(dtype=float)
                for level in pd.unique(clean[group_col])
            )
        ]
        arrays = [group for group in arrays if len(group) > 0]
        name, p, note = "", float("nan"), ""
        if len(arrays) < 2:
            note = "one group"
        elif test == "welch" and min(len(group) for group in arrays) < 2:
            note = "a group of one value"
        else:
            name = SCREEN_TESTS[test][0 if len(arrays) == 2 else 1]
            try:
                if test == "rank":
                    res = (
                        stats.mannwhitneyu(*arrays, alternative="two-sided")
                        if len(arrays) == 2
                        else stats.kruskal(*arrays)
                    )
                elif len(arrays) == 2:
                    res = stats.ttest_ind(*arrays, equal_var=False)
                else:
                    res = anova_oneway(arrays, use_var="unequal", welch_correction=True)
                p = float(res.pvalue)
            except ValueError, ZeroDivisionError, FloatingPointError:
                p = float("nan")
            # no p-value: every value identical, or (Welch's tests) one group whose values are all equal, such as a
            # marker at its detection limit in every control. The second varies, and a rank test takes it: said apart
            if np.isnan(p):
                varies = float(np.ptp(np.concatenate(arrays))) > 0
                name, note = "", "a group with no variation" if varies else "no variation"
        rows.append(
            {"feature": feature, "test": name, "p_raw": p, "p_adj": float("nan"), "note": note}
        )
    table = pd.DataFrame(rows, columns=SCREEN_COLUMNS)
    if not table.empty:
        table["p_adj"] = adjust(table["p_raw"].tolist(), correction or "none")
    return table


__all__ = [
    "DISPLAY_NAMES",
    "KINDS",
    "LEGACY_NAMES",
    "SCREEN_COLUMNS",
    "SCREEN_TESTS",
    "compare_groups",
    "groups_from_frame",
    "recommend",
    "screen_features",
]
