"""A statistic shown under one name is computed one way (M5): Cramer's V is bias-corrected everywhere, Describe's
Shapiro-Wilk p-value is the analyses' (D'Agostino's K2 beyond 5,000 values), and a 2x2 table has one main p-value,
on the summary row and in its panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostats.effect_sizes import cramers_v
from biostats.missing import scan_missingness_dependencies
from biostats.normality import shapiro_p
from utils.analysis_utils import analyze_variable
from utils.statistics_utils import normality_test


def _table(*rows: tuple[str, tuple[int, ...]]) -> pd.DataFrame:
    """One row per participant: ``("treated", (16, 24))`` is 16 with the first level of the outcome and 24 with the
    second, and so on for a third level."""
    levels = ("yes", "no", "unknown")
    arms, events = [], []
    for arm, counts in rows:
        for level, count in zip(levels, counts, strict=False):
            arms += [arm] * count
            events += [level] * count
    return pd.DataFrame({"arm": arms, "event": events})


def _row(df: pd.DataFrame, test: str = "Auto-Detect") -> dict:
    return analyze_variable(df, "arm", "event", [], ["event"], ["event"], manual_test=test)


def test_a_2x2_table_has_one_main_p_value_on_the_row_and_in_the_panel() -> None:
    """The row held the chi-square with Yates' correction (SciPy's default at one degree of freedom) and the 2x2 panel
    under it Pearson's: 0.074 and 0.044 for 16/24 against 25/15, both called chi-square. The run's adjusted p-values
    and the dossier read the row."""
    row = _row(_table(("treated", (16, 24)), ("control", (25, 15))))
    panel = row["epi_2x2"]
    assert row["Test Used"] == "Chi-Square" and panel["primary_test"] == "Pearson chi-square test"
    assert row["P-Value"] == pytest.approx(panel["primary_pvalue"]) == pytest.approx(0.0441, abs=5e-5)
    assert row["Statistic"] == pytest.approx(panel["chi2_statistic"]) == pytest.approx(4.0525, abs=5e-5)
    # the correction's p-value is still computed, and shown under its own name beside Fisher's
    assert panel["chi2_yates_pvalue"] == pytest.approx(0.0735, abs=5e-5)
    assert "without continuity correction" in row["Assumptions"]


def test_an_expected_count_below_five_gives_fishers_test_on_the_row_and_in_the_panel() -> None:
    """Fisher's exact test stays where it was: chosen when an expected count is below 5, and offered by hand."""
    sparse = _table(("treated", (2, 8)), ("control", (1, 9)))
    row = _row(sparse)
    panel = row["epi_2x2"]
    assert row["Test Used"] == "Fisher's Exact" and panel["primary_test"].startswith("Fisher's exact test")
    assert row["P-Value"] == pytest.approx(panel["primary_pvalue"]) == pytest.approx(panel["fisher_exact_pvalue"])
    assert "Fisher's exact test" in row["Assumptions"]
    # asked by hand on a table whose expected counts are all 5 or more
    by_hand = _row(_table(("treated", (16, 24)), ("control", (25, 15))), "Fisher's Exact")
    assert by_hand["Test Used"] == "Fisher's Exact"
    assert by_hand["P-Value"] == pytest.approx(by_hand["epi_2x2"]["fisher_exact_pvalue"])
    # the chi-square test asked by hand on the sparse table: Pearson's, and the row says what it rests on
    forced = _row(sparse, "Chi-Square")
    assert forced["Test Used"] == "Chi-Square"
    assert forced["P-Value"] == pytest.approx(forced["epi_2x2"]["chi2_pvalue"])
    assert "approximation may be poor" in forced["Assumptions"]


@pytest.mark.parametrize("family", ["Auto-Detect", "Welch's t-test", "Mann-Whitney U", "ANOVA", "Kruskal-Wallis"])
def test_a_family_forced_for_numeric_variables_does_not_choose_the_test_of_a_table(family: str) -> None:
    """A summary run with a forced family gives its numeric test to every variable. A table took any name that was
    not "Auto-Detect" for a choice by hand and ran the chi-square: 0.019 for 6/4 against 1/9, where the rule, the
    plan above the run and the panel under the row give Fisher's 0.057 (the row read 0.061 with Yates' correction)."""
    from ui.guidance.analysis import plan_group_comparison

    sparse = _table(("treated", (6, 4)), ("control", (1, 9)))
    row = _row(sparse, family)
    panel = row["epi_2x2"]
    assert row["Test Used"] == "Fisher's Exact" and panel["primary_test"].startswith("Fisher's exact test")
    assert row["P-Value"] == pytest.approx(panel["primary_pvalue"]) == pytest.approx(0.0573, abs=5e-5)
    assert "approximation may be poor" not in row["Assumptions"]  # the note of a chi-square chosen by hand
    full = _row(_table(("treated", (16, 24)), ("control", (25, 15))), family)
    assert full["Test Used"] == "Chi-Square"
    assert full["P-Value"] == pytest.approx(full["epi_2x2"]["primary_pvalue"]) == pytest.approx(0.0441, abs=5e-5)
    # the plan shown above the run names the row's test, whatever the strategy chosen for the numeric variables
    for strategy in ("Auto-Detect (Recommended)", "Force Parametric (T-test/ANOVA)", "Force Non-Parametric (Mann-Whitney/Kruskal)"):
        plan = plan_group_comparison(
            sparse, "arm", ["treated", "control"], ["event"], numeric_cols=[], categorical_cols=["event"], strategy=strategy
        )
        assert [item.test for item in plan.tests] == ["Fisher's exact test"]


def test_a_table_without_a_degree_of_freedom_is_not_computed_and_its_notes_are_sentences() -> None:
    """An outcome with a single value in the groups read "Chi-Square", p = 1, "All expected counts are 5 or more":
    the plan says "not computed". The notes of a table are sentences: joined by "; " they read "...correction.; An
    expected count...", and Fisher's test was named twice for a sparse larger table."""
    one_value = _row(_table(("treated", (12,)), ("control", (9,))))
    assert one_value["Test Used"] == "not computed" and np.isnan(one_value["P-Value"])
    assert one_value["Assumptions"] == "Not computed: the outcome takes a single value in these groups."
    sparse = _row(_table(("a", (2, 9, 14)), ("b", (1, 15, 8)), ("c", (2, 11, 13))), "Fisher's Exact")
    assert ".;" not in sparse["Assumptions"] and sparse["Assumptions"].count("Fisher") == 1
    assert "Merge sparse categories" in sparse["Assumptions"]


def test_a_larger_table_keeps_its_chi_square_and_one_name() -> None:
    """Yates' correction exists at one degree of freedom only: a larger table's numbers are those of before. Fisher's
    test asked for it gave the name "Chi-Square (Fisher N/A for >2x2)", which the Power tab did not know."""
    df = _table(("a", (12, 9, 14)), ("b", (10, 15, 8)), ("c", (9, 11, 13)))
    expected = stats.chi2_contingency(pd.crosstab(df["arm"], df["event"]), correction=False)
    for test in ("Auto-Detect", "Chi-Square", "Fisher's Exact"):
        row = _row(df, test)
        assert row["Test Used"] == "Chi-Square"
        assert row["Statistic"] == pytest.approx(expected[0]) and row["P-Value"] == pytest.approx(expected[1])
        assert "epi_2x2" not in row
    assert "offered for 2x2 tables only" in _row(df, "Fisher's Exact")["Assumptions"]
    sparse = _row(_table(("a", (2, 9, 14)), ("b", (1, 15, 8)), ("c", (2, 11, 13))))
    assert sparse["Test Used"] == "Chi-Square" and "Merge sparse categories" in sparse["Assumptions"]


def test_the_panel_names_its_three_tests() -> None:
    """One main test, and the two others under their names: the Yates-corrected chi-square is no longer the row's."""
    from app_pages.epidemiology import twobytwo_tests_line

    line = twobytwo_tests_line(_row(_table(("treated", (16, 24)), ("control", (25, 15))))["epi_2x2"])
    assert line.startswith("Test: Pearson chi-square test, p = 0.044.")
    assert "Fisher's exact test, p = 0.073" in line
    assert "chi-square with Yates' continuity correction, p = 0.074" in line
    sparse = twobytwo_tests_line(_row(_table(("treated", (2, 8)), ("control", (1, 9))))["epi_2x2"])
    assert sparse.startswith("Test: Fisher's exact test (two-sided), p = 1.000 (an expected count is below 5).")
    assert "Pearson chi-square, p " in sparse and "Yates' continuity correction, p " in sparse


def test_a_tables_p_value_keeps_two_figures_under_one_hundredth() -> None:
    """To three decimals Pearson's 0.0015 and the Yates-corrected 0.0019 of the tutorial's table both read
    "p = 0.002": the panel could not show which of them the summary row holds."""
    from app_pages.epidemiology import table_p_text

    assert table_p_text(0.0015) == "= 0.0015" and table_p_text(0.0019) == "= 0.0019"
    assert table_p_text(0.0441) == "= 0.044"  # from 0.01 on, the rule of every p-value
    assert table_p_text(0.0004) == "< 0.001"
    assert table_p_text(None) == "n/a" and table_p_text(float("nan")) == "n/a"


def test_the_missingness_scan_reports_the_bias_corrected_v() -> None:
    # the scan reported the uncorrected V (0.500 on [[3, 1], [1, 3]] against 0.354 corrected) under the same name
    rng = np.random.default_rng(1)
    n = 120
    df = pd.DataFrame({"arm": rng.choice(["a", "b", "c"], n), "ldl": rng.normal(3, 1, n)})
    df.loc[df["arm"] == "a", "ldl"] = np.where(rng.random((df["arm"] == "a").sum()) < 0.6, np.nan, 3.0)
    scan = scan_missingness_dependencies(df, targets=["ldl"], predictors=["arm"])
    row = scan.table[scan.table["Predictor Variable"] == "arm"].iloc[0]
    table = pd.crosstab(df["arm"].astype(str), df["ldl"].isna())
    expected = cramers_v(table.to_numpy(dtype=float), n_boot=0).estimate
    assert row["Effect"] == f"Cramer's V (bias-corrected) = {expected:.2f}"


def test_the_normality_columns_of_describe_say_what_they_hold() -> None:
    """The column "Kolmogorov-Smirnov p-value" holds Lilliefors' p-value (0.54 where a plain Kolmogorov-Smirnov test
    of the same sample gave 0.86), and three flags read "Not Normal" at p < 0.05 whatever the number of values, False
    for a constant column that has no p-value. The frame keeps the names its cache holds; the page renames it."""
    from app_pages.home import NORMALITY_HELP, shown_statistics
    from biostats.normality import lilliefors_p

    computed = pd.DataFrame(
        {
            "mean": [1.0, 2.0, 3.0],
            "Shapiro-Wilk p-value": [0.51, 0.0, np.nan],
            "D'Agostino's K² p-value": [0.71, 0.0, np.nan],
            "Kolmogorov-Smirnov p-value": [0.54, 0.001, np.nan],
            "Not Normal (Shapiro-Wilk)": [False, True, False],
            "Not Normal (D'Agostino K²)": [False, True, False],
            "Not Normal (KS)": [False, True, False],
        },
        index=["normal", "skewed", "constant"],
    )
    shown = shown_statistics(computed)
    flags = ["p < 0.05 (Shapiro-Wilk)", "p < 0.05 (D'Agostino K²)", "p < 0.05 (Lilliefors)"]
    assert list(shown.columns) == [
        "mean",
        "Shapiro-Wilk p-value (K² above 5,000 values)",
        "D'Agostino's K² p-value",
        "Lilliefors p-value",
        *flags,
    ]
    assert set(NORMALITY_HELP) <= set(shown.columns) and "Lilliefors' table" in NORMALITY_HELP["Lilliefors p-value"]
    assert shown["Lilliefors p-value"].tolist()[:2] == [0.54, 0.001]
    for flag in flags:
        assert shown[flag].tolist()[:2] == [False, True]
        assert pd.isna(shown.loc["constant", flag])  # no p-value: no flag, where it read False
    # the frame computed, which the cache holds under its own names, is left as it was
    assert "Kolmogorov-Smirnov p-value" in computed.columns
    assert computed["Not Normal (KS)"].tolist() == [False, True, False]
    # a frame without these columns (another version's cache) is shown as it is
    assert list(shown_statistics(computed[["mean"]]).columns) == ["mean"]
    # the number under the new name is Lilliefors', as the column always computed it
    sample = pd.Series(np.random.default_rng(4).normal(size=200))
    assert normality_test(sample, method="ks") == pytest.approx(round(lilliefors_p(sample), 4))
    plain = stats.kstest((sample - sample.mean()) / sample.std(ddof=1), "norm").pvalue
    assert plain > normality_test(sample, method="ks")  # read against the plain table, the p-value is too large


def test_describe_uses_the_analyses_normality_test() -> None:
    rng = np.random.default_rng(3)
    large = pd.Series(rng.normal(0, 1, 6000))
    assert normality_test(large, method="shapiro") == pytest.approx(round(shapiro_p(large), 4))
    small = pd.Series(rng.normal(0, 1, 50))
    assert normality_test(small, method="shapiro") == pytest.approx(round(shapiro_p(small), 4))
    assert np.isnan(normality_test(pd.Series([1.0, 1.0, 1.0, 1.0]), method="shapiro"))  # no variance
