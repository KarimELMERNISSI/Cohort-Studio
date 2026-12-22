"""Power semantics (audit S2), reference Z-scores (S5) and the full-family missingness scan (S3)."""

import numpy as np
import pandas as pd
import pytest

from biostats.missing import scan_missingness_dependencies
from biostats.power import (
    ARE_NORMAL,
    anova_power,
    anova_sample_size,
    chi2_degrees_of_freedom,
    chi2_independence_power,
    chi2_independence_sample_size,
    kruskal_power,
    kruskal_sample_size,
)
from biostats.zscores import reference_zscores


class TestPower:
    def test_anova_total_versus_per_group(self) -> None:
        res = anova_sample_size(0.25, 3, alpha=0.05, power=0.8)
        assert res.n_total == pytest.approx(157.19, abs=0.1)  # statsmodels nobs is the TOTAL
        assert res.n_per_group == 53
        assert "TOTAL" in res.method

    def test_anova_power_per_group(self) -> None:
        res = anova_power(0.25, 30, 3, alpha=0.05)
        assert res.n_total == 90
        assert res.power == pytest.approx(
            0.5396, abs=2e-3
        )  # the page reported 0.195 before the fix

    def test_kruskal_are_scaling(self) -> None:
        res = kruskal_sample_size(0.25, 3, alpha=0.05, power=0.8, are=ARE_NORMAL)
        assert res.n_total == pytest.approx(157.19 / 0.955, abs=0.2)
        assert res.n_per_group == 55
        assert kruskal_power(0.25, 30, 3).power < anova_power(0.25, 30, 3).power

    def test_chi2_df_semantics(self) -> None:
        assert chi2_degrees_of_freedom(2, 2) == 1 and chi2_degrees_of_freedom(3, 2) == 2
        res = chi2_independence_sample_size(0.3, df=1, alpha=0.05, power=0.8)
        assert res.n_total == pytest.approx(87.2, abs=0.2)  # Cohen (1988) table: 88
        assert chi2_independence_power(0.3, 88, df=1).power == pytest.approx(0.8035, abs=2e-3)
        assert chi2_independence_power(0.3, 108, df=2).power == pytest.approx(0.8037, abs=2e-3)


class TestZScores:
    def test_control_group_coded_zero(self) -> None:
        df = pd.DataFrame({"grp": [0, 0, 0, 1, 1, 1], "x": [10, 12, 14, 20, 22, 24]})
        out, stats = reference_zscores(df, ["x"], "control", ref_col="grp", ref_value=0)
        assert stats["x"].mean == 12 and stats["x"].std == 2 and stats["x"].n == 3
        assert out.loc[3, "x_Z"] == pytest.approx(4.0)  # was 20.0 (raw value) before the fix

    def test_manual_reference(self) -> None:
        df = pd.DataFrame({"x": [130.0, 85.0]})
        out, stats = reference_zscores(df, ["x"], "manual", manual={"x": (100.0, 15.0)})
        assert out["x_Z"].tolist() == pytest.approx([2.0, -1.0])
        assert stats["x"].source == "manual reference values"

    def test_cohort_and_errors(self) -> None:
        df = pd.DataFrame({"grp": ["a", "b"], "x": [1.0, 3.0]})
        out, _ = reference_zscores(df, ["x"], "cohort")
        assert out["x_Z"].abs().max() == pytest.approx(np.sqrt(0.5))
        with pytest.raises(ValueError):
            reference_zscores(df, ["x"], "control", ref_col="grp", ref_value=None)
        with pytest.raises(ValueError, match="No rows"):
            reference_zscores(df, ["x"], "control", ref_col="grp", ref_value="zzz")
        with pytest.raises(ValueError, match="missing"):
            reference_zscores(df, ["x"], "manual", manual={})
        with pytest.raises(ValueError, match="> 0"):
            reference_zscores(df, ["x"], "manual", manual={"x": (0.0, 0.0)})


class TestMissingnessScan:
    @pytest.fixture
    def mar_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        n = 300
        df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 11)})
        lab = rng.normal(size=n)
        lab[df["x1"] > 0.5] = np.nan  # missing when x1 is high (MAR driver)
        df["lab"] = lab
        return df

    def test_every_test_is_returned_and_corrected_over_the_full_family(
        self, mar_df: pd.DataFrame
    ) -> None:
        result = scan_missingness_dependencies(mar_df, targets=["lab"], correction="fdr_bh")
        assert (
            result.n_tests == 10 and len(result.table) == 10
        )  # ten predictors, all complete: no co-occurrence tests
        assert set(result.table["Dependency Type"]) == {"Value association"}
        best = result.table.iloc[0]
        assert best["Predictor Variable"] == "x1" and best["Significant"]
        assert (result.table["P-Value (Adj)"] >= result.table["P-Value"]).all()
        assert result.n_significant >= 1
        assert best["Compared"] == "x1: rows with lab missing vs recorded"

    def test_a_row_says_what_it_compares_and_concludes_nothing(self, mar_df: pd.DataFrame) -> None:
        """Every test is listed, whatever its p-value: the column once read "Values of x7 differ between rows where
        lab is missing and rows where it is observed" on a row with an adjusted p-value of 0.65."""
        mar_df = mar_df.assign(
            x2=mar_df["x2"].where(mar_df.index % 7 != 0)
        )  # a second variable with gaps
        mar_df = mar_df.assign(
            site=np.where(mar_df.index % 3 == 0, "north", "south")
        )  # a categorical variable
        table = scan_missingness_dependencies(mar_df, targets=["lab"], correction="fdr_bh").table
        assert "Conclusion" not in table.columns and not table["Significant"].all()
        # "Direction" as well: it read "distribution of site differs when lab is missing" on every categorical row
        for column in ("Compared", "Direction"):
            for words in ("differ", "is associated", "depends"):
                assert not table[column].str.contains(words).any(), (column, words)
        together = table[table["Dependency Type"] == "Missingness co-occurrence"]
        assert list(together["Compared"]) == [
            "whether x2 is missing: rows with lab missing vs recorded"
        ]
        values = table[table["Dependency Type"] == "Value association"].set_index(
            "Predictor Variable"
        )
        # a numeric row says which sample mean is the higher, a description; a categorical variable has no direction
        assert values.loc["site", "Direction"] == ""
        assert values.loc["x2", "Direction"] in {
            f"{side} mean of x2 in the rows where lab is missing" for side in ("higher", "lower")
        }

    def test_two_variables_never_missing_together_do_not_read_as_missing_together(self) -> None:
        """The test of two variables' gaps is two-sided and its effect is |phi|: for two assays of which each
        participant has one, the row read "phi = 1.00" and "assay_b and assay_a missing in the same rows", with no
        row missing both. It says what it compares, and gives the rows missing both beside the number expected if
        the two gaps were unrelated (80 x 120 / 200)."""
        df = pd.DataFrame(
            {"assay_a": [1.0] * 120 + [np.nan] * 80, "assay_b": [np.nan] * 120 + [2.0] * 80}
        )
        table = scan_missingness_dependencies(df, targets=["assay_a"], correction="none").table
        assert list(table["Dependency Type"]) == ["Missingness co-occurrence"]
        row = table.iloc[0]
        assert (
            row["Compared"] == "whether assay_b is missing: rows with assay_a missing vs recorded"
        )
        assert row["Direction"] == "0 rows missing both (48.0 expected if unrelated)"
        assert row["Effect"] == "phi = 1.00" and row["P-Value"] < 0.001
        assert "same rows" not in row["Compared"] + row["Direction"]

    def test_the_gaps_of_two_variables_are_tested_once(self) -> None:
        """A value test belongs to the ordered pair (b's values where a is missing, a's values where b is missing),
        the test of two variables' gaps to the pair: one table, one p-value, whichever is the target. When both
        variables were targets and predictors, that test was run in each order, listed twice and counted twice in
        the correction (on the tutorial with the page's predictors, 21 rows for 18 pairs)."""
        index = np.arange(200)
        df = pd.DataFrame(
            {
                "a": np.where(index % 4 == 0, np.nan, index * 1.0),  # 50 gaps
                # 40 gaps, 20 of them in a's: twice what unrelated gaps would share, so the table is no transpose of
                # itself and its p-value is not 1 in both orders
                "b": np.where(np.isin(index % 10, (0, 4)), np.nan, index * 2.0),
            }
        )
        result = scan_missingness_dependencies(df, targets=["a", "b"], correction="fdr_bh")
        table = result.table
        assert result.n_tests == 3 and len(table) == 3 and result.n_skipped == 0
        values = table[table["Dependency Type"] == "Value association"]
        assert sorted(
            zip(values["Target Variable"], values["Predictor Variable"], strict=True)
        ) == [
            ("a", "b"),
            ("b", "a"),
        ]
        together = table[table["Dependency Type"] == "Missingness co-occurrence"]
        # the first order met keeps the row: the targets in the order given, then the predictors
        assert list(together["Compared"]) == [
            "whether b is missing: rows with a missing vs recorded"
        ]
        assert together.iloc[0]["Direction"] == "20 rows missing both (10.0 expected if unrelated)"
        assert together.iloc[0]["P-Value"] < 0.001
        # the other order is the same table, transposed: the same p-value (the chi-square's four terms summed in
        # another order, so equal to rounding)
        mirror = scan_missingness_dependencies(df, targets=["b", "a"], correction="fdr_bh").table
        kept = mirror[mirror["Dependency Type"] == "Missingness co-occurrence"]
        assert list(kept["Target Variable"]) == ["b"]
        assert kept.iloc[0]["P-Value"] == pytest.approx(together.iloc[0]["P-Value"], rel=1e-12)
        # a third variable with gaps, a predictor only: one test for each of the three pairs, and the four value tests
        df["c"] = np.where(index % 3 == 0, np.nan, index * 3.0)
        three = scan_missingness_dependencies(df, targets=["a", "b"], predictors=["a", "b", "c"])
        assert three.n_tests == 7 and three.n_skipped == 0
        pairs = three.table[three.table["Dependency Type"] == "Missingness co-occurrence"]
        assert {
            frozenset(p)
            for p in zip(pairs["Target Variable"], pairs["Predictor Variable"], strict=True)
        } == {
            frozenset(("a", "b")),
            frozenset(("a", "c")),
            frozenset(("b", "c")),
        }

    @pytest.mark.parametrize(
        ("sizes", "sigma", "expected"),
        [((12, 12), 1.2, "Mann-Whitney U"), ((500, 500), 0.15, "Welch's t-test")],
    )
    def test_the_automatic_test_is_the_rule_of_the_group_comparisons(
        self, sizes: tuple[int, int], sigma: float, expected: str
    ) -> None:
        """ "Auto-Detect" chose by a Shapiro-Wilk test in each group: two mildly skewed groups of 500 went to
        Mann-Whitney every time, where the declared rule (Welch first; a rank test for a group under 15 values with a
        strongly skewed one) runs Welch, and two lognormal groups of 12 went to Welch in one draw out of ten."""
        from biostats.inference import recommend
        from biostats.missing import _numeric_test

        rng = np.random.default_rng(11)
        names = {"welch": "Welch's t-test", "mannwhitney": "Mann-Whitney U"}
        ruled = []
        for _ in range(20):
            missing = pd.Series(rng.lognormal(0.0, sigma, sizes[0]))
            observed = pd.Series(rng.lognormal(0.0, sigma, sizes[1]))
            ruled.append(names[recommend({"m": missing.to_numpy(), "o": observed.to_numpy()})[0]])
            assert _numeric_test(missing, observed, "auto")[0] == ruled[-1]
        assert ruled.count(expected) >= 15, ruled  # the case stands for that test
        # asked for by hand, either test runs whatever the groups
        assert _numeric_test(missing, observed, "parametric")[0] == "Welch's t-test"
        assert _numeric_test(missing, observed, "nonparametric")[0] == "Mann-Whitney U"

    def test_no_correction_keeps_raw_pvalues(self, mar_df: pd.DataFrame) -> None:
        result = scan_missingness_dependencies(mar_df, targets=["lab"], correction="none")
        assert (result.table["P-Value (Adj)"] == result.table["P-Value"]).all()

    def test_legacy_shim_returns_all_tests(self, mar_df: pd.DataFrame) -> None:
        from utils.analysis_utils import scan_missingness_dependencies as legacy

        table = legacy(
            mar_df,
            target_cols=["lab"],
            predictor_cols=[f"x{i}" for i in range(1, 11)],
            test_preference="Auto-Detect",
        )
        assert (
            len(table) == 10 and "P-Value" in table.columns and "P-Value (Adj)" not in table.columns
        )
        assert table.attrs["n_tests"] == 10

    def test_small_groups_are_skipped_not_reported(self) -> None:
        df = pd.DataFrame({"x": range(30), "lab": [np.nan] * 2 + list(range(28))})
        result = scan_missingness_dependencies(df, targets=["lab"])
        assert result.n_tests == 0 and result.n_skipped >= 1 and result.table.empty
