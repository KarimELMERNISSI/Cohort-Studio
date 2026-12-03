"""
Unit Tests for Epidemiological Statistics and Biostatistical Engines.

Validates:
- 2x2 contingency analysis (OR, RR, RD, NNT, Woolf/Katz CIs, Haldane-Anscombe correction)
- Effect sizes with confidence intervals (Cohen's d, Hedges' g, η², ω²)
- ANCOVA assumption diagnostics (homogeneity of regression slopes, normality, homoscedasticity)
"""

import numpy as np
import pandas as pd
import pytest

from utils.epidemiology_utils import (
    calculate_2x2_epidemiology_metrics,
    check_ancova_assumptions,
    compute_cohens_d_with_ci,
    compute_eta_and_omega_squared,
)


class TestContingency2x2Epidemiology:
    """Tests for 2x2 table metrics and epidemiological measures."""

    def test_standard_2x2_cohort_trial(self):
        # Benchmark clinical data: Treated vs Placebo on Event
        # a=20 (Treated Event), b=80 (Treated No Event) -> Risk = 20/100 = 0.20
        # c=40 (Placebo Event), d=60 (Placebo No Event) -> Risk = 40/100 = 0.40
        res = calculate_2x2_epidemiology_metrics((20, 80, 40, 60))

        assert res.n_total == 200
        assert not res.haldane_applied
        
        # RR should be 0.20 / 0.40 = 0.50
        assert pytest.approx(res.relative_risk, rel=1e-2) == 0.50
        assert res.relative_risk_ci.lower < res.relative_risk < res.relative_risk_ci.upper

        # OR should be (20*60) / (80*40) = 1200 / 3200 = 0.375
        assert pytest.approx(res.odds_ratio, rel=1e-2) == 0.375
        assert res.odds_ratio_ci.lower < res.odds_ratio < res.odds_ratio_ci.upper

        # RD = 0.20 - 0.40 = -0.20
        assert pytest.approx(res.risk_difference, abs=1e-2) == -0.20
        
        # NNT = 1 / |-0.20| = 5.0
        assert pytest.approx(res.nnt, abs=1e-2) == 5.0

        # Significance
        assert res.chi2_pvalue < 0.01
        assert res.fisher_exact_pvalue < 0.01

    def test_zero_cell_haldane_anscombe_correction(self):
        # Cell with 0: a=15, b=0, c=5, d=20
        res = calculate_2x2_epidemiology_metrics((15, 0, 5, 20))
        assert res.haldane_applied is True
        # Check that OR and RR are finite numbers and do not raise ZeroDivisionError
        assert np.isfinite(res.odds_ratio)
        assert np.isfinite(res.relative_risk)
        assert res.odds_ratio > 0
        assert any("Haldane-Anscombe" in g for g in res.guidance)

    def test_rare_disease_guidance(self):
        # Rare disease: a=2, b=998, c=1, d=999 (prevalence ~ 0.15% < 10%)
        res = calculate_2x2_epidemiology_metrics((2, 998, 1, 999))
        assert any("uncommon" in g for g in res.guidance)


class TestEffectSizeCalculations:
    """Tests for standardized effect sizes with confidence intervals."""

    def test_cohens_d_and_hedges_g(self):
        np.random.seed(42)
        group1 = np.random.normal(loc=110, scale=15, size=50)
        group2 = np.random.normal(loc=100, scale=15, size=50)

        res = compute_cohens_d_with_ci(group1, group2)
        assert res.metric == "Cohen's d"
        assert res.estimate > 0.4  # Expected d around 0.67
        assert res.ci is not None
        assert res.ci.lower < res.estimate < res.ci.upper
        # Hedges' g should be slightly smaller due to small-sample correction factor J
        assert res.hedges_g <= res.estimate

    def test_identical_groups_zero_effect(self):
        group = [10.0, 10.0, 10.0, 10.0]
        res = compute_cohens_d_with_ci(group, group)
        assert res.estimate == 0.0

    def test_eta_and_omega_squared(self):
        g1 = [10, 12, 11, 13, 12]
        g2 = [15, 16, 14, 17, 15]
        g3 = [20, 22, 21, 23, 22]

        res = compute_eta_and_omega_squared([g1, g2, g3])
        assert 0.0 < res["eta_squared"] <= 1.0
        assert 0.0 < res["omega_squared"] <= 1.0
        # Omega squared is less biased than eta squared
        assert res["omega_squared"] <= res["eta_squared"]


class TestANCOVADiagnostics:
    """Tests for ANCOVA epidemiological assumption checks."""

    def test_homogeneity_of_slopes_holds_when_parallel(self):
        np.random.seed(123)
        n = 100
        covariate = np.random.normal(50, 10, n)
        group = np.random.choice(["A", "B"], n)
        
        # Parallel model: identical slope of 0.8 for both groups
        noise = np.random.normal(0, 2, n)
        target = 10.0 + (5.0 * (group == "B")) + 0.8 * covariate + noise

        df = pd.DataFrame({"target": target, "group": group, "cov": covariate})
        diag = check_ancova_assumptions(df, target="target", group="group", covariates=["cov"])

        assert diag.slopes_homogeneous is True
        assert diag.homogeneity_of_slopes_pvalue is not None
        assert diag.homogeneity_of_slopes_pvalue >= 0.05

    def test_homogeneity_of_slopes_violation_detected(self):
        np.random.seed(456)
        n = 150
        covariate = np.random.uniform(20, 80, n)
        group = np.random.choice(["A", "B"], n)
        
        # Strong interaction: slope is 0.2 for A, but 2.5 for B
        slope = np.where(group == "B", 2.5, 0.2)
        noise = np.random.normal(0, 3, n)
        target = 10.0 + slope * covariate + noise

        df = pd.DataFrame({"target": target, "group": group, "cov": covariate})
        diag = check_ancova_assumptions(df, target="target", group="group", covariates=["cov"])

        assert diag.slopes_homogeneous is False
        assert diag.homogeneity_of_slopes_pvalue < 0.05
        assert any("Evidence against parallel slopes" in w for w in diag.warnings)

    def test_a_check_that_was_not_run_is_none_and_the_page_says_so(self):
        """Under 10 complete rows no check runs. Each flag read True, which the page printed as "No evidence against
        residual normality" before formatting a p-value that did not exist (a TypeError on the tab)."""
        from app_pages.epidemiology import ancova_check_readings

        df = pd.DataFrame(
            {
                "target": [5.1, 6.0, 5.5, 7.2, 6.8, 5.9, 7.5, 6.1],
                "group": ["A", "B"] * 4,
                "cov": [50.0, 61.0, 47.0, 58.0, 66.0, 52.0, 70.0, 49.0],
            }
        )
        diag = check_ancova_assumptions(df, target="target", group="group", covariates=["cov"])
        assert (diag.slopes_homogeneous, diag.residuals_normal, diag.homoscedastic) == (None, None, None)
        assert diag.homogeneity_of_slopes_pvalue is None and diag.residual_normality_pvalue is None
        assert diag.warnings == ["Fewer than 10 complete rows: the checks were not run."]
        readings = ancova_check_readings(diag)
        assert readings["not_run"] == "Fewer than 10 complete rows: the checks of the model were not run."
        assert not readings["slopes"] and not readings["normality"] and not readings["variance"]
        # without a covariate the interaction test does not run: no reading of the slopes, the two others stand
        rows = pd.concat([df] * 3, ignore_index=True).assign(
            target=lambda d: d["target"] + np.linspace(0, 1, len(d))
        )
        plain = check_ancova_assumptions(rows, target="target", group="group", covariates=[])
        assert plain.slopes_homogeneous is None and plain.residuals_normal is not None
        said = ancova_check_readings(plain)
        assert not said["slopes"] and "normal residuals (Shapiro-Wilk: p " in said["normality"]

    def test_a_test_that_does_not_reject_is_not_read_as_proof(self):
        """p >= 0.05 read "The covariate effect is uniform across groups; standard ANCOVA adjusted means are
        statistically valid.", in a green box."""
        from app_pages.epidemiology import ancova_check_readings

        rng = np.random.default_rng(123)
        n = 100
        covariate = rng.normal(50, 10, n)
        group = rng.choice(["A", "B"], n)
        parallel = pd.DataFrame(
            {
                "target": 10.0 + 5.0 * (group == "B") + 0.8 * covariate + rng.normal(0, 2, n),
                "group": group,
                "cov": covariate,
            }
        )
        diag = check_ancova_assumptions(parallel, target="target", group="group", covariates=["cov"])
        readings = ancova_check_readings(diag)
        assert diag.slopes_homogeneous is True
        assert readings["slopes"].startswith(
            "No evidence against parallel slopes (F test of the group x covariate interaction: p = "
        )
        assert "not proof that the slopes are equal" in readings["slopes"]
        assert "equal residual variance (Breusch-Pagan: p " in readings["variance"]
        for text in (*readings.values(), *diag.warnings, *diag.guidance):
            for word in ("valid", "uniform", "holds", "detected", "Violation"):
                assert word not in text, (word, text)
        # the slopes differ: evidence against, and what to report
        crossed = parallel.assign(
            target=10.0 + np.where(group == "B", 2.5, 0.2) * covariate + rng.normal(0, 3, n)
        )
        against = check_ancova_assumptions(crossed, target="target", group="group", covariates=["cov"])
        said = ancova_check_readings(against)["slopes"]
        assert against.slopes_homogeneous is False
        assert said.startswith("Evidence against parallel slopes (") and "p < 0.001" in said
        assert "Report the slope of each group" in said

    def test_an_interaction_test_without_a_p_value_is_not_read_as_evidence(self):
        """With 12 complete rows, three groups and three covariates, the model with a slope for each group has no
        residual degree of freedom and the F test no p-value. "nan >= 0.05" is False: the tab read, in a warning,
        "Evidence against parallel slopes (F test of the group x covariate interaction: p n/a)"."""
        from app_pages.epidemiology import SLOPES_NOT_COMPUTED, ancova_check_readings

        rng = np.random.default_rng(5)
        df = pd.DataFrame(
            {
                "target": rng.normal(10, 2, 12),
                "group": ["A", "B", "C"] * 4,
                "c1": rng.normal(0, 1, 12),
                "c2": rng.normal(0, 1, 12),
                "c3": rng.normal(0, 1, 12),
            }
        )
        diag = check_ancova_assumptions(df, target="target", group="group", covariates=["c1", "c2", "c3"])
        assert diag.homogeneity_of_slopes_pvalue is None and diag.slopes_homogeneous is None
        assert not any("Evidence against parallel slopes" in text for text in diag.warnings)
        assert any(text.startswith("The test of parallel slopes could not be computed") for text in diag.warnings)
        readings = ancova_check_readings(diag)
        assert not readings["not_run"] and not readings["slopes"]  # the page then shows SLOPES_NOT_COMPUTED
        assert SLOPES_NOT_COMPUTED.startswith("The test of parallel slopes could not be computed")


def test_a_missing_z_score_is_in_neither_of_the_profile_s_counts():
    """The individual profile's last count was the total minus the others: for 2.4, missing, -0.3, 1.5, missing it
    counted the two missing values as near the reference mean. The counts are now two, as the bars' colours: more
    than 2 SD from the reference mean, or within 2 SD; a missing value is counted apart."""
    from app_pages.epidemiology import Z_BEYOND, Z_WITHIN, zscore_bands

    assert zscore_bands([2.4, float("nan"), -0.3, 1.5, None]) == (1, 2, 2)
    assert zscore_bands([0.2, -0.9, 1.0, -2.0, 2.01]) == (1, 4, 0)  # a value at 2 SD is not beyond it
    assert zscore_bands([]) == (0, 0, 0)
    assert Z_BEYOND != Z_WITHIN
