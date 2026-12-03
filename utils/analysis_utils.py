import logging

import numpy as np
import pandas as pd
from scipy import stats

from biostats.inference import LEGACY_NAMES, compare_groups, groups_from_frame
from biostats.inference import recommend as _recommend_kind
from biostats.posthoc import default_method, pairwise_comparisons

logger = logging.getLogger(__name__)

# The rule's two notes for the test of a table, each a reason and the test it leads to; and the reason alone, for a
# place that has already named the test (the detailed view's box).
EXPECTED_ENOUGH = "All expected counts are 5 or more"
EXPECTED_SPARSE = "An expected count is below 5"
PEARSON_NOTE = f"{EXPECTED_ENOUGH}: Pearson's chi-square test, without continuity correction."
FISHER_NOTE = f"{EXPECTED_SPARSE}: Fisher's exact test."
TABLE_REASONS = {PEARSON_NOTE: f"{EXPECTED_ENOUGH}.", FISHER_NOTE: f"{EXPECTED_SPARSE}."}


def ordered_groups(df, group_col, target):
    """
    The groups of a numeric comparison in a fixed order, the first the reference: sorted by their labels. In order of
    appearance, the difference's sign followed the rows' order (+6.64 in the file's order, -6.64 sorted by arm), and
    the summary table and the result card, which each took their own order, could read one comparison in opposite
    directions. Both take their groups here.
    """
    present = df[[group_col, target]].dropna()[group_col]
    return groups_from_frame(df, group_col, target, levels=sorted(pd.unique(present), key=str))


def analyze_variable(df, group_col, target, numeric_cols, categorical_cols, binary_cols, manual_test="Auto-Detect",
                     *, exposure_ref=None, event_level=None, design="unknown"):
    """
    Analyzes a single variable against the group column, selecting the appropriate test.

    For binary outcomes the 2x2 measures use an explicit orientation (audit S1): ``exposure_ref`` is the
    reference level of ``group_col`` and ``event_level`` the outcome level counted as the event; both are
    auto-detected (0/No/control vs 1/Yes/case) when omitted.
    """
    # Prepare data
    clean_df = df[[group_col, target]].dropna()

    is_numeric = target in numeric_cols
    is_categorical = target in categorical_cols or target in binary_cols
    
    test_name = "Unknown"
    p_value = np.nan
    statistic = np.nan
    assumption_notes = []
    epi_2x2_data = None  # the 2x2 measures, for a binary outcome only
    reasoning = []

    # Effect Size Calculation
    effect_size = np.nan
    effect_size_type = "N/A"
    sample_info = {}

    test_result = None
    estimate = np.nan
    estimate_ci_text = ""
    effect_ci_text = ""
    # the rows this variable is analysed on (the group and the variable recorded), in all and in each group: a
    # comparison of several variables analyses each on its own rows
    counted = clean_df[group_col].value_counts(sort=False)
    n_by_group = dict(sorted((str(level), int(n)) for level, n in counted.items() if n > 0))
    if is_numeric:
        # Welch-first policy; assumptions are diagnostics, not gates (audit S7/S8). Engine: biostats.inference
        groups = ordered_groups(df, group_col, target)
        kind = LEGACY_NAMES.get(manual_test, "auto")
        reference = str(exposure_ref) if exposure_ref is not None and str(exposure_ref) in groups else None
        test_result = compare_groups(groups, kind=kind, reference=reference)
        test_name = test_result.name
        statistic = test_result.statistic if test_result.statistic is not None else np.nan
        p_value = test_result.p_value if test_result.p_value is not None else np.nan
        primary = test_result.primary_effect
        if primary is not None:
            effect_size = primary.estimate
            effect_size_type = primary.name
            effect_ci_text = primary.ci.as_text(3) if primary.ci else ""
        if test_result.estimate is not None:
            estimate = test_result.estimate
            estimate_ci_text = test_result.estimate_ci.as_text(3) if test_result.estimate_ci else ""
        reasoning = list(test_result.warnings) + [f"{c.name}: {c.detail}" for c in test_result.assumptions]
        assumption_notes = reasoning
        sizes = test_result.n_per_group
        if len(sizes) == 2:
            n1, n2 = sizes
            sample_info = {"N1": n1, "N2": n2, "Ratio": n2 / n1 if n1 > 0 else 0}
        else:
            n_total = sum(sizes)
            k = len(sizes)
            sample_info = {"N_Total": n_total, "k_Groups": k, "N_Per_Group": n_total / k if k else 0}

    elif is_categorical:
        # Pearson's chi-square, or Fisher's exact test for a 2x2 table
        contingency_table = pd.crosstab(clean_df[group_col], clean_df[target])
        n_total = contingency_table.sum().sum()
        r, c = contingency_table.shape
        min_dim = min(r-1, c-1)
        sample_info = {"N_Total": n_total, "N_Cats": (r-1)*(c-1) + 1, "Min_Dim": min_dim}
        
        # A test or a family chosen for numeric variables ("Welch's t-test", "Mann-Whitney U": a summary run with a
        # forced family gives one to every variable) does not choose the test of a table; only its own two tests are
        # a choice by hand. A forced family sent a sparse 2x2 table to the chi-square: 0.019 for 6/4 against 1/9,
        # where the rule, the plan above the run and the panel under the row give Fisher's 0.057.
        if manual_test not in ("Chi-Square", "Fisher's Exact"):
            manual_test = "Auto-Detect"

        # No degree of freedom (one group, or an outcome with a single value in these groups): the plan says "not
        # computed"; the row read "Chi-Square", p = 1.
        computable = r >= 2 and c >= 2
        two_by_two = sparse = False
        if computable:
            # Pearson's chi-square without continuity correction, as the 2x2 panel, the scan of missing data and the
            # pooled analysis compute it. SciPy's default applies Yates' correction to a 2x2 table: the row then
            # showed another p-value than the panel under it (0.074 against 0.044 for 16/24 against 25/15), both
            # called chi-square.
            chi2, p, dof, expected = stats.chi2_contingency(contingency_table, correction=False)
            two_by_two = contingency_table.shape == (2, 2)
            sparse = bool((expected < 5).any())

        use_test = manual_test  # a table's own test chosen by hand, unless the rule chooses below
        if not computable:
            reasoning.append("Not computed: the outcome takes a single value in these groups.")
        elif manual_test == "Auto-Detect":
            # the 2x2 panel's rule (biostats.contingency.analyze_twobytwo): Fisher's exact test below 5 expected
            use_test = "Fisher's Exact" if sparse and two_by_two else "Chi-Square"
            if sparse and two_by_two:
                reasoning.append(FISHER_NOTE)
            elif not sparse:
                reasoning.append(PEARSON_NOTE)

        if two_by_two:
            from biostats.contingency import TwoByTwo, analyze_twobytwo
            try:
                table_2x2 = TwoByTwo.from_crosstab(
                    clean_df, group_col, target, exposure_ref=exposure_ref, event_level=event_level
                )
                epi_2x2_data = analyze_twobytwo(table_2x2, design=design).legacy_dict()
            except Exception as e_epi:
                logger.debug("2x2 epidemiology calculation notice (%s)", type(e_epi).__name__)

        if not computable:
            test_name = "not computed"
        elif use_test == "Fisher's Exact" and two_by_two:
            test_name = "Fisher's Exact"
            statistic, p_value = stats.fisher_exact(contingency_table)
            effect_size = epi_2x2_data["odds_ratio"] if epi_2x2_data else statistic
            effect_size_type = "Odds Ratio"
        else:
            # the name is the one the detail's selector and the Power tab know: a table larger than 2x2 for which
            # Fisher's test was asked read "Chi-Square (Fisher N/A for >2x2)", which neither recognised
            test_name = "Chi-Square"
            statistic, p_value = chi2, p
            if use_test == "Fisher's Exact":
                reasoning.append(
                    "Fisher's exact test is offered for 2x2 tables only: Pearson's chi-square test, without "
                    "continuity correction."
                )
            if sparse and not two_by_two and use_test == "Fisher's Exact":
                # the note above has said that Fisher's test is not offered
                reasoning.append(
                    "An expected count is below 5: the chi-square approximation may be poor. Merge sparse categories "
                    "if you can."
                )
            elif sparse and not two_by_two:
                reasoning.append(
                    "An expected count is below 5 in a table larger than 2x2: Fisher's exact test is not offered for "
                    "it, and the chi-square approximation may be poor. Merge sparse categories if you can."
                )
            elif sparse:  # a 2x2 table for which the chi-square test was asked by hand
                reasoning.append(
                    "An expected count is below 5: the chi-square approximation may be poor; Fisher's exact test "
                    "does not rely on it."
                )
            if two_by_two and epi_2x2_data:
                effect_size = epi_2x2_data["odds_ratio"]
                effect_size_type = "Odds Ratio"
            else:
                effect_size = compute_cramers_v(contingency_table)
                effect_size_type = "Cramer's V"

        assumption_notes = reasoning

    ret_dict = {
        "Variable": target,
        "N": int(len(clean_df)),
        "N per group": n_by_group,
        "Test Used": test_name,
        "Statistic": statistic,
        "P-Value": p_value,
        "Effect Size": effect_size,
        "Effect Type": effect_size_type,
        "Effect CI": effect_ci_text,
        "Estimate": estimate,
        "Estimate CI": estimate_ci_text,
        # what the estimate is, and its direction: "mean difference (Intervention - Control)"
        "Estimate of": test_result.estimate_label if test_result is not None else "",
        # a table's notes are whole sentences: joined by "; " they read "...correction.; An expected count..."
        "Assumptions": (" " if is_categorical else "; ").join(assumption_notes),
        "Sample Info": sample_info
    }
    if epi_2x2_data:
        ret_dict["epi_2x2"] = epi_2x2_data
    return ret_dict


def recommend_statistical_test(df, group_col, target_col, numeric_cols, categorical_cols, binary_cols):
    """Recommended test and reasoning: Welch-first for numeric outcomes (audit S7); chi-square family otherwise."""
    from biostats.inference import DISPLAY_NAMES

    if target_col not in numeric_cols:
        return "Chi-Square", ["Target is categorical: chi-square family (Fisher's exact test when expected counts are small)."]
    groups = groups_from_frame(df, group_col, target_col)
    groups = {k: v for k, v in groups.items() if len(v) > 0}
    if len(groups) < 2:
        return "Unknown", ["Fewer than two groups with data."]
    kind, reasons = _recommend_kind(groups)
    sizes = {k: len(v) for k, v in groups.items()}
    reasons = [f"Group sizes: {sizes}."] + reasons
    return DISPLAY_NAMES[kind], reasons


def compare_variable_result(df, group_col, target, manual_test="Auto-Detect", reference=None):
    """Full :class:`biostats.TestResult` for a numeric variable (used by the result card): the summary row's groups,
    reference and numbers."""
    groups = ordered_groups(df, group_col, target)
    if len([v for v in groups.values() if len(v) > 0]) < 2:
        return None
    return compare_groups(groups, kind=LEGACY_NAMES.get(manual_test, "auto"), reference=reference)


def perform_post_hoc(df, group_col, target_col, test_type, adjust_method="holm"):
    """Every pairwise comparison with raw and adjusted p-values; the method follows the omnibus test (audit S7)."""
    groups = groups_from_frame(df, group_col, target_col)
    try:
        return pairwise_comparisons(groups, method=default_method(str(test_type)), adjust_method=adjust_method)
    except Exception as exc:
        logger.warning("Post-hoc comparison failed (%s)", type(exc).__name__)
        return None


def compute_cohens_d(group1, group2):
    """Compute Cohen's d for two independent groups."""
    from utils.epidemiology_utils import compute_cohens_d_with_ci
    return compute_cohens_d_with_ci(group1, group2).estimate

def compute_eta_squared(groups_data):
    """Compute Eta Squared for ANOVA."""
    from utils.epidemiology_utils import compute_eta_and_omega_squared
    return compute_eta_and_omega_squared(groups_data)["eta_squared"]


def compute_cramers_v(confusion_matrix):
    """Bias-corrected Cramer's V (Bergsma 2013) from the Pearson chi-square without Yates correction."""
    from biostats.effect_sizes import cramers_v

    return cramers_v(np.asarray(confusion_matrix, dtype=float), n_boot=0).estimate


def littles_mcar_test(df):
    """Little's MCAR test on EM estimates of the mean and covariance (audit S15); see :mod:`biostats.mcar`."""
    from biostats.mcar import littles_mcar_test as _littles

    return _littles(df)


def scan_missingness_dependencies(df, target_cols=None, predictor_cols=None, test_preference="Auto-Detect",
                                  progress_callback=None, correction="none", alpha=0.05):
    """Deprecated shim over :func:`biostats.missing.scan_missingness_dependencies`.

    Returns EVERY performed test (not only p < 0.05, audit S3) so that a multiplicity correction applied by
    the caller controls the real family. With ``correction`` set, adjusted p-values are included.
    """
    from biostats.missing import scan_missingness_dependencies as _scan

    result = _scan(df, target_cols, predictor_cols, test_preference=test_preference, correction=correction,
                   alpha=alpha, progress_callback=progress_callback)
    table = result.table.copy()
    table.attrs["n_tests"] = result.n_tests
    table.attrs["n_skipped"] = result.n_skipped
    if str(correction).lower() in ("none", ""):
        table = table.drop(columns=["P-Value (Adj)", "Significant"])
    return table
