"""Guidance of the hypothesis-tests page: plan before a run, ANCOVA checks, planning effect sizes, sentences."""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import utils.analysis_utils as au
from ui.guidance.analysis import (
    HELP,
    POWER_CALCULATORS,
    POWER_KEYS,
    TAB_GUIDE,
    TEST_NOTES,
    ancova_check,
    cohens_d_from_means,
    cohens_f_from_means,
    cohens_w_from_proportions,
    p_superiority_from_d,
    parse_numbers,
    plan_group_comparison,
    power_prefill,
    power_sentence,
    recommend_correction,
    sample_size_sentence,
)

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(7)


def _frame() -> pd.DataFrame:
    n = 60
    df = pd.DataFrame(
        {
            "arm": ["A"] * 30 + ["B"] * 30,
            "x": np.r_[rng.normal(10, 2, 30), rng.normal(11, 2, 30)],
            "event": ["yes", "no"] * 30,
            "constant": [1.0] * n,
            "note": ["text"] * n,
            "lab": np.r_[rng.normal(5, 1, 30), rng.normal(5, 1, 30)],
        }
    )
    df.loc[:19, "lab"] = np.nan  # a third missing
    small = pd.DataFrame({"arm": ["C"] * 3, "x": [9.0, 10.0, 11.0], "event": ["yes", "no", "no"],
                          "constant": [1.0] * 3, "note": ["t"] * 3, "lab": [5.0, 5.0, 5.0]})
    return pd.concat([df, small], ignore_index=True)


NUM = ["x", "constant", "lab"]
CAT = ["event"]


def _plan(df, groups, targets, **kw):
    return plan_group_comparison(df, "arm", groups, targets, numeric_cols=NUM, categorical_cols=CAT, **kw)


def test_two_groups_plan_tests_and_advice() -> None:
    plan = _plan(_frame(), ["A", "B"], ["x", "event", "constant", "note", "lab"])
    tests = {p.variable: p for p in plan.tests}
    assert plan.group_sizes == {"A": 30, "B": 30}
    assert tests["x"].test == "Welch's t-test" and "Welch" in tests["x"].reason
    # the detail shows the measures of the study design asked there: the plan promises no risk ratio
    assert tests["event"].test == "Pearson chi-square" and "what the design supports" in tests["event"].reason
    assert tests["constant"].kind == "skipped" and tests["note"].kind == "skipped"
    assert tests["lab"].missing_share == pytest.approx(20 / 60)
    texts = " ".join(a.text for a in plan.advice)
    assert "lab: 33% missing" in texts
    assert "3 tests without correction" in texts  # x, event, lab
    assert plan.correction.option == "Holm (recommended)" and plan.pairs == 0


def test_small_and_many_groups() -> None:
    plan = _plan(_frame(), ["A", "B", "C"], ["x"], correction="Holm (recommended)")
    assert plan.group_sizes["C"] == 3
    assert any(a.level == "caution" and "C: fewer than 5" in a.text for a in plan.advice)
    assert plan.tests[0].test == "Welch ANOVA" and plan.pairs == 3
    assert "3 pairs" in plan.notes[0]
    assert not any("without correction" in a.text for a in plan.advice)


def test_skewed_small_groups_get_a_rank_test_and_strategies_are_respected() -> None:
    df = pd.DataFrame({"arm": ["A"] * 8 + ["B"] * 8, "y": [1, 1, 1, 1, 1, 2, 2, 30] * 2})
    auto = plan_group_comparison(df, "arm", ["A", "B"], ["y"], numeric_cols=["y"], categorical_cols=[])
    assert auto.tests[0].test == "Mann-Whitney U"
    forced = plan_group_comparison(df, "arm", ["A", "B"], ["y"], numeric_cols=["y"], categorical_cols=[],
                                   strategy="Force Parametric (T-test/ANOVA)")
    assert forced.tests[0].test == "Welch's t-test"


def test_the_plan_predicts_what_the_engine_runs() -> None:
    df = _frame()
    sub = df[df["arm"].isin(["A", "B", "C"])]
    plan = _plan(df, ["A", "B", "C"], ["x"])
    engine = au.analyze_variable(sub, "arm", "x", NUM, CAT, [])
    assert engine["Test Used"] == plan.tests[0].test


def test_sparse_2x2_uses_fisher() -> None:
    df = pd.DataFrame({"arm": ["A"] * 10 + ["B"] * 10, "event": ["yes"] * 2 + ["no"] * 8 + ["yes"] + ["no"] * 9})
    plan = plan_group_comparison(df, "arm", ["A", "B"], ["event"], numeric_cols=[], categorical_cols=["event"])
    assert plan.tests[0].test == "Fisher's exact test"


def test_correction_recommendation() -> None:
    assert recommend_correction(1).option == "None"
    assert recommend_correction(4).option == "Holm (recommended)"
    assert recommend_correction(25).option == "Benjamini-Hochberg (FDR)"


def test_ancova_capacity_and_covariate_warnings() -> None:
    n = 60
    group = np.repeat(["T", "C"], n // 2)
    mediator = (group == "T") * 10 + rng.normal(0, 1, n)
    df = pd.DataFrame({"y": rng.normal(0, 1, n), "g": group, "age": rng.normal(50, 10, n), "med": mediator})
    ok = ancova_check(df, "y", "g", ["age"])
    assert ok.parameters == 3 and ok.per_parameter == pytest.approx(20) and ok.advice[0].level == "ok"
    flagged = ancova_check(df, "y", "g", ["age", "med"])
    assert any("med is largely explained by g" in a.text for a in flagged.advice)
    thin_df = df.copy()
    thin_df.loc[::2, "age"] = np.nan  # half the rows, both groups
    thin = ancova_check(thin_df, "y", "g", ["age", "med"])
    assert thin.n_complete == 30 and thin.n_excluded == 30
    assert thin.advice[0].level == "violated"  # 30 / 4 = 7.5 per parameter
    one_group = df.copy()
    one_group.loc[:29, "age"] = np.nan  # every T row
    assert "Only one group" in ancova_check(one_group, "y", "g", ["age"]).advice[0].text


def test_planning_effect_sizes() -> None:
    assert cohens_d_from_means(10, 12, 4) == pytest.approx(0.5)
    assert cohens_f_from_means([0, 0.5, 1.0], 1.0) == pytest.approx(np.sqrt(1 / 6))
    assert cohens_w_from_proportions([0.20, 0.35]) == pytest.approx(0.16797, abs=1e-4)
    assert p_superiority_from_d(0) == pytest.approx(0.5)
    assert p_superiority_from_d(0.5) == pytest.approx(0.6382, abs=1e-4)
    assert parse_numbers("120, 125; 132") == [120.0, 125.0, 132.0]
    with pytest.raises(ValueError):
        cohens_w_from_proportions([0.2, 1.0])
    with pytest.raises(ValueError):
        cohens_d_from_means(1, 2, 0)


def _engine_row(test: str, groups: int) -> dict:
    """A summary row as the Analysis tab computes it, for a numeric outcome and the test named."""
    draw = np.random.default_rng(21)
    arms = ["A", "B", "C"][:groups]
    df = pd.DataFrame(
        {
            "arm": np.repeat(arms, 40),
            "y": np.concatenate([draw.normal(10 + 1.5 * i, 2 + i, 40) for i in range(groups)]),
        }
    )
    return au.analyze_variable(df, "arm", "y", ["y"], [], [], manual_test=test)


@pytest.mark.parametrize(
    ("test", "groups", "calculator", "scale"),
    [
        ("Welch's t-test", 2, "T-Test (Independent)", "es_ttest"),
        ("Student's t-test", 2, "T-Test (Independent)", "es_ttest"),
        ("Mann-Whitney U", 2, "Mann-Whitney U (Non-parametric)", "es_input_Rank-Biserial r"),
        ("Welch ANOVA", 3, "ANOVA (One-way)", "es_anova"),
        ("ANOVA", 3, "ANOVA (One-way)", "es_anova"),
        ("Kruskal-Wallis", 3, "Kruskal-Wallis (Non-parametric)", "es_kw"),
    ],
)
def test_the_power_tab_knows_every_test_and_effect_the_engine_gives(
    test: str, groups: int, calculator: str, scale: str
) -> None:
    """The import compared names the engine never gives ("Rank-Biserial r", "ANOVA", "Epsilon Squared"): a
    rank-biserial r was loaded as P(X < Y), eta squared (H) as Cohen's f, and an ANOVA opened no calculator."""
    row = _engine_row(test, groups)
    prefill = power_prefill(row)
    assert prefill is not None and prefill.calculator == calculator and calculator in POWER_CALCULATORS
    effect = abs(float(row["Effect Size"]))
    # the size of the effect was loaded, and the import says so, with the result's name for it: the page reran
    # without a word (the note's wording by case: the test below)
    assert prefill.loaded and prefill.note.startswith(
        f"Loaded into the {calculator} calculator below: the effect size ("
    )
    assert f" {effect:.3f}" in prefill.note and str(row["Effect Type"]) in prefill.note
    assert prefill.note.endswith(") and the sample sizes.")
    assert prefill.state[scale] == pytest.approx(effect) and effect > 0
    if groups == 2:
        assert prefill.state["n1_mwu" if "Mann" in test else "n1_ttest"] == 40
    else:
        suffix = scale.removeprefix("es_")
        assert prefill.state[f"k_{suffix}"] == 3 and prefill.state[f"n_per_group_{suffix}"] == 40
        # the calculator's own input for a share of variance, which it turns into Cohen's f
        assert prefill.state[f"es_type_{suffix}"] == ("Epsilon Squared" if suffix == "kw" else "Eta Squared")


def test_every_key_the_power_import_writes_is_declared() -> None:
    """The page writes what the import returns through a variable, which the gate on undeclared session keys cannot
    read: every key the import can write, for every calculator, is named once (POWER_KEYS) and declared in
    ui/keys.py."""
    from ui.keys import BY_NAME

    table = {"N_Cats": 3, "N_Total": 200, "Min_Dim": 2}
    sizes = {"N1": 20, "N2": 20, "Ratio": 1.0}
    groups = {"k_Groups": 3, "N_Total": 90}
    rows = [
        _engine_row("Welch's t-test", 2),
        _engine_row("Mann-Whitney U", 2),
        _engine_row("Welch ANOVA", 3),
        _engine_row("Kruskal-Wallis", 3),
        # a rank test whose row holds a standardised effect, and the effects of a table (one no input takes)
        {"Test Used": "Mann-Whitney U", "Effect Size": 0.5, "Effect Type": "Cohen's d", "Sample Info": sizes},
        {"Test Used": "Chi-Square", "Effect Size": 0.2, "Effect Type": "Cramer's V", "Sample Info": table},
        {"Test Used": "Chi-Square", "Effect Size": 2.4, "Effect Type": "Odds Ratio", "Sample Info": table},
        {"Test Used": "Fisher's Exact", "Effect Size": 2.4, "Effect Type": "Odds Ratio", "Sample Info": table},
        # each calculator again for a result without an effect it takes: the sizes are written all the same
        *(
            {"Test Used": test, "Effect Size": float("nan"), "Effect Type": "N/A", "Sample Info": info}
            for test, info in (
                ("Welch's t-test", sizes),
                ("Mann-Whitney U", sizes),
                ("One-way ANOVA", groups),
                ("Kruskal-Wallis", groups),
                ("Chi-Square", table),
            )
        ),
    ]
    written: set[str] = set()
    for row in rows:
        prefill = power_prefill(row)
        assert prefill is not None
        assert set(prefill.state) <= POWER_KEYS, sorted(set(prefill.state) - POWER_KEYS)
        written |= set(prefill.state)
    # every key named is reached by a row above, and each is declared: a new key joins POWER_KEYS, a row here and
    # ui/keys.py
    assert written == POWER_KEYS, sorted(POWER_KEYS - written)
    assert set(BY_NAME) >= POWER_KEYS, sorted(POWER_KEYS - set(BY_NAME))
    assert len(POWER_KEYS) == 24


def test_the_import_names_the_value_as_its_field_does() -> None:
    """The page showed "Effect size: -0.043 (Hedges' g)", the import's note "Hedges' g 0.043", and the field it had
    filled "Effect Size (Cohen's d)": the note now names the field, the result's own name and the sign left out."""
    sizes = {"N1": 30, "N2": 30, "Ratio": 1.0}

    def note(test: str, value: float, name: str, info: dict | None = None) -> str:
        prefill = power_prefill(
            {"Test Used": test, "Effect Size": value, "Effect Type": name, "Sample Info": info or sizes}
        )
        assert prefill is not None and prefill.loaded
        return prefill.note

    t_test = "Loaded into the T-Test (Independent) calculator below: the effect size "
    assert note("Welch's t-test", -0.043, "Hedges' g") == (
        t_test + "(Cohen's d 0.043: the result's Hedges' g, without its sign) and the sample sizes."
    )
    assert note("Welch's t-test", 0.5, "Hedges' g") == (
        t_test + "(Cohen's d 0.500: the result's Hedges' g) and the sample sizes."
    )
    # the field's name is the result's: the value alone, and a word on its sign when one was left out
    assert note("Student's t-test", 0.5, "Cohen's d") == t_test + "(Cohen's d 0.500) and the sample sizes."
    rank = "Loaded into the Mann-Whitney U (Non-parametric) calculator below: the effect size "
    assert note("Mann-Whitney U", -0.6, "rank-biserial r") == (
        rank + "(rank-biserial r 0.600: the result's value, without its sign) and the sample sizes."
    )
    assert note("Mann-Whitney U", 0.4, "Hedges' g") == (
        rank + "(Cohen's d (approx) 0.400: the result's Hedges' g) and the sample sizes."
    )
    assert note("Welch ANOVA", 0.187, "eta squared", {"k_Groups": 3, "N_Total": 90}) == (
        "Loaded into the ANOVA (One-way) calculator below: the effect size (eta squared 0.187) and the sample sizes."
    )


def test_the_power_tab_loads_an_effect_on_its_own_scale() -> None:
    sizes = {"N1": 25, "N2": 50, "Ratio": 2.0}
    rank = power_prefill(
        {"Test Used": "Mann-Whitney U", "Effect Size": -0.6, "Effect Type": "rank-biserial r", "Sample Info": sizes}
    )
    assert rank is not None and rank.state["es_type_mwu"] == "Rank-Biserial r"
    assert rank.state["mwu_p_xy"] == pytest.approx(0.8)  # (|r| + 1) / 2: it was loaded as P(X < Y) = 0.6
    assert rank.state["ratio_mwu"] == 2.0 and rank.state["n1_mwu"] == 25
    share = power_prefill(
        {
            "Test Used": "Kruskal-Wallis",
            "Effect Size": 0.187,
            "Effect Type": "eta squared (H)",
            "Sample Info": {"k_Groups": 3, "N_Total": 90},
        }
    )
    assert share is not None and share.state["es_kw"] == pytest.approx(0.187)
    # what the calculator computes from it, where 0.187 itself was taken for f
    assert np.sqrt(0.187 / (1 - 0.187)) == pytest.approx(0.480, abs=5e-4)
    assert share.state["es_type_kw"] == "Epsilon Squared" and share.state["n_per_group_kw"] == 30


def test_the_power_tab_says_what_it_could_not_load() -> None:
    table = {"N_Cats": 2, "N_Total": 200, "Min_Dim": 1}
    odds = power_prefill(
        {"Test Used": "Chi-Square", "Effect Size": 2.4, "Effect Type": "Odds Ratio", "Sample Info": table}
    )
    assert odds is not None and odds.calculator == "Chi-Square" and not odds.loaded
    # the note says that the w in the field is not this result's, and how to get one: "over its number of rows"
    # read as the two rows of the table
    assert odds.note.startswith(
        "An odds ratio does not give Cohen's w, so none was loaded: the w below is not this result's."
    )
    assert "w = √(χ² / N), with N its number of participants;" in odds.note  # no statistic in the row: no example
    worked = power_prefill(
        {
            "Test Used": "Chi-Square",
            "Statistic": 10.07,
            "Effect Size": 0.64,
            "Effect Type": "Odds Ratio",
            "Sample Info": {"N_Cats": 2, "N_Total": 928, "Min_Dim": 1},
        }
    )
    assert worked is not None and "(here √(10.07 / 928) = 0.10)" in worked.note
    exact = power_prefill(
        {"Test Used": "Fisher's Exact", "Statistic": 0.5, "Effect Size": 0.5, "Effect Type": "Odds Ratio", "Sample Info": table}
    )
    assert exact is not None and "here √" not in exact.note  # Fisher's test has no chi-square statistic
    # no effect is loaded in its place (0.3 was), the table's shape is
    assert not {"chi2_w", "es_chi2_input", "es_type_chi2"} & set(odds.state)
    assert odds.state["df_chi2"] == 1 and odds.state["n_total_chi2"] == 200
    fisher = power_prefill(
        {"Test Used": "Fisher's Exact", "Effect Size": 0.3, "Effect Type": "Cramer's V", "Sample Info": table}
    )
    assert fisher is not None and fisher.loaded and fisher.state["chi2_w"] == pytest.approx(0.3)
    assert fisher.note.startswith("Loaded into the Chi-Square calculator below: the effect size (Cramer's V 0.300)")
    unknown = power_prefill(
        {"Test Used": "Welch's t-test", "Effect Size": float("nan"), "Effect Type": "Hedges' g", "Sample Info": {}}
    )
    assert unknown is not None and "es_ttest" not in unknown.state  # 0.5 was loaded in its place
    assert not unknown.loaded and "none was loaded: the value below is the default or the last one entered" in unknown.note
    # a result whose test was not computed, or that no calculator serves
    for name in ("not computed", "Unknown", "Paired t-test"):
        assert power_prefill({"Test Used": name, "Effect Size": 0.4, "Effect Type": "Hedges' g"}) is None


def test_result_sentences() -> None:
    text = sample_size_sentence("a difference of d = 0.50", power=0.8, alpha=0.05, n_groups=[64, 64])
    assert "64 participants per group (128 in total)" in text and "80% power" in text and "dropouts" in text
    assert "20 in group 1 and 40 in group 2 (60 in total)" in sample_size_sentence(
        "d = 0.8", power=0.9, alpha=0.05, n_groups=[19.2, 39.1]
    )
    assert "88 participants in total" in sample_size_sentence("w = 0.3", power=0.8, alpha=0.05, n_total=87.2)
    assert "would say little" in power_sentence("d = 0.3", 0.32, sample="30 per group")
    assert "below the usual 80%" in power_sentence("d = 0.5", 0.7, sample="50 per group")
    assert "meets the usual" in power_sentence("d = 0.5", 0.85, sample="70 per group")


def test_orientation_matches_the_page_tabs_and_help_texts_are_complete() -> None:
    source = (ROOT / "app_pages" / "epidemiology.py").read_text(encoding="utf-8")
    tabs = re.search(r"^TABS = (\(.*?\))$", source, re.S | re.M)  # the labels of the page's tabs (M5b)
    assert tabs
    assert [g.tab for g in TAB_GUIDE] == list(ast.literal_eval(tabs.group(1)))
    assert all(text.strip() for text in HELP.values()) and len(HELP) >= 45
    assert set(TEST_NOTES) >= {"Auto-Detect", "Student's t-test", "Welch's t-test", "Mann-Whitney U",
                               "ANOVA", "Kruskal-Wallis", "Chi-Square", "Fisher's Exact"}


def test_a_test_not_computed_names_its_groups_of_one_value() -> None:
    """F (490 rows) and M (710) beside six groups of one row read "fewer than two groups with two or more values":
    the groups that hold one value are named, and how to leave them out."""
    df = pd.DataFrame(
        {
            "sex": ["F"] * 40 + ["M"] * 40 + ["f", "m"],
            "x": np.r_[rng.normal(10, 2, 80), [9.0, 11.0]],
        }
    )
    plan = plan_group_comparison(
        df, "sex", ["F", "M", "f", "m"], ["x"], numeric_cols=["x"], categorical_cols=[]
    )
    (test,) = [p for p in plan.tests if p.variable == "x"]
    assert test.test == "not computed"
    assert test.reason == "one value in f, m, where a test needs two or more per group: leave them out of the groups"
