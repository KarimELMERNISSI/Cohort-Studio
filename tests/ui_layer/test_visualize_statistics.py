"""
The statistics of Explore > Visualize say what they are. The heat map grouped its features by one unadjusted test each,
under the labels "Sig" and "Not Sig"; the line plot's "Confidence Interval" was one band around every point, the
standard error of the whole series' mean, which is the interval of no plotted value.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
import utils.visualization_utils as vu
from app_pages.visualization import (
    FEATURE_CORRECTION_NOTE,
    FEATURE_CORRECTIONS,
    FEATURE_TESTS,
    MEAN_INTERVAL_NOTE,
    bracket_overflow_note,
    feature_test_labels,
    feature_test_title,
)
from biostats.inference import SCREEN_TESTS, screen_features
from biostats.multiplicity import normalize_method
from ui import nav

MAIN = str(Path(__file__).resolve().parents[2] / "main.py")


def _features(count: int = 200) -> pd.DataFrame:
    """Features that have nothing to do with the two groups, and one that differs between them."""
    rng = np.random.default_rng(2026)
    frame = pd.DataFrame(rng.lognormal(0, 1, (120, count)), columns=[f"f{j}" for j in range(count)])
    frame["arm"] = ["a", "b"] * 60
    frame["marker"] = rng.normal(0, 1, 120) + np.where(frame["arm"] == "a", 2.0, 0.0)
    return frame


def test_a_plot_with_too_many_pairs_says_which_p_value_they_are_under() -> None:
    """The line read "pairs under 0.05" whatever the correction, beside brackets that showed adjusted p-values as
    "p = 0.012"."""
    assert bracket_overflow_note("crp", 6, "None") == (
        "crp: 6 pairs with p < 0.05, too many for brackets. They are in the table below."
    )
    for correction in ("Bonferroni", "Benjamini-Hochberg (FDR)"):
        assert bracket_overflow_note("crp", 6, correction) == (
            "crp: 6 pairs with adjusted p < 0.05, too many for brackets. They are in the table below."
        )


def test_the_choices_are_those_the_engine_reads() -> None:
    assert set(FEATURE_TESTS.values()) == set(SCREEN_TESTS)
    assert list(FEATURE_CORRECTIONS) == [
        "Benjamini-Hochberg (FDR)",
        "Holm",
        "None",
    ]  # the first is selected
    assert all(normalize_method(method) == method for method in FEATURE_CORRECTIONS.values())
    assert "by chance alone" in FEATURE_CORRECTION_NOTE and "unadjusted" in FEATURE_CORRECTION_NOTE


def test_a_feature_is_labelled_on_its_adjusted_p_value_and_the_legend_says_how() -> None:
    """Each label carried the test and the correction ("adjusted p < 0.05 (Mann-Whitney, Benjamini-Hochberg over 8
    features)"): the legend took three quarters of the figure's width. The labels are short, and the legend's title
    says the method once, on short lines."""
    frame = _features()
    names = [c for c in frame.columns if c != "arm"]
    screen = screen_features(frame, names, "arm", test="rank", correction="fdr_bh")
    labels = feature_test_labels(screen, 0.05, "Benjamini-Hochberg (FDR)")
    assert labels["marker"] == "adjusted p < 0.05"
    # no feature that differs by chance alone is labelled under the threshold: 14 were, with no adjustment
    assert [name for name, label in labels.items() if label == "adjusted p < 0.05"] == ["marker"]
    assert set(labels.values()) == {"adjusted p < 0.05", "adjusted p ≥ 0.05"}
    title = feature_test_title(screen, "arm", "Benjamini-Hochberg (FDR)")
    assert (
        title
        == "Test between the arm groups:<br>Mann-Whitney,<br>Benjamini-Hochberg<br>over 201 features"
    )
    assert max(len(line) for line in title.split("<br>")) <= 30
    welch = screen_features(frame, names, "arm", test="welch", correction="holm")
    assert feature_test_labels(welch, 0.01, "Holm")["marker"] == "adjusted p < 0.01"
    assert feature_test_title(welch, "arm", "Holm").endswith(
        "<br>Welch t,<br>Holm<br>over 201 features"
    )


def test_without_a_correction_the_legend_says_unadjusted() -> None:
    frame = _features()
    names = [c for c in frame.columns if c != "arm"]
    screen = screen_features(frame, names, "arm", correction="none")
    labels = feature_test_labels(screen, 0.05, "None")
    assert set(labels.values()) == {"p < 0.05", "p ≥ 0.05"}
    assert (
        sum(label == "p < 0.05" for label in labels.values()) == 15
    )  # 14 by chance, and the marker
    assert not [label for label in labels.values() if "Sig" in label or "adjusted" in label]
    assert feature_test_title(screen, "arm", "None") == (
        "Test between the arm groups:<br>Mann-Whitney,<br>unadjusted"
    )


def test_a_feature_that_was_not_tested_says_why() -> None:
    frame = pd.DataFrame(
        {
            "arm": ["a"] * 6 + ["b"] * 6,
            "ok": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.5],
            "alone": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] + [np.nan] * 6,
        }
    )
    screen = screen_features(frame, ["ok", "alone"], "arm", correction="fdr_bh")
    labels = feature_test_labels(screen, 0.05, "Benjamini-Hochberg (FDR)")
    assert labels["alone"] == "not tested (one group)"
    assert labels["ok"] in {"adjusted p < 0.05", "adjusted p ≥ 0.05"}
    # the family is the one feature tested
    assert feature_test_title(screen, "arm", "Benjamini-Hochberg (FDR)").endswith("over 1 feature")


def test_the_legend_of_the_feature_groups_carries_its_title() -> None:
    frame = _features(6)
    names = [c for c in frame.columns if c != "arm"]
    screen = screen_features(frame, names, "arm")
    figure, error = vu.create_clustermap_streamlit(
        frame,
        value_cols=names,
        group_col="arm",
        row_group_map=feature_test_labels(screen, 0.05, "Benjamini-Hochberg (FDR)"),
        row_group_title=feature_test_title(screen, "arm", "Benjamini-Hochberg (FDR)"),
    )
    assert error is None and figure is not None
    entries = [trace for trace in figure.data if trace.legendgroup == "row_groups"]
    assert {trace.name for trace in entries} <= {"adjusted p < 0.05", "adjusted p ≥ 0.05"}
    assert entries and all(
        trace.legendgrouptitle.text.startswith("Test between the arm groups:<br>Mann-Whitney,")
        for trace in entries
    )


def _series() -> pd.DataFrame:
    """Five values a month for two years, and one month that holds a single value."""
    rng = np.random.default_rng(8)
    days = pd.date_range("2024-01-01", periods=24, freq="MS").repeat(5) + pd.to_timedelta(
        np.tile(np.arange(5), 24), unit="D"
    )
    frame = pd.DataFrame(
        {"visit": days, "sbp": rng.normal(100, 15, 120), "arm": ["a", "b", "a", "b", "a"] * 24}
    )
    return frame[
        ~(
            (frame["visit"].dt.month == 3)
            & (frame["visit"].dt.year == 2025)
            & (frame["visit"].dt.day > 1)
        )
    ]


def test_the_band_of_a_period_is_the_interval_of_that_periods_mean() -> None:
    frame = _series()
    table = vu.resample_means(frame, "visit", "sbp", "None", "Month", level=0.95)
    assert list(table.columns) == ["visit", "sbp", "n", "ci_low", "ci_high"] and len(table) == 24
    january = frame.loc[(frame["visit"].dt.month == 1) & (frame["visit"].dt.year == 2024), "sbp"]
    half = stats.t.ppf(0.975, len(january) - 1) * january.std(ddof=1) / np.sqrt(len(january))
    first = table.iloc[0]
    assert first["n"] == 5 and first["sbp"] == pytest.approx(january.mean())
    assert first["ci_low"] == pytest.approx(january.mean() - half)
    assert first["ci_high"] == pytest.approx(january.mean() + half)
    # each period has its own width, where one half-width was drawn around every point
    widths = (table["ci_high"] - table["ci_low"]).dropna()
    assert widths.nunique() == len(widths) == 23
    former = stats.norm.ppf(0.975) * np.std(table["sbp"]) / np.sqrt(len(table))
    assert widths.median() / 2 > 4 * former
    # a period with a single value has a mean and no interval
    single = table[table["n"] == 1].iloc[0]
    assert single["visit"] == pd.Timestamp("2025-03-31") and pd.notna(single["sbp"])
    assert pd.isna(single["ci_low"]) and pd.isna(single["ci_high"])
    # a wider level gives a wider interval
    wider = vu.resample_means(frame, "visit", "sbp", "None", "Month", level=0.99)
    assert (wider["ci_high"] - wider["ci_low"]).iloc[0] > widths.iloc[0]


def test_a_period_without_a_value_breaks_the_line_and_equal_values_have_no_interval() -> None:
    """The rows of a period with no value were dropped: the line and the band ran from May to July over a June with
    no value, where the plot without the interval leaves a gap. Values that are all equal gave "95% CI 100 to 100"."""
    frame = _series().copy()
    frame = frame[~((frame["visit"].dt.month == 6) & (frame["visit"].dt.year == 2024))].copy()
    frame.loc[(frame["visit"].dt.month == 9) & (frame["visit"].dt.year == 2024), "sbp"] = 100.0
    table = vu.resample_means(frame, "visit", "sbp", "None", "Month")
    assert len(table) == 24
    june, september = table.iloc[5], table.iloc[8]
    assert june["visit"] == pd.Timestamp("2024-06-30") and june["n"] == 0
    assert pd.isna(june["sbp"]) and pd.isna(june["ci_low"])
    assert september["n"] == 5 and september["sbp"] == 100.0 and pd.isna(september["ci_low"])
    line, *bands = vu.mean_interval_figure(table, "visit", "sbp", "None", ["#0072B2"]).data
    # June keeps its place without a point, so the line breaks there
    assert len(line.x) == 24 and pd.isna(line.y[5]) and line.text[5] == ""
    assert line.text[8].endswith("n = 5, all values equal: no interval")
    # four runs of periods with an interval: before June, July and August, October to February, from April on
    assert [len(band.x) // 2 for band in bands] == [5, 2, 5, 9]


def test_the_interval_is_computed_within_each_group() -> None:
    frame = _series()
    table = vu.resample_means(frame, "visit", "sbp", "arm", "Month")
    assert list(table.columns) == ["arm", "visit", "sbp", "n", "ci_low", "ci_high"]
    rows = frame[(frame["arm"] == "b") & (frame["visit"] < "2024-02-01")]["sbp"]
    first = table[table["arm"] == "b"].iloc[0]
    assert first["n"] == len(rows) == 2
    half = stats.t.ppf(0.975, 1) * rows.std(ddof=1) / np.sqrt(2)
    assert first["ci_high"] - first["ci_low"] == pytest.approx(2 * half)


def test_the_figure_draws_a_band_where_there_is_an_interval() -> None:
    table = vu.resample_means(_series(), "visit", "sbp", "None", "Month")
    figure = vu.mean_interval_figure(
        table, "visit", "sbp", "None", ["#0072B2"], level=0.95, title="t"
    )
    line, *bands = figure.data
    assert line.mode == "lines+markers" and len(line.x) == 24
    # the month with one value splits the band in two runs, and its tooltip says why it has none
    assert [band.fill for band in bands] == ["toself", "toself"]
    assert [band.name for band in bands] == ["95% CI of the mean"] * 2
    assert [band.showlegend for band in bands] == [True, False]
    assert len(bands[0].x) + len(bands[1].x) == 2 * 23
    assert sum("no interval" in text for text in line.text) == 1
    assert figure.layout.yaxis.title.text == "Mean sbp"
    grouped = vu.mean_interval_figure(
        vu.resample_means(_series(), "visit", "sbp", "arm", "Month"),
        "visit",
        "sbp",
        "arm",
        ["#0072B2", "#D55E00"],
    )
    assert {trace.name for trace in grouped.data} == {
        "a",
        "b",
        "a: 95% CI of the mean",
        "b: 95% CI of the mean",
    }


def test_the_scale_is_set_by_the_means_and_the_intervals_of_three_values_or_more() -> None:
    """One period of two values (t = 12.7) set the scale, and flattened every other period into a fifth of the
    height. The axis holds every mean and every interval of three values or more; the interval of two values runs
    off the chart, and its limits are in its point's tooltip."""
    frame = _series().copy()
    february = (frame["visit"].dt.month == 2) & (frame["visit"].dt.year == 2024)
    frame = frame[~(february & (frame["visit"].dt.day > 2))].copy()  # two values that month
    frame.loc[(frame["visit"].dt.month == 2) & (frame["visit"].dt.year == 2024), "sbp"] = [
        80.0,
        120.0,
    ]
    table = vu.resample_means(frame, "visit", "sbp", "None", "Month")
    two = table.iloc[1]
    assert two["n"] == 2 and two["sbp"] == 100.0
    half = stats.t.ppf(0.975, 1) * np.std([80.0, 120.0], ddof=1) / np.sqrt(2)
    assert (two["ci_low"], two["ci_high"]) == (pytest.approx(100 - half), pytest.approx(100 + half))
    figure = vu.mean_interval_figure(table, "visit", "sbp", "None", ["#0072B2"])
    low, high = figure.layout.yaxis.range
    steady = table[table["n"] >= 3]
    assert len(steady) == 22
    assert low < table["sbp"].min() and table["sbp"].max() < high
    assert low < steady["ci_low"].min() and steady["ci_high"].max() < high
    # that period's interval is wider than the chart, and its tooltip gives its limits
    assert two["ci_low"] < low and high < two["ci_high"]
    assert figure.data[0].text[1] == (
        f"mean 100<br>95% CI {two['ci_low']:.4g} to {two['ci_high']:.4g}<br>n = 2"
    )
    assert "one from two values may run off the chart" in MEAN_INTERVAL_NOTE
    assert "or whose values are all equal, has a point and no interval" in MEAN_INTERVAL_NOTE


@pytest.fixture(scope="module")
def visualize(tmp_path_factory: pytest.TempPathFactory):
    previous = dp.DATA_ROOT
    dp.DATA_ROOT = str(tmp_path_factory.mktemp("data"))
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "figure_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    at.switch_page(nav.page_path("start")).run()
    at.button(key="start_sample").click().run()
    at.switch_page(nav.page_path("visualize")).run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    yield at
    dp.DATA_ROOT = previous


def _select(widgets, label: str, value: str) -> None:
    next(w for w in widgets if w.label == label).set_value(value)


def _labels(widgets) -> list[str]:
    return [w.label for w in widgets]


def test_the_line_plot_offers_the_interval_of_each_mean_only_for_means(visualize: AppTest) -> None:
    at = visualize
    _select(at.sidebar.selectbox, "Plot Category", "Time Series")
    at.run()
    _select(at.sidebar.selectbox, "Plot Type", "Line Plot")
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert "Add Confidence Interval" not in _labels(at.checkbox)
    assert "Add the confidence interval of each mean" not in _labels(
        at.checkbox
    )  # no aggregation: no mean
    _select(at.selectbox, "Aggregate", "Mean")
    at.run()
    box = next(c for c in at.checkbox if c.label == "Add the confidence interval of each mean")
    box.check().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert any(MEAN_INTERVAL_NOTE in str(c.value) for c in at.caption)
    assert "Confidence Level (%)" in _labels(at.slider)


def test_the_heat_map_offers_the_correction_with_its_reason(visualize: AppTest) -> None:
    at = visualize
    _select(at.sidebar.selectbox, "Plot Category", "Relationships")
    at.run()
    _select(at.sidebar.selectbox, "Plot Type", "Clustermap")
    at.run()
    grouping = next(s for s in at.selectbox if s.label == "Group Features by")
    assert (
        "Test between the sample groups" in grouping.options
        and "P-value (Sample Group)" not in grouping.options
    )
    _select(at.selectbox, "Group Samples by (Optional Color)", "sex")
    grouping.set_value("P-value (Sample Group)").run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    correction = next(s for s in at.selectbox if s.label == "Correction over the features")
    assert correction.value == "Benjamini-Hochberg (FDR)" and list(correction.options) == list(
        FEATURE_CORRECTIONS
    )
    assert list(next(s for s in at.selectbox if s.label == "Test").options) == list(FEATURE_TESTS)
    assert any(FEATURE_CORRECTION_NOTE in str(c.value) for c in at.caption)
    assert "Threshold on the adjusted p-value" in _labels(at.number_input)
    correction.set_value("None").run()
    assert "Threshold on the p-value" in _labels(at.number_input)
    assert "Statistical Test Method" not in _labels(at.selectbox)
