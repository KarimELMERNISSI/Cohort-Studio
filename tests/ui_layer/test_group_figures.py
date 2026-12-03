"""
The figures of a group comparison (app_pages/group_figures.py, M5): one colour per group in every figure, one
height for a two-column grid, histograms as the percentage of each group, and a Q-Q plot of each group standardised
within the group. Before, they stretched to the full width with fixed heights, overlaid opaque histograms of raw
counts, and drew one Q-Q plot of the pooled residuals beside per-group normality checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app_pages.group_figures as gf


def _cohort() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    return pd.DataFrame(
        {
            "diabetes": ["No"] * 300 + ["Yes"] * 100,
            "hba1c": np.r_[rng.normal(5.4, 0.4, 300), rng.normal(7.5, 1.1, 100)],
        }
    )


def test_every_figure_gives_a_group_the_same_colour_and_the_same_height() -> None:
    df = _cohort()
    colors = gf.group_colors(gf.group_order(df, "diabetes"))
    box = gf.box_figure(df, "diabetes", "hba1c", significant_pairs=None)
    means = gf.means_figure(df, "diabetes", "hba1c")
    hist = gf.histogram_figure(df, "diabetes", "hba1c")
    qq = gf.qq_figure(df, "diabetes", "hba1c")
    assert box is not None
    assert [t.marker.color for t in box.data] == [colors["No"], colors["Yes"]]
    assert list(means.data[0].marker.color) == [colors["No"], colors["Yes"]]
    assert {t.name: t.marker.color for t in hist.data} == colors
    assert [t.marker.color for t in qq.data[:2]] == [colors["No"], colors["Yes"]]
    assert {f.layout.height for f in (box, means, hist, qq)} == {gf.HEIGHT}


def test_the_histograms_compare_groups_of_different_sizes() -> None:
    hist = gf.histogram_figure(_cohort(), "diabetes", "hba1c")
    assert all(t.histnorm == "percent" for t in hist.data) and hist.layout.barmode == "overlay"


def test_the_means_carry_their_95_percent_confidence_intervals() -> None:
    from scipy import stats

    df = _cohort()
    means = gf.means_figure(df, "diabetes", "hba1c")
    yes = df.loc[df["diabetes"] == "Yes", "hba1c"]
    half = stats.t.ppf(0.975, len(yes) - 1) * yes.std(ddof=1) / np.sqrt(len(yes))
    assert means.data[0].error_y.array[1] == pytest.approx(half)
    assert means.data[0].x[1] == "Yes<br>n = 100"


def test_a_group_of_one_value_has_its_mean_and_no_interval() -> None:
    """It drew a bar of no width, and its tooltip read "95% CI 150 to 150": a mean known exactly, from one
    participant. The interval is the one the line plot of Visualize draws (biostats.descriptive.mean_ci), which gave
    none for a single value."""
    df = pd.DataFrame(
        {
            "arm": ["a"] * 5 + ["b"] + ["c"] * 3,
            "sbp": [120.0, 131.0, 127.0, 140.0, 133.0, 150.0, 100.0, 100.0, 100.0],
        }
    )
    trace = gf.means_figure(df, "arm", "sbp").data[0]
    assert [x.split("<br>")[0] for x in trace.x] == ["a", "b", "c"]
    bars = list(trace.error_y.array)
    assert bars[0] > 0 and pd.isna(bars[1]) and pd.isna(bars[2])
    assert trace.text[0].startswith("mean 130<br>95% CI ")
    assert trace.text[1] == "mean 150<br>no interval: one value"
    assert trace.text[2] == "mean 100<br>no interval: all values equal"


def test_the_q_q_plot_standardises_each_group() -> None:
    qq = gf.qq_figure(_cohort(), "diabetes", "hba1c")
    for trace in qq.data[:2]:
        values = np.asarray(trace.y)
        assert values.mean() == pytest.approx(0, abs=1e-9) and values.std(ddof=1) == pytest.approx(
            1
        )
    assert qq.data[2].name == "normal"


def test_the_brackets_are_the_pairs_of_the_result_shown() -> None:
    """The brackets were pairwise Welch t-tests of the figure's own, under the summary table's correction (none at
    all with "None"): a figure marked b-c at p = 0.046 beside a Games-Howell table that gave it at 0.11."""
    table = pd.DataFrame(
        {
            "group_1": ["a", "a", "b"],
            "group_2": ["b", "c", "c"],
            "p_raw": [0.0043, 0.1766, 0.1112],
            "p_adj": [0.0043, 0.1766, 0.1112],
        }
    )
    assert gf.pairs_of_the_result(["a", "b", "c"], pairwise=table) == [(0, 1, 0.0043)]
    # the groups by their place in the box plot's order, the smallest p-value first
    both = table.assign(p_adj=[0.0043, 0.1766, 0.0009])
    assert gf.pairs_of_the_result(["c", "b", "a"], pairwise=both) == [
        (1, 0, 0.0009),
        (2, 1, 0.0043),
    ]
    # two groups: the test of the result card, whichever it is
    assert gf.pairs_of_the_result(["No", "Yes"], p_value=0.012) == [(0, 1, 0.012)]
    assert gf.pairs_of_the_result(["No", "Yes"], p_value=0.2) == []
    assert gf.pairs_of_the_result(["No", "Yes"], p_value=float("nan")) == []
    # three groups and no table (the comparison could not be computed): no bracket, never a test of the figure's own
    assert gf.pairs_of_the_result(["a", "b", "c"], p_value=0.001) == []
    assert gf.pairs_of_the_result(["a", "b", "c"], pairwise=table.assign(p_adj=np.nan)) == []


def test_the_brackets_read_in_both_themes_and_do_not_lie_on_each_other() -> None:
    """They were black with black labels, lost on the dark background, each pair on a level of its own 7% of the
    data's range apart: with three pairs each label lay on the bracket above it. The stars repeated the p-value."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    import utils.visualization_utils as vu

    # the neighbours side by side on the first level, the long span above them
    assert vu.bracket_levels([(0, 2, 0.001), (0, 1, 0.01), (1, 2, 0.02)]) == [
        (0, 1, 0.01, 0),
        (1, 2, 0.02, 0),
        (0, 2, 0.001, 1),
    ]
    df = pd.DataFrame(
        {"g": ["a"] * 20 + ["b"] * 20 + ["c"] * 20, "y": list(np.linspace(0, 10, 20)) * 3}
    )
    box = gf.box_figure(
        df, "g", "y", significant_pairs=[(0, 1, 0.0004), (1, 2, 0.012), (0, 2, 0.03)]
    )
    assert box is not None
    lines = [shape for shape in box.layout.shapes if shape.type == "line"]
    assert len(lines) == 9 and {shape.line.color for shape in lines} == {vu.BRACKET_COLOR}
    labels = list(box.layout.annotations)
    # the pairs of three groups carry the pairwise table's adjusted p-values, and each label says so: the figure is
    # exported without the caption that said it
    assert [label.text for label in labels] == [
        "adj. p < 0.001",
        "adj. p = 0.012",
        "adj. p = 0.030",
    ]
    two = gf.box_figure(df[df["g"] != "c"], "g", "y", significant_pairs=[(0, 1, 0.012)])
    assert two is not None and [label.text for label in two.layout.annotations] == ["p = 0.012"]
    assert all(
        label.font.color is None for label in labels
    )  # the figure's own text colour, in either theme
    assert len({label.y for label in labels}) == 2
    # the levels are far enough apart for a label: more than a tenth of the data's range here, where 7% was drawn
    low, high = sorted({label.y for label in labels})
    assert high - low > 0.1 * 10
    # each group's number of values under its name, where a white box under each box hid part of it
    assert list(box.layout.xaxis.ticktext) == ["a<br>n = 20", "b<br>n = 20", "c<br>n = 20"]
    # more pairs than the figure can carry: none is drawn, and the figure says so itself, above its highest value
    # (it is exported without the page's caption, and a figure without a bracket read as no pair under 0.05)
    many = [(0, 1, 0.01), (1, 2, 0.01), (0, 2, 0.01), (0, 3, 0.02), (1, 3, 0.02)]
    four_groups = [[1, 2], [2, 3], [3, 4], [4, 5]]
    for adjusted, expected in (
        (False, "5 pairs with p < 0.05<br>not drawn: see the table"),
        (True, "5 pairs with adj. p < 0.05<br>not drawn: see the table"),
    ):
        figure = go.Figure()
        drawn = vu.add_significance_annotations(figure, four_groups, many, adjusted=adjusted)
        assert drawn == 0 and not figure.layout.shapes
        (note,) = figure.layout.annotations
        assert note.text == expected and note.y > 5 and note.xref == "x domain"
    # in a row of plots, it stands in the plot of its variable
    grid = make_subplots(rows=1, cols=2)
    vu.add_significance_annotations(grid, four_groups, many, row=1, col=2)
    (note,) = grid.layout.annotations
    assert (note.xref, note.yref) == ("x2 domain", "y2")
    # Visualize's correction: the labels of adjusted p-values say "adj.", those of plain ones do not
    for adjusted, expected in ((False, "p = 0.020"), (True, "adj. p = 0.020")):
        figure = go.Figure()
        assert (
            vu.add_significance_annotations(
                figure, [[1, 2], [2, 3]], [(0, 1, 0.02)], adjusted=adjusted
            )
            == 1
        )
        assert [label.text for label in figure.layout.annotations] == [expected]
    # a pair marked just under 0.05 is not labelled "p = 0.050": the label takes the decimals that tell it from 0.05
    figure = go.Figure()
    vu.add_significance_annotations(figure, [[1, 2], [2, 3]], [(0, 1, 0.04996)])
    assert [label.text for label in figure.layout.annotations] == ["p = 0.04996"]


def test_the_brackets_follow_the_engines_pairwise_table() -> None:
    import utils.analysis_utils as au

    rng = np.random.default_rng(4)
    groups = {"a": rng.normal(0, 1, 25), "b": rng.normal(1.4, 1.6, 25), "c": rng.normal(0.2, 1, 25)}
    df = pd.DataFrame([(k, v) for k, values in groups.items() for v in values], columns=["g", "y"])
    table = au.perform_post_hoc(df, "g", "y", "Welch ANOVA")
    assert table is not None and set(table["method"]) == {"Games-Howell"}
    names = gf.group_order(df, "g")
    pairs = gf.pairs_of_the_result(names, pairwise=table)
    under = table[table["p_adj"] < 0.05].sort_values("p_adj")
    assert [(names[i], names[j]) for i, j, _ in pairs] == list(
        zip(under["group_1"], under["group_2"], strict=True)
    )
    assert [p for *_, p in pairs] == pytest.approx(list(under["p_adj"]))
    assert 0 < len(pairs) < 3  # some pairs are marked and some are not, in this draw
    box = gf.box_figure(df, "g", "y", significant_pairs=pairs)
    assert box is not None


def _card_script() -> None:
    import numpy as np

    from biostats.inference import compare_groups
    from ui.components import result_card

    rng = np.random.default_rng(2)
    groups = {"No": rng.normal(5.5, 0.4, 60), "Yes": rng.lognormal(2.0, 0.5, 45)}
    result_card(compare_groups(groups, kind="welch"), group_variable="diabetes")


def test_the_result_card_says_which_group_and_what_each_check_means() -> None:
    at = AppTest.from_function(_card_script, default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    text = " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)
    assert (
        "Normality, diabetes = No (n = 60)" in text and "Normality, diabetes = Yes (n = 45)" in text
    )
    assert "Not required: Welch's test allows the groups different variances." in text
