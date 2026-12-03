"""
The figures of a group comparison (Analyze > Hypothesis tests, the detailed view), built to be read side by side:
- the distribution of each group (box plot, with n and the brackets of the pairs the result above it gives under 0.05);
- the mean of each group with its 95% confidence interval;
- the histograms, as the percentage of each group, so that groups of different sizes compare;
- a normal Q-Q plot of each group, standardised within the group, which matches the normality check of each group
  in the result card.

One colour per group in every figure (the application's colour-blind-safe palette), the application's Plotly
template, and one height, so that a two-column grid stays readable on any screen. No Streamlit here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

import utils.visualization_utils as vu
from biostats.descriptive import mean_ci
from ui.theme import OKABE_ITO, PLOTLY_TEMPLATE_NAME, plotly_template

HEIGHT = 380
MARGIN = {"l": 55, "r": 20, "t": 60, "b": 50}


def group_order(df: pd.DataFrame, group: str) -> list[str]:
    """The groups in the order of the box plot (first appearance), as text."""
    return [str(g) for g in df[group].dropna().unique()]


def group_colors(levels: list[str]) -> dict[str, str]:
    return {level: OKABE_ITO[i % len(OKABE_ITO)] for i, level in enumerate(levels)}


def _values(df: pd.DataFrame, group: str, target: str) -> dict[str, np.ndarray]:
    key = df[group].astype(str)
    return {
        level: pd.to_numeric(df.loc[key == level, target], errors="coerce").dropna().to_numpy()
        for level in group_order(df, group)
    }


def pairs_of_the_result(
    levels: list[str],
    *,
    p_value: float | None = None,
    pairwise: pd.DataFrame | None = None,
    alpha: float = 0.05,
) -> list[tuple[int, int, float]]:
    """
    The brackets of the box plot, taken from the result shown above it, as ``(first group, second group, p)`` with the
    groups by their place in ``levels`` (the box plot's order): for two groups the p-value of the test in the result
    card; for three or more the adjusted p-values of the pairwise table (``group_1``, ``group_2``, ``p_adj``). Only
    the pairs under ``alpha``, the smallest p-value first.

    The brackets were computed apart, by pairwise Welch t-tests adjusted with the summary table's correction (not at
    all when that correction was "None"), whatever test the result used: a figure marked a pair at p = 0.046 that
    the Games-Howell table beside it gave at 0.11.
    """
    place = {level: i for i, level in enumerate(levels)}
    pairs: list[tuple[int, int, float]] = []
    if pairwise is not None and len(levels) > 2:
        for first, second, p in zip(
            pairwise["group_1"], pairwise["group_2"], pairwise["p_adj"], strict=True
        ):
            if str(first) in place and str(second) in place and pd.notna(p) and float(p) < alpha:
                pairs.append((place[str(first)], place[str(second)], float(p)))
    elif len(levels) == 2 and p_value is not None and pd.notna(p_value) and float(p_value) < alpha:
        pairs.append((0, 1, float(p_value)))
    return sorted(pairs, key=lambda pair: pair[2])


def _style(fig: go.Figure, title: str) -> go.Figure:
    plotly_template()
    fig.update_layout(
        template=PLOTLY_TEMPLATE_NAME,
        title={"text": title, "font": {"size": 15}, "x": 0.0, "xanchor": "left"},
        # the group variable is in the title: the legend needs no title, and sits on the right, clear of it
        legend={"title": {"text": ""}, "orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "right", "x": 1.0},
        height=HEIGHT,
        width=None,
        margin=MARGIN,
    )
    return fig


def box_figure(
    df: pd.DataFrame, group: str, target: str, *, significant_pairs=None, reference: float | None = None
) -> go.Figure | None:
    """Each group's distribution, its mean as a dashed line, the significance brackets and n under each box. The
    pairs of three groups or more carry adjusted p-values (``pairs_of_the_result``), and their brackets say so."""
    plotly_template()  # registered before the helper below names it
    levels = group_order(df, group)
    colors = group_colors(levels)
    fig = vu.create_boxplot_with_significance_streamlit(
        df=df,
        group_col=group,
        value_col=target,
        significant_pairs=significant_pairs or [],
        adjusted=len(levels) > 2,
        title="",
        y_label=target,
        palette=[colors[level] for level in levels],
        height=HEIGHT,
        width=None,
        font_family="Source Sans 3, Source Sans Pro, Segoe UI, sans-serif",
        font_size=13,
        template=PLOTLY_TEMPLATE_NAME,
    )
    if fig is None:
        return None
    if reference is not None:
        fig.add_hline(y=reference, line_dash="dash", line_color="#B42318")
    fig.update_xaxes(title=group)
    return _style(fig, f"{target} by {group}")


def means_figure(df: pd.DataFrame, group: str, target: str, *, reference: float | None = None) -> go.Figure:
    """
    The mean of each group with its 95% confidence interval (t distribution; biostats.descriptive.mean_ci, the
    interval the line plot of Visualize draws for a period). A group of one value, or whose values are all equal, has
    its mean and no interval: it drew a bar of no width, and its tooltip read "95% CI 150 to 150".
    """
    rows = []
    for level, values in _values(df, group, target).items():
        mean, n, low, high = mean_ci(values)
        rows.append((level, n, mean, low, high))
    colors = group_colors([r[0] for r in rows])
    said = [
        f"mean {mean:.3g}<br>95% CI {low:.3g} to {high:.3g}"
        if np.isfinite(low)
        else f"mean {mean:.3g}<br>no interval: {'one value' if n < 2 else 'all values equal'}"
        for _, n, mean, low, high in rows
    ]
    fig = go.Figure(
        go.Scatter(
            x=[f"{level}<br>n = {n}" for level, n, *_ in rows],
            y=[mean for _, _, mean, _, _ in rows],
            # no bar where there is no interval (a missing value draws none); in the brackets' grey, which reads on
            # the dark background (the default did not)
            error_y={
                "type": "data",
                "array": [high - mean if np.isfinite(high) else None for _, _, mean, _, high in rows],
                "thickness": 2,
                "width": 8,
                "color": vu.BRACKET_COLOR,
            },
            mode="markers",
            marker={"size": 12, "color": [colors[level] for level, *_ in rows]},
            text=said,
            hovertemplate="%{x}<br>%{text}<extra></extra>",
            showlegend=False,
        )
    )
    if reference is not None:
        fig.add_hline(y=reference, line_dash="dash", line_color="#B42318")
    fig.update_xaxes(title=group, range=[-0.6, len(rows) - 0.4])  # the groups inside the panel, not on its edges
    fig.update_yaxes(title=f"Mean {target}")
    return _style(fig, f"Mean {target} with 95% CI")


def histogram_figure(df: pd.DataFrame, group: str, target: str, *, reference: float | None = None) -> go.Figure:
    """Overlaid histograms as the percentage of each group, semi-transparent with outlines."""
    levels = group_order(df, group)
    frame = df[[group, target]].dropna().assign(**{group: lambda d: d[group].astype(str)})
    fig = px.histogram(
        frame,
        x=target,
        color=group,
        barmode="overlay",
        histnorm="percent",
        opacity=0.55,
        color_discrete_map=group_colors(levels),
        category_orders={group: levels},
    )
    fig.update_traces(marker_line_width=0.6, marker_line_color="white")
    if reference is not None:
        fig.add_vline(x=reference, line_dash="dash", line_color="#B42318")
    fig.update_yaxes(title="% of the group")
    return _style(fig, f"Histogram of {target} (% of each group)")


def qq_figure(df: pd.DataFrame, group: str, target: str) -> go.Figure:
    """A normal Q-Q plot of each group, standardised within the group: on the line when the group is normal."""
    fig = go.Figure()
    values = _values(df, group, target)
    colors = group_colors(list(values))
    low = high = 0.0
    for level, x in values.items():
        if len(x) < 3 or np.std(x, ddof=1) == 0:
            continue
        z = (x - np.mean(x)) / np.std(x, ddof=1)
        theoretical, ordered = stats.probplot(z, dist="norm", fit=False)
        low, high = min(low, float(theoretical.min())), max(high, float(theoretical.max()))
        fig.add_trace(
            go.Scatter(
                x=theoretical,
                y=ordered,
                mode="markers",
                name=f"{level} (n = {len(x)})",
                marker={"size": 5, "color": colors[level], "opacity": 0.7},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="normal",
            line={"color": "#5B7480", "dash": "dash"},
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(title="Normal quantiles")
    fig.update_yaxes(title="Standardised values")
    return _style(fig, f"Normal Q-Q plot of {target}, by {group}")


__all__ = [
    "HEIGHT",
    "box_figure",
    "group_colors",
    "group_order",
    "histogram_figure",
    "means_figure",
    "pairs_of_the_result",
    "qq_figure",
]
