"""The confidence interval of a mean, computed in one place (biostats.descriptive)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostats.descriptive import mean_ci, mean_interval_bounds


def test_the_interval_of_a_mean_is_the_t_interval_of_its_values() -> None:
    values = [142.0, 150.0, 131.0, 160.0, 138.0, 147.0]
    mean, n, low, high = mean_ci(values)
    expected = stats.t.interval(0.95, len(values) - 1, loc=np.mean(values), scale=stats.sem(values))
    assert (mean, n) == (pytest.approx(np.mean(values)), 6)
    assert (low, high) == (pytest.approx(expected[0]), pytest.approx(expected[1]))
    # another level, and values that are missing or not numbers left out
    wide = mean_ci([*values, None, float("nan"), "n/a"], level=0.99)
    expected = stats.t.interval(0.99, len(values) - 1, loc=np.mean(values), scale=stats.sem(values))
    assert wide[1] == 6 and (wide[2], wide[3]) == (
        pytest.approx(expected[0]),
        pytest.approx(expected[1]),
    )
    # two values: the interval exists and is very wide (t = 12.7)
    _, _, low, high = mean_ci([120.0, 130.0])
    assert high - low == pytest.approx(
        2 * stats.t.ppf(0.975, 1) * np.std([120.0, 130.0], ddof=1) / np.sqrt(2)
    )


def test_no_interval_for_one_value_nor_for_values_that_do_not_vary() -> None:
    """An interval of no width reads as a mean known exactly: the Analyze figure wrote "95% CI 150 to 150" for a
    group of one participant, where the line plot of Visualize gave no interval."""
    mean, n, low, high = mean_ci([150.0])
    assert (mean, n) == (150.0, 1) and np.isnan(low) and np.isnan(high)
    mean, n, low, high = mean_ci([100.0, 100.0, 100.0])
    assert (mean, n) == (100.0, 3) and np.isnan(low) and np.isnan(high)
    mean, n, low, high = mean_ci([])
    assert np.isnan(mean) and n == 0 and np.isnan(low) and np.isnan(high)


def test_equal_values_that_a_binary_number_rounds_have_no_interval() -> None:
    """ "No variation" was an SD of exactly 0, and NumPy's SD of equal values is not always 0: for 0.1 three times it
    is 1.7e-17, and the figure of the group means read "95% CI 0.1 to 0.1". An SD at the level of rounding is no
    variation; a small one around a mean of 0, or around a large mean, still is."""
    for values in ([0.1, 0.1, 0.1], [0.1] * 6, [123456.789] * 1000):
        assert np.std(values, ddof=1) > 0  # the case: equal values, and an SD that is not 0
        mean, n, low, high = mean_ci(values)
        assert mean == pytest.approx(values[0]) and n == len(values)
        assert np.isnan(low) and np.isnan(high)
    _, _, low, high = mean_ci([-0.001, 0.0, 0.001])
    assert low < 0 < high
    _, _, low, high = mean_ci([1e9 - 0.01, 1e9, 1e9 + 0.01])
    assert low < 1e9 < high


def test_the_bounds_take_arrays_and_one_rule_serves_both_figures() -> None:
    table = pd.DataFrame(
        {"mean": [10.0, 20.0, 30.0, 40.0], "sd": [2.0, float("nan"), 0.0, 3.0], "n": [5, 1, 4, 2]}
    )
    low, high = mean_interval_bounds(table["mean"], table["sd"], table["n"])
    assert not np.isnan(low[0]) and np.isnan(low[1]) and np.isnan(low[2]) and not np.isnan(low[3])
    assert (high[0] - low[0]) / 2 == pytest.approx(stats.t.ppf(0.975, 4) * 2.0 / np.sqrt(5))
    with pytest.raises(ValueError, match="level"):
        mean_interval_bounds(1.0, 1.0, 5, level=1.0)
