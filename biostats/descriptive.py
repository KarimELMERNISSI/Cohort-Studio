"""
Descriptive statistics with their intervals.

The confidence interval of a mean, computed in one place: the Analyze page's figure of group means and the Visualize
page's line of period means each computed their own, and disagreed for a single value (one drew "95% CI 150 to 150",
the other no interval).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

ArrayLike = Sequence[float] | np.ndarray | pd.Series

# An SD this small beside its mean is the rounding of equal values, not a variation: NumPy's SD of [0.1, 0.1, 0.1] is
# 1.7e-17, not 0, and the interval then read "0.1 to 0.1". Twelve digits is far finer than a measurement is recorded.
NO_VARIATION = 1e-12


def mean_interval_bounds(
    mean: ArrayLike | float, sd: ArrayLike | float, n: ArrayLike | float, level: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """
    The bounds of the confidence interval of a mean, from the sample's SD (n - 1 in its denominator) and its size:
    mean +/- t(1 - alpha / 2, n - 1) x SD / sqrt(n). Arrays of one shape, or single values.

    No interval (NaN bounds) for fewer than two values, and where the values do not vary (an SD of 0, or one at the
    level of rounding beside the mean, NO_VARIATION): an interval of no width would read as a mean known exactly,
    which a single participant, or values that are all equal, do not show. The interval takes the values as
    independent: several values of one participant make it too narrow.
    """
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")
    mean_a = np.asarray(mean, dtype=float)
    sd_a = np.asarray(sd, dtype=float)
    n_a = np.asarray(n, dtype=float)
    known = (n_a >= 2) & (sd_a > NO_VARIATION * np.abs(mean_a))
    with np.errstate(invalid="ignore", divide="ignore"):
        quantile = stats.t.ppf(1 - (1 - level) / 2, np.where(known, n_a - 1, np.nan))
        half = quantile * sd_a / np.sqrt(n_a)
    half = np.where(known, half, np.nan)
    return mean_a - half, mean_a + half


def mean_ci(values: ArrayLike, level: float = 0.95) -> tuple[float, int, float, float]:
    """
    The mean of the values present, their number, and the bounds of the mean's confidence interval
    (:func:`mean_interval_bounds`): ``(mean, n, low, high)``. The mean is NaN when no value is present; the bounds
    are NaN for fewer than two values and for values that do not vary.
    """
    numbers = np.asarray(pd.to_numeric(pd.Series(list(values)), errors="coerce"), dtype=float)
    numbers = numbers[~np.isnan(numbers)]
    n = int(numbers.size)
    if n == 0:
        return float("nan"), 0, float("nan"), float("nan")
    mean = float(numbers.mean())
    sd = float(numbers.std(ddof=1)) if n >= 2 else float("nan")
    low, high = mean_interval_bounds(mean, sd, n, level)
    return mean, n, float(low), float(high)


__all__ = ["NO_VARIATION", "mean_ci", "mean_interval_bounds"]
