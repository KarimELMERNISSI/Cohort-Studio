"""
What the two test files of the missing-data scan's Monte Carlo p-value share (test_missing_scan_rules.py, at every
run; test_montecarlo_r_parity.py, against R): tables the scan draws, another library's draws of the same reference
set, and when two estimates of one exact p-value agree.
"""

from __future__ import annotations

from functools import cache
from math import sqrt

import numpy as np
from scipy import stats

from biostats.missing import MONTE_CARLO_REACHED, MONTE_CARLO_TABLES

# Tables of two columns, each as the rows of each level of a predictor and, of them, those where the target is
# missing: the first nine of tests/reference/r/make_montecarlo_fixtures.R, under the names it gives them (five levels
# of 40 rows; the sparse frame of test_missing_scan_rules.py; three tables of the tutorial cohort)
FIVE = (2, 3, 5, 10, 20)
TABLES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "five levels, an association": (FIVE, (2, 2, 1, 2, 1)),
    "five levels, just under 0.05": (FIVE, (0, 2, 1, 4, 1)),
    "five levels, just above 0.05": (FIVE, (2, 1, 1, 2, 2)),
    "five levels, a weak association": (FIVE, (1, 0, 1, 3, 3)),
    "five levels, no association": (FIVE, (1, 1, 1, 2, 3)),
    "ten levels, eight of one row": ((1,) * 8 + (96, 96), (1, 1, 0, 0, 0, 0, 0, 0, 27, 18)),
    "tutorial: nt_probnp_pg_ml by site": (
        (1, 2, 3, 2, 242, 244, 315, 397),
        (1, 1, 2, 0, 42, 37, 62, 53),
    ),
    "tutorial: hba1c_pct by site": (
        (1, 2, 2, 3, 242, 244, 315, 397),
        (1, 1, 0, 1, 60, 50, 78, 75),
    ),
    "tutorial: egfr_ml_min_1_73m2 by sex": ((1,) * 8 + (489, 709), (0,) * 8 + (28, 33)),
}

TAIL = float(stats.norm.sf(4))  # the chance beyond 4 standard errors, on one side


def counts(rows, missing) -> np.ndarray:
    """The table of two columns: for each level, the rows where the target is recorded, then where it is missing."""
    sizes, gaps = np.asarray(rows, dtype=np.int64), np.asarray(missing, dtype=np.int64)
    return np.column_stack([sizes - gaps, gaps])


@cache
def numpys(
    rows: tuple[int, ...], missing: tuple[int, ...], tables: int = 200_000, seed: int = 7
) -> tuple[float, float]:
    """
    The chi-square's Monte Carlo p-value of a table of two columns by another library and another algorithm than the
    engine's (SciPy's ``random_table``, Patefield's): with both margins fixed, the counts of one column over the
    levels are multivariate hypergeometric, which NumPy's ``Generator`` draws. Over ``tables`` random tables, the
    observed one counted with them and a tie within SciPy's 100 machine epsilons. Returns the p-value and its
    standard error. Computed once for a table (the tuples of ``TABLES``): several tests read it.
    """
    observed = counts(rows, missing)
    sizes = observed.sum(axis=1)
    expected = stats.contingency.expected_freq(observed).ravel()
    statistic = float(((observed.ravel() - expected) ** 2 / expected).sum())
    rng = np.random.default_rng(seed)
    reached, left = 0, tables
    while left:
        size = min(left, 50_000)
        column = rng.multivariate_hypergeometric(sizes, int(observed[:, 1].sum()), size=size)
        both = np.stack([sizes - column, column], axis=-1).reshape(size, -1)
        drawn = ((both - expected) ** 2 / expected).sum(axis=-1)
        reached += int((drawn >= statistic * (1 - 100 * np.finfo(float).eps)).sum())
        left -= size
    p = (1 + reached) / (tables + 1)
    return p, sqrt(p * (1 - p) / tables)


def meets(p: float, reference: float, its_error: float) -> bool:
    """
    Whether the engine's p-value ``p`` and a reference's estimate of the same exact p-value (``reference``, with its
    standard error) can be two estimates of one value. Exact in the tail: the engine's p-value is a count (k of the
    9,999 tables reach the statistic: binomial) or a place (the 500th such table is the L-th drawn: 500 plus a
    negative binomial). The count or the place must lie within that distribution's two tails of 4 standard errors'
    chance, taken at the reference less, and plus, 4 of its own standard errors.

    The normal rule, 4 standard errors of the difference, refuses one random table reaching the statistic where the
    exact p-value is 3 in a million: a chance of 3%.
    """
    low, high = max(reference - 4 * its_error, 0.0), min(reference + 4 * its_error, 1.0)
    # stopped at the 500th table that reaches the statistic: sooner under a larger exact p-value
    if p > 0.05:
        place = round(MONTE_CARLO_REACHED / p)
        beyond = place - MONTE_CARLO_REACHED
        not_too_soon = stats.nbinom.cdf(beyond, MONTE_CARLO_REACHED, high) >= TAIL
        not_too_late = low == 0 or stats.nbinom.sf(beyond - 1, MONTE_CARLO_REACHED, low) >= TAIL
        return bool(not_too_soon and not_too_late)
    # every table drawn: those that reach the statistic
    reached = round(p * (MONTE_CARLO_TABLES + 1)) - 1
    not_too_many = stats.binom.sf(reached - 1, MONTE_CARLO_TABLES, high) >= TAIL
    not_too_few = stats.binom.cdf(reached, MONTE_CARLO_TABLES, low) >= TAIL
    return bool(not_too_many and not_too_few)
