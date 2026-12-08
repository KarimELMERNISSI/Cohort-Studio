"""
The missing-data scan's Monte Carlo p-value against R.

- ``stats::chisq.test``: Pearson's statistic and its chi-square approximation, and the p-value R simulates from
  random tables with the table's margins (Patefield's algorithm, the observed table counted with them), over
  1,000,000 tables. R's random numbers are not NumPy's, so the two p-values are two estimates of one exact value: they
  agree within their Monte Carlo errors, the application's over 9,999 tables, or over the tables drawn until the 500th
  reaches the statistic.
- ``MChtest::MCbound("BC")``: the valid p-value at each point where a drawing can end when it stops at the 500th
  random table that reaches the statistic, or at 9,999 tables (Besag and Clifford 1991; Fay, Kim and Hachey 2007).
  The application's rule gives the same p-value at each of the 10,000 points, and at each of the 1,000 points of
  a small boundary of the same rule (50 tables to reach, 999 at most), which R computes first.

The reference values come from tests/reference/r/make_montecarlo_fixtures.R, run by the manual workflow
.github/workflows/r-fixtures.yml; until they are in tests/reference/fixtures/montecarlo these tests are skipped.
Once they are there, a boundary that R did not compute fails its test with R's reason: it is not skipped.
What holds at every run is in test_missing_scan_rules.py: SciPy's own Monte Carlo test to the bit, NumPy's draws of
the same tables, the exact p-value of a small table, and the error rate of the rule to stop.
"""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostats.missing import (
    MONTE_CARLO_REACHED,
    MONTE_CARLO_TABLES,
    _drawn,
    _monte_carlo_p,
    _sequential_p,
)
from tests import montecarlo_reference as mc

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "reference"
    / "fixtures"
    / "montecarlo"
    / "montecarlo_reference.json"
)

pytestmark = pytest.mark.skipif(
    not REFERENCE.is_file(),
    reason="R reference values not generated yet (run the 'R reference fixtures' workflow)",
)


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def _counts(case: dict[str, Any]) -> np.ndarray:
    rows, missing = (
        np.array(case["rows"], dtype=np.int64),
        np.array(case["missing"], dtype=np.int64),
    )
    return np.column_stack([rows - missing, missing])


def test_pearsons_statistic_and_its_approximation_match_r(reference: dict[str, Any]) -> None:
    """
    SciPy's ``chi2_contingency``, which the scan runs on a table that is not sparse, against R's ``chisq.test``: the
    statistic, the degrees of freedom and the approximation. (The statistic a drawing compares with is the engine's
    own, held by the exact enumeration of test_missing_scan_rules.py.)
    """
    assert len(reference["tables"]) >= 10
    # the tables NumPy's draws are compared on at every run are R's, under the same names
    theirs = {
        case["name"]: (tuple(case["rows"]), tuple(case["missing"])) for case in reference["tables"]
    }
    assert mc.TABLES.items() <= theirs.items()
    for case in reference["tables"]:
        result = stats.chi2_contingency(_counts(case), correction=False)
        assert result.statistic == pytest.approx(float(case["statistic"]), rel=1e-10), case["name"]
        assert result.dof == int(case["df"]), case["name"]
        assert result.pvalue == pytest.approx(float(case["p_approximation"]), rel=1e-8), case[
            "name"
        ]


def test_a_drawn_p_value_meets_the_one_r_simulates(reference: dict[str, Any]) -> None:
    """
    Two estimates of one exact p-value (``meets``): the application's p-value is a count of the 9,999 tables, or the
    place of the 500th that reaches the statistic, and must lie within the two tails of 4 standard errors' chance of
    that count's or that place's distribution, taken at R's p-value less, and plus, 4 of its own standard errors.
    """
    for case in reference["tables"]:
        counts = _counts(case)
        # each of them is a table the scan draws: larger than 2x2, and failing Cochran's rule
        assert _drawn(counts.shape, stats.contingency.expected_freq(counts)), case["name"]
        p = _monte_carlo_p(pd.DataFrame(counts))
        r, tables = float(case["p_simulated"]), int(case["tables_drawn"])
        assert tables >= 1_000_000
        assert mc.meets(p, r, sqrt(r * (1 - r) / tables)), (case["name"], p, r)


@pytest.mark.parametrize(
    ("key", "tables", "reached"),
    [("boundary_small", 999, 50), ("boundary", MONTE_CARLO_TABLES, MONTE_CARLO_REACHED)],
)
def test_the_p_value_where_a_drawing_ends_is_the_one_mchtest_gives(
    reference: dict[str, Any], monkeypatch: pytest.MonkeyPatch, key: str, tables: int, reached: int
) -> None:
    """
    At every point of the boundary R computed: the application's own (500 tables to reach, 9,999 at most) and a small
    one of the same rule, computed first so that a comparison exists if the large one runs out of time. A boundary
    that is not in R's file fails here with the reason R recorded: skipped, the comparison was lost without a sign.
    """
    boundary = reference.get(key)
    if not boundary:
        pytest.fail(
            f"the R run did not compute MChtest's boundary ({key}): "
            f"{reference.get(f'{key}_error', 'no reason recorded')}"
        )
    assert (int(boundary["Nmax"]), int(boundary["Smax"])) == (tables, reached)
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_TABLES", tables)
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_REACHED", reached)
    ends = {
        (int(s), int(n)): float(p)
        for s, n, p in zip(boundary["S"], boundary["N"], boundary["p_value"], strict=True)
    }
    # stopped at the last table to reach the statistic (for the application's boundary, the 500th to the 9,999th
    # drawn); or every table drawn with fewer of them reaching it
    stopped = {(reached, n) for n in range(reached, tables + 1)}
    drew_all = {(k, tables) for k in range(reached)}
    assert set(ends) == stopped | drew_all and len(ends) == tables + 1
    for (s, n), p in ends.items():
        assert _sequential_p(s, n) == pytest.approx(p, rel=1e-8, abs=1e-12), (s, n)
