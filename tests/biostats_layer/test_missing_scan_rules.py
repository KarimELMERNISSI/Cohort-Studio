"""
The missing-data scan's rules for what a predictor is compared by, and its list of what it did not test. A date was
crossed as one level per day (on the tutorial, hf_phenotype by enrol_date read p = 6 x 10^-7 over 727 days, where the
times differ by 4 days, p = 0.94); an identifier as one level per row, whose chi-square equals the number of rows
whatever the target; a sparse table larger than 2x2 had the chi-square's approximation, whose p-values do not hold
there (too small or too large); and a test left out was counted, never named.
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostats import RANDOM_STATE
from biostats.missing import (
    GAPS,
    MONTE_CARLO_CELLS,
    MONTE_CARLO_TABLES,
    MONTE_CARLO_TEST,
    NOT_TESTED_REASONS,
    VALUES,
    NotTested,
    ScanResult,
    _monte_carlo_p,
    scan_missingness_dependencies,
)


def _later_gaps(n: int = 400, seed: int = 3) -> pd.DataFrame:
    """A visit date over 400 days (each day once) and a laboratory value missing more often in the later rows."""
    rng = np.random.default_rng(seed)
    visit = pd.Series(pd.date_range("2022-01-01", periods=n, freq="D")).sample(
        frac=1, random_state=seed
    )
    visit = visit.reset_index(drop=True)
    later = (visit - visit.min()).dt.days.to_numpy() / n
    lab = rng.normal(size=n)
    lab[rng.random(n) < 0.6 * later] = np.nan
    return pd.DataFrame({"visit": visit, "lab": lab})


def _row(result: ScanResult, predictor: str) -> pd.Series:
    table = result.table
    return table[
        (table["Predictor Variable"] == predictor) & (table["Dependency Type"] == VALUES)
    ].iloc[0]


def test_a_date_is_compared_as_a_time() -> None:
    """In days, by the rule of the numeric variables, its direction in time and by how many days."""
    df = _later_gaps()
    result = scan_missingness_dependencies(df, targets=["lab"], correction="none")
    row = _row(result, "visit")
    assert row["Test Used"] == "Welch's t-test" and row["P-Value"] < 0.001
    assert row["Direction"].startswith("later mean of visit, by ")
    assert row["Direction"].endswith(" days, in the rows where lab is missing")
    assert row["Effect"].startswith("d = ")
    # the same days, so the same test: Welch's t-test on the days after the earliest
    days = (df["visit"] - df["visit"].min()).dt.days
    gaps = df["lab"].isna()
    welch = stats.ttest_ind(days[gaps], days[~gaps], equal_var=False)
    assert row["P-Value"] == pytest.approx(float(welch.pvalue), rel=1e-12)
    later = days[gaps].mean() - days[~gaps].mean()
    assert f", by {round(later):,} days, " in row["Direction"]
    # with a time zone, the same times
    zoned = df.assign(visit=df["visit"].dt.tz_localize("UTC"))
    again = _row(scan_missingness_dependencies(zoned, targets=["lab"], correction="none"), "visit")
    assert again["P-Value"] == row["P-Value"] and again["Direction"] == row["Direction"]


def test_a_date_by_ranks_says_which_dates_come_more_often() -> None:
    df = _later_gaps()
    result = scan_missingness_dependencies(
        df, targets=["lab"], correction="none", test_preference="nonparametric"
    )
    row = _row(result, "visit")
    assert row["Test Used"] == "Mann-Whitney U" and row["Effect"].startswith("rank-biserial r = ")
    assert row["Direction"] == "later dates of visit more often in the rows where lab is missing"


@pytest.mark.parametrize(
    ("hours", "direction"),
    [
        (10, "later mean of when, by less than a day, in the rows where lab is missing"),
        (30, "later mean of when, by 1 day, in the rows where lab is missing"),
        (-30, "earlier mean of when, by 1 day, in the rows where lab is missing"),
        (72, "later mean of when, by 3 days, in the rows where lab is missing"),
    ],
)
def test_a_dates_direction_gives_its_days_in_words(hours: int, direction: str) -> None:
    """
    The same 60 days in both groups, those where lab is missing moved by ``hours``: the means differ by that. The days
    come before the rows, which the target names: on the tutorial, the eight rows of enrol_date ran to 71 to 84
    characters, where the column shows about 65, and each lost its days.
    """
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(60), unit="D")
    when = pd.Series([*(days + pd.Timedelta(hours=hours)), *days])
    lab = np.r_[np.full(60, np.nan), np.arange(60.0)]
    df = pd.DataFrame({"when": when, "lab": lab})
    row = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "when")
    assert row["Test Used"] == "Welch's t-test" and row["Direction"] == direction


def test_dates_held_as_text_are_not_read_here() -> None:
    """biostats reads no text: the same dates written as text are 400 different values among 400, an identifier."""
    df = _later_gaps()
    as_text = df.assign(visit=df["visit"].dt.strftime("%d/%m/%Y"))
    result = scan_missingness_dependencies(as_text, targets=["lab"], correction="none")
    assert result.table.empty and result.n_tests == 0
    [left] = result.not_tested
    assert (left.predictor, left.reason, left.distinct, left.recorded) == (
        "visit",
        "identifier",
        400,
        400,
    )
    # read by the caller, they are compared as times, and their gaps stay the frame's
    read = scan_missingness_dependencies(
        as_text,
        targets=["lab"],
        correction="none",
        dates={"visit": pd.to_datetime(as_text["visit"], format="%d/%m/%Y")},
    )
    assert (
        _row(read, "visit")["P-Value"]
        == _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "visit")[
            "P-Value"
        ]
    )


def test_the_dates_given_are_dates_on_the_frame() -> None:
    df = _later_gaps()
    with pytest.raises(ValueError, match="visit"):
        scan_missingness_dependencies(df, targets=["lab"], dates={"visit": df["visit"].astype(str)})
    with pytest.raises(ValueError, match="visit"):
        scan_missingness_dependencies(
            df, targets=["lab"], dates={"visit": df["visit"].reset_index(drop=True).iloc[1:]}
        )


def test_a_value_that_is_not_a_date_is_missing_for_the_value_tests_only() -> None:
    """The caller's reading leaves 20 values unread: they are not compared, and the gaps of the column stay its own."""
    df = _later_gaps(200)
    df["visit_text"] = df["visit"].dt.strftime("%Y-%m-%d")
    df.loc[:19, "visit_text"] = "unknown"
    dates = pd.to_datetime(df["visit_text"], format="%Y-%m-%d", errors="coerce")
    result = scan_missingness_dependencies(
        df.drop(columns="visit"), targets=["lab"], correction="none", dates={"visit_text": dates}
    )
    row = _row(result, "visit_text")
    assert row["n_missing"] + row["n_observed"] == 180
    # the column has no gap of its own: no test of its gaps with the target's
    assert not (result.table["Dependency Type"] == GAPS).any()


def test_an_identifier_is_not_tested_and_is_named() -> None:
    """300 identifiers, 10 of them on two rows: 300 different values among 310 recorded."""
    rng = np.random.default_rng(8)
    ids = [f"ID-{i:04d}" for i in range(1, 301)] + [f"ID-{i:04d}" for i in range(1, 11)]
    lab = rng.normal(size=310)
    lab[rng.random(310) < 0.3] = np.nan
    df = pd.DataFrame({"patient_id": ids, "x": rng.normal(size=310), "lab": lab})
    result = scan_missingness_dependencies(df, targets=["lab"], correction="fdr_bh")
    assert list(result.table["Predictor Variable"]) == ["x"] and result.n_tests == 1
    [left] = result.not_tested
    assert (left.target, left.predictor, left.dependency, left.reason) == (
        "lab",
        "patient_id",
        VALUES,
        "identifier",
    )
    assert (left.distinct, left.recorded) == (300, 310) and result.n_skipped == 1


def test_an_identifier_is_more_different_values_than_half_the_recorded_ones() -> None:
    """100 levels of two rows each among 200 are tested (a table of levels); one level more, and they are not."""
    rng = np.random.default_rng(9)
    levels = pd.Series([f"L{i:03d}" for i in range(100)] * 2)
    lab = rng.normal(size=200)
    lab[rng.random(200) < 0.3] = np.nan
    half = scan_missingness_dependencies(
        pd.DataFrame({"level": levels, "lab": lab}), targets=["lab"], correction="none"
    )
    assert half.n_tests == 1 and not half.not_tested
    levels[0] = "L100"
    more = scan_missingness_dependencies(
        pd.DataFrame({"level": levels, "lab": lab}), targets=["lab"], correction="none"
    )
    assert more.n_tests == 0 and [n.reason for n in more.not_tested] == ["identifier"]
    # a number is never an identifier: a sequential number keeps its comparison of means
    numbered = scan_missingness_dependencies(
        pd.DataFrame({"number": np.arange(200.0), "lab": lab}), targets=["lab"], correction="none"
    )
    assert numbered.n_tests == 1


def test_an_identifier_is_named_whatever_the_targets_gaps() -> None:
    """
    The identifier rule comes before the size of the groups: with a target missing in 3 rows only (fewer than 5), the
    identifier is still named as one, so that the note says it of every target.
    """
    rng = np.random.default_rng(10)
    lab = rng.normal(size=300)
    lab[rng.random(300) < 0.3] = np.nan
    rare = rng.normal(size=300)
    rare[:3] = np.nan
    ids = [f"ID-{i:04d}" for i in range(300)]
    df = pd.DataFrame({"patient_id": ids, "lab": lab, "rare": rare})
    result = scan_missingness_dependencies(df, targets=["lab", "rare"], predictors=["patient_id"])
    assert [(n.target, n.reason) for n in result.not_tested if n.dependency == VALUES] == [
        ("lab", "identifier"),
        ("rare", "identifier"),
    ]


def _sparse(seed: int = 4) -> pd.DataFrame:
    """Two large levels and eight levels of one row: expected counts below 1, where the chi-square's approximation
    does not hold."""
    rng = np.random.default_rng(seed)
    site = np.array(["north"] * 96 + ["south"] * 96 + [f"r{i}" for i in range(1, 9)])
    lab = rng.normal(size=200)
    lab[rng.random(200) < 0.25] = np.nan
    return pd.DataFrame({"site": site, "lab": lab})


def test_a_sparse_table_has_a_monte_carlo_p_value_that_does_not_move() -> None:
    df = _sparse()
    row = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "site")
    assert row["Test Used"] == MONTE_CARLO_TEST
    assert row["Test Used"].startswith("Chi-square test, Monte Carlo p-value (9,999 tables, seed ")
    # the seed alone draws other tables: the file says that the table's counts seed them too
    assert row["Test Used"].endswith(f"seed {RANDOM_STATE} with the table's counts)")
    p = row["P-Value"]
    assert 0.0001 <= p <= 1 and round(p * 10_000) == pytest.approx(p * 10_000, abs=1e-6)
    assert row["Effect"].startswith("Cramer's V (bias-corrected) = ")
    # the same table, whatever the order of the rows or the names of the columns: the same p-value
    again = scan_missingness_dependencies(df, targets=["lab"], correction="none")
    shuffled = df.sample(frac=1, random_state=11).reset_index(drop=True)
    renamed = df.rename(columns={"site": "centre", "lab": "assay"})
    assert _row(again, "site")["P-Value"] == p
    assert _row(scan_missingness_dependencies(shuffled, targets=["lab"]), "site")["P-Value"] == p
    assert _row(scan_missingness_dependencies(renamed, targets=["assay"]), "centre")["P-Value"] == p


def _levels(sizes: list[int], gaps: list[int]) -> pd.DataFrame:
    """A predictor whose levels hold ``sizes`` rows, and a target missing in ``gaps`` of each level's rows."""
    level: list[str] = []
    lab: list[float] = []
    for i, (size, missing) in enumerate(zip(sizes, gaps, strict=True)):
        level += [f"level_{i}"] * size
        lab += [np.nan] * missing + [1.0] * (size - missing)
    return pd.DataFrame({"level": level, "lab": lab})


def test_each_table_draws_its_own_random_tables() -> None:
    """
    The random tables are drawn from the application's seed and the table's own counts. Two tables with the same
    margins in the same order and the same statistic, neither a reordering of the other's rows (4, 6 and 10 of the 10,
    40 and 50 rows missing, against 0, 10 and 10: the same sum of a^2 / r; four levels of one row recorded in both),
    draw other tables. Drawn from the application's seed alone, they drew the same 9,999 tables and shared one Monte
    Carlo error.
    """
    sizes = [10, 40, 50, 1, 1, 1, 1]
    first, other = (
        _row(
            scan_missingness_dependencies(_levels(sizes, gaps), targets=["lab"], correction="none"),
            "level",
        )
        for gaps in ([4, 6, 10, 0, 0, 0, 0], [0, 10, 10, 0, 0, 0, 0])
    )
    assert first["Test Used"] == other["Test Used"] == MONTE_CARLO_TEST
    assert first["Effect"] == other["Effect"]
    assert first["P-Value"] != other["P-Value"]


def test_a_tables_p_value_does_not_depend_on_the_names_of_its_levels() -> None:
    """A level renamed to sort elsewhere puts the table's rows in another order: the same table, the same p-value."""
    df = _sparse()
    renamed = df.assign(site=df["site"].replace({"north": "zz_north", "r1": "a_r1"}))
    first = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "site")
    again = _row(scan_missingness_dependencies(renamed, targets=["lab"], correction="none"), "site")
    assert first["Test Used"] == MONTE_CARLO_TEST and again["P-Value"] == first["P-Value"]


def _exact_p(rows: list[int], missing: list[int]) -> float:
    """
    The exact conditional p-value of Pearson's statistic for a table of two columns: every table with the margins of
    ``rows`` (each level's rows) and ``missing`` (of them, where the target is missing) enumerated with its
    hypergeometric probability, those at least as far from independence as the observed one summed.
    """
    total, gaps = sum(rows), sum(missing)
    share = gaps / total

    def pearson(cells: tuple[int, ...]) -> float:
        return sum(
            (k - r * share) ** 2 / (r * share)
            + ((r - k) - r * (1 - share)) ** 2 / (r * (1 - share))
            for r, k in zip(rows, cells, strict=True)
        )

    observed = pearson(tuple(missing))
    p = 0.0
    for cells in itertools.product(*(range(r + 1) for r in rows)):
        if sum(cells) == gaps and pearson(cells) >= observed - 1e-9:
            p += np.prod([comb(r, k) for r, k in zip(rows, cells, strict=True)]) / comb(total, gaps)
    return float(p)


def test_a_drawn_p_value_meets_the_exact_one() -> None:
    """
    A table of five levels, 40 rows: its exact p-value, every table with its margins enumerated, is 0.0075. The drawn
    one meets it within 4 Monte Carlo standard errors (0.0009 each); drawn otherwise it does not: the other tail gave
    0.9948, two tails 0.0130 and the statistic without its expected counts 0.0367. The value itself is held: a release
    of NumPy or SciPy that drew other tables would move the p-values the CHANGELOG gives.
    """
    rows, missing = [2, 3, 5, 10, 20], [2, 2, 1, 2, 1]
    table = pd.DataFrame(
        {False: [r - k for r, k in zip(rows, missing, strict=True)], True: missing},
        index=[f"level_{i}" for i in range(len(rows))],
    )
    exact = _exact_p(rows, missing)
    assert exact == pytest.approx(0.0075, abs=5e-5)
    drawn = _monte_carlo_p(table)
    standard_error = np.sqrt(exact * (1 - exact) / MONTE_CARLO_TABLES)
    assert abs(drawn - exact) <= 4 * standard_error
    # (1 + k) / (B + 1): a count of 10,000ths, from the seed and the table's counts
    assert drawn == pytest.approx(0.0065, abs=1e-12)
    assert _row(
        scan_missingness_dependencies(_sparse(), targets=["lab"], correction="none"), "site"
    )["P-Value"] == pytest.approx(0.3476, abs=1e-12)


def test_the_tables_are_drawn_in_batches_of_bounded_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """MONTE_CARLO_TABLES tables in all, by Patefield's algorithm, and no batch of more than MONTE_CARLO_CELLS cells."""
    drawn: list[tuple[int, int, str]] = []
    draw = stats.random_table.rvs

    def spy(row, col, *, size, method, random_state):
        drawn.append((size, len(row) * len(col), method))
        return draw(row, col, size=size, method=method, random_state=random_state)

    monkeypatch.setattr(stats.random_table, "rvs", spy)
    sizes = [20] * 3 + [1] * 97  # 100 levels, 200 cells: 1,000 tables a batch
    table = pd.DataFrame({False: [s - s // 4 for s in sizes], True: [s // 4 for s in sizes]})
    _monte_carlo_p(table)
    assert sum(size for size, _, _ in drawn) == MONTE_CARLO_TABLES
    assert max(size * cells for size, cells, _ in drawn) <= MONTE_CARLO_CELLS
    assert len(drawn) == 10 and {method for _, _, method in drawn} == {"patefield"}


def test_a_reason_not_to_test_is_one_the_page_has_words_for() -> None:
    with pytest.raises(ValueError, match="unknown reason 'too_few'"):
        NotTested("lab", "site", VALUES, "too_few")  # type: ignore[arg-type]


def test_a_table_of_many_levels_has_a_p_value_that_does_not_depend_on_the_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    About 570 levels among 2,000 rows: left to choose, SciPy draws such a table by Boyett's algorithm, whose tables
    depend on the batch (this table: 0.666 in batches of 1,000 tables, 0.6593 in one). Patefield's, named, draws the
    same tables in any batch (0.6728 in both).
    """
    rng = np.random.default_rng(2)
    code = rng.integers(0, 600, size=2_000).astype(str)
    lab = rng.normal(size=2_000)
    lab[rng.random(2_000) < 0.2] = np.nan
    df = pd.DataFrame({"code": code, "lab": lab})
    first = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "code")
    assert first["Test Used"] == MONTE_CARLO_TEST
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_CELLS", 10_000)  # 8 tables a batch
    again = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "code")
    assert again["P-Value"] == first["P-Value"]


def _table_of(sizes: list[int], gaps: int) -> pd.DataFrame:
    """A predictor whose levels hold ``sizes`` rows and a target missing in ``gaps`` rows: its expected counts."""
    level = np.repeat([f"level_{i}" for i in range(len(sizes))], sizes)
    rng = np.random.default_rng(12)
    lab = rng.normal(size=len(level))
    lab[rng.permutation(len(level))[:gaps]] = np.nan
    return pd.DataFrame({"level": level, "lab": lab})


@pytest.mark.parametrize(
    ("sizes", "gaps", "drawn"),
    [
        ([60, 60, 60, 60], 40, False),  # every expected count 8 or more
        ([60, 60, 60, 20], 40, False),  # 1 cell in 8 below 5 (4.0), none below 1: 12.5 %
        ([80, 80, 20, 20], 40, True),  # 2 cells in 8 below 5: 25 %
        ([300, 300, 300, 95, 5], 100, True),  # 2 cells in 10 below 5 (20 %), but one below 1 (0.5)
        (
            [330, 330, 300, 20, 20],
            100,
            False,
        ),  # 2 cells in 10 below 5 (2.0): a fifth exactly, none below 1
    ],
)
def test_cochrans_rule_chooses_the_p_value_of_a_larger_table(
    sizes: list[int], gaps: int, drawn: bool
) -> None:
    df = _table_of(sizes, gaps)
    row = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "level")
    table = pd.crosstab(df["level"], df["lab"].isna())
    if drawn:
        assert row["Test Used"] == MONTE_CARLO_TEST
    else:
        assert row["Test Used"] == "Chi-square test"
        assert row["P-Value"] == stats.chi2_contingency(table, correction=False).pvalue


def test_a_sparse_2x2_table_keeps_fishers_exact_test() -> None:
    df = _table_of([190, 10], 20)  # an expected count of 1 where the 10 rows are missing
    row = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "level")
    table = pd.crosstab(df["level"], df["lab"].isna())
    assert row["Test Used"] == "Fisher's exact test"
    assert row["P-Value"] == stats.fisher_exact(table).pvalue


def test_a_mann_whitney_row_gives_the_side_of_the_ranks() -> None:
    """
    Eleven low values and one very high one where lab is missing: the ranks are lower (r = -0.71, medians 41 against
    50) and the mean is higher. The row read "d = 1.08" and "higher mean of x", against the test it ran.
    """
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(50, 5, n)
    lab = rng.normal(size=n)
    gaps = np.arange(n) < 12
    x[gaps] = np.r_[rng.normal(42, 2, 11), 400.0]
    lab[gaps] = np.nan
    row = _row(
        scan_missingness_dependencies(
            pd.DataFrame({"x": x, "lab": lab}), targets=["lab"], correction="none"
        ),
        "x",
    )
    assert row["Test Used"] == "Mann-Whitney U"
    assert row["Effect"] == "rank-biserial r = -0.71"
    assert row["Direction"] == "lower values of x more often in the rows where lab is missing"


def test_a_variable_of_one_value_is_not_tested() -> None:
    """It read "Welch's t-test" with no p-value, counted as p = 1: Bonferroni multiplied the other p-values by 2."""
    rng = np.random.default_rng(6)
    lab = rng.normal(size=200)
    lab[:50] = np.nan
    df = pd.DataFrame({"constant": 7.0, "x": rng.normal(size=200), "lab": lab})
    result = scan_missingness_dependencies(df, targets=["lab"], correction="bonferroni")
    assert result.n_tests == 1 and list(result.table["Predictor Variable"]) == ["x"]
    assert result.table["P-Value (Adj)"].iloc[0] == result.table["P-Value"].iloc[0]
    [left] = result.not_tested
    assert (left.predictor, left.reason, left.recorded) == ("constant", "single_value", 200)
    # as text too
    text = df.assign(constant="same")
    assert [n.reason for n in scan_missingness_dependencies(text, targets=["lab"]).not_tested] == [
        "single_value"
    ]


def test_a_test_without_a_p_value_or_that_fails_is_named_by_its_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    lab = rng.normal(size=100)
    lab[:30] = np.nan
    df = pd.DataFrame({"x": rng.normal(size=100), "lab": lab})
    monkeypatch.setattr(
        "biostats.missing._numeric_test", lambda *args: ("Welch's t-test", float("nan"))
    )
    result = scan_missingness_dependencies(df, targets=["lab"])
    assert result.n_tests == 0 and result.table.empty
    [left] = result.not_tested
    assert (left.reason, left.n_missing, left.n_observed) == ("no_p_value", 30, 70)

    def fails(*args):
        raise ZeroDivisionError("a message that may hold a value: 41.3")

    monkeypatch.setattr("biostats.missing._numeric_test", fails)
    [left] = scan_missingness_dependencies(df, targets=["lab"]).not_tested
    assert (left.reason, left.error) == ("error", "ZeroDivisionError")
    assert "41.3" not in repr(left)


def test_a_row_of_two_variables_gaps_counts_the_targets_groups() -> None:
    """a is missing in 30 rows and b in 50: the row compares the 30 rows where a is missing with the 170 others."""
    index = np.arange(200)
    df = pd.DataFrame(
        {
            "a": np.where(index < 30, np.nan, 1.0),
            "b": np.where((index >= 10) & (index < 60), np.nan, 2.0),
        }
    )
    table = scan_missingness_dependencies(df, targets=["a"], predictors=["b"]).table
    together = table[table["Dependency Type"] == GAPS].iloc[0]
    assert (together["n_missing"], together["n_observed"]) == (30, 170)
    assert together["Direction"] == "20 rows missing both (7.5 expected if unrelated)"


def test_every_test_left_out_is_named_once_with_its_reason() -> None:
    rng = np.random.default_rng(10)
    n = 120
    lab = rng.normal(size=n)
    lab[: n // 3] = np.nan
    df = pd.DataFrame(
        {
            "lab": lab,
            "empty": np.nan,  # a target missing in every row
            "full": rng.normal(size=n),  # a target with no gap
            "few": np.where(np.arange(n) < 8, 1.0, np.nan),  # 8 values recorded
            "rare": np.where(np.arange(n) < 42, np.nan, rng.normal(size=n)),
        }
    )
    result = scan_missingness_dependencies(
        df, targets=["lab", "empty", "full"], predictors=["few", "rare", "lab"]
    )
    reasons = [(n.target, n.predictor, n.reason) for n in result.not_tested]
    assert ("lab", "few", "few_recorded") in reasons
    # rare is recorded only where lab is: fewer than 5 rows where lab is missing
    assert ("lab", "rare", "small_group") in reasons
    assert [r for r in reasons if r[0] == "empty"] == [
        ("empty", p, "target_all_missing") for p in ("few", "rare", "lab")
    ]
    assert [r for r in reasons if r[0] == "full"] == [
        ("full", p, "target_complete") for p in ("few", "rare", "lab")
    ]
    assert result.n_skipped == len(result.not_tested)
    assert {n.reason for n in result.not_tested} <= set(NOT_TESTED_REASONS)


def test_the_value_tests_alone() -> None:
    index = np.arange(200)
    df = pd.DataFrame(
        {
            "a": np.where(index % 4 == 0, np.nan, index * 1.0),
            "b": np.where(index % 5 == 0, np.nan, index * 2.0),
        }
    )
    result = scan_missingness_dependencies(df, targets=["a"], cooccurrence=False)
    assert set(result.table["Dependency Type"]) == {VALUES} and result.n_tests == 1
