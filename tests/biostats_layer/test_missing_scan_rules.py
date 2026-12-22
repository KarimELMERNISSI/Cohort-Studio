"""
The missing-data scan's rules for what a predictor is compared by, and its list of what it did not test. A date was
crossed as one level per day (on the tutorial, hf_phenotype by enrol_date read p = 6 x 10^-7 over 727 days, where the
times differ by 4 days, p = 0.94); an identifier as one level per row, whose chi-square equals the number of rows
whatever the target; a sparse table larger than 2x2 had the chi-square's approximation, whose p-values do not hold
there (too small or too large); and a test left out was counted, never named.
"""

from __future__ import annotations

import itertools
from math import comb, hypot, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostats import RANDOM_STATE
from biostats.missing import (
    COLUMNS,
    GAPS,
    MONTE_CARLO_CELLS,
    MONTE_CARLO_REACHED,
    MONTE_CARLO_REFERENCES,
    MONTE_CARLO_TABLES,
    MONTE_CARLO_TEST,
    NOT_TESTED_REASONS,
    PAIR_ROWS,
    PAIR_WORK,
    VALUES,
    DrawnTable,
    NotTested,
    ScanResult,
    _drawn,
    _monte_carlo_p,
    _sequential_p,
    drawn_tables,
    scan_missingness_dependencies,
    with_correction,
)
from biostats.references import REFERENCES
from tests import montecarlo_reference as mc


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
    assert (left.predictor, left.reason, left.distinct, left.n_values) == (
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
    assert row["n_missing"] + row["n_recorded"] == 180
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
    assert (left.distinct, left.n_values) == (300, 310) and result.n_skipped == 1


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
    assert row["Test Used"].startswith(
        "Chi-square test, Monte Carlo p-value (9,999 tables, or until 500 reach the statistic; seed "
    )
    # the seed alone draws other tables: the file says that the table's counts seed them too
    assert row["Test Used"].endswith(f"seed {RANDOM_STATE} with the table's counts)")
    p = row["P-Value"]
    # above 0.05, the drawing stopped at its 500th table that reaches the statistic: 500 over the tables drawn till then
    tables = MONTE_CARLO_REACHED / p
    assert 0.05 < p <= 1 and round(tables) == pytest.approx(tables, abs=1e-6)
    assert MONTE_CARLO_REACHED <= round(tables) <= MONTE_CARLO_TABLES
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
    # 500 over the 1,433 tables drawn when the 500th reached the statistic (0.3476 with every table drawn)
    assert _row(
        scan_missingness_dependencies(_sparse(), targets=["lab"], correction="none"), "site"
    )["P-Value"] == pytest.approx(500 / 1433, abs=1e-12)


@pytest.mark.parametrize(
    ("missing", "exact", "tables"),
    [
        ([2, 0, 1, 2, 3], 0.0698, 7445),  # near 0.05: most of the 9,999 tables are drawn
        ([0, 2, 1, 1, 4], 0.2460, 2028),
        ([1, 0, 1, 3, 3], 0.6160, 788),
        ([1, 1, 1, 2, 3], 0.9121, 542),
    ],
)
def test_a_p_value_of_a_drawing_that_stopped_meets_the_exact_one(
    missing: list[int], exact: float, tables: int
) -> None:
    """
    The same five levels, with gaps that give an exact p-value above 0.05: the drawing stops at its 500th table that
    reaches the statistic, and 500 over the tables drawn till then meets the exact value within 4 standard errors of
    such a p-value, p x sqrt((1 - p) / 500) (the number of tables drawn until the 500th is negative binomial).
    """
    rows = [2, 3, 5, 10, 20]
    table = pd.DataFrame(
        {False: [r - k for r, k in zip(rows, missing, strict=True)], True: missing},
        index=[f"level_{i}" for i in range(len(rows))],
    )
    enumerated = _exact_p(rows, missing)
    assert enumerated == pytest.approx(exact, abs=5e-5)
    drawn = _monte_carlo_p(table)
    assert abs(drawn - enumerated) <= 4 * enumerated * np.sqrt(
        (1 - enumerated) / MONTE_CARLO_REACHED
    )
    assert drawn == pytest.approx(MONTE_CARLO_REACHED / tables, abs=1e-12)


def _drawings(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, str]]:
    """Each batch the engine draws from here on: its tables, the cells of one table, the algorithm."""
    drawn: list[tuple[int, int, str]] = []
    draw = stats.random_table.rvs

    def spy(row, col, *, size, method, random_state):
        drawn.append((size, len(row) * len(col), method))
        return draw(row, col, size=size, method=method, random_state=random_state)

    monkeypatch.setattr(stats.random_table, "rvs", spy)
    return drawn


def test_the_tables_are_drawn_in_batches_of_bounded_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    By Patefield's algorithm, no batch of more than MONTE_CARLO_CELLS cells, nor of more tables than a drawing needs
    to stop. Three levels missing in every row: no random table reaches the statistic, and all 9,999 are drawn. The
    same levels with a quarter of each missing: the drawing stops in the batch of its 500th table that reaches it.
    """
    sizes = [20] * 3 + [
        1
    ] * 97  # 100 levels, 200 cells: 1,000 tables fit the cells, 500 are drawn at once
    drawn = _drawings(monkeypatch)
    table = pd.DataFrame({False: [0] * 3 + [1] * 97, True: [20] * 3 + [0] * 97})
    assert _monte_carlo_p(table) == 1 / (MONTE_CARLO_TABLES + 1)
    assert sum(size for size, _, _ in drawn) == MONTE_CARLO_TABLES
    assert max(size * cells for size, cells, _ in drawn) <= MONTE_CARLO_CELLS
    assert max(size for size, _, _ in drawn) == MONTE_CARLO_REACHED
    assert len(drawn) == 20 and {method for _, _, method in drawn} == {"patefield"}
    drawn.clear()
    table = pd.DataFrame({False: [s - s // 4 for s in sizes], True: [s // 4 for s in sizes]})
    p = _monte_carlo_p(table)
    place = round(MONTE_CARLO_REACHED / p)  # of the 500th table that reaches the statistic
    assert p > 0.05 and place == pytest.approx(MONTE_CARLO_REACHED / p, abs=1e-6)
    assert place <= sum(size for size, _, _ in drawn) < place + MONTE_CARLO_REACHED


def test_a_reason_not_to_test_is_one_the_page_has_words_for() -> None:
    with pytest.raises(ValueError, match="unknown reason 'too_few'"):
        NotTested("lab", "site", VALUES, "too_few")  # type: ignore[arg-type]


def test_a_table_of_many_levels_has_a_p_value_that_does_not_depend_on_the_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    About 570 levels among 2,000 rows: left to choose, SciPy draws such a table by Boyett's algorithm, whose tables
    depend on the batch (this table, every one of the 9,999 drawn: 0.666 in batches of 1,000 tables, 0.6593 in one).
    Patefield's, named, draws the same tables in any batch (0.6728 in both), and the tables that reach the statistic
    are counted one by one: the drawing stops at the same table in any batch, the 772nd.
    """
    df = _many_levels()
    first = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "code")
    assert first["Test Used"] == MONTE_CARLO_TEST
    assert first["P-Value"] == pytest.approx(MONTE_CARLO_REACHED / 772, abs=1e-12)
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_CELLS", 10_000)  # 8 tables a batch
    again = _row(scan_missingness_dependencies(df, targets=["lab"], correction="none"), "code")
    assert again["P-Value"] == first["P-Value"]


def _many_levels() -> pd.DataFrame:
    """About 570 codes among 2,000 rows, and a laboratory value missing in a fifth of them, whatever the code."""
    rng = np.random.default_rng(2)
    code = rng.integers(0, 600, size=2_000).astype(str)
    lab = rng.normal(size=2_000)
    lab[rng.random(2_000) < 0.2] = np.nan
    return pd.DataFrame({"code": code, "lab": lab})


def _counted(rows: list[int], missing: list[int]) -> pd.DataFrame:
    """A table of two columns from each level's rows and, of them, those where the target is missing."""
    return pd.DataFrame(
        {False: [r - k for r, k in zip(rows, missing, strict=True)], True: missing},
        index=[f"level_{i}" for i in range(len(rows))],
    )


def _crossed(df: pd.DataFrame, predictor: str, target: str = "lab") -> pd.DataFrame:
    return pd.crosstab(df[predictor].astype(str).to_numpy(), df[target].isna().to_numpy())


# Tables the engine draws, by what SciPy gives each with every table drawn: under 0.05, just under, just above, above
_FIVE = [2, 3, 5, 10, 20]
_REFERENCE_TABLES = {
    "an association: 0.0065": lambda: _counted(_FIVE, [2, 2, 1, 2, 1]),
    "the smallest p-value: 0.0001": lambda: pd.DataFrame(
        {False: [0] * 3 + [1] * 97, True: [20] * 3 + [0] * 97}
    ),
    "just under 0.05: 0.0496": lambda: _counted(_FIVE, [0, 2, 1, 4, 1]),
    "just above 0.05: 0.0507": lambda: _counted(_FIVE, [2, 1, 1, 2, 2]),
    "ten levels, eight of one row: 0.3476": lambda: _crossed(_sparse(), "site"),
    "about 570 levels: 0.6728": lambda: _crossed(_many_levels(), "code"),
    "no association at all: 0.9139": lambda: _counted(_FIVE, [1, 1, 1, 2, 3]),
}


def _scipys(table: pd.DataFrame):
    """
    The reference the engine's drawing is held to: SciPy's ``monte_carlo_test`` of Pearson's statistic over all 9,999
    random tables, drawn by Patefield's algorithm from the application's seed and the table's counts, the rows in the
    order of their counts. In batches of 1,000 tables, which are not the engine's. Its result holds the p-value, the
    table's statistic and the statistic of each random table in the order drawn.
    """
    counts = table.to_numpy().astype(np.int64)
    counts = counts[np.lexsort(counts.T[::-1])]
    margins = counts.sum(axis=1), counts.sum(axis=0)
    expected = stats.contingency.expected_freq(counts).ravel()
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_STATE, *counts.ravel().tolist()]))

    def draw(size: tuple[int, int]) -> np.ndarray:
        tables = stats.random_table.rvs(
            *margins, size=size[0], method="patefield", random_state=rng
        )
        return tables.reshape(size)

    def pearson(tables: np.ndarray, axis: int) -> np.ndarray:
        return np.sum((tables - expected) ** 2 / expected, axis=axis)

    return stats.monte_carlo_test(
        counts.ravel(),
        draw,
        pearson,
        alternative="greater",
        n_resamples=MONTE_CARLO_TABLES,
        batch=1_000,
    )


def _scipys_own(table: pd.DataFrame) -> float:
    """
    SciPy's Monte Carlo chi-square test, whole: ``chi2_contingency`` with a ``MonteCarloMethod`` builds the draws, the
    statistic and the count itself, where :func:`_scipys` gives SciPy's counting loop the engine's recipe typed again
    (an error in the recipe would be typed on both sides). Given the rows in the engine's order and the engine's seed.
    """
    counts = table.to_numpy().astype(np.int64)
    counts = counts[np.lexsort(counts.T[::-1])]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_STATE, *counts.ravel().tolist()]))
    method = stats.MonteCarloMethod(n_resamples=MONTE_CARLO_TABLES, batch=1_000, rng=rng)
    return float(stats.chi2_contingency(counts, correction=False, method=method).pvalue)


@pytest.mark.parametrize("name", list(_REFERENCE_TABLES))
def test_a_drawing_that_runs_to_its_end_gives_scipys_p_value(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Without the rule to stop (more tables to reach than are drawn), every table has SciPy's p-value, to the bit: that
    of its counting loop given the engine's draws and statistic, and that of its own Monte Carlo chi-square test,
    which builds both itself.
    """
    table = _REFERENCE_TABLES[name]()
    reference = float(_scipys(table).pvalue)
    assert reference == pytest.approx(float(name.rsplit(": ", 1)[1]), abs=1e-12)
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_REACHED", MONTE_CARLO_TABLES + 1)
    p = _monte_carlo_p(table)
    assert p == reference
    own = _scipys_own(table)
    if name.startswith("about 570 levels"):
        # left to choose, SciPy draws this table by Boyett's algorithm (more cells than n / log(n + 1)): other tables
        # with the same margins, so another estimate of the same p-value, within 4 standard errors of the difference.
        # A release of SciPy that chose otherwise would move a table from one assertion to the other
        assert own != p
        assert abs(own - p) <= 4 * np.sqrt(2 * p * (1 - p) / MONTE_CARLO_TABLES)
    else:
        # five of these six tables are drawn by Patefield's algorithm on both sides, the same tables; the table of
        # the smallest p-value is drawn by Boyett's, and is equal because no random table reaches its statistic under
        # either: 1 / 10,000
        assert own == p


@pytest.mark.parametrize("name", list(_REFERENCE_TABLES))
def test_a_drawing_stops_at_the_500th_of_scipys_tables_that_reaches_the_statistic(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Besag and Clifford's rule, read on SciPy's own random tables in the order it drew them. Fewer than 500 of the
    9,999 reach the table's statistic: the engine gives SciPy's p-value to the bit, at or under 0.05. 500 or more do:
    it gives 500 over the place of the 500th, above 0.05, and has drawn no batch beyond that table's. So no p-value
    changes side of 0.05, and one under 0.05 rests on every table.
    """
    table = _REFERENCE_TABLES[name]()
    reference = _scipys(table)
    # SciPy's comparison: a random table reaches the statistic within 100 machine epsilons of it
    tolerance = abs(np.finfo(reference.statistic.dtype).eps * 100 * reference.statistic)
    reaching = np.flatnonzero(reference.null_distribution >= reference.statistic - tolerance)
    assert float(reference.pvalue) == (len(reaching) + 1) / (MONTE_CARLO_TABLES + 1)
    drawn = _drawings(monkeypatch)
    p = _monte_carlo_p(table)
    tables = sum(size for size, _, _ in drawn)
    if len(reaching) < MONTE_CARLO_REACHED:
        assert p == float(reference.pvalue) <= 0.05
        assert tables == MONTE_CARLO_TABLES
    else:
        place = int(reaching[MONTE_CARLO_REACHED - 1]) + 1
        assert p == MONTE_CARLO_REACHED / place > 0.05
        assert place <= tables < place + MONTE_CARLO_REACHED
    assert (p < 0.05) == (float(reference.pvalue) < 0.05)
    assert name.startswith("just") == (0.049 < float(reference.pvalue) < 0.051)


@pytest.mark.parametrize("name", list(mc.TABLES))
def test_a_drawn_p_value_meets_another_librarys_draws(name: str) -> None:
    """
    The reference set by another library and another algorithm than the engine's: for a table of two columns with
    both margins fixed, the counts of one column are multivariate hypergeometric, which NumPy draws (the engine draws
    by SciPy's ``random_table``, Patefield's algorithm). Over 200,000 tables, on nine tables of up to 10 levels and
    1,206 rows, three of them the tutorial's: the engine's p-value, of all 9,999 tables or of a drawing that stops,
    is an estimate of the same exact p-value. The exact enumeration holds tables of 40 rows only, and R's 1,000,000
    tables are compared once its values are in the repository (test_montecarlo_r_parity.py).
    """
    rows, missing = mc.TABLES[name]
    counts = mc.counts(rows, missing)
    assert _drawn(counts.shape, stats.contingency.expected_freq(counts))  # a table the scan draws
    p = _monte_carlo_p(pd.DataFrame(counts))
    numpys, its_error = mc.numpys(rows, missing)
    assert mc.meets(p, numpys, its_error), (p, numpys, its_error)
    if not name.startswith("five levels, just"):
        # the seven others are 16 standard errors or more from 0.05; of the two near it, the estimates of the table
        # just above 0.05 would fall on one side 58 times in 100 under other draws, which says nothing of the engine
        assert (p > 0.05) == (numpys > 0.05)


LONG = 199_999  # the tables of a long drawing: with the observed one, as many as NumPy's


@pytest.mark.parametrize("name", list(mc.TABLES))
def test_a_long_drawing_meets_another_librarys_draws(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The engine's own drawing made long: 199,999 tables and no rule to stop, against NumPy's 200,000. The comparison
    above rests on the application's 9,999 tables at most, and sees an error of a p-value only beyond 4 to 5 of the
    engine's own standard errors: a fifth of a p-value near 0.05, half of one near 0.007. Over a long drawing the
    same code (the draws, the statistic, the tolerance for ties, the batches) is held to 1% of a p-value of 0.6, 6% of
    one near 0.05 and 15% of one near 0.007, within 4 standard errors of the difference.
    """
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_TABLES", LONG)
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_REACHED", LONG + 1)
    drawn = _drawings(monkeypatch)
    rows, missing = mc.TABLES[name]
    p = _monte_carlo_p(pd.DataFrame(mc.counts(rows, missing)))
    assert sum(size for size, _, _ in drawn) == LONG  # the long drawing itself, to its last table
    numpys, its_error = mc.numpys(rows, missing)
    assert abs(p - numpys) <= 4 * hypot(sqrt(p * (1 - p) / LONG), its_error), (p, numpys, its_error)


@pytest.mark.parametrize("name", [name for name, (rows, _) in mc.TABLES.items() if rows == mc.FIVE])
def test_another_librarys_draws_meet_the_exact_p_value(name: str) -> None:
    """
    The reference is itself held where an exact p-value exists: NumPy's 200,000 tables, within 4 standard errors of
    the enumeration's p-value on the five tables of 40 rows. A reference and an engine wrong in the same way would
    agree with each other, and not with it.
    """
    rows, missing = mc.TABLES[name]
    exact = _exact_p(list(rows), list(missing))
    numpys, _ = mc.numpys(rows, missing)
    assert abs(numpys - exact) <= 4 * sqrt(exact * (1 - exact) / 200_000), (numpys, exact)


def test_two_estimates_of_one_p_value_are_told_from_two_p_values() -> None:
    """The rule the comparisons with NumPy and with R use (``meets``), on values whose answer is known."""
    # every table drawn, 219 of them reaching the statistic: 0.0220 beside a reference of 0.0199, not beside 0.0300
    assert mc.meets(0.0220, 0.0199, 0.0003) and not mc.meets(0.0220, 0.0300, 0.0003)
    assert not mc.meets(0.0220, 0.0140, 0.0003)
    # stopped at the 842nd table: 0.5938 beside 0.62, not beside 0.70 nor beside 0.50
    stopped = MONTE_CARLO_REACHED / 842
    assert mc.meets(stopped, 0.6207, 0.0005)
    assert not mc.meets(stopped, 0.70, 0.0005) and not mc.meets(stopped, 0.50, 0.0005)
    # far under the floor, exact 3 in a million: one random table reaching the statistic has a chance of 3%, and
    # gives 0.0002, which 4 standard errors of the difference refuse; twenty of them have none
    floor = 1 / (MONTE_CARLO_TABLES + 1)
    assert mc.meets(floor, 3e-6, 1.7e-6) and mc.meets(2 * floor, 3e-6, 1.7e-6)
    assert not mc.meets(21 * floor, 3e-6, 1.7e-6)
    # an exact reference, without error
    assert mc.meets(0.0075, _exact_p(_FIVE, [2, 2, 1, 2, 1]), 0.0)
    assert mc.TABLES["five levels, an association"] == (tuple(_FIVE), (2, 2, 1, 2, 1))
    # the reference's own error counts: 0.68 known to 0.02 holds a p-value of 0.5938, known to 0.002 it does not
    assert mc.meets(stopped, 0.68, 0.02) and not mc.meets(stopped, 0.68, 0.002)
    # the tail is that of 4 standard errors: beside an exact 0.0220 (220 tables of 9,999 awaited), 264 tables are 3
    # standard errors away and are taken, 293 are 5 away and are not
    assert mc.meets(0.0265, 0.0220, 0.0) and not mc.meets(0.0294, 0.0220, 0.0)
    # and to the count: beside 3 in a million, three tables reaching the statistic are taken, four are not
    assert mc.meets(4 * floor, 3e-6, 1.7e-6) and not mc.meets(5 * floor, 3e-6, 1.7e-6)


def _where_a_drawing_ends() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Every point where a drawing can end, as (tables reaching the statistic, tables drawn), with the p-value the engine
    gives there: stopped at its 500th table that reaches the statistic, the 500th to the 9,999th drawn; or at 9,999
    tables with 0 to 499 of them reaching it.
    """
    stopped = np.arange(MONTE_CARLO_REACHED, MONTE_CARLO_TABLES + 1)
    fewer = np.arange(MONTE_CARLO_REACHED)
    reached = np.concatenate([np.full(len(stopped), MONTE_CARLO_REACHED), fewer])
    drawn = np.concatenate([stopped, np.full(len(fewer), MONTE_CARLO_TABLES)])
    p = np.array([_sequential_p(int(r), int(n)) for r, n in zip(reached, drawn, strict=True)])
    return reached, drawn, p


def test_the_p_value_given_where_a_drawing_ends_is_the_valid_one() -> None:
    """
    The property that makes a p-value of a drawing that can stop early a p-value (Besag and Clifford 1991; Fay, Kim
    and Hachey 2007): when the share of the random tables that reach the statistic is uniform between 0 and 1, as a
    continuous statistic's is under the null hypothesis, the p-value given is at or below each value it can take
    exactly that often. Computed exactly over the 10,000 points where a drawing can end: one stopped at the n-th table
    has probability 500 / (n (n + 1)), one that drew every table with k of them reaching the statistic 1 / 10,000.
    """
    reached, drawn, p = _where_a_drawing_ends()
    probability = np.where(
        reached == MONTE_CARLO_REACHED,
        MONTE_CARLO_REACHED / (drawn * (drawn + 1.0)),
        1 / (MONTE_CARLO_TABLES + 1),
    )
    assert probability.sum() == pytest.approx(1, abs=1e-12)
    # the two formulas are SciPy's distributions under a uniform share: the tables drawn beyond the 500th that reaches
    # the statistic are beta negative binomial, those that reach it among 9,999 beta binomial
    scipys = np.where(
        reached == MONTE_CARLO_REACHED,
        stats.betanbinom.pmf(drawn - MONTE_CARLO_REACHED, MONTE_CARLO_REACHED, 1, 1),
        stats.betabinom.pmf(reached, MONTE_CARLO_TABLES, 1, 1),
    )
    np.testing.assert_allclose(scipys, probability, rtol=1e-9, atol=0)
    order = np.argsort(p, kind="stable")
    assert len(np.unique(p)) == len(p) == MONTE_CARLO_TABLES + 1  # no two ends share a p-value
    np.testing.assert_allclose(np.cumsum(probability[order]), p[order], rtol=0, atol=1e-12)
    # the p-values a drawing of every table gave, 1 / 10,000 to 500 / 10,000, are kept; the others are above 0.05
    np.testing.assert_allclose(
        p[order][:MONTE_CARLO_REACHED] * (MONTE_CARLO_TABLES + 1),
        np.arange(1, MONTE_CARLO_REACHED + 1),
        rtol=0,
        atol=1e-9,
    )
    assert p[order][MONTE_CARLO_REACHED] == MONTE_CARLO_REACHED / MONTE_CARLO_TABLES > 0.05
    # 500 is the smallest number of tables to reach that stops no drawing at or under 0.05: with 499, one stops at
    # 499 / 9,999, under 0.05
    assert MONTE_CARLO_REACHED == 500
    assert (
        (MONTE_CARLO_REACHED - 1) / MONTE_CARLO_TABLES
        < 0.05
        < MONTE_CARLO_REACHED / MONTE_CARLO_TABLES
    )


def test_the_p_value_keeps_its_error_rate_on_a_table_of_few_rows() -> None:
    """
    A statistic of few values, with ties: the five levels of 40 rows with 8 gaps, every table with those margins
    enumerated with its hypergeometric probability and its exact p-value. Given a table, the tables drawn until the
    500th reaches its statistic are negative binomial and those that reach it among 9,999 binomial: the chance that
    the engine's p-value is at or under a level, summed over the tables, is no more than the level, at every level.
    """
    rows, gaps = _FIVE, 8
    total = sum(rows)
    share = gaps / total
    cells = np.array(
        [c for c in itertools.product(*(range(r + 1) for r in rows)) if sum(c) == gaps], dtype=float
    )
    sizes = np.array(rows, dtype=float)
    statistic = ((cells - sizes * share) ** 2 / (sizes * share)).sum(axis=1) + (
        ((sizes - cells) - sizes * (1 - share)) ** 2 / (sizes * (1 - share))
    ).sum(axis=1)
    chance = np.array(
        [np.prod([comb(r, int(k)) for r, k in zip(rows, c, strict=True)]) for c in cells],
        dtype=float,
    ) / comb(total, gaps)
    assert chance.sum() == pytest.approx(1, abs=1e-12)
    # each table's exact p-value: the chance of a table at least as far from independence
    exact = np.array([chance[statistic >= s - 1e-9].sum() for s in statistic]).clip(max=1.0)
    reached, drawn, p = _where_a_drawing_ends()
    stopped = reached == MONTE_CARLO_REACHED
    # for each table (a row), the chance that its drawing ends at each of the 10,000 points (a column)
    ends = np.empty((len(exact), len(p)))
    for i, e in enumerate(exact):
        ends[i, stopped] = stats.nbinom.pmf(
            drawn[stopped] - MONTE_CARLO_REACHED, MONTE_CARLO_REACHED, e
        )
        ends[i, ~stopped] = stats.binom.pmf(reached[~stopped], MONTE_CARLO_TABLES, e)
    np.testing.assert_allclose(ends.sum(axis=1), 1, rtol=0, atol=1e-9)
    at_or_under = {
        level: float(chance @ ends[:, p <= level].sum(axis=1))
        for level in (0.0001, 0.001, 0.01, 0.025, 0.05, 0.0501, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
    }
    assert all(rate <= level + 1e-9 for level, rate in at_or_under.items()), at_or_under
    # and at each of the 10,000 values the p-value can take, not at these twelve levels alone
    order = np.argsort(p)
    assert (np.cumsum((chance @ ends)[order]) <= p[order] + 1e-9).all()
    # and the rate is not kept by rejecting less: at 0.05, a table whose exact p-value is under 0.045 is under 0.05
    # in 99 drawings of 100, and the tables are under 0.05 as often as their exact p-values are, within the share of
    # the tables whose exact p-value is between 0.045 and 0.055
    assert at_or_under[0.05] >= 0.99 * float(chance[exact <= 0.045].sum())
    near = float(chance[(exact > 0.045) & (exact <= 0.055)].sum())
    assert abs(at_or_under[0.05] - float(chance[exact <= 0.05].sum())) <= near + 1e-3


def _associated() -> pd.DataFrame:
    """
    100 levels among 314 rows, three of 40 rows where the laboratory value is missing in every row: no random table
    reaches the statistic, and all 9,999 are drawn, in 20 batches.
    """
    level = np.repeat([f"level_{i}" for i in range(100)], [40] * 3 + [2] * 97)
    lab = np.array([np.nan] * 120 + [1.0] * 194)
    return pd.DataFrame({"level": level, "lab": lab, "x": np.arange(314.0)})


def test_the_progress_is_given_from_within_a_drawing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A drawing of thousands of levels runs for seconds: the progress was given between two tests only, every tenth,
    so that a page could neither show the work nor end it. It is given by the time passed, also between two batches of
    a drawing, and never steps back. It counts work, not tests, so that it follows the time: a pair of variables counts
    PAIR_WORK, and a table that is drawn one more for each of its levels, done by the part of its drawing done: here
    the share of its tables drawn, as none reaches the statistic (counted in tests, the drawing of 100 levels was half
    of this scan's progress; it is 100 parts of 104).
    """
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 0.0)  # every time it can be given
    seen: list[float] = []
    result = scan_missingness_dependencies(
        _associated(), ["lab"], ["level", "x"], progress_callback=seen.append, correction="none"
    )
    assert _row(result, "level")["P-Value"] == 1 / (MONTE_CARLO_TABLES + 1)
    assert seen == sorted(seen) and seen[0] == 0.0 and seen[-1] == 1.0
    # the work: two pairs, and the 100 levels of the one table drawn, in 20 batches
    total = 2 * PAIR_WORK + 100
    within = [share for share in seen if 0 < share <= 100 / total]
    assert len(within) == 20
    assert within[0] == pytest.approx(100 * MONTE_CARLO_REACHED / MONTE_CARLO_TABLES / total)
    assert within[-1] == pytest.approx(100 / total)
    # then the second pair begins, the first one done: its own work and its table's levels
    assert seen[21:] == [pytest.approx((PAIR_WORK + 100) / total), 1.0]
    # a scan that draws nothing counts its pairs
    seen.clear()
    scan_missingness_dependencies(
        _later_gaps(), ["lab"], ["visit", "lab"], progress_callback=seen.append
    )
    assert seen == [0.0, 0.5, 1.0]
    # the tables to draw are looked for only when a caller follows the progress
    with monkeypatch.context() as patch:
        patch.setattr("biostats.missing._drawn_levels", lambda *args: 1 / 0)
        assert len(scan_missingness_dependencies(_associated(), ["lab"], ["x"]).table) == 1
    # by the time passed: with a year between two, the scan gives its end only
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 3.0e7)
    seen.clear()
    scan_missingness_dependencies(
        _associated(), ["lab"], ["level", "x"], progress_callback=seen.append
    )
    assert seen == [1.0]


def test_a_drawing_that_stops_early_is_followed_by_the_tables_that_reach_the_statistic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A drawing ends at the 500th table that reaches the statistic, or at the 9,999th drawn: its part done is the fuller
    of the two counts. Followed by the tables drawn alone, a drawing that stops at its 772nd table stood at 7% of its
    work, then at its end. The tables that reach the statistic are read here on SciPy's own, in the order it drew
    them.
    """
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 0.0)
    df = _many_levels()
    reference = _scipys(_crossed(df, "code"))
    tolerance = abs(np.finfo(reference.statistic.dtype).eps * 100 * reference.statistic)
    reaching = np.flatnonzero(reference.null_distribution >= reference.statistic - tolerance)
    place = int(reaching[MONTE_CARLO_REACHED - 1]) + 1
    assert place == 772
    (table,) = drawn_tables(df, ["lab"], ["code"])
    total = PAIR_WORK + table.levels
    drawn = _drawings(monkeypatch)
    seen: list[float] = []
    result = scan_missingness_dependencies(
        df, ["lab"], ["code"], progress_callback=seen.append, correction="none"
    )
    # followed or not, the drawing gives the same p-value: 500 over the place of the 500th table
    assert _row(result, "code")["P-Value"] == MONTE_CARLO_REACHED / place
    # the batches before the one where the drawing stops: the progress is given after each
    batch = drawn[0][0]
    ends = [batch * i for i in range(1, len(drawn))]
    assert len(ends) == 4 and ends[-1] < place <= ends[-1] + batch
    reached = [int((reaching < n).sum()) for n in ends]
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)
    assert seen[1:-1] == [
        pytest.approx(table.levels * k / MONTE_CARLO_REACHED / total) for k in reached
    ]
    # nine tenths of the drawing done at its last batch but one, where the tables drawn are 7% of the 9,999
    assert reached[-1] / MONTE_CARLO_REACHED > 0.85 and ends[-1] / MONTE_CARLO_TABLES < 0.08
    # and a drawing that no table ends early is followed by its tables drawn: the fuller count is theirs
    seen.clear()
    monkeypatch.setattr("biostats.missing.MONTE_CARLO_REACHED", MONTE_CARLO_TABLES + 1)
    scan_missingness_dependencies(
        df, ["lab"], ["code"], progress_callback=seen.append, correction="none"
    )
    within = seen[1:-1]
    assert len(within) == -(-MONTE_CARLO_TABLES // batch)
    assert within[0] == pytest.approx(table.levels * batch / MONTE_CARLO_TABLES / total)
    assert within[-1] == pytest.approx(table.levels / total)


def test_a_pair_weighs_by_the_rows_and_a_drawing_by_its_levels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A pair's time grows with the rows, a drawing's does not: a pair counts PAIR_WORK for each PAIR_ROWS rows, and
    PAIR_WORK at least. Counted alike at any size, a scan of 30 pairs and two drawings among 100,000 rows showed 49% at
    a quarter of its time. Here 40,000 rows: each of the two pairs counts 4, beside the 100 levels of the table drawn.
    """
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 0.0)
    rows = 2 * PAIR_ROWS
    rng = np.random.default_rng(5)
    level = np.repeat(
        [f"level_{i}" for i in range(100)],
        [2] * 97 + [(rows - 194) // 3] * 2 + [rows - 194 - 2 * ((rows - 194) // 3)],
    )
    lab = rng.normal(size=rows)
    lab[rng.random(rows) < 0.1] = np.nan
    frame = pd.DataFrame({"level": level, "lab": lab, "x": rng.normal(size=rows)})
    assert drawn_tables(frame, ["lab"], ["level", "x"]) == [DrawnTable("lab", "level", 100)]
    seen: list[float] = []
    scan_missingness_dependencies(frame, ["lab"], ["level", "x"], progress_callback=seen.append)
    pair = PAIR_WORK * rows / PAIR_ROWS
    total = 2 * pair + 100
    assert pair == 4 and seen == sorted(seen) and seen[0] == 0.0 and seen[-1] == 1.0
    # the second pair begins once the first is done, its own work and its table's levels: 104 of 108, not 102 of 104
    assert seen[-2] == pytest.approx((pair + 100) / total)
    assert all(share <= 100 / total + 1e-12 for share in seen[1:-2])
    # and the size of a frame under PAIR_ROWS rows plays no part
    seen.clear()
    scan_missingness_dependencies(
        _later_gaps(), ["lab"], ["visit", "lab"], progress_callback=seen.append
    )
    assert seen == [0.0, 0.5, 1.0]


def test_a_date_read_for_the_scan_is_neither_in_its_plan_nor_in_its_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Dates held as text on 40 days among 400 rows are, as text, a sparse table of 40 levels, which a scan draws. Read as
    dates they are compared as a time, and nothing is drawn: the plan and the progress read the same dates as the scan.
    Without them the line before a run named the column and the bar weighed its 40 levels.
    """
    rng = np.random.default_rng(11)
    days = pd.date_range("2022-01-01", periods=40, freq="D")[rng.integers(0, 40, size=400)]
    lab = rng.normal(size=400)
    lab[rng.random(400) < 0.25] = np.nan
    frame = pd.DataFrame(
        {"visit": days.strftime("%d/%m/%Y"), "lab": lab, "x": rng.normal(size=400)}
    )
    read = {"visit": pd.Series(days, index=frame.index)}
    assert frame["visit"].nunique() == 40
    assert drawn_tables(frame, ["lab"], ["visit"]) == [DrawnTable("lab", "visit", 40)]
    assert drawn_tables(frame, ["lab"], ["visit"], dates=read) == []
    as_text = scan_missingness_dependencies(frame, ["lab"], ["visit"], cooccurrence=False)
    assert _row(as_text, "visit")["Test Used"] == MONTE_CARLO_TEST
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 0.0)
    seen: list[float] = []
    result = scan_missingness_dependencies(
        frame, ["lab"], ["visit", "x"], dates=read, progress_callback=seen.append
    )
    assert MONTE_CARLO_TEST not in set(result.table["Test Used"])
    assert seen == [0.0, 0.5, 1.0]  # two pairs, and no level of a drawing


class _Stopped(BaseException):
    """What a page raises to end its script, as Streamlit's Stop: not an ``Exception``."""


@pytest.mark.parametrize("raised", [_Stopped, RuntimeError])
def test_a_scan_ends_where_its_callback_ends_it(
    raised: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Within a drawing, at the batch under way: Streamlit raises its Stop from the message a progress bar sends, and
    the scan lets it through. An error of the callback is the caller's too: it is not listed as a test that failed
    while the scan runs on.
    """
    monkeypatch.setattr("biostats.missing.PROGRESS_SECONDS", 0.0)
    drawn = _drawings(monkeypatch)
    calls: list[float] = []

    def callback(share: float) -> None:
        calls.append(share)
        if len(calls) == 3:  # before the test, after its first batch, then after its second
            raise raised

    with pytest.raises(raised):
        scan_missingness_dependencies(_associated(), ["lab"], ["level"], progress_callback=callback)
    assert [size for size, _, _ in drawn] == [MONTE_CARLO_REACHED] * 2 and len(calls) == 3


def _mixed() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    Predictors of each kind beside two targets: a sparse text, a text that is not sparse, an identifier, True/False, a
    number, a date, a date held as text that the caller reads, and a text recorded in too few rows.
    """
    rng = np.random.default_rng(21)
    n = 400
    frame = pd.DataFrame(
        {
            "ward": rng.choice([f"w{i}" for i in range(60)], size=n),
            "arm": rng.choice(["a", "b", "c"], size=n),
            "id": [f"p{i:04d}" for i in range(n)],
            "smoker": rng.random(n) < 0.3,
            "age": rng.normal(60, 10, size=n),
            "visit": pd.date_range("2023-01-01", periods=n, freq="D"),
            "seen": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
            "note": [f"n{i % 4}" if i < 8 else None for i in range(n)],
        }
    )
    for name, share in (("lab", 0.25), ("scan", 0.1), ("full", 0.0)):
        value = rng.normal(size=n)
        value[rng.random(n) < share] = np.nan
        frame[name] = value
    frame["none"] = np.nan
    read = {"seen": pd.to_datetime(frame["seen"], format="%d/%m/%Y")}
    return frame, read


def test_the_tables_a_scan_will_draw_are_found_before_it_runs() -> None:
    """
    By the scan's own rules, without a draw: the plan names the tables whose test the scan then reads "Monte Carlo",
    no other, with the levels of each. A date the caller reads is not crossed, nor is one the frame holds.
    """
    frame, read = _mixed()
    targets = ["lab", "scan", "full", "none"]
    predictors = [c for c in frame.columns if c not in ("full", "none")]
    plan = drawn_tables(frame, targets, predictors, dates=read)
    table = scan_missingness_dependencies(
        frame, targets, predictors, dates=read, correction="none"
    ).table
    drawn = table[table["Test Used"] == MONTE_CARLO_TEST]
    assert sorted((t.target, t.predictor) for t in plan) == sorted(
        zip(drawn["Target Variable"], drawn["Predictor Variable"], strict=True)
    )
    assert plan == [DrawnTable("lab", "ward", 60), DrawnTable("scan", "ward", 60)]
    # read as text, the dates held as text are 400 values among 400 rows, an identifier: nothing more is drawn
    assert drawn_tables(frame, targets, predictors) == plan
    # by default the targets are the columns with a gap and the predictors every column, as the scan's
    assert drawn_tables(frame, dates=read) == drawn_tables(
        frame, [c for c in frame.columns if frame[c].isna().any()], list(frame.columns), dates=read
    )
    assert drawn_tables(_sparse(), ["lab"]) == [DrawnTable("lab", "site", 10)]
    assert drawn_tables(_many_levels()) == [DrawnTable("lab", "code", 573)]
    assert drawn_tables(_later_gaps()) == []
    with pytest.raises(ValueError, match="the dates given for 'seen' are not datetimes"):
        drawn_tables(frame, targets, predictors, dates={"seen": frame["seen"]})


@pytest.mark.parametrize("text_gaps", [0.0, 0.2])
@pytest.mark.parametrize("seed", range(6))
def test_the_plan_from_the_margins_is_the_scans_own(seed: int, text_gaps: float) -> None:
    """
    The plan reads Cochran's rule on the expected counts its margins give, without crossing a table; the scan crosses
    each table and reads the rule on SciPy's expected counts. On frames of texts of 2 to 60 levels, some of them of
    one row, under several shares of gaps: the tables planned are the rows the scan gives a Monte Carlo p-value. With
    every text recorded, and with a fifth of each missing: the scan's table leaves those rows out, and so must the
    margins.
    """
    rng = np.random.default_rng(seed)
    rows = 300
    frame = pd.DataFrame(
        {
            f"text_{levels}": rng.choice(
                [f"v{i}" for i in range(levels)], size=rows, p=rng.dirichlet(np.full(levels, 0.6))
            )
            for levels in (2, 3, 5, 12, 30, 60)
        }
    )
    for share in (0.03, 0.1, 0.3, 0.6):
        values = rng.normal(size=rows)
        values[rng.random(rows) < share] = np.nan
        frame[f"lab_{share}"] = values
    if text_gaps:
        gaps = np.random.default_rng(100 + seed)
        for name in [name for name in frame.columns if name.startswith("text_")]:
            frame.loc[gaps.random(rows) < text_gaps, name] = np.nan
    targets = [name for name in frame.columns if name.startswith("lab_")]
    predictors = [name for name in frame.columns if name.startswith("text_")]
    planned = {
        (table.target, table.predictor) for table in drawn_tables(frame, targets, predictors)
    }
    table = scan_missingness_dependencies(frame, targets, predictors, cooccurrence=False).table
    drawn = table[table["Test Used"] == MONTE_CARLO_TEST]
    assert planned == set(zip(drawn["Target Variable"], drawn["Predictor Variable"], strict=True))
    assert planned and len(planned) < len(table)  # some are drawn and some are not


def test_the_plan_leaves_out_the_rows_where_the_predictor_is_missing() -> None:
    """
    The scan's table holds only the rows where the predictor is recorded, and so do the plan's margins: the levels'
    rows, the target's gaps and the rows they are divided by. A text of three levels recorded in 50 of 100 rows (20,
    15 and 15), the target missing in 26 of those 50: over the 50 rows every expected count is 7.2 or more, the scan
    gives the chi-square and the plan lists nothing. Divided by all 100 rows, five of the six counts would fall under
    5: the line before a run would name a table that is not drawn, and the bar would weigh its levels.
    """
    text = ["a"] * 20 + ["b"] * 15 + ["c"] * 15 + [None] * 50
    lab = np.arange(100, dtype=float)
    lab[[*range(0, 20, 2), *range(20, 35, 2), *range(35, 50, 2)]] = (
        np.nan
    )  # 10, 8 and 8 of the three levels
    lab[50:60] = np.nan  # gaps where the text is missing too: they play no part
    frame = pd.DataFrame({"text": text, "lab": lab})
    assert int(frame.loc[frame["text"].notna(), "lab"].isna().sum()) == 26
    table = scan_missingness_dependencies(frame, ["lab"], ["text"], cooccurrence=False).table
    assert table["Test Used"].tolist() == ["Chi-square test"]
    assert drawn_tables(frame, ["lab"], ["text"]) == []


def test_the_sources_of_a_drawn_p_value_are_in_the_references() -> None:
    assert len(MONTE_CARLO_REFERENCES) == 6
    assert set(MONTE_CARLO_REFERENCES) <= set(REFERENCES.values())
    assert [reference.split(" (")[0] for reference in MONTE_CARLO_REFERENCES] == [
        "Cochran WG",
        "Hope ACA",
        "Patefield WM",
        "Besag J, Clifford P",
        "Fay MP, Kim HJ, Hachey M",
        "Phipson B, Smyth GK",
    ]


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
    assert (left.predictor, left.reason, left.n_values) == ("constant", "single_value", 200)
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
    assert (left.reason, left.n_missing, left.n_recorded) == ("no_p_value", 30, 70)

    def fails(*args):
        raise ZeroDivisionError("a message that may hold a value: 41.3")

    monkeypatch.setattr("biostats.missing._numeric_test", fails)
    [left] = scan_missingness_dependencies(df, targets=["lab"]).not_tested
    assert (left.reason, left.error) == ("error", "ZeroDivisionError")
    assert "41.3" not in repr(left)


CORRECTIONS = ("none", "bonferroni", "holm", "fdr_bh")


def test_a_correction_made_after_the_scan_gives_the_scans_own_table() -> None:
    """
    From a result by any correction to any other: the table, its order and its counts are those of a scan run with that
    correction, to the bit, tests of the same p-value included (two copies of a variable, and rows of gaps at p = 1).
    """
    rng = np.random.default_rng(13)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=120) for i in range(6)})
    frame["same"], frame["site"] = frame["x1"], np.where(np.arange(120) % 3 == 0, "north", "south")
    for name, share in (("lab", 0.3), ("dose", 0.2), ("visit", 0.2)):
        frame[name] = np.where(rng.random(120) < share, np.nan, frame["x2"])
    scans = {
        method: scan_missingness_dependencies(frame, correction=method) for method in CORRECTIONS
    }
    for made in CORRECTIONS:
        for asked in CORRECTIONS:
            given, scan = with_correction(scans[made], asked), scans[asked]
            pd.testing.assert_frame_equal(given.table, scan.table, check_exact=True)
            assert (given.correction, given.n_significant) == (asked, scan.n_significant)
            assert (given.n_tests, given.not_tested) == (scan.n_tests, scan.not_tested)
        assert scans[made].correction == made  # the result itself is left as it was
        assert scans[made].table["P-Value"].is_monotonic_increasing  # the smallest first
    assert scans["none"].table["P-Value"].duplicated().any()
    assert len({scan.n_significant for scan in scans.values()}) > 1
    # a row under 0.05 by one correction is under it by a less severe one
    under = [
        set(scans[method].significant[COLUMNS[:3]].itertuples(index=False, name=None))
        for method in ("bonferroni", "holm", "fdr_bh", "none")
    ]
    assert under[0] <= under[1] <= under[2] <= under[3]
    # the name another page shows is known, and a name nobody knows is refused, not taken for a method
    assert with_correction(scans["none"], "Holm (recommended)").correction == "holm"
    for asked in ("Sidak", "fdr_by"):
        with pytest.raises(ValueError, match="Unknown multiplicity method"):
            with_correction(scans["none"], asked)
        with pytest.raises(ValueError, match="Unknown multiplicity method"):
            scan_missingness_dependencies(frame[["x1", "lab"]], correction=asked)
    # a scan that performed no test has nothing to adjust
    none = scan_missingness_dependencies(frame[["x1", "lab"]].iloc[:8], ["lab"], ["x1"])
    assert none.n_tests == 0 and with_correction(none, "bonferroni").table.empty


@pytest.mark.parametrize("method", CORRECTIONS)
def test_a_p_value_of_005_is_not_under_005(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """
    The least p-value of 20 tests, 0.0025, is 0.05 once adjusted, by each method: statsmodels rejects there, so the
    page read "0.0500" and "Yes", and counted the row among those under 0.05. Benjamini-Hochberg's arithmetic gives
    0.049999999999999996, which is 0.05 too. A p-value under it by one table of 10,000 is under it.
    """
    rng = np.random.default_rng(12)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=100) for i in range(20)})
    frame["lab"] = np.where(np.arange(100) < 30, np.nan, 1.0)
    at_the_level = 0.05 if method == "none" else 0.0025
    for least, under in ((at_the_level, 0), (at_the_level - 0.0001, 1)):
        given = iter([least] + [0.9] * 19)
        monkeypatch.setattr(
            "biostats.missing._numeric_test",
            lambda *args, given=given: ("Welch's t-test", next(given)),
        )
        result = scan_missingness_dependencies(frame, targets=["lab"], correction=method)
        assert result.n_tests == 20 and result.n_significant == under, (method, least)
        assert result.table["Significant"].tolist() == [bool(under)] + [False] * 19
        if not under:
            assert result.table["P-Value (Adj)"].iloc[0] == pytest.approx(0.05, rel=1e-12)
        if method != "none":  # and by any other correction, made on the result
            others = [with_correction(result, other) for other in CORRECTIONS[1:]]
            assert [made.n_significant for made in others] == [under] * 3


def test_a_fishers_exact_p_of_one_in_twenty_is_not_under_005() -> None:
    """a is missing in 5 rows of 100, and b in one of them: 5 in 100, which SciPy gives a hair under 0.05. No
    correction was asked for, and the row read "Yes"."""
    index = np.arange(100)
    df = pd.DataFrame(
        {
            "a": np.where(index < 5, np.nan, 1.0 + index),
            "b": np.where(index == 0, np.nan, 2.0 + index % 7),
        }
    )
    result = scan_missingness_dependencies(df, targets=["a"], predictors=["b"], correction="none")
    [row] = result.table.to_dict("records")
    assert row["Test Used"] == "Fisher's exact test"
    assert row["P-Value"] == pytest.approx(0.05, rel=1e-12)
    assert not row["Significant"] and result.n_significant == 0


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
    assert (together["n_missing"], together["n_recorded"]) == (30, 170)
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
