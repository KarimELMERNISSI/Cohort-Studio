"""
Dates read with a format (M6): a catalogue of formats read whole, never value by value; the format detected from the
shape of the values, the order of day and month from the values that show it, else asked; two-digit years only with a
pivot; Excel serial numbers only when accepted; partial dates never completed; placeholder dates set to missing on
request. The reader before M6 (smart_parse_dates) is pinned by test_dates_golden.py and unchanged.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from core.state import ParseOptions
from ingest.dates import (
    AS_DATES,
    DATE_FORMATS,
    METHOD,
    PLACEHOLDERS,
    PRESELECTED,
    UNREADABLE,
    Detection,
    asks_first,
    convert,
    date_report,
    detect,
    partial_dates,
    placeholders_found,
    read_dates,
    read_unasked,
    recorded,
    recorded_formats,
)
from ingest.loaders import read_table
from ui.state import TUTORIAL_COHORT_PATH

S = pd.Series
T = pd.Timestamp


@pytest.mark.parametrize(
    ("format_id", "values", "read"),
    [
        (
            "iso",
            ["2024-12-31", "2024/01/05 10:30", "2024.02.30"],
            [T("2024-12-31"), T("2024-01-05 10:30"), None],
        ),
        (
            "day_first",
            ["31/12/2024", "05-03-2021 14:30:15", "31.02.2021"],
            [T("2024-12-31"), T("2021-03-05 14:30:15"), None],
        ),
        ("month_first", ["12/31/2024", "03/05/2021"], [T("2024-12-31"), T("2021-03-05")]),
        (
            "ymd_compact",
            ["20241231", "17991231"],
            [T("2024-12-31"), None],
        ),  # a year before 1800 is not one
        ("dmy_compact", ["31122024", "05032021"], [T("2024-12-31"), T("2021-03-05")]),
        ("excel_serial", [45657, "45657", 1.5], [T("2024-12-31"), T("2024-12-31"), None]),
    ],
)
def test_each_format_reads_its_shape_and_real_dates_only(format_id, values, read) -> None:
    got = read_dates(S(values, dtype=object), format_id)
    assert [None if pd.isna(v) else v for v in got] == read
    assert str(got.dtype) == "datetime64[us]"


def test_the_formats_are_a_catalogue_of_ids_never_renamed() -> None:
    assert DATE_FORMATS.ids() == (
        "iso",
        "day_first",
        "month_first",
        "ymd_compact",
        "dmy_compact",
        "excel_serial",
        "dates",
    )
    assert DATE_FORMATS.get("day_first").other_order == "month_first"
    assert [f.id for f in DATE_FORMATS if not f.writing] == ["dates"]  # it reads no text


def test_years_from_1_to_9999_hold_and_a_blank_is_missing() -> None:
    got = read_dates(S(["1582-10-14", "9999-12-31", "  ", None]), "iso")
    assert got.tolist()[:2] == [T("1582-10-14"), T("9999-12-31")] and got[2:].isna().all()


def test_a_two_digit_year_reads_only_with_a_pivot() -> None:
    values = S(["05/03/21", "05/03/26", "05/03/27", "05/03/68"])
    assert read_dates(values, "day_first").isna().all()
    assert [d.year for d in read_dates(values, "day_first", pivot=26)] == [
        2021,
        2026,
        1927,
        1968,
    ]  # never %y's 2068


def _slash(day_only: int, month_only: int, ambiguous: int) -> S:
    return S(["13/01/2021"] * day_only + ["01/13/2021"] * month_only + ["05/03/2021"] * ambiguous)


@pytest.mark.parametrize(
    ("day_only", "month_only", "ambiguous", "decided", "found"),
    [
        (5, 0, 95, True, "day_first"),  # 5 of 100 = ceil(0.05 n): the data decide
        (4, 0, 96, False, "day_first"),  # one fewer: asked, pre-filled day first
        (0, 5, 95, True, "month_first"),
        (600, 1, 0, False, "day_first"),  # a conflict: asked, the minority unread
        (0, 0, 100, False, "day_first"),  # no evidence (every visit on a day <= 12): asked
    ],
)
def test_the_data_decide_the_order_only_when_they_show_it(
    day_only, month_only, ambiguous, decided, found
) -> None:
    detection = detect(_slash(day_only, month_only, ambiguous), dayfirst=True)
    assert (detection.format, detection.decided) == (found, decided)
    assert (detection.day_first_only, detection.month_first_only) == (day_only, month_only)
    one_way = bool(day_only) != bool(
        month_only
    )  # under 5 %, one way only: pre-filled from those values
    assert detection.order_source == (
        "data" if decided else "few_values" if one_way else "import_setting"
    )


def test_an_order_not_shown_is_pre_filled_from_the_import_setting() -> None:
    assert detect(_slash(0, 0, 10), dayfirst=False).format == "month_first"
    assert detect(_slash(0, 0, 10), dayfirst=True).format == "day_first"


@pytest.mark.parametrize(("shaped", "decided"), [(950, True), (949, False)])
def test_a_shape_at_95_percent_is_chosen_and_below_it_proposed(shaped: int, decided: bool) -> None:
    values = S(["2021-03-05"] * shaped + ["unknown"] * (1000 - shaped))
    detection = detect(values, dayfirst=True)
    assert (detection.format, detection.decided, detection.shape) == ("iso", decided, shaped)


def test_two_digit_years_always_ask_for_a_pivot() -> None:
    detection = detect(S(["13/03/21", "05/03/21"]), dayfirst=True)
    assert (detection.format, detection.decided, detection.two_digit_years) == (
        "day_first",
        False,
        2,
    )


def test_partial_dates_are_counted_and_never_completed() -> None:
    values = S(["2021", "03/2021", "2021-03", "05/03/2021"])
    assert partial_dates(values) == 3
    assert read_dates(values, "day_first").notna().sum() == 1
    assert detect(S(["2021", "03/2021"]), dayfirst=True).format is None


def test_excel_serial_numbers_are_proposed_for_a_date_column_and_never_chosen() -> None:
    serials = S([44197, 44562, 45657])
    proposed = detect(serials, dayfirst=True, name="admission_date")
    assert (proposed.format, proposed.decided) == ("excel_serial", False)
    assert detect(serials, dayfirst=True, name="fu_days").format is None  # a duration is not a date
    assert detect(S([0, 1, 45657]), dayfirst=True, name="admission_date").format is None


def test_placeholder_dates_are_found_and_set_to_missing_when_chosen() -> None:
    assert {p.date for p in PLACEHOLDERS if not p.preselected} == {
        "1904-01-01",
        "1960-01-01",
        "1970-01-01",
    }
    dates = read_dates(S(["01/01/1900", "15/03/2021", "31/12/9999", "01/01/1900"]), "day_first")
    assert placeholders_found(dates) == {"1900-01-01": 2, "9999-12-31": 1}
    table = pd.DataFrame({"d": ["01/01/1900", "15/03/2021", "31/12/9999"]})
    read = convert(table, {"d": {"format": "day_first", "placeholders_to_missing": ["1900-01-01"]}})
    assert read["d"].tolist()[1:] == [T("2021-03-15"), T("9999-12-31")] and pd.isna(read["d"][0])
    assert table["d"][0] == "01/01/1900"  # the table given is left as it was


def test_a_column_of_dates_has_nothing_to_detect() -> None:
    assert detect(S(pd.to_datetime(["2021-03-05"])), dayfirst=True) == Detection(None, False, 1, 0)


def test_the_tutorials_dates_are_day_first_by_their_values() -> None:
    raw = TUTORIAL_COHORT_PATH.read_bytes()
    df = read_table(raw, TUTORIAL_COHORT_PATH.name, ParseOptions(dayfirst=True)).df
    for column, day_only in (("enrol_date", 740), ("last_contact_date", 1041)):
        detection = detect(
            df[column], dayfirst=False, name=column
        )  # the data decide, whatever the setting
        assert (detection.format, detection.decided, detection.order_source) == (
            "day_first",
            True,
            "data",
        )
        assert (detection.day_first_only, detection.month_first_only) == (day_only, 0)
        assert read_dates(df[column], "day_first").notna().sum() == df[column].notna().sum() == 1206


def test_a_large_column_reads_without_parsing_value_by_value() -> None:
    values = S(["05/03/2021", "13/03/2021", "2021-03-05"] * 10_000)
    start = time.perf_counter()
    detect(values, dayfirst=True)
    read_dates(values, "day_first")
    assert time.perf_counter() - start < 5  # 0.3 s measured; dateutil took seconds per column


def test_the_report_counts_what_reading_found() -> None:
    values = S(
        [
            "05/03/2021",
            "04/04/2021",
            "13/03/21",
            "15/03/2030 10:00",
            "01/01/1900",
            "1899",
            "01/01/1883",
            None,
        ]
    )
    report = date_report(values, "day_first", pivot=26, extraction=date(2026, 10, 29))
    assert report.to_record() == {
        "values": 7,
        "unreadable": 1,  # 1899, a year alone
        "partial": 1,
        "ambiguous": 1,  # 05/03; 04/04 and 01/01 read the same both ways
        "two_digit_years": 1,
        "with_time": 1,
        "before_1900": 1,  # 1883
        "after_extraction": 1,  # 2030
        "january_first": False,
        "month_first_day": False,
    }
    assert report.placeholders == 1  # 1900-01-01: on screen only, never recorded
    assert (
        date_report(values, "day_first", pivot=26).after_extraction is None
    )  # no extraction date given


@pytest.mark.parametrize(
    ("values", "january", "month"),
    [
        (
            ["01/01/2020"] * 5 + ["15/06/2020"] * 10,
            True,
            False,
        ),  # 1 January no longer among the 1sts
        (["01/01/2020"] * 4 + ["15/06/2020"], False, False),  # fewer than 5 on the day
        (["01/03/2020"] * 5 + ["15/06/2020"] * 20, False, True),
        (
            ["01/03/2020"] * 5 + ["15/06/2020"] * 100,
            False,
            False,
        ),  # 4.8 %: what the 1st of a month holds anyway
    ],
)
def test_dates_heaped_on_a_first_day_are_told(
    values: list[str], january: bool, month: bool
) -> None:
    report = date_report(S(values), "day_first")
    assert (report.january_first, report.month_first_day) == (january, month)


@pytest.mark.parametrize(
    ("values", "name", "found"),
    [
        (
            [f"2023{i:04d}" for i in range(1, 400)] + ["pending"],
            "patient_code",
            None,
        ),  # identifiers, not dates
        (
            [20210305, 20220414, 20230101] * 10,
            "visit_date",
            "ymd_compact",
        ),  # whole numbers, eight digits
        ([5032021, 14042022, 1012023] * 10, "date_visite", "dmy_compact"),  # a leading zero lost
        ([3200, 2800, 4100] * 10, "birth_weight", None),  # a measure named like a date
        ([1950, 1962, 1971] * 10, "annee_naissance", None),  # years, below 1910 as serials
        ([120, 3000, 45] * 10, "days_to_death", None),  # a duration
        (
            [44197, 44562, 45657] * 10,
            "stage_date",
            "excel_serial",
        ),  # "stage" holds "age", but is no measure
        ([44197, 44562, 45657] * 10, "décès", "excel_serial"),
    ],
)
def test_numbers_and_digits_are_dates_only_when_they_read_as_dates(values, name, found) -> None:
    detection = detect(pd.Series(values), dayfirst=True, name=name)
    assert detection.format == found
    assert (
        not detection.decided or found is None or isinstance(values[0], str)
    )  # numbers are only proposed


def test_an_order_shown_one_way_by_a_few_values_is_pre_filled_from_them() -> None:
    """30 of 1,000 values read only day first, none only month first: the import's month first swapped 888 others."""
    gen = np.random.default_rng(1)
    ambiguous = [
        f"{d:02d}/{m:02d}/2021"
        for d, m in zip(gen.integers(1, 13, 970), gen.integers(1, 13, 970), strict=True)
    ]
    day_only = [
        f"{d}/{m:02d}/2021"
        for d, m in zip(gen.integers(13, 29, 30), gen.integers(1, 13, 30), strict=True)
    ]
    found = detect(pd.Series(ambiguous + day_only), dayfirst=False, name="visit")
    assert (found.format, found.order_source, found.decided) == (
        "day_first",
        "few_values",
        False,
    )  # asked


def test_a_heap_on_1_january_is_not_a_heap_on_the_first_of_the_month() -> None:
    """50 more dates on 1 January among 1,000 spread over the year set the 1st-of-the-month flag too (87 > 65.7)."""
    spread = pd.date_range("2020-01-01", periods=1000, freq="9h").strftime("%d/%m/%Y").tolist()
    report = date_report(S(spread + ["01/01/2021"] * 50), "day_first")
    assert (report.january_first, report.month_first_day) == (True, False)


def test_dates_spread_over_the_year_are_not_told_heaped() -> None:
    """Five times the expected share flagged even dates by chance one time in ten at n = 76."""
    even = pd.date_range("2020-01-01", periods=76, freq="4D19h").strftime("%d/%m/%Y").tolist()
    report = date_report(S(even), "day_first")
    assert (report.january_first, report.month_first_day) == (False, False)


def test_a_merge_reads_the_format_the_last_conversion_recorded() -> None:
    conversion = {"function": "data_type_conversion"}
    steps = [
        {**conversion, "params": {"method": "smart_parse_dates", "columns": ["a"]}},
        {
            **conversion,
            "params": {
                "method": METHOD,
                "formats": {
                    "a": {"format": "day_first", "order_source": "user"},
                    "b": {"format": "iso"},
                },
            },
        },
        {"function": "enrichment", "params": {"formats": {"a": {"format": "iso"}}}},
        {
            **conversion,
            "params": {
                "method": METHOD,
                "formats": {
                    "a": {"format": "month_first", "pivot": 30, "placeholders_to_missing": []}
                },
            },
        },
    ]
    assert recorded_formats(steps) == {
        "a": {"format": "month_first", "pivot": 30},
        "b": {"format": "iso"},
    }
    assert recorded_formats(steps[:1]) == {}  # a conversion recorded before M6 holds no format
    renamed = [
        *steps,
        {"function": "rename_columns", "params": {"mapping": {"a": "visit", "b": "a"}}},
    ]
    assert recorded_formats(renamed) == {
        "visit": {"format": "month_first", "pivot": 30},
        "a": {"format": "iso"},  # the column now named a: b's format, never a's
    }


def test_a_column_already_dates_is_checked_as_it_is() -> None:
    """Date cells read on load are counted as a conversion counts, and their placeholders set to missing; never read
    again from text."""
    held = S([T("1900-01-01"), T("2021-03-15 10:30"), pd.NaT, T("2099-12-31")], name="visit")
    assert read_dates(held, AS_DATES) is held
    report = date_report(held, AS_DATES, extraction=date(2024, 1, 1), dates=held)
    assert (report.values, report.unreadable, report.partial, report.ambiguous) == (3, 0, 0, 0)
    assert (report.with_time, report.placeholders, report.after_extraction) == (1, 2, 1)
    days = ["1900-01-01", "2099-12-31"]
    out = convert(
        pd.DataFrame({"visit": held}),
        {"visit": {"format": AS_DATES, "placeholders_to_missing": days}},
    )
    assert out["visit"].isna().tolist() == [True, False, True, True]
    with pytest.raises(ValueError, match="'visit' does not hold dates"):
        read_dates(S(["2021-03-15"], name="visit"), AS_DATES)
    conversion = {"function": "data_type_conversion"}
    steps = [
        {**conversion, "params": {"method": METHOD, "formats": {"visit": {"format": "day_first"}}}},
        {**conversion, "params": {"method": METHOD, "formats": {"visit": {"format": AS_DATES}}}},
    ]
    assert recorded_formats(steps) == {
        "visit": {"format": "day_first"}
    }  # how a merge reads a file's visit


def test_dates_completed_to_the_first_are_pre_filled_from_the_spread_of_their_months() -> None:
    """No value shows the order, but read day first a month-first column of dates completed to the 1st, over more
    than one year, falls in one month (January): month first is pre-filled, whatever the setting, and asked; and the
    other way round."""
    month_first = pd.Series([f"{m:02d}/01/{y}" for y in (2022, 2023) for m in range(1, 13)] * 15)
    found = detect(month_first, dayfirst=True, name="visit")
    assert (found.format, found.order_source, found.decided) == ("month_first", "one_month", False)
    day_first = pd.Series([f"01/{m:02d}/{y}" for y in (2022, 2023) for m in range(1, 13)] * 15)
    found = detect(day_first, dayfirst=False, name="visit")
    assert (found.format, found.order_source, found.decided) == ("day_first", "one_month", False)
    # a constant month is no day completed to the 1st (a March window, a campaign every March, written day first),
    # nor is a constant 1 within one year (a January window): the setting decides, as before
    march = pd.Series([f"{d:02d}/03/{y}" for y in (2022, 2023) for d in range(1, 13)] * 15)
    found = detect(march, dayfirst=True, name="visit")
    assert (found.format, found.order_source) == ("day_first", "import_setting")
    january = pd.Series([f"{d:02d}/01/2023" for d in range(1, 13)] * 30)
    found = detect(january, dayfirst=True, name="visit")
    assert (found.format, found.order_source) == ("day_first", "import_setting")
    # a value that shows the order still decides, and two months are no spread
    assert (
        detect(pd.Series(["13/01/2023", *month_first]), dayfirst=True).order_source == "few_values"
    )
    assert (
        detect(pd.Series(["01/01/2023", "02/01/2023"] * 50), dayfirst=True).order_source
        == "import_setting"
    )


def _days_written(first_day: str = "2023-01-01", periods: int = 400) -> pd.Series:
    return pd.Series(pd.date_range(first_day, periods=periods, freq="D")).dt.strftime("%d/%m/%Y")


def test_a_column_is_read_unasked_only_as_its_conversion_would_read_it() -> None:
    """
    The missing-data scan compares as times the text columns Clean > Dates converts without asking: the data decide
    the way of writing, at most 5 % of the values do not read, and the placeholder dates ticked by default are set to
    missing, as the conversion sets them with its defaults.
    """
    written = _days_written()
    dates = read_unasked(written, detect(written, dayfirst=False, name="visit"))
    assert dates is not None and dates.notna().all()
    assert dates.equals(read_dates(written, "day_first"))
    # every day 12 or under: the order of day and month is asked
    low = written[pd.to_datetime(written, format="%d/%m/%Y").dt.day <= 12].reset_index(drop=True)
    assert read_unasked(low, detect(low, dayfirst=True, name="visit")) is None
    # 10 % of values that are not dates: fewer than 95 % have the shape, the way of writing is only proposed
    unread = written.copy()
    unread[: len(unread) // 10] = "not known"
    found = detect(unread, dayfirst=True, name="visit")
    assert not found.decided and read_unasked(unread, found) is None
    # 6 % with the shape that read as no real date: the conversion asks ("Convert anyway")
    bad = written.copy()
    bad[:24] = "31/02/2023"
    found = detect(bad, dayfirst=True, name="visit")
    assert found.decided and read_unasked(bad, found) is None
    # 4 %: read, those values missing
    few = written.copy()
    few[:16] = "31/02/2023"
    found = detect(few, dayfirst=True, name="visit")
    assert found.decided and int(read_unasked(few, found).isna().sum()) == 16
    # a placeholder date ticked by default is missing; one a person may have (1 January 1970) stays
    held = written.copy()
    held[0], held[1] = "01/01/1900", "01/01/1970"
    read = read_unasked(held, detect(held, dayfirst=True, name="visit"))
    assert pd.isna(read[0]) and read[1] == T("1970-01-01")
    assert UNREADABLE == 0.05
    # two-digit years ask for a pivot; Excel serial numbers are never read unasked; a column of dates is no text:
    # detect() gives it no format, and the format of a column already of dates reads no text
    short = pd.Series(pd.date_range("2023-01-13", periods=200, freq="D")).dt.strftime("%d/%m/%y")
    assert read_unasked(short, detect(short, dayfirst=True, name="visit")) is None
    serials = pd.Series(np.arange(45_000, 45_400))
    assert read_unasked(serials, detect(serials, dayfirst=True, name="visit_date")) is None
    assert read_unasked(written, Detection(None, False, 400, 0)) is None
    held_dates = pd.Series(pd.date_range("2023-01-13", periods=400, freq="D"))
    assert read_unasked(held_dates, Detection(AS_DATES, True, 400, 400)) is None


def test_a_reading_unasked_gives_the_dates_the_conversion_gives_with_its_defaults() -> None:
    """
    The scan's reading and the conversion with the placeholder dates it ticks by default give the same dates: a
    placeholder set to missing, a time of day kept, a day that does not exist missing, a blank missing.
    """
    written = _days_written()
    written[0], written[1], written[2], written[3] = (
        "01/01/1900",
        "15/03/2023 14:30",
        "31/02/2023",
        " ",
    )
    found = detect(written, dayfirst=True, name="visit")
    read = read_unasked(written, found)
    how = {"format": found.format, "placeholders_to_missing": list(PRESELECTED)}
    converted = convert(pd.DataFrame({"visit": written}), {"visit": how})["visit"]
    pd.testing.assert_series_equal(read, converted, check_names=False)
    assert read[1] == T("2023-03-15 14:30") and read[[0, 2, 3]].isna().all()
    assert "1900-01-01" in PRESELECTED and "1970-01-01" not in PRESELECTED


def test_a_reading_unasked_counts_the_values_of_the_column_it_reads() -> None:
    """
    A detection made on another frame counted other rows (600 rows read with the 1,206 rows' count were not read, and
    the reverse counted -606 values left out): the values are counted on the column read.
    """
    written = _days_written()
    written[:16] = "31/02/2023"  # 4 % of the 400 values: read
    found = detect(written, dayfirst=True, name="visit")
    assert read_unasked(written, found) is not None
    # the first 200 rows hold the 16 (8 %): the conversion of these rows alone would ask
    assert read_unasked(written[:200], found) is None
    # the last 200 hold none: read, every value a date
    later = read_unasked(written[200:], found)
    assert later is not None and later.notna().all() and len(later) == 200


@pytest.mark.parametrize(("unread", "asked"), [(16, False), (24, True)])
def test_a_reading_unasked_asks_where_the_conversion_asks(unread: int, asked: bool) -> None:
    """The conversion holds a column back, asking, by the rule the scan's reading follows: one count, one threshold."""
    written = _days_written()
    written[:unread] = "31/02/2023"
    found = detect(written, dayfirst=True, name="visit")
    report = date_report(written, found.format)
    assert asks_first(report.unreadable, report.values) is asked
    assert (read_unasked(written, found) is None) is asked


def test_a_value_is_recorded_unless_blank() -> None:
    """A blank is missing, as reading a column counts it: the scan counted a blank among the values left out."""
    values = pd.Series(["01/02/2023", "", "  ", None, np.nan, "not known"], dtype=object)
    assert recorded(values).tolist() == [True, False, False, False, False, True]
    # more than UNREADABLE of the values recorded: asked; none recorded: nothing to ask
    assert not asks_first(5, 100) and asks_first(6, 100) and not asks_first(0, 0)
