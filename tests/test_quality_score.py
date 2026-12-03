"""Global data-quality score: weighted decomposition, audit details behind lost points, and the charts."""

import numpy as np
import pandas as pd
import pytest

from core.progress import revision_labels
from explore.data_quality_auditor import DETAIL_COLUMNS, DataQualityAuditor
from explore.quality_score import (
    DEFAULT_WEIGHTS,
    OUTLIER_FREE,
    band,
    interpretation,
    weighted_score,
)
from ui.quality_charts import LOST_COLOR, history_figure, loss_figure, ring_figure

METRICS = {"Completeness": 98.0, "Uniqueness": 100.0, OUTLIER_FREE: 90.0, "Consistency": 100.0}


def test_global_score_is_100_minus_the_points_lost() -> None:
    q = weighted_score(METRICS, {"Completeness": 1, "Uniqueness": 1, OUTLIER_FREE: 2, "Consistency": 1})
    shares = {d.name: d.share for d in q.dimensions}
    assert shares[OUTLIER_FREE] == pytest.approx(0.4) and shares["Completeness"] == pytest.approx(0.2)
    assert q.total == pytest.approx((98 + 100 + 2 * 90 + 100) / 5)
    assert q.total == pytest.approx(100 - q.lost)
    assert [d.name for d in q.by_loss()][:2] == [OUTLIER_FREE, "Completeness"]
    assert q.by_loss()[0].lost == pytest.approx(4.0)


def test_missing_dimensions_and_zero_weights() -> None:
    q = weighted_score({**METRICS, "Domain Validity": None}, DEFAULT_WEIGHTS)
    assert "Domain Validity" not in {d.name for d in q.dimensions}  # no rules: left out, not counted as 0
    zero = weighted_score(METRICS, dict.fromkeys(METRICS, 0.0))
    assert zero.total == 0.0 and all(d.share == 0 for d in zero.dimensions)
    assert [d.name for d in q.dimensions] == ["Completeness", OUTLIER_FREE, "Consistency", "Uniqueness"]


def test_bands_and_interpretation() -> None:
    assert [band(s) for s in (95, 85, 60, 10)] == ["excellent", "good", "fair", "poor"]
    # the sentence says where the score lies and what the index found: the band's word read as a verdict
    assert interpretation(99.6).startswith(
        "A score of 90 or more: the index found few of the issues it counts."
    )
    assert interpretation(85.0).startswith("A score of 80 to under 90:")
    assert interpretation(60.0).startswith("A score of 50 to under 80:")
    assert interpretation(10.0).startswith("A score under 50:")
    # one dimension at 0 is enough for a score between 50 and 80: "several dimensions lose points" was not always so
    assert interpretation(71.4) == (
        "A score of 50 to under 80: the index loses more than a fifth of its points; start with the dimension that "
        "loses most."
    )


def test_the_sentence_reads_the_score_as_it_is_printed() -> None:
    """89.96 is printed "90.0": the sentence beside it read "80 to under 90", from the band of the unrounded score."""
    from explore.quality_score import score_text, shown_band

    assert score_text(89.96) == "90.0" and band(89.96) == "good" and shown_band(89.96) == "excellent"
    assert interpretation(89.96).startswith("A score of 90 or more:")
    assert interpretation(79.97).startswith("A score of 80 to under 90:")
    assert interpretation(49.96).startswith("A score of 50 to under 80:")
    assert shown_band(89.94) == "good" and interpretation(89.94).startswith("A score of 80 to under 90:")


def test_auditor_records_where_points_are_lost() -> None:
    df = pd.DataFrame(
        {
            "age": [30, 31, 32, 33, 34, 35, 36, 37, 38, 400.0],
            "sbp": [120, np.nan, 130, np.nan, 125, 128, 122, 127, 124, 126],
            "code": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
            "sex": ["M", "m", "F", "F ", "M", "F", "M", "F", "M", "F"],
        }
    )
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)  # one exact duplicate row
    auditor = DataQualityAuditor(df)
    auditor.run_audit()
    details = auditor.details
    for table in details.values():
        assert list(table.columns) == list(DETAIL_COLUMNS)
    completeness = details["Completeness"]
    assert completeness.iloc[0].tolist()[:3] == ["sbp", "empty cells", 2]
    assert details["Uniqueness"].iloc[0]["Count"] == 1
    validity = details[OUTLIER_FREE]
    assert "age" in set(validity["Where"]) and validity.set_index("Where").loc["age", "Count"] >= 1
    assert details["Consistency"].iloc[0][["Where", "Issue"]].tolist() == ["code", "numbers stored as text"]
    assert details["Uniformity"].iloc[0]["Where"] == "sex"


def test_revision_labels_name_each_version_of_the_data() -> None:
    steps = [
        {"function": "initial_load"},
        {"function": "rename_columns", "description": "Renamed 2 columns"},
        {"function": "imputation", "description": "Imputation (KNN)"},
        {"function": "apply_filter", "description": "Kept 480 of 500 rows"},
    ]
    assert revision_labels(steps) == ["as loaded", "Imputation (KNN)", "Kept 480 of 500 rows"]


def test_ring_is_built_from_the_dimensions() -> None:
    q = weighted_score(METRICS, DEFAULT_WEIGHTS)
    fig = ring_figure(q, previous=q.total - 1.0)
    pie = fig.data[0]
    assert sum(pie.values) == pytest.approx(100.0)  # earned + lost of every dimension
    assert pie.labels[0] == "Completeness" and pie.labels[1] == "Completeness: points lost"
    assert pie.marker.colors[1] == LOST_COLOR
    assert "weight 1" in pie.customdata[0] and "loses 0.50" in pie.customdata[0]
    texts = [a.text for a in fig.layout.annotations]
    assert texts[0] == f"<b>{q.total:.1f}</b>" and any("▲ 1.0 since the last check" in t for t in texts)
    assert len(ring_figure(q).layout.annotations) == 2  # no previous check, no delta
    # the score and "/ 100" take the theme's text colour: a fixed one read on one background only
    assert [a.font.color for a in ring_figure(q).layout.annotations] == [None, None]


def test_loss_bars_and_history() -> None:
    q = weighted_score(METRICS, DEFAULT_WEIGHTS)
    bars = loss_figure(q)
    assert bars is not None and list(bars.data[0].y) == [OUTLIER_FREE, "Completeness"]
    assert loss_figure(weighted_score(dict.fromkeys(METRICS, 100.0))) is None

    checks = [
        {"revision": 0, "label": "as loaded", "metrics": METRICS, "at": "2026-10-13T10:00:00"},
        {
            "revision": 1,
            "label": "Imputation (KNN)",
            "metrics": {**METRICS, "Completeness": 100.0},
            "at": "2026-10-13T10:05:00",
        },
    ]
    fig = history_figure(checks, DEFAULT_WEIGHTS)
    totals = list(fig.data[0].y)
    assert totals[1] - totals[0] == pytest.approx(2.0 / 4)  # completeness +2 points with a 1/4 share
    assert len(fig.data) == 1 + len(METRICS) and fig.data[1].visible == "legendonly"
    assert fig.layout.xaxis.ticktext[1] == "1. Imputation (KNN)"


def test_the_ring_s_hover_carries_a_dimension_s_note_as_text() -> None:
    q = weighted_score({"Completeness": 90.0, "Domain Validity": 99.0}, {})
    fig = ring_figure(q, notes={"Domain Validity": "3 rows break a rule <b>"})
    hovers = list(fig.data[0].customdata)
    (domain,) = [h for h in hovers if h.startswith("<b>Domain Validity</b>")]
    assert domain.endswith("<br>3 rows break a rule &lt;b&gt;")
    assert not any("rows break" in h for h in hovers if not h.startswith("<b>Domain Validity</b>"))


def test_a_failing_score_never_prints_100() -> None:
    from explore.quality_score import lost_text, score_text

    assert (score_text(99.99), score_text(99.96), score_text(100.0), score_text(97.64)) == (
        "99.99",
        "99.96",
        "100.0",
        "97.6",
    )
    assert (lost_text(0.01), lost_text(0.004), lost_text(2.34)) == ("0.01", "0.01", "2.3")
    q = weighted_score({"Completeness": 100.0, "Domain Validity": 99.99}, {})
    fig = loss_figure(q)
    assert fig is not None and list(fig.data[0].y) == ["Domain Validity"]  # a failing check is never hidden
    assert ring_figure(q).layout.annotations[0].text == "<b>99.99</b>"


def test_the_score_s_sentence_is_never_a_verdict_on_the_analysis() -> None:
    """It read "Excellent: ready for analysis." and "Fair: fix the main issues before reliable analysis.": the index
    counts empty cells, flagged outliers, declared rules, text formats and duplicate rows, and knows nothing of what
    an analysis needs."""
    for score in np.arange(0.0, 100.5, 0.5):
        for high in (False, True):
            said = interpretation(float(score), high_advice=high).lower()
            for word in ("ready", "excellent", "reliable", "clean"):
                assert word not in said, (score, high, said)
    assert interpretation(97.0).endswith("It does not judge whether the data suit an analysis.")
    assert interpretation(97.0, high_advice=True) == (
        "A score of 90 or more: review the high-priority advice below before analysis."
    )


def test_an_outcome_two_fifths_missing_is_not_called_ready() -> None:
    """Twenty columns, the outcome 40% missing: Completeness 98, a global score of 99.5, "Excellent: ready for
    analysis.", and for only advice "Great job! Your dataset looks clean and ready for analysis."."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({f"x{i}": rng.normal(0, 1, 500) for i in range(19)})
    df["outcome"] = rng.normal(0, 1, 500)
    df.loc[rng.random(500) < 0.40, "outcome"] = np.nan
    auditor = DataQualityAuditor(df)
    quality = weighted_score(auditor.run_audit())
    assert quality.total > 99 and df["outcome"].isna().mean() > 0.35
    (advice,) = auditor.advice
    assert advice["severity"] == "success" and advice["message"].startswith("No advice from these checks.")
    assert "they do not judge whether the data suit your analysis" in advice["message"]
    texts = (advice["message"] + " " + interpretation(quality.total)).lower()
    for word in ("ready", "clean", "great job", "excellent"):
        assert word not in texts, word
    # the ring gives the score and no word for its band
    assert [a.text for a in ring_figure(quality).layout.annotations] == [f"<b>{quality.total:.1f}</b>", "/ 100"]
