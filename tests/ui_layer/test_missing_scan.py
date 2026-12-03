"""
The scan of missing data on Validate's dashboard says what it did. Its sentence read "Found N significant dependencies
(Adjusted p < 0.05)" whatever the correction chosen, "None" included; the page computed the correction again on the
engine's table; and "Auto-Detect" chose each test by a Shapiro-Wilk test, another rule than on the analysis pages.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import utils.analysis_utils as au
import utils.data_paths as dp
from app_pages.data_quality_dashboard import (
    SCAN_CORRECTIONS,
    SCAN_TESTS,
    SCAN_TESTS_NOTE,
    scan_shown,
)
from biostats.missing import _CORRECTION_ALIASES, _PREFERENCE_ALIASES
from ui import nav

MAIN = str(Path(__file__).resolve().parents[2] / "main.py")


def _frame(predictors: int = 10) -> pd.DataFrame:
    """A laboratory value missing when the first variable is high, and variables that have nothing to do with it."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({f"x{i}": rng.normal(size=300) for i in range(1, predictors + 1)})
    lab = rng.normal(size=300)
    lab[frame["x1"] > 0.5] = np.nan
    return frame.assign(lab=lab)


def _scan(frame: pd.DataFrame, correction: str) -> pd.DataFrame:
    return au.scan_missingness_dependencies(
        frame, target_cols=["lab"], correction=SCAN_CORRECTIONS[correction]
    )


def test_the_choices_are_those_the_engine_reads() -> None:
    """The selector shows what each choice runs; the values kept in the session are the engine's names."""
    assert all(key.lower() in _PREFERENCE_ALIASES for key in SCAN_TESTS)
    assert all(value in _CORRECTION_ALIASES for value in SCAN_CORRECTIONS.values())
    assert (
        "Welch" in SCAN_TESTS["Force Parametric"]
        and "Mann-Whitney" in SCAN_TESTS["Force Non-Parametric"]
    )
    assert "fewer than 15 values" in SCAN_TESTS_NOTE and "pre-test" in SCAN_TESTS_NOTE


@pytest.mark.parametrize("correction", ["Bonferroni", "Benjamini-Hochberg (FDR)"])
def test_an_adjusted_scan_says_how_it_was_adjusted(correction: str) -> None:
    table = _scan(_frame(), correction)
    shown, sentence, note = scan_shown(table, correction)
    under = int(table["Significant"].sum())
    name = correction.replace(" (FDR)", "")
    verb = "has" if under == 1 else "have"
    assert (
        sentence
        == f"{under} of 10 tests {verb} an adjusted p-value under 0.05 ({name} over the 10 tests)."
    )
    assert "Significant" not in shown.columns
    assert list(shown["Adjusted p < 0.05"]) == [
        "Yes" if value else "No" for value in table["Significant"]
    ]
    assert (
        list(shown.columns).index("Adjusted p < 0.05")
        == list(shown.columns).index("P-Value (Adj)") + 1
    )
    assert note == "Every test performed is listed. An association is not a cause."
    assert "Significant" in table.columns  # the engine's table is left as it was


def test_a_scan_of_one_test_is_said_in_the_singular() -> None:
    """It read "1 of 1 test has an adjusted p-value under 0.05 (Bonferroni over the 1 tests)."."""
    sentence = scan_shown(_scan(_frame(1), "Bonferroni"), "Bonferroni")[1]
    assert sentence.startswith(("0 of 1 test have ", "1 of 1 test has "))
    assert sentence.endswith("an adjusted p-value under 0.05 (Bonferroni over the 1 test).")


def test_a_scan_without_correction_says_unadjusted_and_what_chance_gives() -> None:
    table = _scan(_frame(40), "None")
    shown, sentence, note = scan_shown(table, "None")
    under = int((table["P-Value"] < 0.05).sum())
    assert "P-Value (Adj)" not in shown.columns and "Adjusted p < 0.05" not in shown.columns
    assert list(shown["p < 0.05"]).count("Yes") == under >= 1
    assert sentence.startswith(f"{under} of 40 tests ")
    assert "p < 0.05, unadjusted: about 2 are expected by chance alone" in sentence
    assert "adjusted p-value" not in sentence
    assert "No adjustment was asked for" in note and "not a cause" in note
    # few tests: chance gives less than one, and the sentence does not say "about 0"
    few = scan_shown(_scan(_frame(4), "None"), "None")[1]
    assert "of 4 tests " in few and "fewer than 1 is expected by chance alone" in few


@pytest.fixture(scope="module")
def app(tmp_path_factory: pytest.TempPathFactory):
    previous = dp.DATA_ROOT
    dp.DATA_ROOT = str(tmp_path_factory.mktemp("data"))
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "scan_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    at.switch_page(nav.page_path("start")).run()
    at.button(key="start_sample").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    yield at
    dp.DATA_ROOT = previous


def _run_scan(app: AppTest) -> list[str]:
    next(button for button in app.button if button.label == "Run the scan").click().run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    return [str(info.value) for info in app.info]


def test_the_page_says_adjusted_only_when_it_adjusted(app: AppTest) -> None:
    app.switch_page(nav.page_path("validate")).run()
    app.radio(key="dq_mar_mode").set_value("Global Dependency Scan").run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    tests = app.selectbox(key="scan_test_pref")
    assert tests.value == "Auto-Detect" and list(tests.options) == list(SCAN_TESTS.values())
    assert any(SCAN_TESTS_NOTE in str(caption.value) for caption in app.caption)
    adjusted = _run_scan(app)  # Benjamini-Hochberg, the choice the page opens on
    assert any(
        "adjusted p-value under 0.05 (Benjamini-Hochberg over the" in text for text in adjusted
    ), adjusted
    app.selectbox(key="scan_correction").select("None").run()
    plain = _run_scan(app)
    assert any("p < 0.05, unadjusted:" in text for text in plain), plain
    assert not any("adjusted p-value" in text for text in plain), plain
    shown = [str(s.value) for s in app.success] + plain
    assert not any("significant dependencies" in text for text in shown), shown
