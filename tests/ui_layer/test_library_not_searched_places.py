"""The line "not searched" in the places that said nothing (AppTest): the AI renaming suggestions of Explore, and
an AI quality score of the column renaming.

The renaming searches the document library before it asks the chat model, and went on without passages when that
search was refused or failed: the page showed what came back as if it were drawn from the documents. The engine
now records it (tests/test_library_search.py); here, what each page shows and for how long.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from manage.rag_library import LIBRARY_NOT_SEARCHED
from tests.ui_layer.drawn_order import after, texts
from tests.ui_layer.test_ai_quality_refusal import _Engine as _QualityEngine
from tests.ui_layer.test_ai_quality_refusal import _Evaluator

MARK = ":orange[:material/warning:]"  # the mark of a note that something did not happen
LINE = f"{MARK} {LIBRARY_NOT_SEARCHED}"
SEARCHED = pytest.mark.parametrize(
    "searched", [False, True, None], ids=["not searched", "searched", "an engine of older code"]
)


class _Engine:
    """A running engine whose requests were drawn with or without the library (``library_searched``, as the engine
    sets it: None at a request's start, then what its search did); ``searched`` None: an engine of older code, which
    does not say. Once ``fails`` is set, a request gets a provider's error."""

    initialized = True
    formulas_registry: dict = {}

    def __init__(self, searched: bool | None, taxonomy: dict | None = None, **answers: Any) -> None:
        self.searched = searched
        self.variable_taxonomy = dict(taxonomy or {})
        self.answers = answers
        self.fails = False

    def _asked(self) -> None:
        if self.searched is not None:
            self.library_searched = None if self.fails else self.searched

    def suggest_column_renaming(self, columns, strategy="literature", progress_callback=None):
        self._asked()
        return (None, "its quota is spent") if self.fails else (self.answers["names"], None)


@pytest.fixture
def workspace(tmp_path: Path):
    previous = dp.DATA_ROOT
    dp.DATA_ROOT = str(tmp_path)
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    yield tmp_path
    dp.DATA_ROOT = previous


def _ok(at: AppTest) -> None:
    assert not at.exception, [str(e.value)[:300] for e in at.exception]


def _click(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click().run()
    _ok(at)


def _captions(node: Any) -> list[str]:
    return [c.value for c in node.caption]


def _drawn(node: Any, like: list[str]) -> list[str]:
    """The texts drawn from the one that reads as the first of ``like``, as many as ``like`` holds."""
    drawn = texts(node)
    start = drawn.index(like[0])
    return drawn[start : start + len(like)]


# --- Explore > Statistics & correlations > Columns Renaming > AI Renaming Suggestions (RAG) ---------------------


def _renaming() -> None:
    from types import SimpleNamespace

    import streamlit as st

    from app_pages.home import RenameColumnsComponent

    frame = st.session_state["working_df"]
    none: list[str] = []
    analyzer = SimpleNamespace(
        numeric_cols=list(frame.columns),
        categorical_cols=none,
        date_cols=none,
        binary_cols=none,
        low_cardinality_numeric_cols=none,
        non_binary_low_cardinality_numeric_cols=none,
        high_cardinality_cat_cols=none,
    )
    RenameColumnsComponent(frame, analyzer).display()


def _rename_list(engine: _Engine) -> AppTest:
    at = AppTest.from_function(_renaming, default_timeout=120)
    at.session_state["username"] = "renaming_user"
    at.session_state["working_df"] = pd.DataFrame({"sbp": [120.0, 131.0], "visit": [1.0, 2.0]})
    at.session_state["rag_manager"] = engine
    at.run()
    _ok(at)
    return at


AVAILABLE = "AI Suggestions available."
EARLIER_NAMES = "The suggestions below are those of an earlier request."
# an answer that is no list of names: the page shows it as the chat model wrote it
NO_LIST = [{"original": "sbp", "new": "systolic_bp"}]


@SEARCHED
def test_renaming_suggestions_drawn_without_the_library_say_so(
    workspace: Path, searched: bool | None
) -> None:
    at = _rename_list(_Engine(searched, names={"sbp": "systolic_bp"}))
    assert AVAILABLE not in " ".join(texts(at.main)) and LINE not in _captions(at)
    _click(at, "Generate Suggestions")
    assert any("Suggestions received!" in s.value for s in at.success)
    # in the request's run, then at the next one: the expander closed, the list's head stays
    for _ in range(2):
        assert any(AVAILABLE in i.value for i in at.info)
        # at the head of the list, right under the message that names the suggestions
        assert (after(at.main, AVAILABLE) == LINE) is (searched is False)
        assert _captions(at).count(LINE) == (1 if searched is False else 0)
        assert any("AI Suggestion:" in c for c in _captions(at))
        at.run()
        _ok(at)


@pytest.mark.parametrize(
    "names",
    [{}, {"sbp": "sbp", "visit": "visit"}, {"weight": "body_weight"}],
    ids=["an empty answer", "every name as it is", "no column of the table"],
)
@SEARCHED
def test_an_answer_with_no_new_name_says_so_and_keeps_nothing(
    workspace: Path, searched: bool | None, names: dict
) -> None:
    """Without passages the chat model, told to keep to the documents, often has no name to give: the page said
    "Click 'Apply' next to the suggestion" where there was none."""
    at = _rename_list(_Engine(searched, names=names))
    _click(at, "Generate Suggestions")
    assert "No new name was suggested." in [i.value for i in at.info]
    assert EARLIER_NAMES not in _captions(at)
    assert (after(at.main, "No new name was suggested.") == LINE) is (searched is False)
    assert not at.success and not any(AVAILABLE in i.value for i in at.info)
    assert "ai_renaming_suggestions" not in at.session_state
    at.run()  # the message was the request's: nothing of it is left
    _ok(at)
    assert LINE not in _captions(at) and not any("No new name" in i.value for i in at.info)


@pytest.mark.parametrize("first", [False, True], ids=["not searched", "searched"])
@pytest.mark.parametrize("later", ["an error", "no new name", "no list of names"])
def test_a_later_request_with_nothing_to_keep_leaves_the_names_with_their_own_line(
    workspace: Path, first: bool, later: str
) -> None:
    engine = _Engine(first, names={"sbp": "systolic_bp"})
    at = _rename_list(engine)
    _click(at, "Generate Suggestions")
    engine.searched = not first  # the later request's search did the opposite
    if later == "an error":
        engine.fails = True
    else:
        engine.answers["names"] = {} if later == "no new name" else NO_LIST
    _click(at, "Generate Suggestions")
    if later == "an error":
        assert any("its quota is spent" in e.value for e in at.error)
        assert EARLIER_NAMES not in _captions(at)
    else:
        # the later request's own line stands right under its answer, and only then whose the names below are: the
        # one's line was read as the other's
        answer = "No new name was suggested." if later == "no new name" else str(NO_LIST)
        said = [answer, *([LINE] if first else []), EARLIER_NAMES]
        assert _drawn(at.main, said) == said
    for _ in range(2):
        assert at.session_state["ai_renaming_suggestions"] == {"sbp": "systolic_bp"}
        assert (after(at.main, AVAILABLE) == LINE) is (first is False)
        at.run()
        _ok(at)


@SEARCHED
def test_an_answer_that_is_no_list_of_names_has_the_line_too(
    workspace: Path, searched: bool | None
) -> None:
    """It is shown as the chat model wrote it, names included."""
    at = _rename_list(_Engine(searched, names=NO_LIST))
    _click(at, "Generate Suggestions")
    assert [c.value for c in at.code] == [str(NO_LIST)] and not at.success
    assert EARLIER_NAMES not in _captions(at)
    assert (LINE in _captions(at)) is (searched is False)
    assert "ai_renaming_suggestions" not in at.session_state


def test_new_names_drawn_from_the_library_take_the_line_away(workspace: Path) -> None:
    engine = _Engine(False, names={"sbp": "systolic_bp"})
    at = _rename_list(engine)
    _click(at, "Generate Suggestions")
    assert after(at.main, AVAILABLE) == LINE
    engine.searched, engine.answers["names"] = True, {"visit": "visit_number"}
    _click(at, "Generate Suggestions")
    assert at.session_state["ai_renaming_suggestions"] == {"visit": "visit_number"}
    assert LINE not in _captions(at)


# --- Admin > AI quality > Quick Evaluation of the column renaming --------------------------------------------------


class _Renaming(_QualityEngine):
    """An engine whose column renaming searches the library itself, as the engine does, and says what its search
    did."""

    def __init__(self, refused: int, searched: bool | None) -> None:
        super().__init__(refused)
        self.renaming_searched = searched

    def suggest_column_renaming(self, columns: list[str]) -> tuple[dict[str, str], None]:
        if self.renaming_searched is not None:
            self.library_searched = self.renaming_searched
        self.asked += 1
        return {"sbp": "systolic_bp"}, None


def _quality(function: str = "suggest_column_renaming") -> None:
    import streamlit as st

    from app_pages.rag_monitoring import run_single_evaluation

    run_single_evaluation(
        st.session_state["evaluator"],
        st.session_state["engine"],
        "blood pressure",
        function,
    )


@SEARCHED
def test_a_renaming_scored_without_the_library_says_so_and_keeps_it_with_the_score(
    searched: bool | None,
) -> None:
    """The page's own search answers, so the judge has passages; the renaming's own search, inside the engine, did
    not: the score stood with no word that the names were drawn without the documents they are measured against."""
    at = AppTest.from_function(_quality, default_timeout=60)
    engine, evaluator = _Renaming(5, searched), _Evaluator()
    at.session_state["engine"], at.session_state["evaluator"] = engine, evaluator
    at.run()
    _ok(at)
    assert not at.error and at.success and len(evaluator.recorded) == 1
    assert (after(at.main, "Evaluation complete!") == LINE) is (searched is False)
    assert _captions(at) == ([LINE] if searched is False else [])
    if searched is False:
        assert evaluator.recorded[0]["library_searched"] is False
    else:
        assert "library_searched" not in evaluator.recorded[0]
