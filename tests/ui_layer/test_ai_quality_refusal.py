"""AI quality (app_pages/rag_monitoring.py) when the engine's index has changed since it started (AppTest): a search
of it is refused (``IndexChanged``), and the page says so instead of scoring an answer given without the documents.
Nothing is recorded: the quality record holds no score of such an answer. A refusal of the page's own search asks the
chat model nothing; one inside a suggestion, which the engine goes on without, is seen by a look after its answer. A
suggestion whose own search failed, unrefused, is scored, with a line saying that the library was not searched, and
its record keeps the fact with the score."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from manage.vectorstores.base import SEARCH_REFUSED
from tests.ui_layer.drawn_order import after, texts
from ui.components.text import plain


class _Engine:
    """An engine whose searches another tab's start refuses from the ``refused``-th on (0: every one), and whose index
    reads as changed once one was refused; it counts what its chat model is asked."""

    def __init__(self, refused: int) -> None:
        self.refused, self.searched, self.asked = refused, 0, 0
        self.vector_store = SimpleNamespace(similarity_search=self._search, changed=self._changed)
        self.llm = SimpleNamespace(invoke=self._ask)

    def _search(self, query: str, k: int = 4) -> list[Any]:
        from manage.vectorstores.base import IndexChanged

        self.searched += 1
        if self.searched > self.refused:
            raise IndexChanged(SEARCH_REFUSED)
        return [SimpleNamespace(page_content="eGFR is estimated from the creatinine [kidney.pdf]")]

    def _changed(self) -> bool:
        return self.searched > self.refused

    def _ask(self, prompt: str) -> Any:
        self.asked += 1
        return SimpleNamespace(content="From the creatinine.")

    def suggest_computed_variables(
        self, columns: list[str], search_hint: str = "", num_suggestions: int = 3
    ) -> tuple[dict[str, str], None]:
        """As the engine does: a search of its own, whose refusal it goes on without (no passages)."""
        from manage.vectorstores.base import IndexChanged

        try:
            self._search(search_hint)
        except IndexChanged:
            pass  # on purpose: the engine's suggestions go on without passages when their search is refused
        self.asked += 1
        return {"bmi_kg_m2": "weight_kg / (height_m ** 2)"}, None


class _Evaluator:
    """Scores every answer 7 out of 10 and keeps what the page records."""

    def __init__(self) -> None:
        self.llm: Any = None
        self.recorded: list[dict[str, Any]] = []

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "overall_score": 7.0,
            "context_relevance": 7,
            "faithfulness": 7,
            "answer_relevance": 7,
        }

    def log_result(self, result: dict[str, Any]) -> None:
        self.recorded.append(result)

    def get_recent_evaluations(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.recorded[-limit:]


def _quality(run: str) -> None:
    import streamlit as st

    from app_pages.rag_monitoring import run_single_evaluation, run_test_suite_with_progress

    evaluator, engine = st.session_state["evaluator"], st.session_state["engine"]
    if run == "evaluation":
        run_single_evaluation(evaluator, engine, "How is kidney function estimated?", "generic_qa")
    elif run == "suggestion":
        run_single_evaluation(evaluator, engine, "body mass", "suggest_computed_variables")
    else:
        tests = [
            {"id": "kidney", "query": "How is kidney function estimated?"},
            {"id": "bmi", "query": "What is a BMI?"},
            {"id": "egfr", "query": "Which equation gives the eGFR?"},
        ]
        run_test_suite_with_progress(evaluator, engine, tests, ["kidney", "bmi", "egfr"])


class _FailedSearch(_Engine):
    """An engine whose suggestion's own search fails (the vector database, the embedding provider) without being
    refused: the engine goes on without passages, and says so (``library_searched``)."""

    def suggest_computed_variables(
        self, columns: list[str], search_hint: str = "", num_suggestions: int = 3
    ) -> tuple[dict[str, str], None]:
        self.library_searched = False
        self.asked += 1
        return {"bmi_kg_m2": "weight_kg / (height_m ** 2)"}, None


def _page(
    run: str, refused: int, kind: type[_Engine] = _Engine
) -> tuple[AppTest, _Engine, _Evaluator]:
    at = AppTest.from_function(_quality, kwargs={"run": run}, default_timeout=60)
    engine, evaluator = kind(refused), _Evaluator()
    at.session_state["engine"], at.session_state["evaluator"] = engine, evaluator
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at, engine, evaluator


def test_an_evaluation_of_a_changed_index_says_so_and_records_nothing() -> None:
    """The Quick Evaluation went on without passages: it asked the chat model with "No context retrieved", scored the
    answer, recorded the score and said "Evaluation complete"."""
    at, engine, evaluator = _page("evaluation", refused=0)
    assert [e.value for e in at.error] == [plain(SEARCH_REFUSED)]
    assert engine.asked == 0 and evaluator.recorded == [] and not at.success

    # nothing changed: scored and recorded, as before
    at, engine, evaluator = _page("evaluation", refused=1)
    assert not at.error and engine.asked == 1 and len(evaluator.recorded) == 1


def test_a_suggestion_answered_after_the_index_changed_is_not_scored() -> None:
    """The two suggestion modes search again inside the engine, which goes on without passages when that search is
    refused: the page's own search had passed, and the page scored and recorded an answer made without them."""
    # the page's search passes; the engine's own, in the suggestion, is refused
    at, engine, evaluator = _page("suggestion", refused=1)
    assert engine.searched == 2 and engine.asked == 1
    assert [e.value for e in at.error] == [plain(SEARCH_REFUSED)]
    assert evaluator.recorded == [] and not at.success

    # nothing changed: scored and recorded, as before
    at, engine, evaluator = _page("suggestion", refused=2)
    assert not at.error and len(evaluator.recorded) == 1 and at.success


def test_a_suggestion_drawn_without_the_library_is_scored_and_says_so() -> None:
    """A suggestion's own search that failed, unrefused, gave a score with no word that the suggestion was drawn
    without the documents its context relevance and faithfulness are measured against."""
    from manage.rag_library import LIBRARY_NOT_SEARCHED

    at, engine, evaluator = _page("suggestion", refused=5, kind=_FailedSearch)
    assert not at.error and len(evaluator.recorded) == 1 and at.success
    line = f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}"
    assert [c.value for c in at.caption] == [line]
    assert after(at.main, "Evaluation complete!") == line  # under the score, above its three parts
    assert evaluator.recorded[0]["library_searched"] is False  # kept with the score

    at, engine, evaluator = _page("suggestion", refused=5)  # its search answered: no line, no field
    assert at.success and not at.caption
    assert len(evaluator.recorded) == 1 and "library_searched" not in evaluator.recorded[0]


def _details() -> None:
    import streamlit as st

    from app_pages.rag_monitoring import render_evaluation_details

    render_evaluation_details(st.session_state["evaluator"])


def test_a_score_read_later_still_says_that_the_library_was_not_searched() -> None:
    """The line showed once, under the score of its run: in the details read later the score stood among the others
    with no word of it. The table tells it apart too, in a column drawn only when the list holds such a score."""
    from manage.rag_library import LIBRARY_NOT_SEARCHED

    evaluator = _Evaluator()
    score = {"function_name": "suggest_computed_variables", "overall_score": 7.0}
    evaluator.recorded = [
        score | {"eval_id": "a1", "library_searched": False},
        score | {"eval_id": "b2"},
    ]
    at = AppTest.from_function(_details, default_timeout=60)
    at.session_state["evaluator"] = evaluator
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    searched, without = at.expander  # the last one recorded first
    line = f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}"
    assert [c.value for c in without.caption] == [line]
    assert texts(without)[0] == line  # first in the score's details
    assert not searched.caption
    table = at.dataframe[0].value
    assert list(table["Library searched"]) == ["", "no"]
    # beside the score: added last, the column lies past the table's right edge on a common screen
    assert list(table.columns)[list(table.columns).index("Overall") + 1] == "Library searched"

    evaluator.recorded = [
        score | {"eval_id": "b2"}
    ]  # no score of the list has the mark: no column for it
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert not at.caption and "Library searched" not in at.dataframe[0].value.columns


def test_the_details_list_the_last_evaluation_first() -> None:
    """The list ran from the oldest record to the newest: the score just recorded stood at the table's end, and
    the Detailed View, which draws five, left it out as soon as the list held six."""
    evaluator = _Evaluator()
    evaluator.recorded = [
        {"function_name": f"run {n}", "eval_id": f"id-{n}", "overall_score": float(n)}
        for n in range(1, 8)
    ]
    at = AppTest.from_function(_details, default_timeout=60)
    at.session_state["evaluator"] = evaluator
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert list(at.dataframe[0].value["Function"]) == [f"run {n}" for n in range(7, 0, -1)]
    assert [e.label for e in at.expander] == [
        f"#{i}: run {n} - Score: {n:.1f}" for i, n in enumerate(range(7, 2, -1), 1)
    ]
    # the records themselves, which the export writes, stay in the order they were made
    assert [e["eval_id"] for e in evaluator.recorded] == [f"id-{n}" for n in range(1, 8)]


def test_the_bars_of_the_details_read_a_score_out_of_ten() -> None:
    """With no format given, Streamlit labelled the bar of a score of 6 out of 10 "6%"."""
    evaluator = _Evaluator()
    evaluator.recorded = [{"function_name": "custom", "overall_score": 6.0, "faithfulness": 6}]
    at = AppTest.from_function(_details, default_timeout=60)
    at.session_state["evaluator"] = evaluator
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    columns = json.loads(at.dataframe[0].proto.columns)
    for name in ("Context", "Faithful", "Relevance"):
        bar = columns[name]["type_config"]
        assert bar["type"] == "progress" and bar["format"] == "%g / 10", name
        assert (bar["min_value"], bar["max_value"]) == (0, 10), name


def test_a_test_suite_stops_at_its_first_refused_search_and_says_why() -> None:
    """The test suite read ERROR for each test, without a word of why, and went on with the next one."""
    # the second test's search is refused: the third is not run
    at, engine, evaluator = _page("suite", refused=1)
    assert [e.value for e in at.error] == [plain(SEARCH_REFUSED)]
    assert engine.searched == 2 and engine.asked == 1 and len(evaluator.recorded) == 1
    assert any("1 passed, 0 failed, 2 not run" in m.value for m in at.markdown)


def _whole_page() -> None:
    from app_pages.rag_monitoring import render_rag_monitoring

    render_rag_monitoring()


def test_a_score_just_recorded_is_in_the_other_tabs_at_once(tmp_path, monkeypatch) -> None:
    """They were drawn before the evaluation ran: "No evaluations recorded yet." stood in both until the next click,
    and after a second evaluation the list held the first alone."""
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    engine = _Engine(refused=99)
    engine.initialized = True
    at = AppTest.from_function(_whole_page, default_timeout=60)
    at.session_state["rag_manager"] = engine
    at.run()
    assert [i.value for i in at.info].count("No evaluations recorded yet.") == 1
    next(s for s in at.selectbox if s.label.startswith("Select RAG")).select("query (Q&A)").run()
    for asked in (1, 2):
        hint = next(t for t in at.text_input if t.label.startswith("Search Hint"))
        hint.input(f"question {asked}")
        next(b for b in at.button if b.label == "Run Evaluation").click().run()
        assert not at.exception, [str(e.value)[:300] for e in at.exception]
        listed = next(d.value for d in at.dataframe if "Overall" in d.value.columns)
        assert [q[:10] for q in listed["Query"]] == [f"question {n}" for n in range(asked, 0, -1)]
        # the Overview's table by function
        counted = next(d.value for d in at.dataframe if "Evaluations" in d.value.columns)
        assert counted["Evaluations"].sum() == asked


class _Unsure(_Engine):
    """An engine whose searches fail from the ``refused``-th on, without being refused, and whose chat model fails on
    the question about a BMI."""

    def _search(self, query: str, k: int = 4) -> list[Any]:
        self.searched += 1
        if self.searched > self.refused:
            raise ConnectionError("no answer for 'participant PX007'")
        return [SimpleNamespace(page_content=query)]

    def _changed(self) -> bool:
        return False

    def _ask(self, prompt: str) -> Any:
        if "BMI" in prompt:
            raise TimeoutError("the chat model did not answer about 'participant PX007'")
        return super()._ask(prompt)


def test_a_test_of_the_suite_that_ends_on_an_error_has_no_score_and_a_reason_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """It read "ERROR" with a score of 0, which nothing had given it, and neither the page nor the server's log said
    why."""
    with caplog.at_level(logging.DEBUG):
        at, engine, evaluator = _page("suite", refused=2, kind=_Unsure)
    assert any("1 passed, 2 failed" in m.value for m in at.markdown)
    table = at.dataframe[0].value
    assert list(table["Status"]) == ["PASSED", "ERROR", "ERROR"]
    assert table["Score"].iloc[0] == 7.0 and table["Score"].iloc[1:].isna().all()
    assert at.dataframe[0].proto.placeholder == "N/A"  # as the column beside it reads
    assert len(evaluator.recorded) == 1
    # one of the two had its search fail: said under the results
    line = ":orange[:material/warning:] Tests without a score because your document library could not be searched: 1."
    assert [c.value for c in at.caption] == [line] and after(at.main, "### Results") == line
    logged = [r for r in caplog.records if r.name == "app_pages.rag_monitoring"]
    assert [r.levelno for r in logged] == [logging.WARNING] * 2
    answer, search = [r.getMessage() for r in logged]
    assert "in its answer or its scores: TimeoutError" in answer
    assert "in its search of the document library: ConnectionError" in search
    assert not [w for w in ("PX007", "BMI", "eGFR") if w in answer + search]

    at, engine, evaluator = _page("suite", refused=3)  # every search and answer came: no line
    assert not at.caption and list(at.dataframe[0].value["Score"]) == [7.0] * 3
