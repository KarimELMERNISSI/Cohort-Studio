"""Whether the AI suggestions searched the document library (LibrarySearchMixin.library_searched).

A search that raises, refused because another start changed the index or failed (the embedding provider, the
vector database), gave the chat model no passage, and the suggestions came back with no word of it, as if drawn
from the library. The engine now records it for the page, which says so under them; concepts drawn without the
library are not kept, so that the same request, once the library answers, is drawn from it.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from manage.rag_computed_vars import ComputedVarsMixin
from manage.vectorstores.base import SEARCH_REFUSED, IndexChanged
from utils.llm_utils import clean_json_response

COLUMNS = ["creatinine", "age"]
PASSAGE = "eGFR is estimated from the creatinine and the age"


class _Chat:
    """A chat model that records its prompts: asked for concepts, it names one; asked to map them, it maps none."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        if prompt.startswith(
            "Role: Expert Data Engineer."
        ):  # the mapping (prompts/map_formulas.py)
            return SimpleNamespace(content=json.dumps({"suggestions": []}))
        return SimpleNamespace(
            content=json.dumps([{"name": "egfr", "formula": "creatinine * age"}])
        )

    def concepts_asked(self) -> list[str]:
        return [prompt for prompt in self.prompts if "Context from Documents:" in prompt]


class _Engine(ComputedVarsMixin):
    """The suggestion pipeline of RAGManager over a library whose search answers, is refused or fails."""

    def __init__(self) -> None:
        self.initialized = True
        self.llm = _Chat()
        self.search: Exception | None = None  # what the next search raises, if anything
        self.vector_store = SimpleNamespace(similarity_search=self._search)
        self.concept_cache: dict = {}
        self.adherence_score = 0.5
        self.adherence_guidance = ""
        self.current_role = "Medical Researcher"
        self.variable_taxonomy = None

    def _search(self, query: str, k: int = 4) -> list[Any]:
        if self.search is not None:
            raise self.search
        return [SimpleNamespace(page_content=PASSAGE, metadata={"source": "kidney.pdf"})]

    @staticmethod
    def _clean_json_response(text: str) -> str:
        return clean_json_response(text)


def test_suggestions_from_a_library_that_answers_say_it_was_searched() -> None:
    engine = _Engine()
    assert engine.library_searched is None  # no search yet
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert engine.library_searched is True
    assert PASSAGE in engine.llm.concepts_asked()[0]
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert len(engine.llm.concepts_asked()) == 1  # the concepts are kept while the engine runs


def test_the_suggestions_prompt_names_the_document_of_each_passage() -> None:
    """The concepts are drawn with their sources: each passage goes to the chat model under its document's name.
    The other requests that search the library send the passages' texts alone, through the same helper."""
    engine = _Engine()
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert f"SOURCE: kidney.pdf | CONTENT: {PASSAGE}" in engine.llm.concepts_asked()[0]


@pytest.mark.parametrize(
    "search",
    [
        IndexChanged(SEARCH_REFUSED),
        OSError("the vector database did not answer"),
        TimeoutError("embeddings"),
    ],
    ids=["refused", "the vector database", "the embedding provider"],
)
def test_suggestions_drawn_without_the_library_say_so_and_are_not_kept(search: Exception) -> None:
    engine = _Engine()
    engine.search = search
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert engine.library_searched is False
    assert PASSAGE not in engine.llm.concepts_asked()[0]
    assert engine.concept_cache == {}

    engine.search = None  # the library answers again: the same request is drawn from it
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert engine.library_searched is True
    assert len(engine.llm.concepts_asked()) == 2 and PASSAGE in engine.llm.concepts_asked()[1]


def test_a_search_that_fails_after_one_that_answered_takes_nothing_kept() -> None:
    """The suggestions of a request whose search raised are drawn without the library, as their line says, even when
    the same request drew concepts from it earlier in the run."""
    engine = _Engine()
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    engine.search = OSError("the vector database did not answer")
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert engine.library_searched is False
    asked = engine.llm.concepts_asked()
    assert len(asked) == 2 and PASSAGE in asked[0] and PASSAGE not in asked[1]


def test_concepts_answered_after_a_start_of_the_engine_are_kept_nowhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every stop and every start of the engine drops the kept concepts. A request the user left behind can still
    be waiting for its concepts then, drawn from the passages of the run that ended: kept, they would be sent to
    the next run's chat model."""
    engine = _Engine()
    answer = engine.llm.invoke
    started: list[dict] = []

    def invoke(prompt: str) -> Any:
        if not started:  # a start (RAGManager._drop_connections) while the first question, the concepts, is answered
            started.append({})
            engine.concept_cache = started[0]
        return answer(prompt)

    monkeypatch.setattr(engine.llm, "invoke", invoke)
    assert engine.suggest_computed_variables(COLUMNS)[1] is None
    assert len(engine.llm.concepts_asked()) == 1
    assert engine.concept_cache is started[0] and engine.concept_cache == {}


def test_a_search_that_raises_is_named_in_the_log_by_its_kind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The handbook sends a user whose line comes back to an administrator, who finds the error in the server's log:
    its kind and its words, never the path of the index that a vector database's error holds."""
    engine = _Engine()
    where = "/srv/cohortstudio/users/index.lance"
    engine.search = OSError(f"LanceError(IO): cannot read {where}")
    with caplog.at_level(logging.WARNING, logger="manage.rag_library"):
        engine.suggest_computed_variables(COLUMNS)
        said = [r.getMessage() for r in caplog.records if r.name == "manage.rag_library"]
        assert len(said) == 1 and "search of the document library" in said[0]
        assert "OSError" in said[0] and where not in caplog.text

        caplog.clear()
        engine.search = None  # a search that answers leaves no line
        engine.suggest_computed_variables(COLUMNS)
        assert not [r for r in caplog.records if r.name == "manage.rag_library"]


def test_checked_suggestions_record_the_search_too() -> None:
    """The pages ask for the suggestions whose formulas are checked, which run the same pipeline."""
    engine = _Engine()
    engine.search = OSError("the vector database did not answer")
    assert engine.suggest_computed_variables_with_validation(COLUMNS)[1] is None
    assert engine.library_searched is False
    engine.search = None
    assert engine.suggest_computed_variables_with_validation(COLUMNS)[1] is None
    assert engine.library_searched is True


def test_a_request_that_makes_no_search_says_nothing_of_one() -> None:
    """A stopped engine, or a request refused before its search, leaves no word of an earlier request's search."""
    engine = _Engine()
    engine.search = OSError("the vector database did not answer")
    engine.suggest_computed_variables(COLUMNS)
    assert engine.library_searched is False
    engine.initialized = False
    assert engine.suggest_computed_variables(COLUMNS) == (None, "RAG system not initialized.")
    assert engine.library_searched is None
