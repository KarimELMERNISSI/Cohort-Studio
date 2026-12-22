"""Whether a request of the AI engine searched the document library (LibrarySearchMixin.library_searched).

The column renaming, the variable map's generation and Enrich Taxonomy search the library once before they ask the
chat model. A search that raised, refused because another start changed the index or failed (the embedding
provider, the vector database), gave the chat model no passage, and each request went on with no word of it: no
record for its page, no line in the server's log. They now record it as the AI suggestions do, through the one
helper all four share (tests/test_ai_suggestions_library.py holds the suggestions' side).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from manage.rag_library import LibrarySearchMixin, passage_texts
from manage.rag_taxonomy import TaxonomyMixin
from manage.vectorstores.base import SEARCH_REFUSED, IndexChanged
from utils.llm_utils import clean_json_response

LOGGER = "manage.rag_library"
PASSAGE = "SBP is the systolic blood pressure, in mmHg"
NO_PASSAGE = "No specific documentation found."
COLUMNS = [{"name": "sbp", "type": "float"}, {"name": "visit", "type": "int"}]
TAXONOMY = {"sbp": {"standard_name": "Systolic blood pressure", "description": "at rest"}}

FAILURES = [
    IndexChanged(SEARCH_REFUSED),
    OSError("the vector database did not answer"),
    TimeoutError("embeddings"),
]
FAILURE_IDS = ["refused", "the vector database", "the embedding provider"]


class _Library:
    """A document library whose search answers one passage, or raises what ``fails`` holds."""

    def __init__(self) -> None:
        self.fails: Exception | None = None
        self.asked: list[tuple[str, int]] = []  # each search's query and number of passages

    def similarity_search(self, query: str, k: int = 4) -> list[Any]:
        self.asked.append((query, k))
        if self.fails is not None:
            raise self.fails
        return [SimpleNamespace(page_content=PASSAGE, metadata={"source": "protocol.pdf"})]


class _Chat:
    """A chat model that records its prompts and gives every one the same answer."""

    def __init__(self, answer: object) -> None:
        self.prompts: list[str] = []
        self.answer = json.dumps(answer)

    def invoke(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.answer)


class _Engine(TaxonomyMixin):
    """The taxonomy requests of RAGManager over a library whose search answers, is refused or fails."""

    def __init__(self, answer: object = TAXONOMY) -> None:
        self.initialized = True
        self.llm = _Chat(answer)
        self.vector_store = _Library()
        self.current_role = "Medical Researcher"
        self.adherence_guidance = ""
        self.variable_taxonomy: dict = {}

    @staticmethod
    def _clean_json_response(text: str) -> str:
        return clean_json_response(text)


def _renaming(engine: Any) -> tuple[object, object]:
    return engine.suggest_column_renaming(["sbp", "visit"])


def _simple_map(engine: Any) -> tuple[object, object]:
    taxonomy, _, error = engine.generate_variable_taxonomy(COLUMNS)
    return taxonomy, error


def _deep_map(engine: Any) -> tuple[object, object]:
    taxonomy, _, error = engine.generate_variable_taxonomy(COLUMNS, deep_analysis=True)
    return taxonomy, error


# each request, the words that name it in the log, and what its prompt holds in place of the passages
REQUESTS = [
    pytest.param(_renaming, "the column renaming", NO_PASSAGE, id="column renaming"),
    pytest.param(_simple_map, "the variable map", NO_PASSAGE, id="variable map"),
    pytest.param(_deep_map, "the variable map", NO_PASSAGE, id="variable map, deep analysis"),
]


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


# --- the helper -----------------------------------------------------------------------------------------------


class _Searcher(LibrarySearchMixin):
    def __init__(self) -> None:
        self.vector_store = _Library()


def test_a_search_that_answers_gives_its_passages_and_is_recorded() -> None:
    searcher = _Searcher()
    assert searcher.library_searched is None  # no search yet
    assert searcher._library_passages("blood pressure", "the test") == PASSAGE
    assert searcher.library_searched is True
    assert searcher.vector_store.asked == [("blood pressure", 5)]

    named = searcher._library_passages(
        "blood pressure",
        "the test",
        lambda docs: f"{len(docs)} from {docs[0].metadata['source']}",
        3,
    )
    assert named == "1 from protocol.pdf" and searcher.vector_store.asked[-1] == (
        "blood pressure",
        3,
    )


def test_the_plain_join_writes_the_passages_one_after_the_other() -> None:
    docs = [SimpleNamespace(page_content="first"), SimpleNamespace(page_content="second")]
    assert passage_texts(docs) == "first\n\nsecond"
    assert passage_texts([]) == ""  # an empty library was searched, and holds nothing


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
def test_a_search_that_raises_gives_nothing_and_is_recorded(failure: Exception) -> None:
    searcher = _Searcher()
    assert searcher._library_passages("blood pressure", "the test") == PASSAGE
    searcher.vector_store.fails = failure
    assert searcher._library_passages("blood pressure", "the test") is None
    assert searcher.library_searched is False
    searcher.vector_store.fails = None  # the library answers again
    assert searcher._library_passages("blood pressure", "the test") == PASSAGE
    assert searcher.library_searched is True


def test_passages_that_cannot_be_written_count_as_not_searched() -> None:
    """The record is True only once the passages are in hand: a request cut short in between never reads as
    searched."""

    def unreadable(docs: list[Any]) -> str:
        raise KeyError("page_content")

    searcher = _Searcher()
    assert searcher._library_passages("blood pressure", "the test", unreadable) is None
    assert searcher.library_searched is False


def test_a_request_left_behind_says_nothing_of_the_next_ones_search() -> None:
    """When the user touches a page, Streamlit runs it again at once, in a thread of its own, and the first request
    goes on beside the next one, on the same engine, until it looks at the page. Its search answered late, and a
    request drawn without the library then read as searched."""
    searcher = _Searcher()
    asked, answer = threading.Event(), threading.Event()

    class _Slow(_Library):
        def similarity_search(self, query: str, k: int = 4) -> list[Any]:
            asked.set()
            assert answer.wait(30)
            return super().similarity_search(query, k)

    read: list[bool | None] = []

    def left_behind() -> None:
        searcher._library_passages("blood pressure", "the test")
        read.append(searcher.library_searched)

    searcher.vector_store = _Slow()
    first = threading.Thread(target=left_behind)
    first.start()
    assert asked.wait(30)
    searcher.vector_store = _Library()
    searcher.vector_store.fails = OSError("the vector database did not answer")
    assert searcher._library_passages("blood pressure", "the test") is None
    answer.set()
    first.join(30)
    assert read == [True] and searcher.library_searched is False
    # nor does one engine's search say anything of another's
    assert _Searcher().library_searched is None


def test_a_search_that_raises_is_named_in_the_log_by_its_request_and_its_kind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An administrator finds which request went on without the library and why: the request's name, the error's
    kind and words; never the query (column names) nor the path of the index that a vector database's error holds."""
    searcher = _Searcher()
    where = "/srv/cohortstudio/users/index.lance"
    searcher.vector_store.fails = OSError(f"LanceError(IO): cannot read {where}")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        searcher._library_passages("Dataset variables: creatinine_umol", "the column renaming")
        said = _lines(caplog)
        assert len(said) == 1 and caplog.records[-1].levelno == logging.WARNING
        assert said[0].startswith(
            "The search of the document library for the column renaming was refused or failed: OSError"
        )
        assert where not in caplog.text and "creatinine_umol" not in caplog.text

        caplog.clear()
        searcher.vector_store.fails = None  # a search that answers leaves no line
        searcher._library_passages("Dataset variables: creatinine_umol", "the column renaming")
        assert _lines(caplog) == []


def test_a_search_after_a_stop_of_the_engine_is_logged_as_that(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stop takes the library from a request that the user has left and that still runs. The line then named the
    failure of a search (an AttributeError), and an administrator would have looked for a broken library."""
    searcher = _Searcher()

    class _Stopped(_Library):
        """A library whose engine is stopped while the search runs."""

        def similarity_search(self, query: str, k: int = 4) -> list[Any]:
            searcher.vector_store = None
            raise OSError("the database is closed")

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        for library in (None, _Stopped()):  # before the search, and during it
            caplog.clear()
            searcher.vector_store = library
            assert searcher._library_passages("blood pressure", "the test") is None
            assert searcher.library_searched is False
            assert _lines(caplog) == [
                "The document library was not searched for the test: the AI engine was stopped"
            ]
            assert caplog.records[-1].levelno == logging.INFO


# --- the requests ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("ask", "named", "without"), REQUESTS)
def test_a_request_whose_search_answers_says_the_library_was_searched(
    ask: Callable[[Any], tuple[object, object]], named: str, without: str
) -> None:
    engine = _Engine()
    assert engine.library_searched is None  # no search yet
    result, error = ask(engine)
    assert error is None and "sbp" in result
    assert engine.library_searched is True
    assert len(engine.vector_store.asked) == 1  # one search a request, the deep analysis included
    assert PASSAGE in engine.llm.prompts[0] and without not in engine.llm.prompts[0]


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
@pytest.mark.parametrize(("ask", "named", "without"), REQUESTS)
def test_a_request_drawn_without_the_library_says_so(
    ask: Callable[[Any], tuple[object, object]],
    named: str,
    without: str,
    failure: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The request still answers, from the chat model alone; the engine records it for the page, and the log names
    the request once."""
    engine = _Engine()
    engine.vector_store.fails = failure
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result, error = ask(engine)
    assert error is None and "sbp" in result
    assert engine.library_searched is False
    assert PASSAGE not in engine.llm.prompts[0] and without in engine.llm.prompts[0]
    said = _lines(caplog)
    assert (
        len(said) == 1 and f"for {named} was refused or failed: {type(failure).__name__}" in said[0]
    )

    engine.vector_store.fails = None  # the library answers again: the next request is drawn from it
    asked = len(engine.llm.prompts)
    assert ask(engine)[1] is None
    assert engine.library_searched is True and PASSAGE in engine.llm.prompts[asked]


@pytest.mark.parametrize(("ask", "named", "without"), REQUESTS)
def test_a_request_that_makes_no_search_says_nothing_of_one(
    ask: Callable[[Any], tuple[object, object]], named: str, without: str
) -> None:
    """A stopped engine leaves no word of an earlier request's search: the page reads the record right after its
    own request."""
    engine = _Engine()
    engine.vector_store.fails = OSError("the vector database did not answer")
    ask(engine)
    assert engine.library_searched is False
    engine.initialized = False
    assert ask(engine) == (None, "RAG system not initialized.")
    assert engine.library_searched is None
    assert len(engine.vector_store.asked) == 1  # nothing was searched for the stopped engine


def test_a_column_name_that_is_not_text_does_not_stop_the_search() -> None:
    """A name that was not text raised inside the search's own guard, so the variable map was drawn without the
    library and nothing said so; the name is now written as text in the query."""
    engine = _Engine()
    _, _, error = engine.generate_variable_taxonomy([{"name": 2019}, {"name": "sbp"}])
    assert error is None and engine.library_searched is True
    assert engine.vector_store.asked == [("Dataset variables definition: 2019, sbp", 5)]


def test_the_queries_and_their_passages_are_the_requests_own() -> None:
    """What each request asks the library, and that its prompt gets the passages' texts without their documents'
    names (the suggestions name them; these prompts never did)."""
    engine = _Engine()
    _renaming(engine)
    _simple_map(engine)
    assert engine.vector_store.asked == [
        ("Dataset variables: sbp, visit", 5),
        ("Dataset variables definition: sbp, visit", 5),
    ]
    assert all("protocol.pdf" not in prompt for prompt in engine.llm.prompts)


# --- Enrich Taxonomy, which RAGManager itself holds --------------------------------------------------------------


def _manager(tmp_path: Any) -> Any:
    """A RAGManager that sends nothing: its chat model and its library are the stand-ins above."""
    pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
    import manage.rag_manager as rm

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="ollama")
    manager.llm = _Chat(
        {"new_variables": {"map": {"standard_name": "Mean arterial pressure"}}, "new_formulas": {}}
    )
    manager.vector_store = _Library()
    manager.adherence_guidance = ""
    manager.initialized = True
    return manager


def test_enrich_taxonomy_says_whether_the_library_was_searched(tmp_path: Any) -> None:
    manager = _manager(tmp_path)
    assert manager.library_searched is None
    candidates, _, error = manager.enrich_variable_taxonomy(TAXONOMY, COLUMNS)
    assert error is None and list(candidates) == ["map"]
    assert manager.library_searched is True and PASSAGE in manager.llm.prompts[0]
    assert manager.vector_store.asked == [("medical formulas clinical scores calculations", 5)]


@pytest.mark.parametrize("failure", FAILURES, ids=FAILURE_IDS)
def test_enrich_taxonomy_drawn_without_the_library_says_so(
    tmp_path: Any, failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    manager = _manager(tmp_path)
    manager.vector_store.fails = failure
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        candidates, _, error = manager.enrich_variable_taxonomy(TAXONOMY, COLUMNS)
    assert error is None and list(candidates) == [
        "map"
    ]  # the candidates still come, from the chat model alone
    assert manager.library_searched is False and PASSAGE not in manager.llm.prompts[0]
    said = _lines(caplog)
    assert len(said) == 1
    assert f"for Enrich Taxonomy was refused or failed: {type(failure).__name__}" in said[0]

    manager.vector_store.fails = None
    assert manager.enrich_variable_taxonomy(TAXONOMY, COLUMNS)[2] is None
    assert manager.library_searched is True and PASSAGE in manager.llm.prompts[1]


def test_enrich_taxonomy_of_a_stopped_engine_says_nothing_of_a_search(tmp_path: Any) -> None:
    manager = _manager(tmp_path)
    manager.vector_store.fails = OSError("the vector database did not answer")
    manager.enrich_variable_taxonomy(TAXONOMY, COLUMNS)
    assert manager.library_searched is False
    manager.initialized = False
    assert manager.enrich_variable_taxonomy(TAXONOMY, COLUMNS) == (
        {},
        {},
        "RAG system not initialized.",
    )
    assert manager.library_searched is None
