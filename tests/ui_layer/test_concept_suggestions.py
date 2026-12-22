"""Knowledge > Variable map > Refinement > "Add Missing Concept Node (AI)" (AppTest): concept suggestions drawn
without the document library, whose search was refused or failed, say so under them."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from manage.rag_library import LIBRARY_NOT_SEARCHED
from tests.ui_layer.drawn_order import after

TAXONOMY = {
    "fasting_glucose": {"standard_name": "Fasting glucose", "category": "metabolic"},
    "fasting_insulin": {"standard_name": "Fasting insulin", "category": "metabolic"},
}


LINE = f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}"  # under the mark of a note that something did not happen


class _Engine:
    """A running engine whose concept suggestions were drawn with or without the library (``library_searched``);
    None: an engine of older code, which does not say. Once ``fails`` is set, a request gets a provider's error
    before any search, and says nothing of the library."""

    initialized = True
    variable_taxonomy = TAXONOMY
    formulas_registry: dict = {}
    fails = False

    def __init__(self, searched: bool | None, suggestions: list[dict]) -> None:
        self.searched = searched
        self.suggestions = suggestions

    def enrich_variable_taxonomy(self, *args, **kwargs):
        """The page takes an engine without it for one of older code."""
        raise AssertionError("not asked here")

    def suggest_computed_variables_with_validation(self, columns, **kwargs):
        if self.searched is not None:
            self.library_searched = None if self.fails else self.searched
        if self.fails:
            return None, "The AI engine did not answer: its quota is spent"
        return json.dumps({"suggestions": self.suggestions}), None


def _page() -> None:
    from app_pages.data_insight import app

    app()


@pytest.fixture
def workspace(tmp_path: Path):
    previous = dp.DATA_ROOT
    dp.DATA_ROOT = str(tmp_path)
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    yield tmp_path
    dp.DATA_ROOT = previous


HOMA = {
    "name": "homa_ir",
    "description": "Insulin resistance",
    "formula": "fasting_glucose * fasting_insulin / 405",
    "input_variables": ["fasting_glucose", "fasting_insulin"],
}


def _map(engine: _Engine) -> AppTest:
    at = AppTest.from_function(_page, default_timeout=120)
    at.session_state["username"] = "concept_user"
    at.session_state["rag_manager"] = engine
    at.run()
    _ok(at)
    at.text_input(key="refine_search_hint").input("HOMA-IR").run()
    return at


def _ok(at: AppTest) -> None:
    assert not at.exception, [str(e.value)[:300] for e in at.exception]


def _generate(at: AppTest) -> None:
    next(b for b in at.button if b.label == "Generate Concept Suggestions").click().run()
    _ok(at)


@pytest.mark.parametrize(
    "searched", [False, True, None], ids=["not searched", "searched", "an engine of older code"]
)
@pytest.mark.parametrize("found", [[HOMA], []], ids=["a concept", "none"])
def test_concepts_drawn_without_the_library_say_so(
    workspace: Path, searched: bool | None, found: list[dict]
) -> None:
    at = _map(_Engine(searched, found))
    _generate(at)
    for _ in range(2):  # as the concepts are drawn, then at the next run
        assert (LINE in [c.value for c in at.caption]) is (searched is False)
        assert any("No suggestions returned." in i.value for i in at.info) is not bool(found)
        # right under the heading, above the first card, or right under the message of an answer that holds none
        above = "Suggested Concepts" if found else "No suggestions returned."
        assert (after(at.main, above) == LINE) is (searched is False)
        at.run()
        _ok(at)


class _Asked(_Engine):
    """The same, which keeps what the page asked it."""

    def suggest_computed_variables_with_validation(self, columns, **kwargs):
        self.asked = kwargs
        return super().suggest_computed_variables_with_validation(columns, **kwargs)


@pytest.mark.parametrize(
    ("category", "sent", "shown"),
    [("Auto (AI)", ["metabolic"], "Generated (AI)"), ("metabolic", None, "metabolic (User)")],
)
def test_the_maps_categories_are_sent_only_for_the_ai_to_choose_one(
    workspace: Path, category: str, sent: list[str] | None, shown: str
) -> None:
    """A map belongs to no dataset, and its categories can be another study's. They were sent with every request,
    also when the user had chosen the category, which then takes the place of the AI's."""
    engine = _Asked(True, [HOMA])
    at = _map(engine)
    at.selectbox(key="refine_target_category").select(category).run()
    _generate(at)
    assert engine.asked["existing_categories"] == sent
    assert f"**Category:** {shown}" in [m.value for m in at.markdown]


@pytest.mark.parametrize("first", [False, True], ids=["not searched", "searched"])
def test_a_request_that_fails_leaves_the_concepts_shown_with_their_own_line(
    workspace: Path, first: bool
) -> None:
    """The concepts shown stay when a later request gets an error, and so does what was said of them."""
    engine = _Engine(first, [HOMA])
    at = _map(engine)
    _generate(at)
    engine.fails = True
    _generate(at)
    assert any("its quota is spent" in e.value for e in at.error)
    for _ in range(2):
        assert any("Suggested Concepts" in m.value for m in at.markdown)
        assert (LINE in [c.value for c in at.caption]) is (first is False)
        at.run()
        _ok(at)


def test_a_concept_added_to_the_graph_joins_the_open_taxonomy(workspace: Path) -> None:
    """A taxonomy the engine alone held, as one generated on the empty page was, gave way to the one concept
    added: every other variable left the page."""
    engine = _Engine(True, [HOMA])
    engine.variable_taxonomy = {name: dict(entry) for name, entry in TAXONOMY.items()}
    at = _map(engine)
    _generate(at)
    next(b for b in at.button if b.label == "Add to Graph").click().run()
    _ok(at)
    assert list(engine.variable_taxonomy) == [*TAXONOMY, "homa_ir"]
    assert at.session_state["offline_taxonomy"] == engine.variable_taxonomy
    assert (
        "refine_suggestions_text" not in at.session_state
    )  # added: the suggestions go, and their note
    assert "refine_suggestions_unsearched" not in at.session_state
