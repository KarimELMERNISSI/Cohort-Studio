"""Variable map: how a taxonomy is opened, a saved version or one the AI engine generates (AppTest).

A version loads with its formulas in one click. A generated taxonomy opens whole, once its request has answered. The
session and its AI engine, running or stopped, hold the same one.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from app_pages.data_insight import load_and_repair_taxonomy
from manage.rag_taxonomy import TaxonomyMixin
from ui.components.text import plain
from utils.llm_utils import clean_json_response

TAXONOMY = {
    "weight_kg": {"standard_name": "Body weight", "category": "anthropometry"},
    "height_cm": {"standard_name": "Body height", "category": "anthropometry"},
    "bmi": {"standard_name": "Body mass index", "category": "anthropometry"},
}
FORMULAS = {
    "f_bmi": {
        "output_variable": "bmi",
        "input_variables": ["weight_kg", "height_cm"],
        "formula": "weight_kg / (height_cm / 100) ** 2",
    }
}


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


def _save_version(username: str) -> Path:
    from core.workspace import UserScope

    version = Path(UserScope.for_user(username).taxonomy_dir()) / "v1"
    version.mkdir(parents=True)
    (version / "taxonomy_metadata.json").write_text(json.dumps(TAXONOMY), encoding="utf-8")
    (version / "formulas_metadata.json").write_text(json.dumps(FORMULAS), encoding="utf-8")
    return version / "taxonomy_metadata.json"


def test_loading_a_version_from_the_empty_page_brings_its_formulas(workspace: Path) -> None:
    saved = _save_version("vmap_user")
    engine = Steps()
    engine.initialized = False
    at = open_map(engine)
    load = [b for b in at.button if b.label == "Load v1"]
    assert load, [b.label for b in at.button]  # the empty state offers the saved version
    load[0].click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert at.session_state["offline_formulas"] == FORMULAS  # one click, formulas included
    taxonomy = at.session_state["offline_taxonomy"]
    assert taxonomy["bmi"]["related_formula_ids"] == ["f_bmi"]  # links repaired from the registry
    assert sorted(taxonomy["weight_kg"]["related_formula_ids"]) == ["f_bmi"]
    assert Path(at.session_state["loaded_path"]) == saved  # Overwrite targets the loaded version
    assert engine.variable_taxonomy == taxonomy  # and the engine's next start finds the same one


def test_overwrite_names_the_version_it_wrote(workspace: Path) -> None:
    """It named the file, "taxonomy_metadata.json", which every version has."""
    _save_version("vmap_user")
    at = open_map(Steps())
    click(at, "Load v1")
    click(at, "Overwrite")
    assert [t.value for t in at.toast] == ["Overwritten v1!"]


# --- a taxonomy the AI engine generates ------------------------------------------------------------------------------


NEW_FORMULA = {"id": "f_new", "output_variable": "height_cm", "input_variables": ["weight_kg"]}


def left_behind(meanwhile: Callable[[], object]) -> None:
    """A touch of the page as Streamlit answers it: the page's next run starts at once, on the same session and the
    same engine (``meanwhile`` is what it does there), and this run goes on until its next look at the page, where
    it ends."""
    meanwhile()
    this_run = get_script_run_ctx()
    assert this_run is not None and this_run.script_requests is not None
    this_run.script_requests.request_stop()


class Steps(TaxonomyMixin):
    """The engine's own generation of a taxonomy, in its five steps, over a library whose search answers or fails. The
    user touches the page while the chat model answers question ``touched``: the script stops there or, with
    ``meanwhile``, goes on with the answer beside the page's next run (``left_behind``)."""

    initialized, current_role, adherence_guidance = True, "Medical Researcher", ""
    enrich_variable_taxonomy = None  # the page takes an engine without it for one of older code
    names = ("Body weight (new)", "Body height (new)")

    def __init__(
        self,
        touched: int | None = None,
        searched: bool = True,
        meanwhile: Callable[[], object] | None = None,
    ) -> None:
        self.variable_taxonomy: dict = {}
        self.meanwhile = meanwhile
        self.vector_store = self.llm = self
        self.touched, self.searched, self.questions = touched, searched, 0
        self.asked: list[str] = []

    def similarity_search(self, query: str, k: int = 4) -> list[Any]:
        if not self.searched:
            raise OSError("the index cannot be read")
        return [SimpleNamespace(page_content="Weight is measured at each visit.")]

    def answers(self) -> tuple[dict, ...]:
        """Each question's answer: names and categories, clinical usage, formulas, what the formulas' variables are
        called in the dataset, and the variables' links."""
        columns = ("weight_kg", "height_cm")
        return (
            {
                c: {"standard_name": n, "category": "new"}
                for c, n in zip(columns, self.names, strict=False)
            },
            {"weight_kg": {"clinical_usage": "Follow-up of nutrition."}},
            {
                "formulas": [
                    NEW_FORMULA | {"output_variable": "stature", "input_variables": ["mass"]}
                ]
            },
            # the last one is a variable of the saved version's formula, not of this taxonomy's
            {"stature": "height_cm", "mass": "weight_kg", "bmi": "weight_kg"},
            {},
        )

    def question(self) -> None:
        self.questions += 1
        if self.questions == self.touched and self.meanwhile:
            left_behind(self.meanwhile)
        elif self.questions == self.touched:
            st.rerun()  # stops the script as a touch of the page does

    def invoke(self, prompt: str) -> Any:
        self.asked.append(prompt)
        self.question()
        return SimpleNamespace(content=json.dumps(self.answers()[self.questions - 1]))

    def refine_variable_taxonomy(self, taxonomy: dict, feedback: dict, columns: list) -> Any:
        """As the engine does: the refined taxonomy is returned, another one than the one that is open."""
        self.question()
        refined = {
            name: entry | {"standard_name": f"{name}: {feedback[name]}"}
            for name, entry in taxonomy.items()
            if name in feedback
        }
        return taxonomy | refined, None

    def left_to_finish(self) -> None:
        self.touched, self.questions = None, 0

    @staticmethod
    def _clean_json_response(text: str) -> str:
        return clean_json_response(text)


def open_map(engine: Any, username: str = "vmap_user") -> AppTest:
    at = AppTest.from_function(_page, default_timeout=120)
    at.session_state["username"] = username
    at.session_state["working_df"] = pd.DataFrame(
        {"weight_kg": [70.0, 81.0], "height_cm": [170, 182]}
    )
    at.session_state["rag_manager"] = engine
    return run(at)


def run(at: AppTest) -> AppTest:
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def click(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click()
    run(at)


def names_shown(at: AppTest) -> list[str]:
    """The names the Overview shows; none when no taxonomy is open."""
    tables = [d.value for d in at.dataframe if "Standard Name" in d.value.columns]
    return list(tables[0]["Standard Name"]) if tables else []


SAVED_NAMES = ["Body weight", "Body height", "Body mass index"]

STOPPED = "The generation was stopped before its end."
NOT_CHANGED = f"{STOPPED} The taxonomy that was open has not changed."


def said_of_a_stop(at: AppTest) -> list[str]:
    return [i.value for i in at.info if STOPPED in i.value]


def test_the_engine_returns_a_generated_taxonomy_and_opens_nothing() -> None:
    engine = Steps()
    engine.variable_taxonomy = opened = {"age": {"standard_name": "Age"}}
    engine.library_searched = None
    held = set(vars(engine))
    for deep in (False, True):
        engine.left_to_finish()
        taxonomy, formulas, error = engine.generate_variable_taxonomy(
            [{"name": "weight_kg"}, {"name": "height_cm"}], deep_analysis=deep
        )
        assert error is None and list(taxonomy) == ["weight_kg", "height_cm"]
        assert formulas == ({"f_new": NEW_FORMULA} if deep else {})
        assert engine.variable_taxonomy is opened and list(opened) == ["age"]
        assert set(vars(engine)) == held  # nor does it hold the formulas


REFINED = {"weight_kg": {"standard_name": "Weight at admission"}}


@pytest.mark.parametrize(
    "answer",
    [REFINED, REFINED | {"height_cm": "tall"}],
    ids=["an answer", "an answer that breaks off"],
)
def test_the_engine_returns_a_refined_taxonomy_and_opens_nothing(
    tmp_path: Path, answer: dict
) -> None:
    """The refined taxonomy took the place of the engine's own, which the page shows: a version loaded while the
    request was answered was replaced by it, under that version's name. An answer that could be read in part left
    its first variables changed under the message of an error."""
    pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
    import manage.rag_manager as rm

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="ollama")
    manager.llm = SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=json.dumps(answer)))
    manager.initialized = True
    manager.variable_taxonomy = opened = copy.deepcopy(TAXONOMY)
    refined, error = manager.refine_variable_taxonomy(
        opened,
        {"weight_kg": "at admission", "height_cm": "standing"},
        [{"name": "weight_kg", "stats": {"50%": 71.0}}],
    )
    assert (error is None) is (answer == REFINED)
    assert refined["weight_kg"]["standard_name"] == "Weight at admission"
    assert refined["bmi"] == TAXONOMY["bmi"]
    assert manager.variable_taxonomy is opened and opened == TAXONOMY


@pytest.mark.parametrize("touched", [1, 2, 3, 4, 5])
def test_a_generation_stopped_on_the_way_leaves_what_was_open(
    workspace: Path, touched: int
) -> None:
    """Streamlit stops a page's script when the user touches the page. The engine opened the new taxonomy from its
    first step on: an unfinished one stood on the page as if it were the version loaded before, and Overwrite wrote
    it over that version."""
    saved = _save_version("vmap_user")
    engine = Steps(touched)
    at = open_map(engine)
    click(at, "Load v1")
    before = json.loads(json.dumps(at.session_state["offline_taxonomy"]))
    click(at, "New Taxonomy")
    assert engine.questions == touched
    # the page's next run says that the generation was stopped, once
    for said in ([NOT_CHANGED], []):
        assert said_of_a_stop(at) == said and not at.toast
        assert names_shown(at) == SAVED_NAMES
        assert engine.variable_taxonomy == at.session_state["offline_taxonomy"] == before
        assert at.session_state["offline_formulas"] == FORMULAS
        run(at)
    click(at, "Overwrite")
    assert json.loads(saved.read_text(encoding="utf-8")) == before
    formulas = saved.with_name("formulas_metadata.json")
    assert json.loads(formulas.read_text(encoding="utf-8")) == FORMULAS

    engine.left_to_finish()  # the next one opens, whole, with its own formulas: those of the taxonomy it
    click(at, "New Taxonomy")  # replaced were kept, and saved with it
    assert engine.questions == 5 and names_shown(at) == list(Steps.names)
    assert [t.value for t in at.toast] == ["The new taxonomy is open."]
    # its formula in the dataset's own names
    assert at.session_state["offline_formulas"] == {"f_new": NEW_FORMULA}
    opened = at.session_state["offline_taxonomy"]
    assert [opened[c]["node_type"] for c in ("weight_kg", "height_cm")] == [
        "Input-Internal",
        "Derived-Internal",
    ]
    assert "Overwrite" not in [b.label for b in at.button]  # it is no version yet
    for _ in range(2):
        assert not said_of_a_stop(at)
        run(at)


@pytest.mark.parametrize("touched", [1, 2, 3, 4, 5])
def test_a_generation_left_behind_changes_nothing_of_the_version_opened_meanwhile(
    workspace: Path, touched: int
) -> None:
    """The generation wrote the formulas it was answered into the engine's, which were by then those of the version
    the user had just loaded: they stood among that version's own, whose variables it renamed, and Overwrite wrote
    them to it."""
    saved = _save_version("vmap_user")
    engine = Steps(touched, meanwhile=lambda: load_and_repair_taxonomy(str(saved), engine))
    at = open_map(engine)
    click(at, "Load v1")
    before = json.loads(json.dumps(at.session_state["offline_taxonomy"]))
    click(at, "New Taxonomy")
    assert engine.questions == touched  # the script ended at its next look at the page
    run(at)
    assert not said_of_a_stop(at)  # the version was opened since
    assert names_shown(at) == SAVED_NAMES
    assert engine.variable_taxonomy == at.session_state["offline_taxonomy"] == before
    assert at.session_state["offline_formulas"] == FORMULAS
    click(at, "Overwrite")
    formulas = saved.with_name("formulas_metadata.json")
    assert json.loads(formulas.read_text(encoding="utf-8")) == FORMULAS


@pytest.mark.parametrize("touched", [1, 2, 5])
def test_a_first_generation_stopped_on_the_way_opens_nothing(workspace: Path, touched: int) -> None:
    at = open_map(Steps(touched))
    click(at, "Generate Taxonomy")
    for said in ([STOPPED], []):
        assert any("No taxonomy loaded" in i.value for i in at.info) and not at.tabs
        assert said_of_a_stop(at) == said and not at.session_state["offline_formulas"]
        run(at)


@pytest.mark.parametrize("button", ["Generate Taxonomy", "New Taxonomy"])
def test_an_answer_with_no_variable_is_an_error_and_leaves_what_was_open(
    workspace: Path, button: str
) -> None:
    """It put an empty taxonomy in place of the open one, with no message."""
    _save_version("vmap_user")
    engine = Steps()
    engine.names = ()
    at = open_map(engine)
    if button == "New Taxonomy":
        click(at, "Load v1")
    # a second click on the button stopped the first one's generation: nothing is said of it under this one
    at.session_state["taxonomy_generation"] = True
    click(at, button)
    said = "The AI engine's answer holds no variable. Generate the taxonomy again."
    assert [e.value for e in at.error] == [f"Error: {plain(said)}"]
    for _ in range(2):  # nor of an error, which is no stop
        assert not said_of_a_stop(at) and not at.toast
        assert names_shown(at) == (SAVED_NAMES if button == "New Taxonomy" else [])
        run(at)


def test_a_version_loaded_replaces_the_engines_taxonomy_running_or_stopped(workspace: Path) -> None:
    """The page shows a running engine's taxonomy. A version loaded while the engine was stopped was the session's
    alone: at the next start the engine's earlier taxonomy came back in its place, under its version's name."""
    _save_version("vmap_user")
    engine = Steps()
    at = open_map(engine)
    for running in (True, False):
        engine.initialized = True
        engine.left_to_finish()
        run(at)
        click(at, "New Taxonomy" if names_shown(at) else "Generate Taxonomy")
        assert names_shown(at) == list(Steps.names)
        engine.initialized = running
        run(at)
        click(at, "Load")
        engine.initialized = True  # started again, when it was stopped
        for _ in range(2):
            assert names_shown(at) == SAVED_NAMES
            assert at.session_state["offline_formulas"] == FORMULAS
            run(at)


def test_a_version_that_cannot_be_read_leaves_what_is_open(workspace: Path) -> None:
    _save_version("vmap_user").write_text("{", encoding="utf-8")
    at = open_map(Steps())
    click(at, "Generate Taxonomy")
    click(at, "Load")
    assert any("Load failed" in e.value for e in at.sidebar.error)
    assert names_shown(at) == list(Steps.names)
    assert list(at.session_state["offline_formulas"]) == ["f_new"]
    assert at.session_state["loaded_path"] is None


def test_a_taxonomy_generated_on_the_empty_page_stays_open_without_its_engine(
    workspace: Path,
) -> None:
    """It was the engine's alone: once the engine stopped, the page was empty again, and could not save it."""
    engine = Steps()
    at = open_map(engine)
    click(at, "Generate Taxonomy")
    assert [t.value for t in at.toast] == ["The new taxonomy is open."] and not said_of_a_stop(at)
    engine.initialized = False
    for _ in range(
        2
    ):  # the engine stopped, then another in its place, as after a change of the API key
        run(at)
        assert names_shown(at) == list(Steps.names)
        at.session_state["rag_manager"] = Steps()
    click(at, "Save New (v1)")
    from core.workspace import UserScope

    version = Path(UserScope.for_user("vmap_user").taxonomy_dir()) / "v1"
    formulas = json.loads((version / "formulas_metadata.json").read_text(encoding="utf-8"))
    assert list(formulas) == ["f_new"]


@pytest.mark.parametrize("button", ["Generate Taxonomy", "New Taxonomy"])
def test_the_page_says_while_it_generates_that_a_click_stops_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, button: str
) -> None:
    """A user who went on exploring stopped it, and the page did not say so."""
    spun: list[str] = []
    monkeypatch.setattr(st, "spinner", lambda text: spun.append(text) or nullcontext())
    _save_version("vmap_user")
    at = open_map(Steps())
    if button == "New Taxonomy":
        click(at, "Load v1")
    click(at, button)
    assert spun == ["Generating... A click, or opening another page, stops it."]


@pytest.mark.parametrize("button", ["Generate Taxonomy", "New Taxonomy"])
def test_the_names_the_user_gave_the_columns_go_with_the_request(
    workspace: Path, button: str
) -> None:
    _save_version("vmap_user")
    engine = Steps()
    at = open_map(engine)
    at.session_state["rename_dict"] = {"weight_kg": "weight_at_admission"}
    if button == "New Taxonomy":
        click(at, "Load v1")
    click(at, button)
    assert "weight_at_admission" in engine.asked[0]


def refine_weight(at: AppTest) -> None:
    next(m for m in at.multiselect if m.label == "Select variables:").select("weight_kg")
    run(at)
    at.text_area(key="feed_weight_kg").input("without shoes")
    click(at, "Refine Selected Variables")


def test_a_refinement_left_behind_changes_nothing_of_the_version_opened_meanwhile(
    workspace: Path,
) -> None:
    saved = _save_version("vmap_user")
    engine = Steps(meanwhile=lambda: load_and_repair_taxonomy(str(saved), engine))
    at = open_map(engine)
    click(at, "Generate Taxonomy")
    engine.touched, engine.questions = 1, 0
    refine_weight(at)
    assert engine.questions == 1
    run(at)
    assert names_shown(at) == SAVED_NAMES
    assert engine.variable_taxonomy == at.session_state["offline_taxonomy"]
    assert Path(at.session_state["loaded_path"]) == saved


def test_a_refined_taxonomy_stays_open_without_its_engine(workspace: Path) -> None:
    """The session holds the refined taxonomy too: it stays open once the engine stops."""
    _save_version("vmap_user")
    engine = Steps()
    at = open_map(engine)
    click(at, "Load v1")
    refine_weight(at)
    for running in (True, False):
        engine.initialized = running
        run(at)
        assert names_shown(at) == ["weight_kg: without shoes", *SAVED_NAMES[1:]]
