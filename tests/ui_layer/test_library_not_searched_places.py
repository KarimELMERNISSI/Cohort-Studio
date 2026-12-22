"""The line "not searched" in the places that said nothing (AppTest): the AI renaming suggestions of Explore, a
taxonomy generated on the Variable map, its enrichment proposals, and an AI quality score of the column renaming.

Each of these requests searches the document library before it asks the chat model, and went on without passages
when that search was refused or failed: the page showed what came back as if it were drawn from the documents. The
engine now records it (tests/test_library_search.py); here, what each page shows and for how long: a taxonomy's
line is saved with its version, the proposals go with the taxonomy they were drawn for, and an AI quality
evaluation whose own search of the library fails scores nothing.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from manage.rag_library import LIBRARY_NOT_SEARCHED, NOT_SCORED, TAXONOMY_NOT_SEARCHED
from tests.ui_layer.drawn_order import after, texts
from tests.ui_layer.test_ai_quality_refusal import _Engine as _QualityEngine
from tests.ui_layer.test_ai_quality_refusal import _Evaluator
from tests.ui_layer.test_variable_map_load import NOT_CHANGED, Steps, names_shown
from ui.components.text import plain

MARK = ":orange[:material/warning:]"  # the mark of a note that something did not happen
LINE = f"{MARK} {LIBRARY_NOT_SEARCHED}"
TAXONOMY_LINE = f"{MARK} {TAXONOMY_NOT_SEARCHED}"
SEARCHED = pytest.mark.parametrize(
    "searched", [False, True, None], ids=["not searched", "searched", "an engine of older code"]
)

TAXONOMY = {
    "sbp": {"standard_name": "Systolic blood pressure", "category": "vital signs"},
    "dbp": {"standard_name": "Diastolic blood pressure", "category": "vital signs"},
}
PROPOSALS = (
    {"map": {"standard_name": "Mean arterial pressure", "description": "from sbp and dbp"}},
    {"f_map": {"name": "MAP", "formula": "(sbp + 2 * dbp) / 3", "output_variable": "map"}},
)


class _Engine:
    """A running engine whose requests were drawn with or without the library (``library_searched``, as the engine
    sets it: None at a request's start, then what its search did); ``searched`` None: an engine of older code, which
    does not say. Once ``fails`` is set, a request gets a provider's error."""

    initialized = True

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

    def generate_variable_taxonomy(self, columns_info, **kwargs):
        self._asked()
        return (None, {}, "its quota is spent") if self.fails else (dict(TAXONOMY), {}, None)

    def enrich_variable_taxonomy(self, taxonomy, columns_info, distance=1, progress_callback=None):
        self._asked()
        variables, formulas = ({}, {}) if self.fails else self.answers["proposals"]
        return variables, formulas, "its quota is spent" if self.fails else None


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


# --- Knowledge > Variable map: a generated taxonomy -----------------------------------------------------------------


def _variable_map() -> None:
    from app_pages.data_insight import app

    app()


def _map(engine: _Engine) -> AppTest:
    at = AppTest.from_function(_variable_map, default_timeout=120)
    at.session_state["username"] = "taxonomy_user"
    at.session_state["working_df"] = pd.DataFrame({"sbp": [120.0, 131.0], "dbp": [80.0, 85.0]})
    at.session_state["rag_manager"] = engine
    at.run()
    _ok(at)
    return at


@pytest.mark.parametrize("button", ["Generate Taxonomy", "New Taxonomy"])
@pytest.mark.parametrize("searched", [False, True], ids=["not searched", "searched"])
def test_a_taxonomy_generated_without_the_library_says_so_above_its_tabs(
    workspace: Path, searched: bool, button: str
) -> None:
    """The generating run ends in a rerun, which takes its messages with it: the line is kept with the taxonomy and
    drawn above its tabs, first on the page, for as long as that taxonomy is the one open."""
    at = _map(_Engine(searched, taxonomy=TAXONOMY if button == "New Taxonomy" else None))
    assert TAXONOMY_LINE not in _captions(at)
    _click(at, button)
    for _ in range(2):
        assert len(at.tabs) >= 6  # the taxonomy is open
        assert (texts(at.main)[0] == TAXONOMY_LINE) is (searched is False)
        assert _captions(at).count(TAXONOMY_LINE) == (1 if searched is False else 0)
        assert LINE not in _captions(at)  # a taxonomy is not offered as suggestions
        at.run()
        _ok(at)


def test_a_taxonomy_generated_again_from_the_library_takes_the_line_away(workspace: Path) -> None:
    engine = _Engine(False)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    assert texts(at.main)[0] == TAXONOMY_LINE
    engine.fails = True  # a generation that fails leaves the open taxonomy, and what is said of it
    _click(at, "New Taxonomy")
    assert any("its quota is spent" in e.value for e in at.sidebar.error)
    assert texts(at.main)[0] == TAXONOMY_LINE
    engine.fails, engine.searched = False, True
    _click(at, "New Taxonomy")
    assert TAXONOMY_LINE not in _captions(at)


# --- Knowledge > Variable map: Enrich Taxonomy ----------------------------------------------------------------------

EARLIER_PROPOSALS = "The proposals in the Overview tab are those of an earlier request."


@SEARCHED
def test_enrichment_proposals_drawn_without_the_library_say_so(
    workspace: Path, searched: bool | None
) -> None:
    at = _map(_Engine(searched, taxonomy=TAXONOMY, proposals=PROPOSALS))
    _click(at, "Enrich Taxonomy")
    found = "Found 1 vars & 1 formulas!"
    assert any(found in s.value for s in at.sidebar.success)
    # in the request's run, in the sidebar, where the request was made: right under its message
    assert (after(at.sidebar, found) == LINE) is (searched is False)
    assert EARLIER_PROPOSALS not in _captions(at)
    # and for as long as the proposals are kept, right under their heading in the Overview
    for run in range(2):
        assert (after(at.main, "Enrichment Proposals") == LINE) is (searched is False)
        assert _captions(at.main).count(LINE) == (1 if searched is False else 0)
        assert (LINE in _captions(at.sidebar)) is (searched is False and run == 0)
        at.run()
        _ok(at)


@SEARCHED
def test_an_enrichment_with_no_proposal_says_so_under_its_message(
    workspace: Path, searched: bool | None
) -> None:
    at = _map(_Engine(searched, taxonomy=TAXONOMY, proposals=({}, {})))
    _click(at, "Enrich Taxonomy")
    assert "No new candidates found." in [i.value for i in at.sidebar.info]
    assert EARLIER_PROPOSALS not in _captions(at)
    assert (after(at.sidebar, "No new candidates found.") == LINE) is (searched is False)
    assert LINE not in _captions(at.main) and "enrichment_candidates" not in at.session_state


@pytest.mark.parametrize("first", [False, True], ids=["not searched", "searched"])
@pytest.mark.parametrize("kept", [PROPOSALS, ({}, PROPOSALS[1])], ids=["both", "formulas alone"])
def test_an_enrichment_with_no_proposal_says_whose_the_kept_ones_are(
    workspace: Path, kept: tuple, first: bool
) -> None:
    engine = _Engine(first, taxonomy=TAXONOMY, proposals=kept)
    at = _map(engine)
    _click(at, "Enrich Taxonomy")
    engine.searched, engine.answers["proposals"] = not first, ({}, {})
    _click(at, "Enrich Taxonomy")
    # this request's own line right under its message, and only then whose the kept ones are
    said = ["No new candidates found.", *([LINE] if first else []), EARLIER_PROPOSALS]
    assert _drawn(at.sidebar, said) == said
    assert _captions(at.sidebar).count(LINE) == (1 if first else 0)
    # and they keep their own
    assert (after(at.main, "Enrichment Proposals") == LINE) is (first is False)


@pytest.mark.parametrize("first", [False, True], ids=["not searched", "searched"])
def test_an_enrichment_that_fails_leaves_the_proposals_with_their_own_line(
    workspace: Path, first: bool
) -> None:
    engine = _Engine(first, taxonomy=TAXONOMY, proposals=PROPOSALS)
    at = _map(engine)
    _click(at, "Enrich Taxonomy")
    engine.fails, engine.searched = True, not first
    _click(at, "Enrich Taxonomy")
    assert any("its quota is spent" in e.value for e in at.sidebar.error)
    assert LINE not in _captions(at.sidebar)  # an error says nothing of the library
    for _ in range(2):
        assert (after(at.main, "Enrichment Proposals") == LINE) is (first is False)
        at.run()
        _ok(at)


def test_merged_proposals_take_their_line_with_them(workspace: Path) -> None:
    """The line stands in view while the user decides what to merge; once merged, the proposals and their note are
    gone, and proposals drawn later from the library carry none."""
    engine = _Engine(False, taxonomy=TAXONOMY, proposals=PROPOSALS)
    at = _map(engine)
    _click(at, "Enrich Taxonomy")
    assert after(at.main, "Enrichment Proposals") == LINE
    _click(at, "Merge Selected")
    assert LINE not in _captions(at) and "Enrichment Proposals" not in " ".join(texts(at.main))
    # merged into the open taxonomy, which carries no mark for it
    assert "map" in engine.variable_taxonomy
    assert TAXONOMY_LINE not in _captions(at)

    engine.searched = True
    engine.answers["proposals"] = ({"pp": {"standard_name": "Pulse pressure"}}, {})
    _click(at, "Enrich Taxonomy")
    assert "Enrichment Proposals" in " ".join(texts(at.main)) and LINE not in _captions(at)


# --- Knowledge > Variable map: the line of a saved version -----------------------------------------------------------


def _version(number: int = 1) -> Path:
    from core.workspace import UserScope

    return Path(UserScope.for_user("taxonomy_user").taxonomy_dir()) / f"v{number}"


VERSION_NAMES = ["Systolic pressure (v1)", "Diastolic pressure (v1)"]


def _saved_version(unsearched: bool = False) -> None:
    from app_pages.data_insight import _save_version

    taxonomy = {
        name: {"standard_name": shown, "category": "vital signs"}
        for name, shown in zip(TAXONOMY, VERSION_NAMES, strict=True)
    }
    _save_version(_version() / "taxonomy_metadata.json", taxonomy, {}, unsearched)


def _files(version: Path) -> dict[str, Any]:
    """What a version's files hold, by their names."""
    if not version.exists():
        return {}
    return {f.name: json.loads(f.read_text(encoding="utf-8")) for f in version.iterdir()}


def test_a_taxonomy_saved_without_the_library_says_so_when_its_version_is_loaded(
    workspace: Path,
) -> None:
    """The line lived for the session: a version saved and loaded another day showed its names and categories with
    no word that they were the chat model's alone. A small file beside the version keeps the note; the taxonomy's
    own file stays the taxonomy alone."""
    engine = _Engine(False)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    assert texts(at.main)[0] == TAXONOMY_LINE
    _click(at, "Save New (v1)")
    assert json.loads((_version() / "generation_metadata.json").read_text(encoding="utf-8")) == {
        "library_searched": False
    }
    saved = json.loads((_version() / "taxonomy_metadata.json").read_text(encoding="utf-8"))
    assert set(saved) == set(TAXONOMY) and "library_searched" not in saved
    assert texts(at.main)[0] == TAXONOMY_LINE  # saving changes nothing of what is open

    engine.searched = True  # another taxonomy, drawn from the library, is opened: no line
    _click(at, "New Taxonomy")
    assert TAXONOMY_LINE not in _captions(at)
    _click(at, "Load")  # the saved version comes back with its line
    for _ in range(2):
        assert texts(at.main)[0] == TAXONOMY_LINE and _captions(at).count(TAXONOMY_LINE) == 1
        at.run()
        _ok(at)

    # another session, the page opened with nothing loaded: the empty page's own Load button
    later = _map(_Engine(True))
    assert TAXONOMY_LINE not in _captions(later)
    _click(later, "Load v1")
    assert texts(later.main)[0] == TAXONOMY_LINE


def test_a_taxonomy_drawn_from_the_library_is_saved_and_loaded_without_a_note(
    workspace: Path,
) -> None:
    engine = _Engine(True)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    _click(at, "Save New (v1)")
    assert (_version() / "taxonomy_metadata.json").exists()
    assert not (_version() / "generation_metadata.json").exists()
    engine.searched = False  # a taxonomy generated without the library is open, and says so
    _click(at, "New Taxonomy")
    assert texts(at.main)[0] == TAXONOMY_LINE
    _click(at, "Load")  # the saved one takes the line away: it was drawn from the documents
    assert TAXONOMY_LINE not in _captions(at)


def test_a_version_overwritten_keeps_the_note_of_the_taxonomy_now_saved(workspace: Path) -> None:
    engine = _Engine(False)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    _click(at, "Save New (v1)")
    # as a version saved by an earlier release: no note
    (_version() / "generation_metadata.json").unlink()
    _click(at, "Overwrite")
    assert json.loads((_version() / "generation_metadata.json").read_text(encoding="utf-8")) == {
        "library_searched": False
    }


def test_the_note_of_a_version_is_read_and_written_as_the_taxonomy_was_generated(
    tmp_path: Path,
) -> None:
    from app_pages.data_insight import _generated_without_the_library, _save_version

    version = tmp_path / "v1"  # made with its files
    taxonomy, note = version / "taxonomy_metadata.json", version / "generation_metadata.json"
    _save_version(taxonomy, TAXONOMY, {}, False)
    assert _files(version) == {"taxonomy_metadata.json": TAXONOMY, "formulas_metadata.json": {}}
    assert _generated_without_the_library(taxonomy) is False  # no note: nothing is said
    for _ in range(2):  # then written again over itself
        _save_version(taxonomy, TAXONOMY, PROPOSALS[1], True)
        assert _files(version) == {
            "taxonomy_metadata.json": TAXONOMY,
            "formulas_metadata.json": PROPOSALS[1],
            "generation_metadata.json": {"library_searched": False},
        }
        assert _generated_without_the_library(taxonomy) is True
    # another taxonomy saved over the version: the earlier note goes
    _save_version(taxonomy, PROPOSALS[0], {}, False)
    assert _files(version) == {"taxonomy_metadata.json": PROPOSALS[0], "formulas_metadata.json": {}}
    assert _generated_without_the_library(taxonomy) is False

    # the file is written for nothing else: one that cannot be read still says so; one that says otherwise does not
    for content, said in (
        ("", True),
        ("{", True),
        ("[]", True),
        ("[" * 100_000, True),
        ('{"library_searched": false}', True),
        ('{"library_searched": true}', False),
        ("{}", False),
    ):
        note.write_text(content, encoding="utf-8")
        assert _generated_without_the_library(taxonomy) is said, content[:40]


@pytest.mark.parametrize(
    "broken", ["generation_metadata.json", "formulas_metadata.json", "taxonomy_metadata.json"]
)
@pytest.mark.parametrize("over", [False, True], ids=["a new version", "over a version"])
def test_a_save_that_breaks_off_leaves_no_taxonomy_without_its_other_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str, over: bool
) -> None:
    """A version is listed by its taxonomy, which was not written last: a full disk or a file held by another program
    on the way left a version without its formulas, or one whose taxonomy was generated without the library and says
    nothing of it."""
    from app_pages import data_insight as page

    path, write = tmp_path / "v1" / "taxonomy_metadata.json", page.write_atomic
    if over:
        page._save_version(path, PROPOSALS[0], {}, False)

    def breaks(target: Path, content: str) -> None:
        if target.name == broken:
            raise OSError("no space left on device")
        write(target, content)

    monkeypatch.setattr(page, "write_atomic", breaks)
    with pytest.raises(OSError, match="no space left"):
        page._save_version(path, TAXONOMY, PROPOSALS[1], True)
    saved = _files(tmp_path / "v1").get("taxonomy_metadata.json")
    assert saved == (PROPOSALS[0] if over else None)


def test_a_save_that_breaks_off_leaves_the_earlier_taxonomy_its_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app_pages import data_insight as page

    path = tmp_path / "v1" / "taxonomy_metadata.json"
    page._save_version(path, TAXONOMY, {}, True)

    def full(target: Path, content: str) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(page, "write_atomic", full)
    with pytest.raises(OSError, match="no space left"):
        page._save_version(path, PROPOSALS[0], {}, False)
    assert _files(tmp_path / "v1")["taxonomy_metadata.json"] == TAXONOMY
    assert page._generated_without_the_library(path) is True


# --- Knowledge > Variable map: the proposals go with the taxonomy they were drawn for --------------------------------

HEADING = "Enrichment Proposals"
KEPT = ("enrichment_candidates", "enrichment_formulas", "enrichment_unsearched")


def _proposals_gone(at: AppTest) -> None:
    assert HEADING not in " ".join(texts(at.main)) and LINE not in _captions(at)
    assert not [key for key in KEPT if key in at.session_state]


@pytest.mark.parametrize("opened", ["New Taxonomy", "Load"])
def test_another_taxonomy_takes_the_proposals_of_the_one_before_with_it(
    workspace: Path, opened: str
) -> None:
    """The proposals stayed when another taxonomy was generated or loaded: variables and formulas proposed for
    one taxonomy were offered for merging into another, under the note of a search made for the first."""
    engine = _Engine(False, taxonomy=TAXONOMY, proposals=PROPOSALS)
    at = _map(engine)
    _click(at, "Save New (v1)")
    _click(at, "Enrich Taxonomy")
    assert after(at.main, HEADING) == LINE
    _click(at, opened)
    _proposals_gone(at)
    at.run()
    _ok(at)
    _proposals_gone(at)


def test_a_taxonomy_generated_on_the_empty_page_shows_no_proposal_kept_from_an_earlier_one(
    workspace: Path,
) -> None:
    """Whatever the session still keeps of an earlier taxonomy's proposals, none is offered for the one just
    generated."""
    at = _map(_Engine(True))
    at.session_state["enrichment_candidates"] = PROPOSALS[0]
    at.session_state["enrichment_formulas"] = PROPOSALS[1]
    at.session_state["enrichment_unsearched"] = True
    _click(at, "Generate Taxonomy")
    assert len(at.tabs) >= 6
    _proposals_gone(at)


@pytest.mark.parametrize(
    "proposals", [PROPOSALS, ({}, PROPOSALS[1])], ids=["variables and formulas", "formulas alone"]
)
def test_discard_all_takes_the_formulas_and_the_line_too(workspace: Path, proposals: tuple) -> None:
    """Discard All cleared the proposed variables and left the proposed formulas: the heading, the formulas and
    the note stayed, with nothing left to discard them."""
    at = _map(_Engine(False, taxonomy=TAXONOMY, proposals=proposals))
    _click(at, "Enrich Taxonomy")
    assert after(at.main, HEADING) == LINE
    _click(at, "Discard All")
    _proposals_gone(at)
    assert "map" not in at.session_state["rag_manager"].variable_taxonomy  # discarded, not merged


@pytest.mark.parametrize("button", ["Merge Selected", "Discard All"])
def test_a_taxonomys_own_line_stays_when_proposals_are_merged_or_discarded(
    workspace: Path, button: str
) -> None:
    engine = _Engine(False, proposals=PROPOSALS)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    engine.searched = True  # the proposals are drawn from the library, the taxonomy was not
    _click(at, "Enrich Taxonomy")
    assert HEADING in " ".join(texts(at.main)) and LINE not in _captions(at)
    _click(at, button)
    _proposals_gone(at)
    assert texts(at.main)[0] == TAXONOMY_LINE


# --- Knowledge > Variable map: each line goes with its own taxonomy, whatever happens on the way ----------------------


@pytest.mark.parametrize("searched", [False, True], ids=["not searched", "searched"])
@pytest.mark.parametrize("touched", [2, 5])
def test_a_generation_stopped_on_the_way_leaves_the_line_of_what_is_open(
    workspace: Path, touched: int, searched: bool
) -> None:
    """The unfinished taxonomy stood under the line, or the silence, of the version loaded before
    (tests/ui_layer/test_variable_map_load.py), with that version's proposals."""
    _saved_version(
        unsearched=searched
    )  # the version's line is the opposite of the stopped generation's
    engine = Steps(touched, searched)
    at = _map(engine)
    _click(at, "Load v1")
    at.session_state["enrichment_candidates"] = PROPOSALS[0]
    _click(at, "New Taxonomy")
    assert engine.questions == touched  # the first question comes after the search
    # the stop is said over the line, which was read as the new taxonomy's
    for stopped in ([NOT_CHANGED], []):
        said = [*stopped, *([TAXONOMY_LINE] if searched else [])]
        assert [t for t in texts(at.main)[:2] if t in (NOT_CHANGED, TAXONOMY_LINE)] == said
        assert names_shown(at) == VERSION_NAMES and (TAXONOMY_LINE in _captions(at)) is searched
        assert at.session_state["enrichment_candidates"] == PROPOSALS[0]
        at.run()
        _ok(at)
    _click(at, "Overwrite")
    assert ("generation_metadata.json" in _files(_version())) is searched

    engine.left_to_finish()
    _click(at, "New Taxonomy")
    assert names_shown(at) == list(Steps.names)
    assert (TAXONOMY_LINE in _captions(at)) is not searched
    assert "enrichment_candidates" not in at.session_state


@pytest.mark.parametrize("unsearched", [False, True], ids=["searched", "not searched"])
def test_a_version_loaded_while_the_engine_is_stopped_keeps_its_own_line_when_it_starts(
    workspace: Path, unsearched: bool
) -> None:
    _saved_version(unsearched)
    engine = _Engine(unsearched)  # the taxonomy generated first has the opposite line
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    assert (TAXONOMY_LINE in _captions(at)) is not unsearched
    engine.initialized = False
    at.run()
    _click(at, "Load")
    for running in (False, True):
        engine.initialized = running
        at.run()
        _ok(at)
        assert names_shown(at) == VERSION_NAMES
        assert (TAXONOMY_LINE in _captions(at)) is unsearched


def test_a_version_that_cannot_be_read_changes_no_line(workspace: Path) -> None:
    _saved_version()
    (_version() / "taxonomy_metadata.json").write_text("{", encoding="utf-8")
    at = _map(_Engine(False, proposals=PROPOSALS))
    _click(at, "Generate Taxonomy")
    _click(at, "Enrich Taxonomy")
    _click(at, "Load")
    assert any("Load failed" in e.value for e in at.sidebar.error)
    assert texts(at.main)[0] == TAXONOMY_LINE and after(at.main, HEADING) == LINE


def test_a_taxonomy_generated_on_the_empty_page_keeps_its_line_without_its_engine(
    workspace: Path,
) -> None:
    engine = _Engine(False)
    at = _map(engine)
    _click(at, "Generate Taxonomy")
    engine.initialized = False
    for _ in range(2):  # the engine stopped, then another in its place
        at.run()
        _ok(at)
        assert texts(at.main)[0] == TAXONOMY_LINE
        at.session_state["rag_manager"] = _Engine(True)
    _click(at, "Save New (v1)")
    assert _files(_version())["generation_metadata.json"] == {"library_searched": False}


@pytest.mark.parametrize("opened", ["New Taxonomy", "Load"])
def test_another_taxonomy_takes_the_suggested_concepts_with_it(
    workspace: Path, opened: str
) -> None:
    """As the enrichment proposals: they were suggested for the taxonomy that was open."""
    _saved_version()
    at = _map(_Engine(False, taxonomy=TAXONOMY))
    at.session_state["refine_suggestions_text"] = json.dumps({"suggestions": [{"name": "map"}]})
    at.session_state["refine_suggestions_unsearched"] = True
    at.run()
    assert after(at.main, "Suggested Concepts") == LINE
    _click(at, opened)
    assert "Suggested Concepts" not in " ".join(texts(at.main)) and LINE not in _captions(at)
    assert "refine_suggestions_text" not in at.session_state
    assert "refine_suggestions_unsearched" not in at.session_state


# --- Knowledge > Variable map: the Overview's column -----------------------------------------------------------------


def test_the_overview_says_whether_a_variable_has_a_clinical_usage_note(workspace: Path) -> None:
    """The column was named "Context" and read "Documented": the note is the chat model's, written by a step that
    searches no document, and the word stood beside the line that says the library was not searched."""
    taxonomy = {
        "sbp": TAXONOMY["sbp"] | {"clinical_usage": "Screening and follow-up of hypertension."},
        "dbp": TAXONOMY["dbp"],
        "visit": {
            "standard_name": "Visit number",
            "category": "administrative",
            "clinical_usage": "",
        },
    }
    at = _map(_Engine(False, taxonomy=taxonomy))
    table = next(d.value for d in at.dataframe if "Original Name" in d.value.columns)
    assert "Context" not in table.columns
    assert dict(zip(table["Original Name"], table["Clinical usage"], strict=True)) == {
        "sbp": "yes",
        "dbp": "no",
        "visit": "no",
    }
    assert "Documented" not in " ".join(map(str, table.to_numpy().ravel()))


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


# --- Admin > AI quality > Quick Evaluation: the page's own search of the library -----------------------------------


class _NoIndex(_Renaming):
    """An engine whose index does not answer the page's own search (the vector database, the embedding provider),
    without refusing it."""

    def _search(self, query: str, k: int = 4) -> list[Any]:
        self.searched += 1
        raise ConnectionError("no answer from http://qdrant.example:6333 for 'participant PX007'")

    def suggest_computed_variables(self, columns, search_hint="", num_suggestions=3):
        self.asked += 1
        return {"map": "(sbp + 2 * dbp) / 3"}, None


@pytest.mark.parametrize(
    "function", ["query (Q&A)", "custom", "suggest_computed_variables", "suggest_column_renaming"]
)
def test_an_evaluation_whose_own_search_fails_scores_nothing_and_says_so(
    function: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The page searches the library itself, to give the judge its context. When that search failed, the answer
    was scored against the words "No context retrieved", recorded, and counted in the averages, with no word of
    it. Now the chat model is asked nothing and nothing is recorded; the server's log names the error, without
    what it quotes."""
    at = AppTest.from_function(_quality, kwargs={"function": function}, default_timeout=60)
    engine, evaluator = _NoIndex(5, True), _Evaluator()
    at.session_state["engine"], at.session_state["evaluator"] = engine, evaluator
    with caplog.at_level(logging.DEBUG):
        at.run()
    _ok(at)
    assert [e.value for e in at.error] == [plain(NOT_SCORED)]
    # asked for neither the answer nor the judge's questions
    assert engine.searched == 1 and engine.asked == 0
    assert evaluator.recorded == [] and not at.success and not at.caption and not at.metric
    [record] = [r for r in caplog.records if r.name == "app_pages.rag_monitoring"]
    logged = record.getMessage()
    assert record.levelno == logging.WARNING  # the server's log keeps no line under it
    assert "ConnectionError" in logged and "search of the document library" in logged
    # neither what the error quotes nor the user's question; the server's address, for the administrator
    assert "PX007" not in logged and "blood pressure" not in logged
    assert "no answer from http://qdrant.example:6333 for" in logged


def test_an_evaluation_whose_search_answers_is_scored_as_before() -> None:
    at = AppTest.from_function(_quality, kwargs={"function": "query (Q&A)"}, default_timeout=60)
    engine, evaluator = _QualityEngine(5), _Evaluator()
    at.session_state["engine"], at.session_state["evaluator"] = engine, evaluator
    at.run()
    _ok(at)
    assert not at.error and at.success and engine.asked == 1 and len(evaluator.recorded) == 1
    assert not at.caption and "library_searched" not in evaluator.recorded[0]
