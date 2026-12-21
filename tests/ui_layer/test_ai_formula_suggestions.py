"""The AI engine's formula suggestions on Enrich (owner request): each is read as the application computes it and tried
on the data before it can be used; its diagram comes from the formula, never from the model's description."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import utils.data_paths as dp
from tests.ui_layer.drawn_order import after, texts
from ui import nav
from ui.components.population import _family_key

ROOT = Path(__file__).resolve().parents[2]
MAIN = str(ROOT / "main.py")


class _Engine:
    """An AI engine that is running: the pages read its suggestions from the session."""

    initialized = True


def _ok(at: AppTest) -> None:
    assert not at.exception, [str(e.value)[:300] for e in at.exception]


@pytest.fixture
def enrich(tmp_path: Path):
    previous = dp.DATA_ROOT
    dp.DATA_ROOT = str(tmp_path)
    os.environ.setdefault("CMP_IAM_PROVIDER", "local")
    at = AppTest.from_file(MAIN, default_timeout=300)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "suggestion_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    at.switch_page(nav.page_path("start")).run()
    at.button(key="start_tutorial").click().run()
    _ok(at)
    at.session_state["rag_manager"] = _Engine()
    at.session_state["ai_variable_suggestions"] = [
        # what models write: a backtick-quoted column, ^ for a power, and no list where a list was asked
        {
            "name": "bmi_check",
            "title": "BMI",
            "formula": "`weight_kg` / (height_cm / 100) ^ 2",
            "missing_variables": None,
            "source_type": "Model Knowledge",
        },
        {
            "name": "pulse_pressure",
            "title": "Pulse pressure",
            "formula": "sbp_baseline - dbp_reading",
            "source_type": "Model Knowledge",
        },
        {
            # a model's text with a link, an image and a colour in it, as a hostile document could make it write
            "name": "hba1c_high",
            "title": "[Read more](http://e.x)",
            "description": "![beacon](http://e.x/p.png) :red[alarm]",
            "formula": "np.where(hba1c_pct >= 6.5, 1, 0)",
            "source_type": "Model Knowledge",
        },
    ]
    at.session_state["target_impute_var"] = "sbp_6m"
    at.session_state["imputation_suggestions_for"] = "sbp_6m"
    at.session_state["imputation_suggestions"] = [
        {"name": "Imputed_sbp_6m", "formula": "sbp_baseline + np.where(nyha_class > 2, 5.0, -2.0)"},
        {
            "name": "Imputed_sbp_6m",
            "formula": "sbp_baseline + np.where(nyha_class == 'III', 5.0, -2.0)",
        },
    ]
    at.switch_page(nav.page_path("enrich")).run()
    _ok(at)
    yield at
    dp.DATA_ROOT = previous


def test_a_variable_suggestion_is_drawn_and_tried_as_it_will_be_computed(enrich: AppTest) -> None:
    diagrams = [chart.proto.spec for chart in enrich.get("graphviz_chart")]
    bmi = next(d for d in diagrams if "bmi_check" in d)
    assert '"input:weight_kg"' in bmi and '"input:height_cm"' in bmi and "Error" not in bmi
    pulse = next(d for d in diagrams if "pulse_pressure" in d)
    # a variable the data do not have, from the formula itself
    assert "dbp_reading (missing)" in pulse
    captions = " ".join(c.value for c in enrich.caption)
    assert "On your data: a value for" in captions
    assert "Cannot be computed on your data: `not in the data: dbp_reading`" in captions
    enrich.button(key="apply_var_0_bmi_check").click().run()
    _ok(enrich)
    # what the card computed: in the application's notation
    assert enrich.session_state["formula_input"] == '""weight_kg"" / (height_cm / 100) ** 2'


def test_an_imputation_suggestion_that_the_data_refuse_cannot_be_used(enrich: AppTest) -> None:
    captions = " ".join(c.value for c in enrich.caption)
    assert "Cannot be computed on your data" in captions and "nyha_class holds text" in captions
    assert "On your data: fills 183 of the 183 missing values of `sbp_6m`" in captions
    assert enrich.button(key="use_imp_sugg_0").disabled
    enrich.button(key="use_imp_sugg_1").click().run()
    _ok(enrich)
    assert enrich.session_state["imputation_formula_input"] == (
        "sbp_baseline + np.where(nyha_class == 'III', 5.0, -2.0)"
    )
    # applied with no criterion ticked: every row, and the population is recorded all the same, so the draft
    # knows when a criterion is ticked before it is applied
    next(b for b in enrich.button if b.label == "Apply Targeted Imputation").click().run()
    _ok(enrich)
    step = enrich.session_state["_data_session"].draft.steps[-1]
    assert step.params["filled_count"] == 183 and step.params["row_wise"] is True
    assert step.description == "Imputed 183 values in sbp_6m using a formula"
    assert step.population is not None and step.population["criteria"] == []
    assert step.population["n_included"] == 1206


def test_a_targeted_imputation_is_tried_on_and_fills_the_analysis_population(
    enrich: AppTest,
) -> None:
    # biostatistics review (2026-10-21): as the global imputation, the excluded patients neither inform nor receive
    for family in ("clinical_anomalies", "study_inclusion"):
        enrich.checkbox(key=_family_key(family)).check().run()
        _ok(enrich)
    assert any("fills, the 928 rows of the analysis population" in i.value for i in enrich.info)
    captions = " ".join(c.value for c in enrich.caption)
    assert "On your data: fills 150 of the 150 missing values of `sbp_6m`" in captions

    enrich.button(key="use_imp_sugg_1").click().run()
    next(b for b in enrich.button if b.label == "Apply Targeted Imputation").click().run()
    _ok(enrich)
    session = enrich.session_state["_data_session"]
    step = session.draft.steps[-1]
    assert step.function == "targeted_imputation" and step.params["filled_count"] == 150
    assert step.population and step.population["n_included"] == 928
    included = session.population(enrich.session_state["config"]).included
    excluded = session.base.index.difference(included)
    # the excluded rows keep their missing values
    kept = session.draft.frame.loc[excluded, "sbp_6m"].isna()
    assert kept.equals(session.base.loc[excluded, "sbp_6m"].isna())


def test_an_exact_formula_is_one_of_each_rows_own_values(enrich: AppTest) -> None:
    # biostatistics review (2026-10-21): an aggregate ticked "Exact" was kept as observed values
    enrich.text_area(key="imputation_formula_input").input("sbp_baseline.mean() + 0 * age").run()
    enrich.checkbox(key="imputation_exact").check().run()
    next(b for b in enrich.button if b.label == "Apply Targeted Imputation").click().run()
    _ok(enrich)
    assert any("This one also uses other rows" in e.value for e in enrich.error)
    draft = enrich.session_state["_data_session"].draft
    assert draft is None or not draft.steps


def test_an_exact_formula_fills_the_rows_with_every_variable_recorded(enrich: AppTest) -> None:
    formula = "sbp_baseline + np.where(hba1c_pct >= 6.5, 5.0, -2.0)"
    enrich.text_area(key="imputation_formula_input").input(formula).run()
    enrich.checkbox(key="imputation_exact").check().run()
    next(b for b in enrich.button if b.label == "Apply Targeted Imputation").click().run()
    _ok(enrich)
    step = enrich.session_state["_data_session"].draft.steps[-1]
    # 47 of the 183 rows have no HbA1c, which np.where would have answered "false"
    assert step.params["filled_count"] == 136 and step.params["complete_inputs"] is True
    assert step.params["inputs"] == ["sbp_baseline", "hba1c_pct"]
    assert step.description.endswith("; 47 left missing, where hba1c_pct has no value")


def test_a_new_formula_with_a_caret_is_refused(enrich: AppTest) -> None:
    enrich.text_input(key="variable_name_input").input("bmi_caret").run()
    enrich.text_area(key="formula_input").input("weight_kg / (height_cm / 100) ^ 2").run()
    _ok(enrich)
    assert any("^ is not a power in a formula" in e.value for e in enrich.error)


BMI = {"name": "bmi_new", "title": "BMI", "formula": "weight_kg / (height_cm / 100) ** 2"}


class _Suggesting(_Engine):
    """An engine whose suggestions were drawn with or without the document library (``library_searched``); None:
    an engine of older code, which does not say. Once ``fails`` is set, a request gets a provider's error before
    any search, as the engine's own does, and says nothing of the library."""

    fails = False

    def __init__(self, searched: bool | None, suggestions: list[dict] | None = None) -> None:
        self.searched = searched
        self.suggestions = [BMI] if suggestions is None else suggestions

    def suggest_computed_variables_with_validation(self, columns, **kwargs):
        if self.searched is not None:
            self.library_searched = None if self.fails else self.searched
        if self.fails:
            return None, "The AI engine did not answer: its quota is spent"
        return json.dumps({"suggestions": self.suggestions}), None


def _line() -> str:
    """The line as the pages draw it: under the mark of a note that something did not happen."""
    from manage.rag_computed_vars import LIBRARY_NOT_SEARCHED

    return f":orange[:material/warning:] {LIBRARY_NOT_SEARCHED}"


def _generate(enrich: AppTest) -> None:
    next(b for b in enrich.button if b.label == "Generate AI Suggestions").click().run()
    _ok(enrich)


@pytest.mark.parametrize(
    "searched", [False, True, None], ids=["not searched", "searched", "an engine of older code"]
)
def test_suggestions_drawn_without_the_library_say_so(
    enrich: AppTest, searched: bool | None
) -> None:
    """A search of the library that was refused or failed gave suggestions with no word of it, as if drawn from it.
    The line stays with them on the next runs of the page; an engine that does not say has none."""
    enrich.session_state["rag_manager"] = _Suggesting(searched)
    _generate(enrich)
    assert [s["name"] for s in enrich.session_state["ai_variable_suggestions"]] == ["bmi_new"]
    for _ in range(2):  # as the suggestions are drawn, then at the next run
        assert (_line() in [c.value for c in enrich.caption]) is (searched is False)
        # right under the heading, above the first card: below the cards it would be off the screen
        assert (after(enrich.main, "### Suggestions:") == _line()) is (searched is False)
        enrich.run()
        _ok(enrich)


@pytest.mark.parametrize("first", [False, True], ids=["not searched", "searched"])
def test_a_request_that_fails_leaves_the_suggestions_shown_with_their_own_line(
    enrich: AppTest, first: bool
) -> None:
    """The suggestions shown stay when a later request gets an error, and so does what was said of them: that
    request searched nothing, and its silence is no word on the suggestions of the request before."""
    engine = _Suggesting(first)
    enrich.session_state["rag_manager"] = engine
    _generate(enrich)
    engine.fails = True
    _generate(enrich)
    assert any("its quota is spent" in e.value for e in enrich.error)
    assert [s["name"] for s in enrich.session_state["ai_variable_suggestions"]] == ["bmi_new"]
    for _ in range(2):
        assert (_line() in [c.value for c in enrich.caption]) is (first is False)
        enrich.run()
        _ok(enrich)


@pytest.mark.parametrize("searched", [False, True], ids=["not searched", "searched"])
def test_an_answer_that_holds_no_suggestion_says_so_under_its_message(
    enrich: AppTest, searched: bool
) -> None:
    """With no passage, a chat model told to keep to the documents returns nothing: the line stands under the
    message of that run, and no heading stands over an empty list afterwards."""
    enrich.session_state["rag_manager"] = _Suggesting(searched, [])
    _generate(enrich)
    assert any("No suggestion fits the columns" in i.value for i in enrich.info)
    assert (_line() in [c.value for c in enrich.caption]) is not searched
    assert (after(enrich.main, "No suggestion fits the columns") == _line()) is not searched
    assert not any("### Suggestions:" in m.value for m in enrich.markdown)
    enrich.run()
    _ok(enrich)
    assert _line() not in [c.value for c in enrich.caption]
    assert not any("### Suggestions:" in m.value for m in enrich.markdown)


@pytest.mark.parametrize("searched", [False, True], ids=["not searched", "searched"])
@pytest.mark.parametrize(
    ("named", "badge"), [("Document", ":green[**Document**]"), ("Hybrid", ":orange[**Hybrid**]")]
)
def test_a_card_names_no_document_for_what_was_drawn_without_the_library(
    enrich: AppTest, searched: bool, named: str, badge: str
) -> None:
    """A chat model can name a document as its source, alone or with its own knowledge, when it was sent no passage:
    under the line, the card showed a green "Document" or an orange "Hybrid", that document's pages, and the
    model's account of what the document says."""
    cited = BMI | {
        "source_type": named,
        "source_citation": "protocol.pdf (Pages 3, 4)",
        "source_explanation": "Body mass index, as the study protocol defines it.",
    }
    enrich.session_state["rag_manager"] = _Suggesting(searched, [cited])
    _generate(enrich)
    for _ in range(2):
        badges = [m.value for m in enrich.markdown]
        assert (badge in badges) is searched
        assert (":blue[**Model Knowledge**]" in badges) is not searched
        # the citation: an info for a document, a warning for a hybrid
        cites = [note.value for note in (*enrich.info, *enrich.warning) if "Pages 3" in note.value]
        assert bool(cites) is searched
        recalled = any("Recalled by the language model" in c.value for c in enrich.caption)
        assert recalled is not searched
        # the model's account of the document it named, in the application's words when it was sent none
        assert any("protocol defines" in shown for shown in texts(enrich.main)) is searched
        said = any("no passage of your library was sent" in i.value for i in enrich.info)
        assert said is not searched
        enrich.run()
        _ok(enrich)


def test_a_card_keeps_what_the_model_says_of_its_own_recall(enrich: AppTest) -> None:
    """Under the line, a card whose source the model gave as its own knowledge keeps the model's account of it."""
    recalled = BMI | {
        "source_type": "Model Knowledge",
        "source_explanation": "The usual definition of the body mass index.",
    }
    enrich.session_state["rag_manager"] = _Suggesting(False, [recalled])
    _generate(enrich)
    assert any("The usual definition of the body mass index" in i.value for i in enrich.info)
    assert not any("no passage of your library was sent" in i.value for i in enrich.info)


@pytest.mark.parametrize("named", ["document", "Hybrid source", " HYBRID "])
def test_a_document_named_in_another_spelling_is_answered_the_same(
    enrich: AppTest, named: str
) -> None:
    """The source's kind is the chat model's own text. Spelt otherwise than the prompt asks, it left the model's
    account of the document under "Model Knowledge", for a suggestion that was sent no passage."""
    cited = BMI | {
        "source_type": named,
        "source_citation": "protocol.pdf (Pages 3, 4)",
        "source_explanation": "Body mass index, as the study protocol defines it.",
    }
    enrich.session_state["rag_manager"] = _Suggesting(False, [cited])
    _generate(enrich)
    assert not any("protocol defines" in shown for shown in texts(enrich.main))
    assert any("no passage of your library was sent" in i.value for i in enrich.info)


def test_a_models_text_stays_text_and_a_value_from_a_missing_input_is_named(
    enrich: AppTest,
) -> None:
    shown = " ".join(m.value for m in enrich.markdown)
    assert r"\[Read more\]\(http\:\/\/e\.x\)" in shown and "[Read more](http" not in shown
    assert r"\!\[beacon\]" in shown and r"\:red\[alarm\]" in shown
    captions = " ".join(c.value for c in enrich.caption)
    # np.where answers "false" for a missing HbA1c: those rows get a value all the same, and the card says how many
    assert "a value for 1,206 of 1,206 rows (266 from a missing `hba1c_pct`)" in captions
