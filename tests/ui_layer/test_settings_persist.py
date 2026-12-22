"""
Settings keeps its choices across pages (M5, AppTest).

Streamlit drops the value of a widget whose page is not shown. The day-first default was lost on the way to Import,
the page that reads it; a revisit of Settings showed Ollama, the first model and an empty consent box, and the
consent card withdrew the running engine's consent. Each cloud provider has its own consent box, and unticking the
one of the engine that runs stops it.
"""

import contextlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import FileUploader

import utils.data_paths as dp
from manage.preferences import update_preferences
from ui import nav

ROOT = Path(__file__).resolve().parents[2]
MAIN = str(ROOT / "main.py")


def _visit(at: AppTest, page: str) -> None:
    at.switch_page(nav.page_path(page)).run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]


@pytest.fixture
def signed_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "persist_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


@pytest.fixture
def app(signed_in: AppTest) -> AppTest:
    _visit(signed_in, "settings")
    return signed_in


def test_the_day_first_default_reaches_the_import_page(app: AppTest) -> None:
    """Day first until the user chooses; month first, once chosen, reaches the import."""
    assert app.toggle(key="import_default_dayfirst").value is True
    app.toggle(key="import_default_dayfirst").set_value(False).run()
    _visit(app, "import")
    assert app.session_state["import_default_dayfirst"] is False  # what a new import draft reads
    _visit(app, "settings")
    assert app.toggle(key="import_default_dayfirst").value is False


def test_the_ai_provider_model_and_consent_survive_a_revisit(app: AppTest) -> None:
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    app.selectbox(key="rag_provider_select").select("gemini").run()
    app.selectbox(key="rag_gemini_model_select").select("gemini-flash-lite-latest").run()
    app.checkbox(key="rag_consent::gemini").check().run()
    assert app.session_state["rag_manager"].cloud_consent is True

    _visit(app, "start")
    _visit(app, "settings")
    assert app.selectbox(key="rag_provider_select").value == "gemini"
    assert app.selectbox(key="rag_gemini_model_select").value == "gemini-flash-lite-latest"
    assert app.checkbox(key="rag_consent::gemini").value is True
    assert app.session_state["rag_manager"].cloud_consent is True  # not withdrawn by the visit
    assert not [w for w in app.warning if "Session State API" in str(w.value)]


def test_ticking_and_unticking_the_consent_writes_a_line_each_with_the_account(
    app: AppTest, caplog: pytest.LogCaptureFixture
) -> None:
    """The confirmation lives in one browser tab: the server log keeps who gave it, and withdrew it, for which
    recipients and when, never what is sent."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import logging

    app.selectbox(key="rag_provider_select").select("gemini").run()
    with caplog.at_level(logging.INFO, logger="cohortstudio.audit"):
        app.checkbox(key="rag_consent::gemini").check().run()
        _visit(app, "start")
        _visit(app, "settings")  # a revisit writes nothing
        app.checkbox(key="rag_consent::gemini").uncheck().run()
    lines = [r.getMessage() for r in caplog.records if "AI data sharing" in r.getMessage()]
    assert lines == [
        "AI data sharing confirmed by the account persist_user for: gemini",
        "AI data sharing confirmation withdrawn by the account persist_user for: gemini",
    ]


def test_settings_start_from_the_engine_that_runs(signed_in: AppTest, tmp_path: Path) -> None:
    """An engine running before Settings is first shown in the session: the page shows it, not Ollama."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from types import SimpleNamespace

    from manage.rag_manager import RAGManager

    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="mistral")
    manager.initialized = True
    manager.confirm("mistral")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name="mistral-large-latest"))
    signed_in.session_state["rag_manager"] = manager
    _visit(signed_in, "settings")
    assert signed_in.selectbox(key="rag_provider_select").value == "mistral"
    assert signed_in.selectbox(key="rag_mistral_model_select").value == "mistral-large-latest"
    assert signed_in.checkbox(key="rag_consent::mistral").value is True
    assert signed_in.session_state["rag_manager"].cloud_consent is True
    # the model that answers is named where the engine is shown, and the one a start would take at its button
    assert _said(
        signed_in, "The engine answers with the chat model `mistral-large-latest` (Mistral AI)."
    )
    assert _said(
        signed_in, "Initialise / reindex starts the chat model `mistral-large-latest` (Mistral AI)."
    )


def test_unticking_the_consent_stops_the_engine_that_runs(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """The consent was checked only when the engine started: unticking it left the engine answering."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from types import SimpleNamespace

    from manage.rag_manager import RAGManager

    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="mistral")
    manager.initialized = True
    manager.confirm("mistral")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name="mistral-large-latest"))
    manager.vector_store = SimpleNamespace(changed=lambda: False)  # its index, unchanged
    signed_in.session_state["rag_manager"] = manager
    _visit(signed_in, "settings")

    signed_in.selectbox(key="rag_provider_select").select("gemini").run()
    assert signed_in.checkbox(key="rag_consent::gemini").value is False  # one consent per provider
    # looking at another provider stops nothing
    assert signed_in.session_state["rag_manager"].initialized

    signed_in.selectbox(key="rag_provider_select").select("mistral").run()
    signed_in.checkbox(key="rag_consent::mistral").uncheck().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    stopped = signed_in.session_state["rag_manager"]
    assert not stopped.initialized and stopped.llm is None and stopped.vector_store is None
    assert stopped.cloud_consent is False
    assert any("Nothing more is sent from this tab" in t.value for t in signed_in.toast)
    assert any(
        "The engine stopped because the data-sharing confirmation was withdrawn" in c.value
        for c in signed_in.caption
    )


def test_an_engine_whose_index_another_tab_changed_stops_at_its_next_run(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """An engine running in this tab answered from whatever a start in another tab built in the one index of the
    place. The next run of any page stops it, and Settings says why and what starts it again."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager
    from manage.vectorstores import INDEX_CHANGED, DocumentIndex

    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="mistral")
    manager.initialized = True
    manager.confirm("mistral")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name="mistral-large-latest"))
    # the index of its place, whose manifest a start in another tab writes
    place = {"manifest": "the manifest its start left"}
    backend = SimpleNamespace(manifest=lambda: place["manifest"])
    manager.vector_store = DocumentIndex(backend, embeddings=None)
    manager.vector_store.answers_for = "the manifest its start left"
    signed_in.session_state["rag_manager"] = manager
    _visit(signed_in, "settings")
    assert signed_in.session_state["rag_manager"].initialized  # its index as its start left it

    place["manifest"] = "the manifest of another tab's start"
    _visit(signed_in, "start")  # any page: the engine is checked before the page is drawn
    stopped = signed_in.session_state["rag_manager"]
    assert not stopped.initialized and not stopped.holds_connections()
    assert stopped.stop_reason == INDEX_CHANGED
    assert stopped.cloud_consent is True  # the confirmation still holds: only the index changed
    # checked before the sidebar is drawn, in the same run: it no longer shows an engine that runs
    assert any("AI engine off" in badge for badge in _badges(signed_in.sidebar))

    _visit(signed_in, "settings")
    assert any("Stopped" in badge for badge in _badges(signed_in.main))
    assert _said(
        signed_in,
        f"The engine stopped because {INDEX_CHANGED}: it no longer answers. Initialise / reindex starts it "
        "again on the documents selected here.",
    )


def test_an_engine_whose_index_cannot_be_looked_at_stops_at_its_next_run(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """A look at the index that fails (never expected) kept the engine running on an index not known to be the one
    it started on. The next run of any page stops it, and Settings says why and what to do."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager
    from manage.vectorstores import INDEX_UNREADABLE, DocumentIndex

    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="mistral")
    manager.initialized = True
    manager.confirm("mistral")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name="mistral-large-latest"))

    def unreadable() -> None:
        raise PermissionError("the manifest's folder")

    manager.vector_store = DocumentIndex(SimpleNamespace(manifest=unreadable), embeddings=None)
    manager.vector_store.answers_for = "the manifest its start left"
    signed_in.session_state["rag_manager"] = manager
    _visit(signed_in, "start")
    stopped = signed_in.session_state["rag_manager"]
    assert not stopped.initialized and stopped.stop_reason == INDEX_UNREADABLE
    assert stopped.cloud_consent is True  # the confirmation still holds

    _visit(signed_in, "settings")
    assert any("Stopped" in badge for badge in _badges(signed_in.main))
    assert _said(
        signed_in,
        f"The engine stopped because {INDEX_UNREADABLE}: it no longer answers. Initialise / reindex starts it "
        "again on the documents selected here. If it stops again for this reason, ask a CohortStudio "
        "administrator: the server's log names the error.",
    )


def _running_mistral(at: AppTest, tmp_path: Path):
    from types import SimpleNamespace

    from manage.rag_manager import RAGManager

    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="mistral")
    manager.initialized = True
    manager.confirm("mistral")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name="mistral-large-latest"))
    manager.vector_store = SimpleNamespace(changed=lambda: False)  # its index, unchanged
    at.session_state["rag_manager"] = manager
    _visit(at, "settings")


def test_the_running_engine_can_be_stopped_whatever_provider_is_shown(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """With Ollama selected, the page said "no data leaves this server" while a cloud engine ran."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _running_mistral(signed_in, tmp_path)
    signed_in.selectbox(key="rag_provider_select").select("ollama").run()
    assert any("The AI engine runs with Mistral AI" in i.value for i in signed_in.info)
    signed_in.button(key="rag_withdraw_stop").click().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    stopped = signed_in.session_state["rag_manager"]
    assert not stopped.holds_connections() and stopped.confirmed == set()
    signed_in.selectbox(key="rag_provider_select").select("mistral").run()
    assert signed_in.checkbox(key="rag_consent::mistral").value is False  # to confirm again


def test_claude_with_cloud_embeddings_names_both_recipients(signed_in: AppTest) -> None:
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _visit(signed_in, "settings")
    signed_in.selectbox(key="rag_provider_select").select("anthropic").run()
    signed_in.selectbox(key="rag_claude_embed_provider").select("openai").run()
    box = signed_in.checkbox(key="rag_consent::anthropic+openai")
    names = "Anthropic Claude and OpenAI (embeddings)"
    assert box.label == f"I confirm this data may be sent to {names}"
    notice = next(w for w in signed_in.warning if "What leaves this server" in (w.title or ""))
    assert "OpenAI, for the embeddings" in notice.value
    box.check().run()
    confirmed = signed_in.session_state["rag_manager"].confirmed
    assert confirmed == {frozenset({"anthropic", "openai"})}
    # confirmed together as Claude's embedding provider, OpenAI is not confirmed to answer on its own
    signed_in.selectbox(key="rag_provider_select").select("openai").run()
    assert signed_in.checkbox(key="rag_consent::openai").value is False


def test_an_untouched_box_of_another_configuration_stops_nothing(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """Every render withdrew the recipients of an unticked box: looking at Claude with Mistral embeddings
    stopped a Mistral engine."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _running_mistral(signed_in, tmp_path)
    signed_in.selectbox(key="rag_provider_select").select("anthropic").run()
    signed_in.selectbox(key="rag_claude_embed_provider").select("mistral").run()
    assert signed_in.checkbox(key="rag_consent::anthropic+mistral").value is False
    manager = signed_in.session_state["rag_manager"]
    assert manager.initialized and manager.is_confirmed(frozenset({"mistral"}))
    assert not signed_in.toast


def test_a_withdrawal_unticks_the_other_boxes_that_name_the_recipient(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """Unticking OpenAI withdrew the Claude + OpenAI confirmation too, but its box stayed ticked and confirmed
    the pair again, without a click, as soon as it was shown."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _visit(signed_in, "settings")
    signed_in.selectbox(key="rag_provider_select").select("anthropic").run()
    signed_in.selectbox(key="rag_claude_embed_provider").select("openai").run()
    signed_in.checkbox(key="rag_consent::anthropic+openai").check().run()
    signed_in.selectbox(key="rag_provider_select").select("openai").run()
    signed_in.checkbox(key="rag_consent::openai").check().run()
    signed_in.checkbox(key="rag_consent::openai").uncheck().run()
    manager = signed_in.session_state["rag_manager"]
    assert manager.confirmed == set()  # every confirmation naming OpenAI went
    signed_in.selectbox(key="rag_provider_select").select("anthropic").run()
    assert signed_in.checkbox(key="rag_consent::anthropic+openai").value is False
    # not confirmed again by showing it
    assert signed_in.session_state["rag_manager"].confirmed == set()


def _new_session(username: str = "persist_user") -> AppTest:
    """Another session of the same user (a new browser, the next day): only the files are shared."""
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = username
    at.session_state["user_role"] = "researcher"
    at.run()
    _visit(at, "settings")
    return at


def _saved(tmp_path: Path, username: str = "persist_user") -> str:
    path = tmp_path / "users" / username / "preferences.json"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_the_choices_of_settings_are_kept_for_the_next_session(
    app: AppTest, tmp_path: Path
) -> None:
    """Settings kept its choices for the session only: the next sign-in started from the defaults (M5b)."""
    app.toggle(key="import_default_dayfirst").set_value(False).run()  # day first is the default
    assert '"import_dayfirst": false' in _saved(tmp_path)
    later = _new_session()
    assert later.session_state["import_default_dayfirst"] is False  # what the Import page reads
    assert later.toggle(key="import_default_dayfirst").value is False


def test_a_saved_cloud_provider_starts_nothing_and_no_secret_is_saved(
    app: AppTest, tmp_path: Path
) -> None:
    """The provider and its model are kept; keys and consent stay in the session (audit E6)."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    app.selectbox(key="rag_provider_select").select("gemini").run()
    app.text_input(key="rag_gemini_api_key").input("AIza-CANARY-KEY-0123456789").run()
    app.selectbox(key="rag_gemini_model_select").select("gemini-flash-lite-latest").run()
    app.checkbox(key="rag_consent::gemini").check().run()
    boxes = [t.key for t in app.text_input if (t.key or "").startswith("rag_qdrant_api_key::")]
    if boxes:  # a key box of the Qdrant server chosen
        app.text_input(key=boxes[0]).input("QDRANT-CANARY-KEY").run()
    saved = _saved(tmp_path)
    assert '"ai_provider": "gemini"' in saved and "gemini-flash-lite-latest" in saved
    assert "CANARY" not in saved and "consent" not in saved
    later = _new_session()
    assert later.selectbox(key="rag_provider_select").value == "gemini"
    assert later.selectbox(key="rag_gemini_model_select").value == "gemini-flash-lite-latest"
    assert (
        later.checkbox(key="rag_consent::gemini").value is False
    )  # confirmed again in each session
    assert (
        later.session_state["rag_manager"].confirmed == set()
    )  # no recipient confirmed by an earlier session


def test_a_saved_model_no_longer_offered_is_named_and_kept(
    signed_in: AppTest, tmp_path: Path
) -> None:
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    folder = tmp_path / "users" / "persist_user"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preferences.json").write_text(
        '{"ai_provider": "gemini", "ai_chat_model": {"gemini": "gemini-0.1-retired"}}',
        encoding="utf-8",
    )
    later = _new_session()
    assert later.selectbox(key="rag_provider_select").value == "gemini"
    model = later.selectbox(key="rag_gemini_model_select")
    assert model.value == model.options[0]
    said = (  # as code; Google has not been asked: the model may be one only its own list holds
        f"Your saved chat model `gemini-0.1-retired` is not in CohortStudio's own list: `{model.options[0]}` is "
        "selected until Google Gemini gives its list."
    )
    assert _said(later, said)
    assert "gemini-0.1-retired" in _saved(tmp_path)  # kept until the user chooses again
    later.run()
    assert _said(
        later, said
    )  # named until a model is chosen: shown for one run, it was gone at the next click
    later.selectbox(key="rag_gemini_model_select").select(model.options[1]).run()
    assert not _said(later, "gemini-0.1-retired") and "gemini-0.1-retired" not in _saved(tmp_path)


def test_a_saved_model_of_a_provider_without_a_list_of_its_own_is_named(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """Mistral gives no list of its own: nothing is waited for, and the notice says the list as it is."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _prefs(
        tmp_path, '{"ai_provider": "mistral", "ai_chat_model": {"mistral": "mistral-0-retired"}}'
    )
    later = _new_session()
    first = later.selectbox(key="rag_mistral_model_select").options[0]
    assert _said(
        later,
        f"Your saved chat model `mistral-0-retired` is not in this list: `{first}` is selected in its place{STARTS}",
    )
    assert not later.toast  # nothing moved in this session


OTHER = "gemini-9.9-example"  # a chat model the application does not declare
# the end of a note where a start of the engine would replace the saved model by the one selected
STARTS = ", and becomes your saved model once you start the engine."
# the end of the line at the button where the library holds one document, selected: a start indexes it
INDEXES_ONE = " and indexes the document selected under Document library."


def _gemini_models() -> list[str]:
    from manage.rag.providers import declared

    return list(declared("gemini").chat_models)


def _said(at: AppTest, text: str) -> bool:
    return any(text in c.value for c in at.caption)


def test_a_typed_key_is_answered_by_the_providers_own_list(
    app: AppTest, listing: SimpleNamespace
) -> None:
    """With a key typed, Settings offers the chat models the provider lists for it, and no declared model it does
    not list: before, its list was only added after the declared models, which the provider may have stopped
    serving. A model chosen before, which the list does not hold, is named."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    listing.models["gemini"] = [OTHER, models[3], models[1]]
    app.selectbox(key="rag_provider_select").select("gemini").run()
    assert list(app.selectbox(key="rag_gemini_model_select").options) == models
    assert _said(
        app,
        "CohortStudio's own list of chat models. With a key typed above, Google Gemini is asked which chat models "
        "the key may use: the key is sent, none of your data.",
    )
    assert (
        "CohortStudio's own models come first"
        not in app.selectbox(key="rag_gemini_model_select").help
    )
    assert listing.asked == []  # no key: nothing to ask with
    app.selectbox(key="rag_gemini_model_select").select(models[0]).run()  # one Google does not list
    app.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-ONE").run()
    chat = app.selectbox(key="rag_gemini_model_select")
    # the declared models it lists first, in the declared order, then the one it adds; no other
    assert list(chat.options) == [models[1], models[3], OTHER]
    assert chat.value == models[1]
    assert (
        "CohortStudio's own models come first; the others follow in Google Gemini's order."
        in chat.help
    )
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-ONE")]
    assert _said(app, "The chat models Google Gemini lists for the key typed here.")
    assert not _said(app, "None of CohortStudio's own models")
    # the page's own first model was selected already: no choice was saved, and the note promises nothing of a start
    moved = f"`{models[0]}`, is not in this list: `{models[1]}` is selected in its place."
    assert _said(app, f"The chat model selected before, {moved}")
    assert not _said(app, "becomes your saved model")
    # said where the page is scrolled to as well, on the run where the selection moves
    assert [t.value for t in app.toast] == [
        f"Chat model now `{models[1]}`: `{models[0]}` is not in the list now offered."
    ]
    assert _said(app, f"Initialise / reindex starts the chat model `{models[1]}` (Google Gemini).")
    app.run()  # named until a model is chosen: shown for one run, the notice was gone at the next click
    assert _said(app, f"The chat model selected before, {moved}") and not app.toast
    app.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    assert app.selectbox(key="rag_gemini_model_select").value == OTHER
    assert not _said(app, "is not in this list")
    # a list is kept an hour for a key: the provider is not asked at each run of the page
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-ONE")]
    # the confirmation's box speaks of the server's key only where it is the key in use
    assert "server's key" not in app.checkbox(key="rag_consent::gemini").help


def test_a_list_that_holds_none_of_the_declared_models_says_so(
    app: AppTest, listing: SimpleNamespace
) -> None:
    """The first model of the provider's order is then selected, whatever it is: the line asks for a choice."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    listing.models["gemini"] = [OTHER, "gemini-9.8-example"]
    app.selectbox(key="rag_provider_select").select("gemini").run()
    app.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-THREE").run()
    chat = app.selectbox(key="rag_gemini_model_select")
    assert list(chat.options) == [OTHER, "gemini-9.8-example"] and chat.value == OTHER
    assert _said(
        app,
        "The chat models Google Gemini lists for the key typed here. None of CohortStudio's own models is in it: "
        "choose one.",
    )


def test_the_servers_key_asks_the_provider_once_the_session_has_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A provider that is only preselected is asked nothing. With the server's key, it is asked which models the
    key may use once the session has confirmed that data may be sent to it; the page says whose list it offers,
    before and after."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    _prefs(tmp_path, '{"ai_provider": "gemini"}', "server_key_user")
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    at = _new_session("server_key_user")
    assert list(at.selectbox(key="rag_gemini_model_select").options) == models
    assert _said(
        at,
        "CohortStudio's own list of chat models. Once you confirm under Data sharing below, Google Gemini's list for "
        "the server's key replaces it (the key is sent, none of your data), and the model selected may change.",
    )
    assert (
        "Ticking it also asks Google Gemini which chat models the server's key may use (the key is sent, none of "
        "your data): the Chat model list above may change."
        in at.checkbox(key="rag_consent::gemini").help
    )
    assert listing.asked == []
    at.checkbox(key="rag_consent::gemini").check().run()
    assert listing.asked == [("gemini", None)]  # no key typed: the server's
    chat = at.selectbox(key="rag_gemini_model_select")
    assert list(chat.options) == [models[1], OTHER] and chat.value == models[1]
    assert _said(at, "The chat models Google Gemini lists for the server's key.")
    # the box is far below the list: the move is said in a toast, and under the list until a model is chosen
    moved = f"`{models[0]}`, is not in this list: `{models[1]}` is selected in its place."
    assert _said(at, f"The chat model selected before, {moved}") and len(at.toast) == 1
    # no model is saved: a start saves none, and the note promises nothing of it
    assert not _said(at, "becomes your saved model")
    at.run()
    assert _said(at, f"The chat model selected before, {moved}") and not at.toast
    at.checkbox(key="rag_consent::gemini").uncheck().run()  # withdrawn: the declared models again
    chat = at.selectbox(key="rag_gemini_model_select")
    # the model that had left was the page's own first one, which nobody chose: it does not come back, and the
    # same move is not said again at each confirmation
    assert list(chat.options) == models and chat.value == models[1]
    assert not _said(at, "is not in this list") and not at.toast
    at.checkbox(key="rag_consent::gemini").check().run()
    assert at.selectbox(key="rag_gemini_model_select").value == models[1]
    assert not _said(at, "is not in this list") and not at.toast
    assert listing.asked == [("gemini", None)]
    assert "PLANTED" not in "".join(str(c.value) for c in at.caption)


def _server_key_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: str = "", embedding: str = ""
) -> AppTest:
    """A session of a user whose saved provider is Gemini, on a server that holds a key for it (``saved``: the
    saved chat model; ``embedding``: the saved embedding model)."""
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    chat = f', "ai_chat_model": {{"gemini": "{saved}"}}' if saved else ""
    embeds = f', "ai_embedding_model": {{"gemini": "{embedding}"}}' if embedding else ""
    _prefs(tmp_path, f'{{"ai_provider": "gemini"{chat}{embeds}}}', "server_key_user")
    return _new_session("server_key_user")


def test_a_saved_model_only_the_provider_lists_comes_back_with_its_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A model chosen from the provider's own list is kept for the next session, where the list offered at first
    is CohortStudio's own: the model is named as waited for, and selected once the provider's list holds it. Before,
    the first model stayed selected at each session, and the notice named a model the user never chose."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    at = _server_key_session(tmp_path, monkeypatch, saved=OTHER)
    assert at.selectbox(key="rag_gemini_model_select").value == models[0]
    assert _said(
        at,
        f"Your saved chat model `{OTHER}` is not in CohortStudio's own list: `{models[0]}` is selected until Google "
        "Gemini gives its list.",
    )
    at.checkbox(key="rag_consent::gemini").check().run()
    assert at.selectbox(key="rag_gemini_model_select").value == OTHER
    assert not _said(at, "Your saved chat model") and not _said(at, "is not in this list")
    assert [t.value for t in at.toast] == [
        f"Chat model: your saved model `{OTHER}` is in the list now offered and is selected."
    ]
    assert OTHER in _saved(tmp_path, "server_key_user")


def test_a_chosen_model_comes_back_when_the_list_holds_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """After a withdrawn confirmation, or one silence of the provider, CohortStudio's own list is offered for a
    while: the model chosen from the provider's list is named as the one that left, and selected again when the
    provider's list is back. Before, the first model took its place for good, without a word the second time."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    # the note says that the model is waited for, as the note of a saved model does at a session's start
    left = (
        f"The chat model selected before, `{OTHER}`, is not in CohortStudio's own list: `{models[0]}` is selected "
        "until Google Gemini gives its list."
    )

    at.checkbox(key="rag_consent::gemini").uncheck().run()  # the confirmation withdrawn
    assert at.selectbox(key="rag_gemini_model_select").value == models[0]
    assert _said(at, left) and len(at.toast) == 1
    # the list is not Google's: a start would keep the chosen model as the saved one, and the note promises nothing
    assert not _said(at, "becomes your saved model")
    back = [f"Chat model: `{OTHER}` is in the list again and is selected again."]
    at.checkbox(key="rag_consent::gemini").check().run()
    assert at.selectbox(key="rag_gemini_model_select").value == OTHER
    assert not _said(at, "is not in this list") and [t.value for t in at.toast] == back

    listing.models["gemini"] = None  # an hour later, Google does not answer
    listing.an_hour_later()
    at.run()
    assert at.selectbox(key="rag_gemini_model_select").value == models[0]
    assert _said(at, left) and _said(at, "Google Gemini gave no list for the server's key")
    assert not _said(at, "becomes your saved model")
    listing.models["gemini"] = [models[1], OTHER]  # a minute later, it does
    listing.a_minute_later()
    at.run()
    assert at.selectbox(key="rag_gemini_model_select").value == OTHER
    assert not _said(at, "is not in this list") and not _said(at, "gave no list")
    assert [t.value for t in at.toast] == back
    assert listing.asked == [("gemini", None)] * 3


def test_a_start_with_the_model_selected_ends_the_wait_for_the_one_that_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The model a start would take is named at its button. Once an engine has started with the model selected in
    the place of another, that other is no longer named, nor selected again if a later list holds it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager

    started: list[str] = []

    def initialize_system(self: RAGManager, **asked: object) -> tuple[bool, str]:
        started.append(str(asked["model_name"]))
        return True, "started"

    monkeypatch.setattr(RAGManager, "initialize_system", initialize_system)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert _said(at, f"The chat model selected before, `{models[0]}`, is not in this list")
    assert _said(
        at, f"Initialise / reindex starts the chat model `{models[1]}` (Google Gemini){INDEXES_ONE}"
    )
    at.button(key="rag_init_button").click().run()
    assert started == [models[1]] and not at.exception
    at.run()
    assert not _said(at, "is not in this list")
    at.checkbox(
        key="rag_consent::gemini"
    ).uncheck().run()  # CohortStudio's own list again, which holds models[0]
    assert at.selectbox(key="rag_gemini_model_select").value == models[1]


def _starts(monkeypatch: pytest.MonkeyPatch, succeeds: bool = True) -> None:
    """An engine that starts (or does not) without reaching a provider."""
    from manage.rag_manager import RAGManager

    answer = (True, "started") if succeeds else (False, "refused")
    monkeypatch.setattr(RAGManager, "initialize_system", lambda self, **asked: answer)


def test_a_start_saves_the_model_selected_in_the_place_of_a_saved_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A saved model that no list holds was named again at every session: the model selected in its place could not
    be chosen (it is selected already), and a start hid the note for that session only. Once an engine has started,
    the model it started with takes the saved one's place: the note says so before the start, and the start names
    the saved model it replaced. The embedding model, of which none was saved, is not saved."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch, saved="gemini-0.1-retired")
    at.checkbox(key="rag_consent::gemini").check().run()
    assert _said(
        at,
        f"Your saved chat model `gemini-0.1-retired` is not in this list: `{models[1]}` is selected in its "
        f"place{STARTS}",
    )
    assert "gemini-0.1-retired" in _saved(
        tmp_path, "server_key_user"
    )  # nothing is kept before a start
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    # the status of a start that succeeded, and no box of a failure after it
    assert [(box.label, box.state) for box in at.status] == [("started", "complete")]
    # inside it, the bar at its end and no word: this stand-in reports no step
    assert _progress(at.status[0]) == [100] and not at.status[0].caption
    assert not at.error
    kept = json.loads(_saved(tmp_path, "server_key_user"))
    assert kept["ai_chat_model"] == {"gemini": models[1]} and "ai_embedding_model" not in kept
    assert _said(at, f"`{models[1]}` replaces `gemini-0.1-retired` as your saved chat model.")
    assert not _said(at, "as your saved embedding model")
    later = _new_session(
        "server_key_user"
    )  # the next session: the model it started with, and nothing named
    assert later.selectbox(key="rag_gemini_model_select").value == models[1]
    assert not _said(later, "gemini-0.1-retired") and not _said(later, "Your saved chat model")


def test_a_start_saves_no_model_where_none_was_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The engine starts with models nobody chose (the first of each list): none becomes a saved model, the start
    says nothing of one, and the next session starts from CohortStudio's own first model again, so that a later
    default still reaches this user. A model chosen in the list is saved by the choice, as before."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    # in the place of the page's own first model, which Google's list does not hold
    assert at.selectbox(key="rag_gemini_model_select").value == models[1]
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user")) == {"ai_provider": "gemini"}
    assert not _said(at, "as your saved") and not at.error
    later = _new_session("server_key_user")
    assert later.selectbox(key="rag_gemini_model_select").value == models[0]
    assert not _said(later, "Your saved chat model")


def test_a_start_that_fails_keeps_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch, succeeds=False)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch, saved="gemini-0.1-retired")
    at.checkbox(key="rag_consent::gemini").check().run()
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user")) == {
        "ai_provider": "gemini",
        "ai_chat_model": {"gemini": "gemini-0.1-retired"},
    }
    assert _said(at, "Your saved chat model `gemini-0.1-retired` is not in this list")


def _drawn_with(block: object, node: object) -> list | None:
    """What is drawn in the container that holds ``node`` itself, in the page's order."""
    drawn = list(getattr(block, "children", {}).values())
    if any(one is node for one in drawn):
        return drawn
    for one in drawn:
        if (found := _drawn_with(one, node)) is not None:
            return found
    return None


@pytest.mark.parametrize(
    ("reason", "link"),
    [
        ("Gemini API Key is required.", False),
        ("", False),
        ("  \n ", False),
        ("see [the log](https://example.invalid/x)", True),  # not the application's own text
        ("word " * 120, False),  # a provider's whole answer: cut
    ],
    ids=["sentence", "none", "blank", "link", "long"],
)
def test_a_start_that_fails_says_why_under_its_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing: SimpleNamespace,
    reason: str,
    link: bool,
) -> None:
    """The status of a start is folded once the start has ended, and the reason of a failure was drawn inside
    it: the page read "Initialisation failed" and did not say why. The reason is drawn right after the status,
    in the engine's card, with its Markdown escaped (a link written in it draws no words that hide an address)
    and cut after 500 characters; an engine that gives no reason, or a blank one, is said to have given none."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager
    from ui.components.text import plain

    monkeypatch.setattr(RAGManager, "initialize_system", lambda self, **asked: (False, reason))
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert not at.error
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    (status,) = [box for box in at.status if box.label == "Initialisation failed"]
    assert status.state == "error"
    # nothing of the reason inside the status, which the browser shows folded
    assert not status.error
    (error,) = at.error
    assert error.value == (plain(reason, limit=500) or "The engine gave no reason.")
    assert error.value.strip() and ("](" in error.value) is False
    # the long case holds nothing to escape, so the text shown is as long as the text cut; the length that
    # counts is the one of the reason with its white space collapsed
    cut = len(error.value) == 500 and error.value.endswith("\N{HORIZONTAL ELLIPSIS}")
    assert cut is (len(" ".join(reason.split())) > 500)
    assert not link or "\\[the log\\]" in error.value
    card = _drawn_with(at.main, status)
    assert card is not None
    # its sequel, in the same card
    assert card[[one is status for one in card].index(True) + 1] is error
    # no engine ran when the click was made: the box holds the reason alone (read above), nothing of an engine
    assert STOPPED_BY_START not in error.value and KEPT_BY_START not in error.value
    # the stand-in reported no step: the folded status says so, in the place of an empty bar
    assert [c.value for c in status.caption] == [NO_STEP] and not _progress(status)
    # said once: gone at the next run of the page
    at.toggle(key="rag_use_existing_db").set_value(False).run()
    assert not at.error and not at.status


STOPPED_BY_START = (
    "This start stopped the engine that was running: the AI engine is off until Initialise / reindex "
    "succeeds."
)
KEPT_BY_START = "The engine that was running still runs, unchanged."
NO_STEP = "The start ended before its first step."


def _badges(part: object) -> list[str]:
    """The badges a part of the page draws (a badge is Markdown of its own)."""
    return [md.value for md in part.markdown if "badge[" in md.value]  # type: ignore[attr-defined]


def _start_ends(
    monkeypatch: pytest.MonkeyPatch,
    answer: tuple[bool, str],
    *,
    rebuilds: bool,
    reaches: tuple[int, str] | None = None,
) -> None:
    """A start that reaches no provider and leaves the engine as the engine's own start does: a refusal made
    before the rebuild leaves it as it was; once the rebuild has begun (``rebuilds``) the engine that ran is
    dropped, and one runs again only where the start succeeds. ``reaches``: the last step it reports."""
    from manage.rag_manager import RAGManager

    def start(self: RAGManager, **asked: object) -> tuple[bool, str]:
        if rebuilds:
            self._drop_connections()
            self.stop_reason = None
            self.provider, self.model_name = str(asked["provider"]), str(asked["model_name"])
            if reaches:
                asked["progress_callback"](*reaches)  # type: ignore[operator]
            if answer[0]:
                self.llm = SimpleNamespace(config=SimpleNamespace(model_name=asked["model_name"]))
                self.initialized, self.stop_reason = True, None
        return answer

    monkeypatch.setattr(RAGManager, "initialize_system", start)


def _progress(status: object) -> list[int]:
    """The values of the progress bars drawn inside a status."""
    return [bar.proto.value for bar in status.get("progress")]  # type: ignore[attr-defined]


def test_the_page_after_a_reindex_that_fails_shows_no_engine_running(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reindex that fails once the rebuild has begun leaves no engine running. The page of that run was drawn
    before the start: until the next action, its badge read "Active", the data-sharing card "The AI engine runs
    with ..." over its button, and the sidebar the engine's provider. The start's outcome is kept for one run and
    the page drawn again: each part says the engine as it is, and the red box, which is announced, adds to the
    reason what became of the engine that ran."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from ui.components.text import plain

    reason = "Vector database error (LanceDB): no space left"
    _start_ends(
        monkeypatch, (False, reason), rebuilds=True, reaches=(60, "Building the LanceDB index...")
    )
    _library(tmp_path, "persist_user", "paper.pdf")
    _running_mistral(signed_in, tmp_path)
    assert any("Active" in badge for badge in _badges(signed_in.main))
    assert any("AI engine: mistral" in badge for badge in _badges(signed_in.sidebar))
    assert any("The AI engine runs with Mistral AI" in i.value for i in signed_in.info)

    signed_in.button(key="rag_init_button").click().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    assert not signed_in.session_state["rag_manager"].initialized
    assert not any("Active" in badge for badge in _badges(signed_in.main))
    assert any("Not initialised" in badge for badge in _badges(signed_in.main))
    assert [badge for badge in _badges(signed_in.sidebar) if "AI engine" in badge] == [
        ":gray-badge[:material/smart_toy: AI engine off]"
    ]
    assert not any("The AI engine runs with" in i.value for i in signed_in.info)
    assert not [button for button in signed_in.button if button.key == "rag_withdraw_stop"]
    (status,) = signed_in.status
    assert (status.label, status.state) == ("Initialisation failed", "error")
    assert status.proto.expanded is False  # folded, as the browser left the one before
    # the last step the start reached, inside the status, with the bar where it stopped
    assert [c.value for c in status.caption] == ["Last step: Building the LanceDB index."]
    assert _progress(status) == [60]
    # one box, an alert: the reason, then what became of the engine that ran
    (error,) = signed_in.error
    assert error.value == plain(reason, limit=500) + "\n\n" + STOPPED_BY_START
    card = _drawn_with(signed_in.main, status)
    assert card is not None
    assert card[[one is status for one in card].index(True) + 1] is error

    # said once: the next run draws the engine's state alone
    signed_in.toggle(key="rag_use_existing_db").set_value(False).run()
    assert not signed_in.error and not signed_in.status
    assert any("Not initialised" in badge for badge in _badges(signed_in.main))
    assert "rag_last_start" not in signed_in.session_state


def test_a_start_refused_before_the_rebuild_leaves_the_engine_shown_as_it_runs(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine refuses some starts before it rebuilds anything (a key that is missing, an address the server
    no longer offers): the engine that ran still runs, and the page drawn after the start says both."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from ui.components.text import plain

    refusal = "Mistral API Key is required."
    _start_ends(monkeypatch, (False, refusal), rebuilds=False)
    _library(tmp_path, "persist_user", "paper.pdf")
    _running_mistral(signed_in, tmp_path)
    signed_in.button(key="rag_init_button").click().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    assert signed_in.session_state["rag_manager"].initialized
    assert any("Active" in badge for badge in _badges(signed_in.main))
    assert any("AI engine: mistral" in badge for badge in _badges(signed_in.sidebar))
    assert any("The AI engine runs with Mistral AI" in i.value for i in signed_in.info)
    (status,) = signed_in.status
    assert (status.label, status.state) == ("Initialisation failed", "error")
    # it reported no step: the status says so, in the place of an empty bar
    assert [c.value for c in status.caption] == [NO_STEP] and not _progress(status)
    (error,) = signed_in.error
    assert error.value == plain(refusal, limit=500) + "\n\n" + KEPT_BY_START
    card = _drawn_with(signed_in.main, status)
    assert card is not None
    assert card[[one is status for one in card].index(True) + 1] is error


def test_the_page_after_a_first_start_shows_the_engine_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """After a first start that succeeded, the page of that run read "Not initialised" above a status that said
    the engine ready, and the sidebar "AI engine off", until the next action."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _start_ends(
        monkeypatch, (True, "started"), rebuilds=True, reaches=(95, "Setting up LLM chains...")
    )
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert any("Not initialised" in badge for badge in _badges(at.main))
    assert any("AI engine off" in badge for badge in _badges(at.sidebar))

    at.button(key="rag_init_button").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert not any("Not initialised" in badge for badge in _badges(at.main))
    assert any("Active" in badge for badge in _badges(at.main))
    assert any("AI engine: gemini" in badge for badge in _badges(at.sidebar))
    assert any("The AI engine runs with Google Gemini" in i.value for i in at.info)
    assert _said(at, f"The engine answers with the chat model `{models[1]}` (Google Gemini).")
    (status,) = at.status
    assert (status.label, status.state) == ("started", "complete")
    assert status.proto.expanded is False
    # a start that succeeded: the bar at its end, whatever the last step reported
    assert [c.value for c in status.caption] == ["Last step: Setting up LLM chains."]
    assert _progress(status) == [100]
    assert not at.error
    at.toggle(key="rag_use_existing_db").set_value(False).run()
    assert not at.status and any("Active" in badge for badge in _badges(at.main))


@pytest.mark.parametrize("ok", [True, False], ids=["started", "failed"])
def test_an_outcome_is_not_said_of_an_engine_that_changed_since(
    signed_in: AppTest, tmp_path: Path, ok: bool
) -> None:
    """The run that follows a start can be cut before the engine's card is drawn (a click made while the page
    draws), and the outcome then waits for the next run of the page. An engine stopped in between is said by the
    card's badge: no status of the start is drawn under it, which would say the opposite. A saved model the start
    replaced is a fact of the preferences file, and is said all the same."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _visit(signed_in, "settings")
    replaces = "`one` replaces `other` as your saved chat model."
    signed_in.session_state["rag_last_start"] = {
        "ok": ok,
        "label": "started" if ok else "Initialisation failed",
        "reason": None if ok else "Mistral API Key is required.",
        "replaced": [replaces] if ok else [],
        "percent": 95,
        "step": "Setting up LLM chains...",
        "ran": True,
        "runs": True,  # an engine ran when that start ended; none runs now
    }
    signed_in.run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    assert not signed_in.status and not signed_in.error
    assert _said(signed_in, replaces) is ok
    assert "rag_last_start" not in signed_in.session_state


NONE_SELECTED = "No document is selected: select at least one to initialise the engine."
SELECT_ONE = "Select at least one document under Document library to enable initialisation."
CONFIRM_FIRST = "Confirm the data-sharing notice to enable initialisation."
KEEPS_ITS_INDEX = "The engine that runs keeps its current index until it is initialised again."


def _asked_to_start(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """An engine that starts without reaching a provider, and what each start was asked."""
    from manage.rag_manager import RAGManager

    asked: list[dict] = []

    def start(self: RAGManager, **wanted: object) -> tuple[bool, str]:
        asked.append(wanted)
        return True, "started"

    monkeypatch.setattr(RAGManager, "initialize_system", start)
    return asked


def _library(tmp_path: Path, username: str, *names: str) -> None:
    """PDFs in a user's document library (Settings lists their names and reads none of them)."""
    folder = tmp_path / "users" / username / "documents"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"%PDF-1.4\n")


def test_an_empty_selection_of_documents_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """With every document deselected under "Documents to index", Initialise / reindex indexed the whole library:
    the help of the list says that only the selected documents are embedded. The button is now greyed while the
    selection is empty, a line under the list and one at the button say why, and a start is asked for the
    documents selected, by their names."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    _library(tmp_path, "server_key_user", "bmi.pdf", "kidney.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert at.multiselect(key="rag_selected_files_multiselect").value == ["bmi.pdf", "kidney.pdf"]
    assert not at.button(key="rag_init_button").disabled
    assert not _said(at, NONE_SELECTED) and not _said(at, SELECT_ONE)

    at.multiselect(key="rag_selected_files_multiselect").set_value([]).run()
    assert not at.exception
    assert at.button(key="rag_init_button").disabled
    assert _said(at, NONE_SELECTED) and _said(at, SELECT_ONE)
    assert not _said(at, KEEPS_ITS_INDEX)  # no engine runs
    assert asked == []
    # the reason stands right above the button it greys, after the line that names the model
    lines = [c.value for c in at.caption]
    assert lines.index(SELECT_ONE) > next(
        i for i, line in enumerate(lines) if line.startswith("Initialise / reindex starts")
    )

    at.multiselect(key="rag_selected_files_multiselect").set_value(["kidney.pdf"]).run()
    assert not at.button(key="rag_init_button").disabled
    assert not _said(at, NONE_SELECTED) and not _said(at, SELECT_ONE)
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert [start["selected_files"] for start in asked] == [["kidney.pdf"]]


ADD_ONE = "Add a PDF under Document library to enable initialisation."
NO_PDF_YET = "No PDF in your library yet."


def test_a_library_whose_pdfs_are_all_in_subfolders_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The list names the PDFs of the library's folder. Where it named none, the page gave the engine no
    selection, which the engine reads as the whole library, subfolders included: a start embedded every PDF of the
    subfolders, which the page never showed. The button is now greyed, the line above it says to add a PDF (not to
    select one: there is none to select), and a click that comes from a page drawn before the folder's last PDF
    went starts nothing."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    _library(tmp_path, "server_key_user", "kidney.pdf")
    folder = tmp_path / "users" / "server_key_user" / "documents"
    (folder / "archive").mkdir()
    (folder / "archive" / "protocol.pdf").write_bytes(b"%PDF-1.4\n")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert not at.button(key="rag_init_button").disabled  # kidney.pdf, selected

    # the folder's one PDF goes (removed in another tab) before the click of this page comes: the run of the click
    # lists none and greys the button, and Streamlit drops a click sent for a greyed button
    (folder / "kidney.pdf").unlink()
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert asked == [] and not at.status and not at.error
    assert _said(at, NO_PDF_YET) and not at.multiselect
    assert at.button(key="rag_init_button").disabled
    assert _said(at, ADD_ONE) and not _said(at, SELECT_ONE)
    # the line at the button names no document
    does = next(c.value for c in at.caption if c.value.startswith("Initialise / reindex starts"))
    assert "indexes" not in does and "reuses" not in does

    _library(tmp_path, "server_key_user", "bmi.pdf")  # a PDF added: one to select
    at.run()
    assert not at.button(key="rag_init_button").disabled
    assert not _said(at, ADD_ONE) and not _said(at, SELECT_ONE)


def test_both_reasons_stand_above_the_button_in_the_order_of_their_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """With the confirmation missing too, the greyed button gives both reasons right above it, after the line that
    names the model, in the order of the cards they send the reader to: Data sharing, then Document library."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    _library(tmp_path, "server_key_user", "bmi.pdf", "kidney.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.multiselect(key="rag_selected_files_multiselect").set_value([]).run()
    at.checkbox(key="rag_consent::gemini").uncheck().run()
    assert not at.exception and at.button(key="rag_init_button").disabled and asked == []
    lines = [c.value for c in at.caption]
    model = next(
        i for i, line in enumerate(lines) if line.startswith("Initialise / reindex starts")
    )
    assert model < lines.index(CONFIRM_FIRST) < lines.index(SELECT_ONE)


def test_the_last_selected_document_removed_leaves_an_empty_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A document that leaves the library leaves the selection. When it was the only one selected, the selection
    is empty: a start then indexed the documents that were deselected. Nothing starts until one is selected."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    _library(tmp_path, "server_key_user", "bmi.pdf", "kidney.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.multiselect(key="rag_selected_files_multiselect").set_value(["kidney.pdf"]).run()
    (tmp_path / "users" / "server_key_user" / "documents" / "kidney.pdf").unlink()
    at.run()
    assert not at.exception
    assert at.multiselect(key="rag_selected_files_multiselect").value == []
    assert list(at.multiselect(key="rag_selected_files_multiselect").options) == ["bmi.pdf"]
    assert at.button(key="rag_init_button").disabled
    assert _said(at, NONE_SELECTED) and _said(at, SELECT_ONE) and asked == []


def test_an_engine_that_runs_is_said_to_keep_its_index_when_the_selection_is_emptied(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """Deselecting every document takes none out of the index of an engine that runs: it answers from them until
    it is initialised again, which an empty selection does not allow. The line under the list says so, the
    engine runs on, and its badge still reads that it does."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    _running_mistral(signed_in, tmp_path)
    assert not _said(signed_in, NONE_SELECTED) and not _said(signed_in, KEEPS_ITS_INDEX)
    signed_in.multiselect(key="rag_selected_files_multiselect").set_value([]).run()
    assert not signed_in.exception
    assert _said(signed_in, f"{NONE_SELECTED} {KEEPS_ITS_INDEX}")
    assert signed_in.button(key="rag_init_button").disabled and _said(signed_in, SELECT_ONE)
    assert signed_in.session_state["rag_manager"].initialized
    assert _said(signed_in, "The engine answers with the chat model `mistral-large-latest`")


def test_a_click_that_comes_with_the_emptied_selection_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A click can reach the server together with the selection it did not see emptied (the button was still
    drawn as it was). The button of that run is greyed, and Streamlit drops a click sent for a greyed button:
    the engine is asked nothing, no status of a start is drawn, and the two lines say what to do."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    _library(tmp_path, "server_key_user", "bmi.pdf", "kidney.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.multiselect(key="rag_selected_files_multiselect").set_value([])
    at.button(key="rag_init_button").click().run()  # the two in one run
    assert not at.exception
    assert asked == [] and not at.status and not at.error
    assert at.button(key="rag_init_button").disabled
    assert _said(at, NONE_SELECTED) and _said(at, SELECT_ONE)


def test_a_library_without_a_pdf_has_no_selection_to_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A library that holds no PDF shows no list of documents. The button stayed as the confirmation left it, and a
    click asked the engine for the whole library, its subfolders included; it is now greyed, the line above it says
    to add a PDF, and no line asks for a selection: there is none to select."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    asked = _asked_to_start(monkeypatch)
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert not at.exception
    assert not at.multiselect
    assert at.button(key="rag_init_button").disabled
    assert _said(at, ADD_ONE)
    assert not _said(at, NONE_SELECTED) and not _said(at, SELECT_ONE)
    assert asked == []


TO_INDEX = "rag_selected_files_multiselect"
UPLOAD_BOX = "rag_file_uploader_"  # then how many times the box was left for an empty one
PDF = (b"%PDF-1.4\n", "application/pdf")
STORED_ONE = (
    "Stored `kidney.pdf` and selected it under Documents to index: the next Initialise / reindex "
    "indexes it."
)
STORED_MORE = (  # after how many, and which
    " and selected them under Documents to index: the next Initialise / reindex indexes them."
)
NOT_SAVED = (
    ":orange[:material/warning:] This selection could not be saved for your next session: check "
    "this list then, before Initialise / reindex."
)
NAMES_STAY = (
    ":orange[:material/warning:] Your preferences still hold the names of deselected documents "
    "that are no longer in your library: they could not be removed this time."
)
NOT_READ = (
    ":orange[:material/warning:] Your preferences could not be read: documents you deselected in "
    "earlier sessions may be selected here. Check this list before Initialise / reindex."
)
ELSEWHERE = (
    ":orange[:material/warning:] Deselected in another tab or session, but still selected here: "
)


def _documents(tmp_path: Path, username: str = "persist_user") -> list[str]:
    folder = tmp_path / "users" / username / "documents"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def _set_aside(tmp_path: Path, username: str = "persist_user") -> list[str]:
    """The documents the user's preferences file holds as set aside."""
    saved = _saved(tmp_path, username)
    return json.loads(saved).get("documents_set_aside", []) if saved else []


def _upload_box(at: AppTest) -> FileUploader:
    """The document library's upload box: its key changes each time the page has stored its files."""
    (box,) = [box for box in at.file_uploader if str(box.key).startswith(UPLOAD_BOX)]
    return box


def test_an_upload_is_stored_once_and_its_box_is_left_empty(
    app: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The upload box held its files for as long as the page showed it, and the page stored them at each of its
    runs: a document removed from the library came back at the next run, under the line "Stored 1 document(s)".
    A file shown in the box also carried a cross, which took it out of the box and left it in the library. An
    upload is stored once, when it arrives: the box is then drawn empty, the copy Streamlit holds in the
    server's memory is dropped, and the run that follows says the line. A removed document stays removed; the
    same file added again is another upload."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import ui.uploads as uploads
    from core.workspace import remove_pdf

    released: list[list[str]] = []
    monkeypatch.setattr(uploads, "release", lambda files: released.append([f.name for f in files]))
    first = _upload_box(app).key
    _upload_box(app).upload("kidney.pdf", *PDF).run()
    assert not app.exception
    assert _documents(tmp_path) == ["kidney.pdf"]
    assert [line.value for line in app.success] == [STORED_ONE]
    assert app.multiselect(key=TO_INDEX).value == ["kidney.pdf"]
    assert _upload_box(app).key != first and not _upload_box(app).value  # another box, and empty
    assert released == [["kidney.pdf"]]

    app.run()
    assert _documents(tmp_path) == ["kidney.pdf"] and not app.success and len(released) == 1

    # what "Remove" does once confirmed
    remove_pdf(str(tmp_path / "users" / "persist_user" / "documents"), "kidney.pdf")
    app.run()
    assert not app.exception
    assert _documents(tmp_path) == [] and not app.success
    assert not [box for box in app.multiselect if box.key == TO_INDEX]
    app.run()
    assert _documents(tmp_path) == []

    _upload_box(app).upload("kidney.pdf", *PDF).run()
    assert _documents(tmp_path) == ["kidney.pdf"]
    assert [line.value for line in app.success] == [STORED_ONE]
    assert app.multiselect(key=TO_INDEX).value == ["kidney.pdf"]
    assert released == [["kidney.pdf"], ["kidney.pdf"]] and not _upload_box(app).value


def test_an_upload_met_twice_is_stored_once(tmp_path: Path) -> None:
    """The page knows an upload by the id Streamlit gives it. Met a second time (a box that was left can still
    send its files), it is not stored again: a document removed in between stays removed. The same file under
    another id is another upload, and the names stored wait in the session for the list to draw them."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")

    def script(folder: str) -> None:
        import os
        from types import SimpleNamespace

        import streamlit as st

        import app_pages.rag_sidebar as sidebar

        def upload(file_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                file_id=file_id, name="kidney.pdf", getbuffer=lambda: b"%PDF-1.4\n"
            )

        path = os.path.join(folder, "kidney.pdf")
        seen = [sidebar._store_uploads([upload("first")], folder), os.path.exists(path)]
        os.remove(path)  # removed from the library
        seen += [sidebar._store_uploads([upload("first")], folder), os.path.exists(path)]
        seen += [sidebar._store_uploads([upload("second")], folder), os.path.exists(path)]
        st.session_state["seen"] = seen

    at = AppTest.from_function(script, kwargs={"folder": str(tmp_path)}, default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert at.session_state["seen"] == [True, True, False, False, True, True]
    assert at.session_state["rag_documents_just_stored"] == ["kidney.pdf"]


def test_a_removed_document_leaves_the_selection_and_the_others_stay(
    app: AppTest, tmp_path: Path
) -> None:
    """A selected document that is removed leaves the selection alone: the other documents selected stay so, and
    the document set aside stays the only one the preferences hold."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from core.workspace import remove_pdf

    _library(tmp_path, "persist_user", "bmi.pdf", "heart.pdf", "kidney.pdf")
    app.run()
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "kidney.pdf"]).run()
    remove_pdf(str(tmp_path / "users" / "persist_user" / "documents"), "kidney.pdf")
    app.run()
    assert not app.exception
    assert list(app.multiselect(key=TO_INDEX).options) == ["bmi.pdf", "heart.pdf"]
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf"]
    assert app.session_state[TO_INDEX] == ["bmi.pdf"]
    assert json.loads(_saved(tmp_path))["documents_set_aside"] == ["heart.pdf"]


def test_a_pdf_stored_during_a_session_is_selected_and_its_line_says_so(
    app: AppTest, tmp_path: Path
) -> None:
    """A PDF added once the list of "Documents to index" had been shown was listed and not selected, under a line
    that read "Initialise the engine to index them": the start that followed left it out. A document just stored
    joins the selection, the documents deselected stay so, and the line says what was done. The new document
    is selected once: deselected by the user afterwards, it stays deselected."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "heart.pdf")
    app.run()
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()

    _upload_box(app).upload("kidney.pdf", *PDF).run()
    assert not app.exception
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf", "kidney.pdf"]
    assert [line.value for line in app.success] == [STORED_ONE]
    # the list counts the selection, and the button says how many documents a click indexes: the line of the
    # store is gone at the next action, and the list is in another card
    assert app.multiselect(key=TO_INDEX).label == "Documents to index (2 of 3 in your library)"
    at_the_button = "indexes the 2 documents selected under Document library."
    assert _said(app, at_the_button)

    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf"] and not app.success
    assert app.multiselect(key=TO_INDEX).label == "Documents to index (1 of 3 in your library)"
    assert _said(app, "indexes the document selected under Document library.")
    assert not _said(app, at_the_button)
    app.run()
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf"]
    app.multiselect(key=TO_INDEX).set_value([]).run()
    # nothing is indexed, and nothing starts
    assert not _said(app, "selected under Document library.")
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()

    # a deselected document uploaded again is a document just stored; two uploads at once read as two
    _upload_box(app).set_value([("heart.pdf", *PDF), ("lung.pdf", *PDF)]).run()
    assert not app.exception
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf", "heart.pdf", "lung.pdf"]
    assert [line.value for line in app.success] == [
        "Stored 2 documents (`heart.pdf`, `lung.pdf`)" + STORED_MORE
    ]
    assert _documents(tmp_path) == ["bmi.pdf", "heart.pdf", "kidney.pdf", "lung.pdf"]

    # the line names what was stored, the box being empty again: the first three, then how many others
    four = [(f"{name}.pdf", *PDF) for name in ("skin", "bone", "ear", "eye")]
    _upload_box(app).set_value(four).run()
    assert [line.value for line in app.success] == [
        "Stored 4 documents (`skin.pdf`, `bone.pdf`, `ear.pdf` and 1 other)" + STORED_MORE
    ]
    _upload_box(app).set_value([*four, ("nose.pdf", *PDF)]).run()
    assert not app.exception and [line.value for line in app.success] == [
        "Stored 5 documents (`skin.pdf`, `bone.pdf`, `ear.pdf` and 2 others)" + STORED_MORE
    ]
    assert app.multiselect(key=TO_INDEX).label == "Documents to index (8 of 9 in your library)"


def test_the_documents_set_aside_are_kept_for_the_next_session(
    app: AppTest, tmp_path: Path
) -> None:
    """A deselection under "Documents to index" lasted for the session: the next one selected every document
    again. The names of the documents set aside are kept with the user's preferences. The next session selects
    every other document, one added in between included, and the name of a document that left the library
    leaves the file."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "heart.pdf", "kidney.pdf")
    app.run()
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf", "heart.pdf", "kidney.pdf"]
    assert "documents_set_aside" not in _saved(tmp_path)  # nothing is set aside: nothing is written

    app.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    assert not app.exception and not _said(app, NOT_SAVED)
    assert json.loads(_saved(tmp_path))["documents_set_aside"] == ["bmi.pdf", "kidney.pdf"]

    _library(tmp_path, "persist_user", "lung.pdf")
    (tmp_path / "users" / "persist_user" / "documents" / "kidney.pdf").unlink()
    later = _new_session()
    assert list(later.multiselect(key=TO_INDEX).options) == ["bmi.pdf", "heart.pdf", "lung.pdf"]
    assert later.multiselect(key=TO_INDEX).value == ["heart.pdf", "lung.pdf"]
    assert json.loads(_saved(tmp_path))["documents_set_aside"] == ["bmi.pdf"]

    later.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "heart.pdf", "lung.pdf"]).run()
    assert "documents_set_aside" not in _saved(tmp_path)


def test_an_empty_library_leaves_no_name_in_the_preferences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The names of documents set aside, in a library that holds no PDF any more: they leave the file at the
    page's first run, and the other choices stay."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    _prefs(tmp_path, '{"documents_set_aside": ["gone.pdf"], "import_dayfirst": false}')
    at = _new_session()
    assert not at.exception and not _said(at, NOT_SAVED)
    assert json.loads(_saved(tmp_path)) == {"import_dayfirst": False, "version": 1}


def test_a_selection_that_cannot_be_saved_is_said_and_tried_once(
    app: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preferences cannot be written: the selection stays the session's, a line under the list says that it
    is not kept for the next one and what to do then, for as long as the session's change is not in the file,
    and the file is tried once for each change, not at each run of the page."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import ui.preferences as kept

    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    app.run()
    tried: list[object] = []

    def fails(scope: object, **changes: Callable) -> None:
        assert list(changes) == ["documents_set_aside"]
        # what the change makes of a file that holds none
        tried.append(changes["documents_set_aside"](()))

    monkeypatch.setattr(kept, "update_preferences", fails)
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert not app.exception and [c.value for c in app.caption if "saved" in c.value] == [NOT_SAVED]
    app.run()
    assert _said(app, NOT_SAVED) and app.multiselect(key=TO_INDEX).value == ["bmi.pdf"]
    assert tried == [("kidney.pdf",)]

    app.multiselect(key=TO_INDEX).set_value([]).run()
    assert _said(app, NOT_SAVED)
    assert tried[1:] == [("bmi.pdf", "kidney.pdf")]

    # the selection the file holds: nothing to save, nothing to say
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "kidney.pdf"]).run()
    assert not _said(app, NOT_SAVED) and len(tried) == 2
    assert _saved(tmp_path) == ""

    # once the file can be written again, the change that failed last is tried again and kept
    monkeypatch.setattr(kept, "update_preferences", update_preferences)
    app.multiselect(key=TO_INDEX).set_value([]).run()
    assert not _said(app, NOT_SAVED) and _set_aside(tmp_path) == ["bmi.pdf", "kidney.pdf"]


def test_the_names_that_cannot_leave_the_preferences_are_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file holds the name of a deselected document that left the library, and cannot be written. The
    selection itself is what the file holds: the line says that names stay in the preferences, in a library
    that holds a PDF and in one that holds none, and the file is tried once."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import ui.preferences as kept

    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    _prefs(tmp_path, '{"documents_set_aside": ["gone.pdf"]}')
    _library(tmp_path, "persist_user", "bmi.pdf")
    tried: list[object] = []

    def fails(scope: object, **changes: Callable) -> None:
        tried.append(changes["documents_set_aside"](("gone.pdf",)))

    monkeypatch.setattr(kept, "update_preferences", fails)
    at = _new_session()
    assert not at.exception and _said(at, NAMES_STAY) and not _said(at, NOT_SAVED)
    assert at.multiselect(key=TO_INDEX).value == ["bmi.pdf"]
    at.run()
    assert _said(at, NAMES_STAY) and tried == [()]

    (tmp_path / "users" / "persist_user" / "documents" / "bmi.pdf").unlink()
    at.run()
    assert not at.exception and _said(at, NAMES_STAY) and tried == [()]
    assert _set_aside(tmp_path) == ["gone.pdf"]


def test_a_session_signed_in_before_a_deselection_follows_the_file_at_its_first_showing(
    signed_in: AppTest, tmp_path: Path
) -> None:
    """A session reads its user's preferences once, at sign-in. A tab signed in before the user set a document
    aside in another tab so held a copy without it: at its first showing of the list it selected the document,
    and a start there sent it. The list reads the file at each run: the document set aside is not selected, and
    the file keeps it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    other = _new_session()  # a second tab of the user, on Settings
    other.multiselect(key=TO_INDEX).set_value(["kidney.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf"]

    # the first tab, signed in before, shows the list for the first time
    _visit(signed_in, "settings")
    assert signed_in.multiselect(key=TO_INDEX).value == ["kidney.pdf"]
    assert (
        signed_in.multiselect(key=TO_INDEX).label == "Documents to index (1 of 2 in your library)"
    )
    assert _said(signed_in, "indexes the document selected under Document library.")
    assert _set_aside(tmp_path) == ["bmi.pdf"] and not _said(signed_in, NOT_SAVED)


def test_two_tabs_each_keep_what_they_set_aside(app: AppTest, tmp_path: Path) -> None:
    """Two tabs of one user show the list, and each sets a document aside. The page wrote its whole list: the
    second tab's replaced the first's, and the next session selected the first tab's document again. A tab
    writes what it changed: the file holds both, a tab already open keeps its own selection, and the last
    decision made for a document is the one kept."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "heart.pdf", "kidney.pdf")
    app.run()
    other = _new_session()
    everything = ["bmi.pdf", "heart.pdf", "kidney.pdf"]
    assert (
        app.multiselect(key=TO_INDEX).value == other.multiselect(key=TO_INDEX).value == everything
    )

    app.multiselect(key=TO_INDEX).set_value(["heart.pdf", "kidney.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf"]
    other.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "heart.pdf"]).run()
    assert not other.exception and _set_aside(tmp_path) == ["bmi.pdf", "kidney.pdf"]
    # each tab keeps its own selection, and says nothing: what it decided is in the file
    app.run()
    assert app.multiselect(key=TO_INDEX).value == ["heart.pdf", "kidney.pdf"]
    assert other.multiselect(key=TO_INDEX).value == ["bmi.pdf", "heart.pdf"]
    assert not _said(app, NOT_SAVED) and not _said(other, NOT_SAVED)
    assert _set_aside(tmp_path) == ["bmi.pdf", "kidney.pdf"]
    assert _new_session().multiselect(key=TO_INDEX).value == ["heart.pdf"]

    # the last decision for a document wins: the second tab deselects, then selects again, the first one's
    other.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf", "kidney.pdf"]
    other.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "heart.pdf"]).run()
    assert _set_aside(tmp_path) == ["kidney.pdf"]
    app.run()
    assert _set_aside(tmp_path) == ["kidney.pdf"]  # the first tab writes nothing it did not change

    # a document removed in the tab that shows it selected: its name leaves the file at that tab's next run
    (tmp_path / "users" / "persist_user" / "documents" / "kidney.pdf").unlink()
    app.run()
    assert not app.exception and _set_aside(tmp_path) == []
    assert app.multiselect(key=TO_INDEX).value == ["heart.pdf"]


def test_a_document_deselected_in_another_tab_is_named_where_it_stays_selected(
    app: AppTest, tmp_path: Path
) -> None:
    """A tab that has shown the list keeps its selection, on every page, when another tab of the user deselects
    a document: a start in the first tab indexes it, and nothing on its page said so. A line under the list
    names the documents selected there that the file holds as deselected, every one of them (the line asks
    for an act on each), until the tab's selection and the file agree; the file keeps the other tab's decision
    meanwhile."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "ear.pdf", "heart.pdf", "kidney.pdf", "lung.pdf")
    app.run()
    assert not [c.value for c in app.caption if c.value.startswith(ELSEWHERE)]
    _visit(app, "documents")  # the tab has shown the list, and is on another page now

    other = _new_session()
    other.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf", "ear.pdf", "kidney.pdf", "lung.pdf"]
    assert not [c.value for c in other.caption if c.value.startswith(ELSEWHERE)]

    _visit(app, "settings")
    assert not app.exception
    everything = ["bmi.pdf", "ear.pdf", "heart.pdf", "kidney.pdf", "lung.pdf"]
    assert app.multiselect(key=TO_INDEX).value == everything
    assert [c.value for c in app.caption if c.value.startswith(ELSEWHERE)] == [
        ELSEWHERE + "`bmi.pdf`, `ear.pdf`, `kidney.pdf`, `lung.pdf`. Deselect them here before "
        "Initialise / reindex if they are not to be indexed."
    ]
    assert _said(app, "indexes the 5 documents selected under Document library.")
    assert not _said(app, NOT_SAVED) and not _said(app, NOT_READ)

    # another change in this tab leaves the other tab's decisions in the file, and the line names them still
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "ear.pdf", "kidney.pdf", "lung.pdf"]).run()
    assert _set_aside(tmp_path) == everything
    assert len([c.value for c in app.caption if c.value.startswith(ELSEWHERE)]) == 1

    # deselected here too: one document is left to name; selected again here: the file follows, nothing to name
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert [c.value for c in app.caption if c.value.startswith(ELSEWHERE)] == [
        ELSEWHERE + "`bmi.pdf`. Deselect it here before Initialise / reindex if it is not to be "
        "indexed."
    ]
    assert _set_aside(tmp_path) == everything
    app.multiselect(key=TO_INDEX).set_value([]).run()
    assert not [c.value for c in app.caption if c.value.startswith(ELSEWHERE)]
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert not app.exception
    assert _set_aside(tmp_path) == ["ear.pdf", "heart.pdf", "kidney.pdf", "lung.pdf"]
    assert not [c.value for c in app.caption if c.value.startswith(ELSEWHERE)]


@pytest.mark.parametrize(
    "held",
    ['{"documents_set_aside": ["bmi.pdf"]', '{"documents_set_aside": ["bmi.pdf", ""]}'],
    ids=["a-file-that-cannot-be-read", "a-list-that-is-not-valid"],
)
def test_preferences_that_cannot_be_read_are_said_under_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """The file is there, and its list of the documents deselected cannot be read: the list selected every
    document, as with no file, and said nothing, so that a start indexed a document deselected before. A line
    under the list says that the preferences could not be read and what to check, until the file is written
    again; a file that is missing says nothing."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    at = _new_session()
    assert not at.exception and not _said(at, NOT_READ)  # no file yet

    _prefs(tmp_path, held)
    at = _new_session()
    assert not at.exception and at.multiselect(key=TO_INDEX).value == ["bmi.pdf", "kidney.pdf"]
    assert [c.value for c in at.caption if "could not be read" in c.value] == [NOT_READ]
    at.run()
    assert _said(at, NOT_READ) and _saved(tmp_path) == held  # reading writes nothing

    # a deselection writes the file again: the list it holds is this session's, and can be read
    at.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert not at.exception and _set_aside(tmp_path) == ["kidney.pdf"]
    at.run()
    assert not _said(at, NOT_READ)


def test_a_document_the_list_has_not_shown_is_selected_unless_the_file_sets_it_aside(
    app: AppTest, tmp_path: Path
) -> None:
    """A PDF that reaches the library without this tab's upload box (stored by another tab, or copied into the
    folder) was listed and not selected, and the page saved it as set aside: no later session selected it,
    and nobody had deselected it. A document the tab's list has not shown yet is selected, as a new session
    selects it, so that only a deselection sets a document aside; one that another tab set aside stays out."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _library(tmp_path, "persist_user", "bmi.pdf", "heart.pdf")
    app.run()
    app.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf"]

    _library(tmp_path, "persist_user", "lung.pdf")
    app.run()
    assert not app.exception and not app.success  # this tab stored nothing
    assert app.multiselect(key=TO_INDEX).value == ["heart.pdf", "lung.pdf"]
    assert _set_aside(tmp_path) == ["bmi.pdf"]
    app.run()
    assert app.multiselect(key=TO_INDEX).value == ["heart.pdf", "lung.pdf"]
    # selected once: deselected afterwards, it stays so
    app.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    app.run()
    assert app.multiselect(key=TO_INDEX).value == ["heart.pdf"]
    assert _set_aside(tmp_path) == ["bmi.pdf", "lung.pdf"]

    # another tab stores a PDF and sets it aside before this tab's list shows it
    _library(tmp_path, "persist_user", "skin.pdf")
    other = _new_session()
    assert other.multiselect(key=TO_INDEX).value == ["heart.pdf", "skin.pdf"]
    other.multiselect(key=TO_INDEX).set_value(["heart.pdf"]).run()
    assert _set_aside(tmp_path) == ["bmi.pdf", "lung.pdf", "skin.pdf"]
    app.run()
    assert not app.exception and app.multiselect(key=TO_INDEX).value == ["heart.pdf"]
    assert _set_aside(tmp_path) == ["bmi.pdf", "lung.pdf", "skin.pdf"]


def test_a_run_cut_after_a_store_still_selects_the_document_and_says_so(
    app: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An action of the user can cut the run that stores an upload before the list is drawn. The document was
    then stored, and the next run neither selected it nor said it. The names just stored stay in the session
    until the list has drawn them: the next run selects the document and says so, once."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import streamlit as st

    import app_pages.rag_sidebar as sidebar

    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    app.run()
    app.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()
    assert _set_aside(tmp_path) == ["kidney.pdf"]

    listed = sidebar._library_pdfs
    # the run ends at the list
    monkeypatch.setattr(sidebar, "_library_pdfs", lambda folder: st.stop())
    _upload_box(app).upload("kidney.pdf", *PDF).run()
    assert not app.exception and not [box for box in app.multiselect if box.key == TO_INDEX]
    assert _set_aside(tmp_path) == ["kidney.pdf"]

    monkeypatch.setattr(sidebar, "_library_pdfs", listed)
    app.run()
    assert not app.exception
    assert app.multiselect(key=TO_INDEX).value == ["bmi.pdf", "kidney.pdf"]
    assert [line.value for line in app.success] == [STORED_ONE]
    assert _set_aside(tmp_path) == []
    app.run()
    assert not app.success and app.multiselect(key=TO_INDEX).value == ["bmi.pdf", "kidney.pdf"]


def test_a_start_says_nothing_of_a_model_the_file_could_not_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The engine starts and the preferences cannot be written: the saved model stays, and the start does not say
    that it was replaced."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import ui.preferences as kept

    _starts(monkeypatch)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch, saved="gemini-0.1-retired")
    at.checkbox(key="rag_consent::gemini").check().run()
    # as for a file that could not be written
    monkeypatch.setattr(kept, "update_preferences", lambda scope, **changes: None)
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user"))["ai_chat_model"] == {
        "gemini": "gemini-0.1-retired"
    }
    assert not _said(at, "as your saved")


def test_a_start_keeps_no_chat_model_while_the_providers_list_has_not_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The provider gave no list, and the engine starts all the same with a model of CohortStudio's own list: the
    saved model may be one only the provider's list holds, so it stays the saved one, as its note says ("is selected
    until Google Gemini gives its list"). The start does not end the wait either: when the list comes and holds the
    saved model, it is selected again, and the next start keeps it (a start that ended the wait left the first
    model selected, and the next start saved it)."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    models = _gemini_models()
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(
        tmp_path, monkeypatch, saved=OTHER
    )  # listing.models holds nothing: no list
    at.checkbox(key="rag_consent::gemini").check().run()
    assert _said(at, "Google Gemini gave no list for the server's key")
    waited = (
        f"Your saved chat model `{OTHER}` is not in CohortStudio's own list: `{models[0]}` is selected until Google "
        "Gemini gives its list."
    )
    assert _said(at, waited) and not _said(at, "becomes your saved model")
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    kept = json.loads(_saved(tmp_path, "server_key_user"))
    assert kept == {"ai_provider": "gemini", "ai_chat_model": {"gemini": OTHER}}
    assert not _said(at, "as your saved")
    at.run()
    assert _said(at, waited)  # still waited for after the start
    listing.models["gemini"] = [models[1], OTHER]  # a minute later, Google gives its list
    listing.a_minute_later()
    at.run()
    assert at.selectbox(key="rag_gemini_model_select").value == OTHER
    assert [t.value for t in at.toast] == [
        f"Chat model: your saved model `{OTHER}` is in the list now offered and is selected."
    ]
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user"))["ai_chat_model"] == {"gemini": OTHER}
    assert not _said(at, "as your saved")  # the saved model itself: nothing is replaced


def test_a_start_replaces_the_saved_embedding_model_while_the_chat_models_list_has_not_come(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The provider gave no list of chat models: the saved chat model stays. The saved embedding model, whose list
    is CohortStudio's own and no longer holds it, gives way to the one the engine started with, as its note says."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(
        tmp_path, monkeypatch, saved=OTHER, embedding="embedding-0-retired"
    )  # listing.models holds nothing: no list
    at.checkbox(key="rag_consent::gemini").check().run()
    embedding = at.selectbox(key="rag_gemini_embed_select").value
    assert _said(
        at,
        f"Your saved embedding model `embedding-0-retired` is not in this list: `{embedding}` is selected in its "
        f"place{STARTS}",
    )
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    kept = json.loads(_saved(tmp_path, "server_key_user"))
    assert kept["ai_chat_model"] == {"gemini": OTHER}
    assert kept["ai_embedding_model"] == {"gemini": embedding}
    assert _said(at, f"`{embedding}` replaces `embedding-0-retired` as your saved embedding model.")
    assert not _said(at, "as your saved chat model")


def test_a_start_keeps_the_chosen_chat_model_while_the_provider_is_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A model chosen from Google's list, and Google silent an hour later: CohortStudio's own list is offered, the
    note of the model that left promises nothing of a start, and a start keeps the chosen model as the saved one."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    listing.models["gemini"] = None  # an hour later, Google does not answer
    listing.an_hour_later()
    at.run()
    left = (
        f"The chat model selected before, `{OTHER}`, is not in CohortStudio's own list: `{models[0]}` is selected "
        "until Google Gemini gives its list."
    )
    assert _said(at, left) and not _said(at, "becomes your saved model")
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user"))["ai_chat_model"] == {"gemini": OTHER}
    assert not _said(at, "as your saved")


def test_no_note_says_that_a_start_saves_while_the_list_is_awaited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """A model chosen from Google's list that the file could not keep, and Google silent an hour later: the note
    names the model chosen, which is not the saved one, and neither is the model selected in its place. While a
    list is awaited a start keeps the saved chat model, so the note promises nothing of a start here either."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import ui.preferences as kept

    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    at = _server_key_session(tmp_path, monkeypatch, saved="gemini-0.1-retired")
    at.checkbox(key="rag_consent::gemini").check().run()
    # as for a file that could not be written
    monkeypatch.setattr(kept, "update_preferences", lambda scope, **changes: None)
    at.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    assert json.loads(_saved(tmp_path, "server_key_user"))["ai_chat_model"] == {
        "gemini": "gemini-0.1-retired"
    }
    listing.models["gemini"] = None  # an hour later, Google does not answer
    listing.an_hour_later()
    at.run()
    assert at.selectbox(key="rag_gemini_model_select").value == models[0]
    assert _said(
        at,
        f"The chat model selected before, `{OTHER}`, is not in this list: `{models[0]}` is selected in its place.",
    )
    assert not _said(at, "becomes your saved model")


def test_a_start_keeps_the_saved_ollama_model_while_the_server_gives_no_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Ollama server that gives no list (it does not answer): CohortStudio's own Ollama models are offered, and
    the saved model may be one only the server lists. Its note says what is waited for, a start keeps it, and it is
    selected in the session where the server lists it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    _starts(monkeypatch)
    mine = "phi-example:14b"
    pulled: list[str] = []
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: list(pulled))
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    _prefs(
        tmp_path,
        f'{{"ai_provider": "ollama", "ai_chat_model": {{"ollama": "{mine}"}}}}',
        "ollama_user",
    )
    _library(tmp_path, "ollama_user", "paper.pdf")
    at = _new_session("ollama_user")
    first = at.selectbox(key="rag_ollama_model_select").value
    assert _said(
        at,
        f"Your saved chat model `{mine}` is not in CohortStudio's own list: `{first}` is selected until your Ollama "
        "server gives its list.",
    )
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "ollama_user"))["ai_chat_model"] == {"ollama": mine}
    assert not _said(at, "as your saved chat model")
    pulled.extend([first, mine])  # the next day, the server answers
    later = _new_session("ollama_user")
    assert later.selectbox(key="rag_ollama_model_select").value == mine
    assert not _said(later, "Your saved chat model")
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_a_start_keeps_claudes_embedding_model_under_the_provider_that_embeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """Claude answers and Gemini embeds: the embedding model a start takes is saved as Gemini's, in the place of a
    saved one that the list no longer holds. No chat model was saved, and none is."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-9876543210")
    _prefs(
        tmp_path,
        '{"ai_provider": "anthropic", "ai_claude_embedding_provider": "gemini", '
        '"ai_embedding_model": {"gemini": "embedding-0-retired"}}',
        "claude_gemini_user",
    )
    _library(tmp_path, "claude_gemini_user", "paper.pdf")
    listing.models["anthropic"] = ["claude-9-example"]
    at = _new_session("claude_gemini_user")
    embedding = at.selectbox(key="rag_anthropic_gemini_embed_select").value
    assert _said(
        at,
        f"Your saved embedding model `embedding-0-retired` is not in this list: `{embedding}` is selected in its "
        f"place{STARTS}",
    )
    at.checkbox(key="rag_consent::anthropic+gemini").check().run()
    assert at.selectbox(key="rag_anthropic_model_select").value == "claude-9-example"
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    kept = json.loads(_saved(tmp_path, "claude_gemini_user"))
    assert kept["ai_embedding_model"] == {"gemini": embedding}
    assert "ai_chat_model" not in kept
    assert _said(at, f"`{embedding}` replaces `embedding-0-retired` as your saved embedding model.")
    assert not _said(at, "as your saved chat model")


def test_a_start_replaces_no_saved_model_that_no_note_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """Two controls hold one preference, the Ollama embedding model: the one of Claude with Ollama's embeddings,
    and the Ollama provider's own. A model chosen in the second leaves the first on its earlier choice with no
    note, since the list holds both: a start from the first does not take the place of the later choice."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    _starts(monkeypatch)
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: ["llama-example:3b"])
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    _prefs(tmp_path, '{"ai_provider": "anthropic"}', "shared_user")
    _library(tmp_path, "shared_user", "paper.pdf")
    listing.models["anthropic"] = ["claude-9-example"]
    at = _new_session("shared_user")
    for_claude, as_ollama = "rag_anthropic_ollama_embed_select", "rag_ollama_embed_select"
    first, second = list(at.selectbox(key=for_claude).options)[:2]
    earlier, later = second, first  # the first is selected already: choosing it would save nothing
    at.selectbox(key=for_claude).select(earlier).run()
    at.selectbox(key="rag_provider_select").select("ollama").run()
    assert at.selectbox(key=as_ollama).value == earlier  # the one preference
    at.selectbox(key=as_ollama).select(later).run()
    at.selectbox(key="rag_provider_select").select("anthropic").run()
    assert at.selectbox(key=for_claude).value == earlier and not _said(at, "is not in this list")
    assert json.loads(_saved(tmp_path, "shared_user"))["ai_embedding_model"] == {"ollama": later}
    at.checkbox(key="rag_consent::anthropic").check().run()
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "shared_user"))["ai_embedding_model"] == {"ollama": later}
    assert not _said(at, "as your saved")
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_a_start_replaces_no_saved_model_once_its_note_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The saved model is one of CohortStudio's own that Google's list does not hold: its note says that a start
    will replace it. Google is silent an hour later: CohortStudio's own list holds the model, and the note goes.
    When Google's list is back no note stands, and a start replaces nothing: the next session starts from the
    saved model again."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    _starts(monkeypatch)
    models = _gemini_models()
    saved = models[2]
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch, saved=saved)
    at.checkbox(key="rag_consent::gemini").check().run()
    assert _said(
        at,
        f"The chat model selected before, `{saved}`, is not in this list: `{models[1]}` is selected in its "
        f"place{STARTS}",
    )
    listing.models["gemini"] = None  # an hour later, Google does not answer
    listing.an_hour_later()
    at.run()
    listing.models["gemini"] = [models[1], OTHER]  # a minute later, it does
    listing.a_minute_later()
    at.run()
    assert at.selectbox(key="rag_gemini_model_select").value == models[1]
    assert not _said(at, "is not in this list") and not _said(at, "becomes your saved model")
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "server_key_user"))["ai_chat_model"] == {"gemini": saved}
    assert not _said(at, "as your saved")
    assert _new_session("server_key_user").selectbox(key="rag_gemini_model_select").value == saved


def test_no_engine_starts_in_the_run_where_the_list_moves_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The click on Initialise / reindex runs the page, which may ask the provider again (an hour has passed): a
    list that no longer holds the model selected moves the selection in that same run. The engine started with a
    model the page had not shown at its button; now nothing starts, the page says which model is selected, and the
    next click starts with it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager

    started: list[str] = []

    def initialize_system(self: RAGManager, **asked: object) -> tuple[bool, str]:
        started.append(str(asked["model_name"]))
        return True, "started"

    monkeypatch.setattr(RAGManager, "initialize_system", initialize_system)
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    _library(tmp_path, "server_key_user", "paper.pdf")
    at = _server_key_session(tmp_path, monkeypatch)
    at.checkbox(key="rag_consent::gemini").check().run()
    at.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    assert _said(
        at, f"Initialise / reindex starts the chat model `{OTHER}` (Google Gemini){INDEXES_ONE}"
    )
    listing.models["gemini"] = [models[1], models[2]]  # an hour later, Google no longer lists it
    listing.an_hour_later()
    at.button(key="rag_init_button").click().run()
    assert started == [] and not at.exception
    # among the page's warnings (the data-sharing notice is one), the one of this click
    assert [w.value for w in at.warning if w.value.startswith("Nothing was started")] == [
        f"Nothing was started: the list of models changed as you clicked, and the chat model `{models[1]}` is "
        f"now selected in place of `{OTHER}`. Click Initialise / reindex again to start with the model now "
        "selected, or choose another first."
    ]
    assert _said(
        at, f"Initialise / reindex starts the chat model `{models[1]}` (Google Gemini){INDEXES_ONE}"
    )
    at.button(key="rag_init_button").click().run()
    assert started == [models[1]] and not any("Nothing was started" in w.value for w in at.warning)


def test_cohortstudios_own_list_brings_no_model_back(
    app: AppTest, tmp_path: Path, listing: SimpleNamespace
) -> None:
    """A model of CohortStudio's own list, chosen, which the provider's list then left out: when CohortStudio's own
    list is offered again (the key cleared here; a withdrawn confirmation or a silent provider do the same), it
    holds that model, and does not select it again. It is the one model the provider's last list is known to have
    left out, and the next start would take it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    app.selectbox(key="rag_provider_select").select("gemini").run()
    # chosen, and kept as the user's (the first model is the one selected already: choosing it keeps nothing)
    app.selectbox(key="rag_gemini_model_select").select(models[2]).run()
    assert models[2] in _saved(tmp_path)
    app.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-SIX").run()
    assert app.selectbox(key="rag_gemini_model_select").value == models[1]
    assert _said(app, f"The chat model selected before, `{models[2]}`, is not in this list")
    app.text_input(key="rag_gemini_api_key").input("").run()
    chat = app.selectbox(key="rag_gemini_model_select")
    assert list(chat.options) == models and chat.value == models[1]
    assert not _said(app, "is not in this list") and not app.toast
    assert _said(app, f"Initialise / reindex starts the chat model `{models[1]}` (Google Gemini).")


def test_the_first_model_that_left_stays_the_one_named_through_other_lists(
    app: AppTest, listing: SimpleNamespace
) -> None:
    """A model chosen from one key's list leaves with a second key's list, and the model put in its place leaves
    with a third's: the note still names the model chosen, not the one in between, and the first key's list brings
    the chosen model back."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    lists = {
        "ONE": [models[1], OTHER],
        "TWO": [models[1], models[2]],
        "THREE": [models[2], models[3]],
    }
    app.selectbox(key="rag_provider_select").select("gemini").run()

    def typed(key: str) -> str:
        listing.models["gemini"] = lists[key]
        app.text_input(key="rag_gemini_api_key").input(f"AIza-TYPED-KEY-{key}").run()
        assert not app.exception, [str(e.value)[:300] for e in app.exception]
        return str(app.selectbox(key="rag_gemini_model_select").value)

    typed("ONE")
    app.selectbox(key="rag_gemini_model_select").select(OTHER).run()
    assert typed("TWO") == models[1]
    assert typed("THREE") == models[2]
    assert _said(
        app,
        f"The chat model selected before, `{OTHER}`, is not in this list: `{models[2]}` is selected in its "
        f"place{STARTS}",
    )
    assert typed("ONE") == OTHER
    assert not _said(app, "is not in this list")


def test_the_saved_model_takes_the_place_of_one_that_left_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """An engine runs a model that Google's list no longer holds an hour later: the saved model is selected in its
    place, though it is not the first of the list (the first is selected only when the list does not hold the
    saved one)."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager

    models = _gemini_models()
    saved = models[3]
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    _prefs(
        tmp_path,
        f'{{"ai_provider": "gemini", "ai_chat_model": {{"gemini": "{saved}"}}}}',
        "engine_user",
    )
    _library(tmp_path, "engine_user", "paper.pdf")
    listing.models["gemini"] = [models[1], saved, OTHER]
    at = AppTest.from_file(MAIN, default_timeout=240)
    at.run()
    at.session_state["user_authenticated"] = True
    at.session_state["username"] = "engine_user"
    at.session_state["user_role"] = "researcher"
    at.run()
    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="gemini")
    manager.initialized = True
    manager.confirm("gemini")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name=models[1]))
    manager.vector_store = SimpleNamespace(changed=lambda: False)  # its index, unchanged
    at.session_state["rag_manager"] = manager
    _visit(at, "settings")
    assert at.selectbox(key="rag_gemini_model_select").value == models[1]  # the engine's
    listing.models["gemini"] = [OTHER, models[2], saved]  # an hour later
    listing.an_hour_later()
    at.run()
    chat = at.selectbox(key="rag_gemini_model_select")
    assert chat.options[0] == models[2] and chat.value == saved
    assert [t.value for t in at.toast] == [
        f"Chat model now `{saved}`: `{models[1]}` is not in the list now offered."
    ]
    # the model selected is the saved one already: a start changes nothing saved, and the note ends at the place
    assert _said(
        at,
        f"The chat model selected before, `{models[1]}`, is not in this list: `{saved}` is selected in its place.",
    )
    # and the start, with that note under the list, says of no model that it replaced the saved one
    _starts(monkeypatch)
    at.button(key="rag_init_button").click().run()
    assert not at.exception
    assert json.loads(_saved(tmp_path, "engine_user"))["ai_chat_model"] == {"gemini": saved}
    assert not _said(at, "as your saved")


def test_the_ollama_list_is_asked_as_a_list_not_as_an_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The page asks the Ollama server which models it holds, once a minute for an address: the connector is built
    for its list, which the factory writes at DEBUG, where an engine's start is a line at INFO."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar

    built: list[bool] = []

    def connector(cls, cfg, *, for_models: bool = False):
        built.append(for_models)
        return SimpleNamespace(get_available_models=lambda: ["only-example"])

    monkeypatch.setattr(sidebar.ConnectorFactory, "get_llm_connector", classmethod(connector))
    sidebar._discover_ollama_models.clear()
    assert sidebar._discover_ollama_models("http://localhost:11434") == ["only-example"]
    assert built == [True]
    sidebar._discover_ollama_models.clear()


def test_claude_with_cloud_embeddings_asks_anthropic_alone_for_its_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """Claude answers and OpenAI embeds: the box names both, and its confirmation lets the server's key ask
    Anthropic which chat models it may use. OpenAI is asked nothing: it gives no list of its own here."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    _prefs(tmp_path, '{"ai_provider": "anthropic"}', "claude_openai_user")
    listing.models["anthropic"] = ["claude-9-example"]
    at = _new_session("claude_openai_user")
    at.selectbox(key="rag_claude_embed_provider").select("openai").run()
    box = at.checkbox(key="rag_consent::anthropic+openai")
    assert (
        "Ticking it also asks Anthropic Claude which chat models the server's key may use"
        in box.help
    )
    assert listing.asked == []
    box.check().run()
    assert listing.asked == [("anthropic", None)]
    assert list(at.selectbox(key="rag_anthropic_model_select").options) == ["claude-9-example"]
    assert _said(at, "The chat models Anthropic Claude lists for the server's key.")


def test_a_provider_confirmed_with_another_is_not_said_to_wait_for_its_own_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """Claude answers and Gemini embeds: the confirmation of their box names Gemini. Gemini then chosen to answer is
    asked with the server's key at once, its own box unticked: the help of that box said that ticking it is what
    asks Google, as if leaving it unticked kept the key from it."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    _prefs(tmp_path, '{"ai_provider": "anthropic"}', "joint_box_user")
    listing.models["gemini"] = [_gemini_models()[1], OTHER]
    at = _new_session("joint_box_user")
    at.selectbox(key="rag_claude_embed_provider").select("gemini").run()
    at.checkbox(key="rag_consent::anthropic+gemini").check().run()
    assert listing.asked == []  # no key for Anthropic here, and Gemini only embeds
    at.selectbox(key="rag_provider_select").select("gemini").run()
    assert listing.asked == [("gemini", None)]
    assert _said(at, "The chat models Google Gemini lists for the server's key.")
    box = at.checkbox(key="rag_consent::gemini")
    assert box.value is False and "Ticking it also asks" not in box.help
    assert (
        "Google Gemini has already been asked which chat models the server's key may use, under a confirmation "
        "given earlier in this session that names it." in box.help
    )
    box.check().run()
    assert "already been asked" not in at.checkbox(key="rag_consent::gemini").help


def test_the_provider_card_says_which_provider_it_waits_for(
    app: AppTest, listing: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a provider is asked, its card names it and the key (Streamlit draws the words after half a second).
    The words were set on the cached function that asks, which runs inside another cached function: Streamlit
    draws the outermost one's only, and the page waited up to ten seconds without a word."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import streamlit

    waits: list[str] = []
    spinner = streamlit.spinner

    @contextlib.contextmanager
    def recorded(text="In progress...", **how):
        waits.append(str(text))
        with spinner(text, **how):
            yield

    monkeypatch.setattr(streamlit, "spinner", recorded)  # the page's own call: st.spinner
    listing.models["gemini"] = [_gemini_models()[1], OTHER]
    app.selectbox(key="rag_provider_select").select("gemini").run()
    assert not any("which chat models" in said for said in waits)  # no key: nobody is asked
    app.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-FIVE").run()
    assert not app.exception, [str(e.value)[:300] for e in app.exception]
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-FIVE")]
    assert "Asking Google Gemini which chat models the key typed here may use" in waits


def test_a_key_typed_then_cleared_leaves_the_question_to_the_servers_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """Each key has its own answer: the list kept for a typed key is not offered for the server's, which is asked
    in its turn once the session has confirmed, and only then."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    listing.models["gemini"] = [models[1], OTHER]
    at = _server_key_session(tmp_path, monkeypatch)
    at.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-FOUR").run()
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-FOUR")]
    assert _said(at, "The chat models Google Gemini lists for the key typed here.")
    at.text_input(key="rag_gemini_api_key").input("").run()
    assert (
        list(at.selectbox(key="rag_gemini_model_select").options) == models
    )  # CohortStudio's own again
    assert _said(at, "Once you confirm under Data sharing below")
    assert listing.asked == [
        ("gemini", "AIza-TYPED-KEY-FOUR")
    ]  # the server's key asks nothing unconfirmed
    at.checkbox(key="rag_consent::gemini").check().run()
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-FOUR"), ("gemini", None)]
    assert _said(at, "The chat models Google Gemini lists for the server's key.")


def test_withdraw_and_stop_asks_the_provider_nothing(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing: SimpleNamespace
) -> None:
    """The button's click was read after the provider's card, which still saw the confirmation: with no list kept
    (an hour later), the provider was asked once more with the server's key, and the stop waited for its answer."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag_manager import RAGManager

    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    manager = RAGManager(documents_dir=str(tmp_path / "documents"), provider="gemini")
    manager.initialized = True
    manager.confirm("gemini")
    manager.llm = SimpleNamespace(config=SimpleNamespace(model_name=_gemini_models()[1]))
    manager.vector_store = SimpleNamespace(changed=lambda: False)  # its index, unchanged
    signed_in.session_state["rag_manager"] = manager
    _visit(signed_in, "settings")
    assert listing.asked == [("gemini", None)]  # the engine's provider, confirmed in this session
    listing.an_hour_later()
    signed_in.button(key="rag_withdraw_stop").click().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    stopped = signed_in.session_state["rag_manager"]
    assert not stopped.holds_connections() and stopped.confirmed == set()
    assert listing.asked == [("gemini", None)]  # nothing more
    assert any("Nothing more is sent from this tab" in t.value for t in signed_in.toast)


def test_a_provider_that_gives_no_list_is_said_and_asked_again_later(
    app: AppTest, listing: SimpleNamespace
) -> None:
    """A provider that does not answer, or refuses the key: the declared models are offered and the page says that
    one of them may no longer be served. The silence is kept a minute, not an hour as a list is: the provider is
    not asked at each run of the page, and is asked again later."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    models = _gemini_models()
    app.selectbox(key="rag_provider_select").select("gemini").run()
    app.text_input(key="rag_gemini_api_key").input("AIza-TYPED-KEY-TWO").run()
    assert list(app.selectbox(key="rag_gemini_model_select").options) == models
    assert _said(
        app,
        ":orange[:material/warning:] Google Gemini gave no list for the key typed here: it may have refused the "
        "key, or not answered. Until it does, this is CohortStudio's own list, and a model in it may be refused. It "
        "is asked again at your next action after a minute.",
    )
    app.selectbox(key="rag_gemini_model_select").select(models[2]).run()
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-TWO")]  # one question for the three runs
    listing.models["gemini"] = [models[2], models[4]]
    listing.a_minute_later()
    app.run()
    assert listing.asked == [("gemini", "AIza-TYPED-KEY-TWO")] * 2
    chat = app.selectbox(key="rag_gemini_model_select")
    assert list(chat.options) == [models[2], models[4]] and chat.value == models[2]
    assert not _said(app, "gave no list") and not _said(app, "is not in this list")


def _prefs(tmp_path: Path, text: str, username: str = "persist_user") -> None:
    folder = tmp_path / "users" / username
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "preferences.json").write_text(text, encoding="utf-8")


def test_no_key_is_saved_and_an_address_only_as_chosen_from_the_list(
    app: AppTest, tmp_path: Path
) -> None:
    """A key stays in the session; an address is kept for the next session only as chosen among those the server
    offers (manage.server_addresses), never as typed: no box takes one."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from core.workspace import UserScope
    from manage.server_addresses import QDRANT_ADDRESSES

    QDRANT_ADDRESSES.add("http://canary-host:6333", by=UserScope.for_user("an_admin", "admin"))
    assert not [
        box for box in app.text_input if box.key in ("rag_ollama_base_url", "rag_qdrant_url")
    ]
    assert app.selectbox(key="rag_ollama_base_url").options == ["http://localhost:11434"]
    app.segmented_control(key="rag_vector_engine").set_value("qdrant").run()
    assert not [box for box in app.text_input if box.key == "rag_qdrant_url"]
    app.selectbox(key="rag_qdrant_url").select("http://canary-host:6333").run()
    app.text_input(key="rag_qdrant_api_key::http://canary-host:6333").input(
        "QDRANT-CANARY-KEY"
    ).run()
    saved = _saved(tmp_path)
    assert (
        '"vector_store": "qdrant"' in saved
        and '"qdrant_server": "http://canary-host:6333"' in saved
    )
    assert "QDRANT-CANARY-KEY" not in saved


def test_a_saved_choice_this_server_cannot_use_is_named(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each kept choice the server no longer offers is not used, and Settings says which (the models, the provider,
    Claude's embedding provider, the vector database and the graph engine)."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import graph.manager as gm

    monkeypatch.setenv("CMP_OFFLINE", "1")  # yFiles needs internet access
    monkeypatch.setattr(gm, "_GLOBAL_MANAGER", None)
    _prefs(
        tmp_path, '{"ai_provider": "cohere", "vector_store": "retired", "graph_renderer": "yfiles"}'
    )
    later = _new_session()
    captions = " ".join(c.value for c in later.caption)
    assert "`cohere` is not offered here" in captions
    assert "`retired` is not offered here" in captions
    assert later.selectbox(key="rag_provider_select").value == "ollama"
    from ui.graph_view import RENDERER_OVERRIDE_KEY

    assert later.session_state[RENDERER_OVERRIDE_KEY] is None  # the automatic engine
    assert "`yfiles` is not available here" in captions
    monkeypatch.setattr(gm, "_GLOBAL_MANAGER", None)


def test_the_saved_vector_database_and_claude_embedding_provider_come_back(
    signed_in: AppTest, tmp_path: Path
) -> None:
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    pytest.importorskip("qdrant_client", reason="the Qdrant engine is in the optional 'ai' extra")
    _prefs(
        tmp_path,
        '{"ai_provider": "anthropic", "ai_claude_embedding_provider": "gemini", "vector_store": "qdrant"}',
    )
    later = _new_session()
    assert later.selectbox(key="rag_provider_select").value == "anthropic"
    assert later.selectbox(key="rag_claude_embed_provider").value == "gemini"
    assert later.segmented_control(key="rag_vector_engine").value == "qdrant"


@pytest.mark.parametrize("source", ["setting", "saved"])
@pytest.mark.parametrize(
    ("provider", "key_variable"),
    [
        ("mistral", "MISTRAL_API_KEY"),
        # these two list their models: for a key typed, and for the server's once confirmed; never when preselected
        ("gemini", "GOOGLE_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ],
)
def test_a_preselected_cloud_provider_starts_nothing(
    provider: str,
    key_variable: str,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing: SimpleNamespace,
) -> None:
    """CMP_AI_PROVIDER, or the user's saved choice, preselects a cloud provider; it is not confirmed by it, and nothing
    is asked of it, with the server's key planted: no model list, no connector. The visit saves nothing."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.rag.factory import ConnectorFactory

    asked: list[str] = []
    monkeypatch.setattr(
        ConnectorFactory,
        "get_llm_connector",
        classmethod(lambda cls, cfg, **how: asked.append("chat")),
    )
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    if source == "setting":
        monkeypatch.setenv("CMP_AI_PROVIDER", provider)
    else:
        _prefs(tmp_path, f'{{"ai_provider": "{provider}"}}', "server_choice_user")
    before = _saved(tmp_path, "server_choice_user")
    monkeypatch.setenv(key_variable, "PLANTED-SERVER-KEY-0123456789")
    at = _new_session("server_choice_user")
    assert at.selectbox(key="rag_provider_select").value == provider
    assert _saved(tmp_path, "server_choice_user") == before  # preselecting is not choosing
    consent = next(c for c in at.checkbox if (c.key or "").startswith("rag_consent::"))
    assert provider in consent.key and consent.value is False
    assert at.session_state["rag_manager"].confirmed == set() and asked == []
    # nor which models the server's key may use: that is asked once the session has confirmed
    assert listing.asked == []
    # a user's own choice wins over the server's
    at.selectbox(key="rag_provider_select").select("ollama").run()
    later = _new_session("server_choice_user")
    assert later.selectbox(key="rag_provider_select").value == "ollama"


def test_a_qdrant_server_outside_the_network_gets_its_own_confirmation(
    app: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The data-sharing card is drawn above the vector database's: it names the server chosen there, at once. Showing
    the page asks the server nothing (the connection test alone does, when clicked)."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    pytest.importorskip("qdrant_client", reason="the Qdrant engine is in the optional 'ai' extra")
    from manage.vectorstores import qdrant_index

    monkeypatch.setattr(
        qdrant_index, "_client", lambda **kwargs: pytest.fail("Settings asked the Qdrant server")
    )
    from core.workspace import UserScope
    from manage.server_addresses import QDRANT_ADDRESSES

    for address in (
        "https://abc.cloud.qdrant.io:6333",
        "http://qdrant:6333",
        "http://qdrant.lan:6333",
    ):
        QDRANT_ADDRESSES.add(address, by=UserScope.for_user("an_admin", "admin"))
    app.segmented_control(key="rag_vector_engine").set_value("qdrant").run()
    app.selectbox(key="rag_qdrant_url").select("https://abc.cloud.qdrant.io:6333").run()
    box = next(c for c in app.checkbox if (c.key or "").startswith("rag_consent::"))
    assert box.key == "rag_consent::qdrant@abc.cloud.qdrant.io" and box.value is False
    assert "Qdrant at abc.cloud.qdrant.io" in box.label
    assert any("your vector database" in w.value for w in app.warning)
    app.selectbox(key="rag_qdrant_url").select("http://qdrant:6333").run()  # on the private network
    assert not any((c.key or "").startswith("rag_consent::") for c in app.checkbox)
    assert any(
        "kept on the Qdrant server at qdrant, on your network" in c.value for c in app.caption
    )
    assert not any(
        "every prompt, document" in c.value for c in app.caption
    )  # the documents are not all here
    assert any("uses http" in c.value for c in app.caption)
    # added without a scheme: offered as the client reads it, over http
    app.selectbox(key="rag_qdrant_url").select("http://qdrant.lan:6333").run()
    assert any("uses http" in c.value for c in app.caption)
    assert not app.exception, [str(e.value)[:300] for e in app.exception]


def test_settings_moves_an_earlier_server_index_and_names_what_it_left_on_a_server(
    app: AppTest, tmp_path: Path
) -> None:
    """Whatever the engine shown, Settings moves an earlier version's server index to its server's folder (no request
    is made), and names a collection an earlier version left on a server it did not record: one that its pointer
    named beside the manifest of another, too. The beginning of such names, for this account, is given with them."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    from manage.vectorstores.base import IndexManifest
    from manage.vectorstores.qdrant_index import POINTER_NAME, server_folder

    def said(*words: str) -> list[str]:
        return [c.value for c in app.caption if all(word in c.value for word in words)]

    assert not said(
        "cmp_persist_user_chunks_"
    )  # no server is chosen or known: nothing to say of one
    directory = tmp_path / "users" / "persist_user" / "vectors" / "qdrant"
    url, legacy = "https://a.example.org:6333", "cmp_persist_user_chunks_ab12cd34"
    IndexManifest(
        engine="qdrant", embedding="ollama:old", dim=8, chunks=2, location=f"{url} ({legacy})"
    ).save(directory)
    (directory / POINTER_NAME).write_text("cmp_persist_user_chunks_ff00ff00", encoding="utf-8")
    for _ in range(2):  # named at each visit, not only when the files are moved
        app.run()
        assert (server_folder(directory, url) / "manifest.json").exists()
        assert (
            not (directory / "manifest.json").exists() and not (directory / POINTER_NAME).exists()
        )
        assert len(said(url, legacy)) == 1  # the index, on a server the list does not offer
        assert said("your workspace does not name", "Building your index on that server") == said(
            "`cmp_persist_user_chunks_ff00ff00`"
        )
        assert len(said("`cmp_persist_user_chunks_ff00ff00`")) == 1
        assert len(said("version 2.4.1 or earlier", "begin with `cmp_persist_user_chunks_`")) == 1
    assert not app.exception, [str(e.value)[:300] for e in app.exception]


def test_a_model_the_ollama_server_no_longer_lists_is_named(
    signed_in: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama's list is its server's: a model selected there that the server no longer lists (removed, or the
    server not answering for a while) is named as a cloud provider's is, and selected again when the server lists
    it. Before, the first model took its place without a word."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    pulled = ["first-example", "second-example"]
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: list(pulled))
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    _visit(signed_in, "settings")
    signed_in.selectbox(key="rag_provider_select").select("ollama").run()
    signed_in.selectbox(key="rag_ollama_model_select").select("second-example").run()
    pulled.remove("second-example")
    signed_in.run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    assert signed_in.selectbox(key="rag_ollama_model_select").value == "first-example"
    left = (
        "The chat model selected before, `second-example`, is not in this list: `first-example` is selected in its "
        f"place{STARTS}"
    )
    assert _said(signed_in, left) and len(signed_in.toast) == 1
    pulled.append("second-example")
    signed_in.run()
    assert signed_in.selectbox(key="rag_ollama_model_select").value == "second-example"
    assert not _said(signed_in, "is not in this list")
    assert [t.value for t in signed_in.toast] == [
        "Chat model: `second-example` is in the list again and is selected again."
    ]
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_an_ollama_model_run_elsewhere_is_not_selected_again_by_itself(
    signed_in: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that runs on ollama.com, chosen and confirmed, leaves the server's list for a while: a model of this
    machine takes its place, and the page says so. When the list holds it again, it was selected again without a
    word, its box still ticked: the next start sent the prompts to ollama.com. It is now named as back in the list,
    and the user chooses it; the button names the host that runs the model it would start."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    here, away = "here-example:3b", "away-example:120b-cloud"
    pulled = [here, away]
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: list(pulled))
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    _visit(signed_in, "settings")
    signed_in.selectbox(key="rag_provider_select").select("ollama").run()
    signed_in.selectbox(key="rag_ollama_model_select").select(away).run()
    signed_in.checkbox(key="rag_consent::ollama@ollama.com").check().run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    starts = "Initialise / reindex starts the chat model"
    assert _said(signed_in, f"{starts} `{away}` (Ollama, runs on ollama.com).")
    pulled.remove(away)
    signed_in.run()
    assert signed_in.selectbox(key="rag_ollama_model_select").value == here
    assert [t.value for t in signed_in.toast] == [
        f"Chat model now `{here}`: `{away}` is not in the list now offered."
    ]
    pulled.append(away)
    signed_in.run()
    assert signed_in.selectbox(key="rag_ollama_model_select").value == here and not signed_in.toast
    again = (
        f"The chat model selected before, `{away}` (ollama.com), is in the list again: `{here}` stays selected"
        f"{STARTS} Choose `{away}` in the list to use it."
    )
    assert _said(signed_in, again) and _said(signed_in, f"{starts} `{here}` (Ollama).")
    signed_in.run()
    assert _said(signed_in, again)  # until a model is chosen
    signed_in.selectbox(key="rag_ollama_model_select").select(away).run()
    assert not _said(signed_in, "is in the list again")
    assert _said(signed_in, f"{starts} `{away}` (Ollama, runs on ollama.com).")
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_a_saved_ollama_model_run_elsewhere_waits_for_the_users_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved model runs on ollama.com, and the server does not list it when the session starts: once the
    server lists it, the page names it and leaves the model of this machine selected."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    here, away = "here-example:3b", "away-example:120b-cloud"
    pulled = [here]
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: list(pulled))
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    monkeypatch.setitem(os.environ, "CMP_IAM_PROVIDER", "local")
    _prefs(
        tmp_path,
        f'{{"ai_provider": "ollama", "ai_chat_model": {{"ollama": "{away}"}}}}',
        "ollama_user",
    )
    at = _new_session("ollama_user")
    assert at.selectbox(key="rag_ollama_model_select").value == here
    assert _said(
        at,
        f"Your saved chat model `{away}` is not in this list: `{here}` is selected in its place{STARTS}",
    )
    pulled.append(away)
    at.run()
    assert at.selectbox(key="rag_ollama_model_select").value == here and not at.toast
    assert _said(
        at,
        f"Your saved chat model `{away}` (ollama.com) is in the list now offered: `{here}` stays selected{STARTS} "
        f"Choose `{away}` in the list to use it.",
    )
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_a_silent_ollama_server_is_never_drawn_as_local(
    signed_in: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Settings read a silence as "runs here" and drew "Local: no data leaves this server" beside the model, for a
    minute, where the engine's start then refused: it says that where the model runs is not known."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    # the addresses a user may choose: the deployment's list (manage.server_addresses)
    monkeypatch.setenv(
        "CMP_OLLAMA_ADDRESSES",
        "http://localhost:11434, http://127.0.0.2:11434, http://127.0.0.2:11998",
    )

    def silent(base_url, model):
        raise server.NoAnswer(model)

    monkeypatch.setattr(server, "runs_at", silent)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    _visit(signed_in, "settings")
    signed_in.selectbox(key="rag_provider_select").select("ollama").run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    shown = [m.value for m in signed_in.markdown]
    assert any("Where this model runs is not known" in v for v in shown), shown[-6:]
    assert not any("Local: no data leaves this server" in v for v in shown)
    model = signed_in.selectbox(key="rag_ollama_model_select").value
    assert any(  # the model named (it said "this model" above the field that names it)
        f"The Ollama server did not say where it runs `{model}`." in c.value
        for c in signed_in.caption
    )
    # nor does the Data sharing card say that the data stay here
    assert not any("The local provider keeps" in c.value for c in signed_in.caption)
    assert any(
        f"Where the Ollama server runs `{model}` is not known. Nothing is sent until it says where; if it runs it "
        "elsewhere (ollama.com), you are asked to confirm here first." in c.value
        for c in signed_in.caption
    )
    # at an address on the network, what the address says is known all the same: the badge, http, the recipient
    signed_in.selectbox(key="rag_ollama_base_url").select("http://127.0.0.2:11434").run()
    assert not signed_in.exception, [str(e.value)[:300] for e in signed_in.exception]
    shown = [m.value for m in signed_in.markdown]
    assert any("Your network" in v for v in shown), shown[-6:]
    assert any("Data goes to `127.0.0.2`." in c.value for c in signed_in.caption)
    captions = [c.value for c in signed_in.caption]
    assert any("This address uses http" in c for c in captions)
    assert any(
        "Ollama at 127.0.0.2, on your network, then receives the prompts" in c for c in captions
    )

    def unreachable(base_url, model):
        raise server.NoAnswer(model, server.UNREACHABLE)

    # nothing listening at the address: said so, never "did not say"
    monkeypatch.setattr(server, "runs_at", unreachable)
    sidebar._runs_at.clear()
    signed_in.selectbox(key="rag_ollama_base_url").select("http://127.0.0.2:11998").run()
    assert any(
        "The Ollama server did not answer at `127.0.0.2:11998`" in c.value
        for c in signed_in.caption
    ), [c.value for c in signed_in.caption][-6:]
    sidebar._runs_at.clear()


def _index_built(
    tmp_path: Path,
    embedding: str,
    *names: str,
    complete: bool = True,
    folder: Path | None = None,
    location: str = "",
) -> None:
    """The manifest of an index in the user's workspace, built from these documents of the library as they are
    now, or left unfinished by a start that named none: the LanceDB index's, or that of the Qdrant index kept in
    ``folder`` (for a server's, ``location`` names the server and its collection)."""
    from manage.vectorstores import DocumentStamp, IndexManifest

    user = tmp_path / "users" / "persist_user"
    stamps = [stamp for name in names if (stamp := DocumentStamp.of(user / "documents" / name))]
    assert len(stamps) == len(names)
    IndexManifest(
        engine="qdrant" if folder else "lancedb",
        embedding=embedding,
        dim=8,
        chunks=4 if complete else 0,
        documents=tuple(sorted(names)),
        location=location,
        built_at="2026-12-09T10:32:00",
        stamps=tuple(sorted(stamps)),
        complete=complete,
    ).save(folder or user / "vectors" / "lancedb")


def test_the_button_says_when_a_start_reuses_the_index(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With "Reuse the existing index" on and an index built from the selected documents, a click embeds nothing,
    and the line at the button said "indexes the 2 documents". It says "reuses" where the workspace says that the
    index was built, to its end, from these documents as they are now with the embedding model selected, and
    "indexes" in every other case: it never says that less is sent than is."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server

    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: ["llama-example:3b"])
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    at = signed_in
    _visit(at, "settings")
    at.selectbox(key="rag_provider_select").select("ollama").run()
    at.segmented_control(key="rag_vector_engine").set_value("lancedb").run()
    embedding = f"ollama:{at.selectbox(key='rag_ollama_embed_select').value}"
    indexes = "indexes the 2 documents selected under Document library."
    reuses = (
        "reuses the index of the 2 documents selected under Document library (built again if it is gone or has "
        "changed by then)."
    )
    assert _said(at, indexes) and not _said(at, "reuses the index")
    assert _said(at, "No index for this engine yet")

    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf")
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert _said(at, reuses) and not _said(at, indexes)
    assert _said(at, "Index: 4 chunks from 2 document(s), embedded with " + embedding)
    assert _said(at, "library: ~4 chunks (current index).")
    assert "as they are now" in at.toggle(key="rag_use_existing_db").help

    # the toggle off: the index is rebuilt whatever it holds
    at.toggle(key="rag_use_existing_db").set_value(False).run()
    assert _said(at, indexes) and not _said(at, "reuses the index")
    at.toggle(key="rag_use_existing_db").set_value(True).run()
    assert _said(at, reuses)

    at.multiselect(key=TO_INDEX).set_value(["bmi.pdf"]).run()  # another selection than the index's
    assert _said(at, "indexes the document selected under Document library.")
    assert not _said(at, "reuses the index")
    _index_built(tmp_path, embedding, "bmi.pdf")
    at.run()
    assert _said(
        at,
        "reuses the index of the document selected under Document library (built again if it is gone or has "
        "changed by then).",
    )
    at.multiselect(key=TO_INDEX).set_value(["bmi.pdf", "kidney.pdf"]).run()
    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf")
    at.run()
    assert _said(at, reuses)

    # a document replaced under its name since the index was built
    (tmp_path / "users" / "persist_user" / "documents" / "kidney.pdf").write_bytes(
        b"%PDF-1.4 another\n"
    )
    at.run()
    assert _said(at, indexes) and not _said(at, "reuses the index")

    _index_built(tmp_path, "ollama:another-embedding-model", "bmi.pdf", "kidney.pdf")
    at.run()  # built with another embedding model: a start would not reuse it
    assert _said(at, indexes) and not _said(at, "reuses the index")

    # a start that stopped half-way: the card says so, and nothing is reused
    _index_built(tmp_path, embedding, complete=False)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert _said(at, indexes) and not _said(at, "reuses the index")
    day = chr(0xA0).join(("9", "Dec", "2026"))
    assert _said(
        at,
        f"Index: unfinished. A start of {day} failed or was cut short before the index was complete. It is not "
        "reused: Initialise / reindex builds it again from the documents selected.",
    )
    assert not _said(at, "chunks from") and not _said(at, "No index for this engine yet")
    assert not _said(at, "stay on the Qdrant server")  # said of a server's index alone
    # an unfinished index says nothing of the library's size: the machine's line estimates it again
    assert _said(at, "(rough estimate from the PDF sizes).") and not _said(at, "(current index)")
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


BEING_BUILT = "Index: being built by a start in another tab or session. A start here is refused until that one ends."
REFUSED_MEANWHILE = (
    "A start in another tab or session is building this index: Initialise / reindex here is refused until "
    "it ends."
)


def test_the_card_names_an_index_another_start_is_building(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two starts of one index at once are kept apart: while a start in another tab or session holds the index,
    a start here is refused. The card said "unfinished ... failed or was cut short" of an index under way, and
    invited that start; it says the index is being built, the line at the button no longer says "reuses", and a
    line right above the button says that a click is refused until the other start ends."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server
    from manage.vectorstores import build_lock

    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: ["llama-example:3b"])
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    at = signed_in
    _visit(at, "settings")
    at.selectbox(key="rag_provider_select").select("ollama").run()
    at.segmented_control(key="rag_vector_engine").set_value("lancedb").run()
    embedding = f"ollama:{at.selectbox(key='rag_ollama_embed_select').value}"
    reuses = "reuses the index of the 2 documents selected under Document library"
    indexes = "indexes the 2 documents selected under Document library."
    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf")
    at.run()
    assert _said(at, reuses) and not _said(at, "being built") and not _said(at, REFUSED_MEANWHILE)

    place = tmp_path / "users" / "persist_user" / "vectors" / "lancedb"
    with build_lock(place):  # a start in another tab, before its first passages are stored
        at.run()
        assert not at.exception, [str(e.value)[:300] for e in at.exception]
        assert _said(at, BEING_BUILT) and _said(at, REFUSED_MEANWHILE)
        assert _said(at, indexes) and not _said(at, reuses) and not _said(at, "chunks from")
        # once it has emptied the index: under way, not left unfinished by a start that failed
        _index_built(tmp_path, embedding, complete=False)
        at.run()
        assert _said(at, BEING_BUILT) and not _said(at, "Index: unfinished")
        assert not at.button(
            key="rag_init_button"
        ).disabled  # nothing draws the page again when it ends

    # that start has ended: the card describes the index it built
    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf")
    at.run()
    assert _said(at, reuses) and not _said(at, "being built") and not _said(at, REFUSED_MEANWHILE)
    assert _said(at, "Index: 4 chunks from 2 document(s)")
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()


def test_the_button_goes_by_the_index_of_the_place_in_use(
    signed_in: AppTest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Qdrant server's index is kept apart from the embedded one, in a folder of its own in the workspace. With a
    server in use, the line at the button goes by that folder: an index of the selected documents in the embedded
    Qdrant is not one a start with the server reuses. The line then says "indexes": such a start embeds every
    passage again and sends it to the server."""
    pytest.importorskip("langchain_core", reason="the AI engine is in the optional 'ai' extra")
    pytest.importorskip("qdrant_client", reason="the Qdrant engine is in the optional 'ai' extra")
    import app_pages.rag_sidebar as sidebar
    import manage.rag.providers.ollama_server as server
    from core.workspace import UserScope
    from manage.server_addresses import QDRANT_ADDRESSES
    from manage.vectorstores import qdrant_index

    address = "https://qdrant.example.org:6333"
    monkeypatch.setattr(
        qdrant_index, "_client", lambda **kwargs: pytest.fail("Settings asked a Qdrant server")
    )
    monkeypatch.setattr(sidebar, "_discover_ollama_models", lambda base_url: ["llama-example:3b"])
    monkeypatch.setattr(server, "runs_at", lambda base_url, model: None)
    monkeypatch.setattr(server, "remote_models", lambda base_url: {})
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
    QDRANT_ADDRESSES.add(address, by=UserScope.for_user("an_admin", "admin"))
    _library(tmp_path, "persist_user", "bmi.pdf", "kidney.pdf")
    at = signed_in
    _visit(at, "settings")
    at.selectbox(key="rag_provider_select").select("ollama").run()
    at.segmented_control(key="rag_vector_engine").set_value("qdrant").run()
    at.selectbox(key="rag_qdrant_url").select("").run()  # the embedded Qdrant
    embedding = f"ollama:{at.selectbox(key='rag_ollama_embed_select').value}"
    indexes = "indexes the 2 documents selected under Document library."
    reuses = (
        "reuses the index of the 2 documents selected under Document library (built again if it is gone or has "
        "changed by then)."
    )
    embedded = tmp_path / "users" / "persist_user" / "vectors" / "qdrant"
    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf", folder=embedded)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert _said(at, reuses) and not _said(at, indexes)

    # the server in use: the embedded index is not its index
    at.selectbox(key="rag_qdrant_url").select(address).run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert _said(at, indexes) and not _said(at, "reuses the index")
    assert _said(at, "No index for this engine yet") and not _said(at, "chunks from")

    # an index of these documents built with that server
    on_server = {
        "folder": qdrant_index.server_folder(embedded, address),
        "location": f"{address} (cmp_0123abcd)",
    }
    _index_built(tmp_path, embedding, "bmi.pdf", "kidney.pdf", **on_server)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert _said(at, reuses) and not _said(at, indexes)
    assert _said(at, "Index: 4 chunks from 2 document(s), embedded with " + embedding)

    # a start of the embedded Qdrant holds its own place, not the server's; one with that server holds the server's
    from manage.vectorstores import build_lock

    with build_lock(embedded):
        at.run()
        assert _said(at, reuses) and not _said(at, "being built")
    with build_lock(on_server["folder"]):
        at.run()
        assert _said(at, BEING_BUILT) and not _said(at, "reuses the index")

    # that index unfinished, the embedded one whole: nothing is reused with the server
    _index_built(tmp_path, embedding, complete=False, **on_server)
    at.run()
    assert _said(at, indexes) and not _said(at, "reuses the index")
    assert _said(at, "Until then, the passages it holds stay on the Qdrant server.")
    at.selectbox(key="rag_qdrant_url").select(
        ""
    ).run()  # back to the embedded Qdrant, and to its index
    assert _said(at, reuses) and not _said(at, indexes)
    sidebar._runs_at.clear()
    sidebar._remote_models.clear()
