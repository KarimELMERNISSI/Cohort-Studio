"""
The data-sharing confirmation of the AI engine (M5, with the data-protection review).

- Withdrawing it stops the engine: it was checked only when the engine started, so an engine kept
  answering, and sending data to its cloud provider, after the box was unticked.
- Every recipient outside this machine and the private network needs it, as the exact set of one
  box: the embedding provider too (Claude answering, OpenAI embedding), and an Ollama elsewhere.
- A refused, failed or interrupted start leaves no connection behind and never relabels the engine.
- A provider asked for its list of models is sent the key given for it, at its own address: never the key
  or the Ollama address of an earlier engine.
- No prompt carries a statistic that the notice says is never sent (the extremes of a column).
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")

import manage.rag_manager as rm


def _fake_connectors(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Chat and embedding connectors that run offline."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import utils.data_paths as dp
    from tests.test_rag_vector_integration import StockedLoader
    from tests.test_vectorstores import WordHashEmbeddings

    def create(cls, **kwargs):
        return FakeListChatModel(responses=["{}"] * 20), WordHashEmbeddings()

    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("CMP_VECTOR_STORE", raising=False)
    monkeypatch.setattr(rm, "PDFDocumentLoader", StockedLoader)  # the library's two documents, in its folder
    monkeypatch.setattr(rm.ConnectorFactory, "create_connectors", classmethod(create))
    monkeypatch.setattr(
        rm.RAGManager,
        "_analyze_global_context",
        lambda self, texts, dataset_columns=None: {"roles": {}},
    )


def _start(manager: rm.RAGManager, provider: str, embedding: str | None = None) -> tuple[bool, str]:
    return manager.initialize_system(
        provider=provider,
        model_name="model",
        embedding_model="embedding",
        vector_engine="lancedb",
        embedding_provider=embedding,
        embedding_api_key="sk-embed" if embedding else None,
    )


def _engine(monkeypatch, tmp_path, provider: str, embedding: str | None = None) -> rm.RAGManager:
    _fake_connectors(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    manager = rm.RAGManager(documents_dir=str(docs), provider=provider, api_key="sk-test")
    manager.confirm(*rm.RAGManager.recipients_of(provider, None, embedding or provider))
    ok, message = _start(manager, provider, embedding)
    assert ok, message
    return manager


def test_an_engine_that_sends_data_writes_a_line_in_the_record_as_it_starts(
    monkeypatch, tmp_path, caplog
) -> None:
    """A confirmation is a permission: the record also says when an engine started under it, so that data could be
    sent from then on (the account and the recipients, never what is sent). A start refused writes no such line."""
    import logging

    from utils.logging_config import AUDIT_LOGGER

    def lines() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.name == AUDIT_LOGGER]

    with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER):
        refused = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini", api_key="sk-test")
        ok, _ = refused.initialize_system(provider="gemini", model_name="model", account="dr.martin")
        assert not ok and lines() == []
        _engine(monkeypatch, tmp_path, "gemini")
    assert lines() == [
        "AI data sharing confirmed by the account unknown account for: gemini",
        "AI engine starting for the account unknown account; data may be sent to: gemini",
    ]


def test_withdrawing_the_confirmation_stops_a_cloud_engine(monkeypatch, tmp_path) -> None:
    manager = _engine(monkeypatch, tmp_path, "gemini")
    llm = manager.llm
    assert manager.initialized and manager.recipients() == {"gemini"} and manager.cloud_consent

    assert manager.withdraw_consent() is True
    assert not manager.initialized and not manager.holds_connections()
    assert manager.confirmed == set() and manager.llm is None and manager.vector_store is None
    assert "confirmation was withdrawn" in (manager.stop_reason or "")
    answers_before = llm.i
    assert manager.suggest_column_renaming(["age", "sex"]) == (None, "RAG system not initialized.")
    assert manager.suggest_proxy_variable("bmi", ["weight"]) == {"proxy_found": False}
    assert manager.suggest_alternative_formula("egfr", "creat", ["age"]) == {"alternative_found": False}
    assert llm.i == answers_before  # nothing more was sent to the provider

    manager.confirm("gemini")  # confirmed again, and started again
    ok, message = _start(manager, "gemini")
    assert ok, message
    assert manager.initialized and manager.stop_reason is None


def test_a_start_ends_the_reason_of_an_earlier_stop_where_its_rebuild_begins(
    monkeypatch, tmp_path
) -> None:
    """Settings shows why an engine was stopped until one runs again, with what to do ("tick the box again"). A
    start made after the stop that failed once its rebuild had begun left that reason above its own: the engine
    is then off for the reason that start gives. A start refused before the rebuild changes nothing, the reason
    of the stop included."""
    manager = _engine(monkeypatch, tmp_path, "gemini")
    assert manager.withdraw_consent() is True
    stopped = manager.stop_reason
    assert "confirmation was withdrawn" in (stopped or "")

    ok, message = _start(manager, "gemini")  # not confirmed again: refused before anything is rebuilt
    assert not ok and "confirmation" in message
    assert manager.stop_reason == stopped

    manager.confirm("gemini")

    def no_answer(self, texts, dataset_columns=None):
        raise rm.ProviderError("quota exceeded")

    monkeypatch.setattr(rm.RAGManager, "_analyze_global_context", no_answer)
    ok, message = _start(manager, "gemini")
    assert not ok and "did not answer" in message
    assert not manager.initialized and manager.stop_reason is None


def test_a_local_engine_keeps_running(monkeypatch, tmp_path) -> None:
    manager = _engine(monkeypatch, tmp_path, "ollama")
    assert not manager.uses_cloud() and manager.recipients() == set()
    assert manager.withdraw_consent("gemini") is False
    assert manager.initialized and manager.llm is not None and manager.stop_reason is None


def test_the_embedding_provider_needs_the_confirmation_too(monkeypatch, tmp_path) -> None:
    # Claude answers, OpenAI embeds the documents and every search text: one box covered only Claude
    _fake_connectors(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="anthropic", api_key="sk-test")
    manager.confirm("anthropic")
    ok, message = _start(manager, "anthropic", "openai")
    assert not ok and "explicit confirmation" in message and "Anthropic Claude and OpenAI" in message
    manager.confirm("anthropic", "openai")
    ok, message = _start(manager, "anthropic", "openai")
    assert ok, message
    assert manager.recipients() == {"anthropic", "openai"}

    assert manager.withdraw_consent("openai") is True  # the embedding provider's withdrawal stops it
    assert not manager.holds_connections()
    assert manager.confirmed == {frozenset({"anthropic"})}  # every confirmation naming OpenAI went


def test_a_confirmation_covers_its_recipients_together_not_each_alone(monkeypatch, tmp_path) -> None:
    # OpenAI confirmed as Claude's embedding provider made the OpenAI chat box show ticked, and that
    # engine start: answering, it also receives the column summaries, descriptions and criteria
    _fake_connectors(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="openai", api_key="sk-test")
    manager.confirm("anthropic", "openai")
    ok, message = _start(manager, "openai")
    assert not ok and "may leave this server (OpenAI)" in message
    assert not manager.is_confirmed(frozenset({"openai"}))


def test_an_ollama_outside_the_private_network_needs_the_confirmation(monkeypatch, tmp_path) -> None:
    _fake_connectors(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    outside = "https://ollama.example.com"
    monkeypatch.setenv("CMP_OLLAMA_ADDRESSES", outside)  # offered by the server: still confirmed by each session
    ok, message = manager.initialize_system(
        provider="ollama", base_url=outside, model_name="m", vector_engine="lancedb"
    )
    assert not ok and "Ollama at ollama.example.com" in message
    manager.confirm("ollama@ollama.example.com")
    ok, message = manager.initialize_system(
        provider="ollama", base_url=outside, model_name="m", vector_engine="lancedb"
    )
    assert ok, message
    assert manager.recipients() == {"ollama@ollama.example.com"} and manager.uses_cloud()
    for private in ("http://192.168.1.20:11434", "http://gpu-box.lan:11434", "http://ollama:11434"):
        assert rm.RAGManager.recipients_of("ollama", private) == frozenset(), private


def test_an_ollama_cloud_model_needs_the_confirmation(monkeypatch, tmp_path) -> None:
    """A model tagged cloud, pulled into the local Ollama, runs on ollama.com: the loopback address let every prompt
    and document go there unconfirmed."""
    _fake_connectors(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    local, model = "http://localhost:11434", "gpt-oss:120b-cloud"
    ok, message = manager.initialize_system(
        provider="ollama", base_url=local, model_name=model, vector_engine="lancedb"
    )
    assert not ok and "Ollama at ollama.com" in message
    manager.confirm("ollama@ollama.com")
    ok, message = manager.initialize_system(
        provider="ollama", base_url=local, model_name=model, vector_engine="lancedb"
    )
    assert ok, message
    assert manager.recipients() == {"ollama@ollama.com"} and manager.uses_cloud()
    assert manager.withdraw_consent("ollama@ollama.com") is True and not manager.initialized
    assert rm.RAGManager.recipients_of("ollama", local, model_name="llama3.2") == frozenset()
    assert rm.RAGManager.recipients_of("ollama", local, model_name="glm-4.6:cloud") == {"ollama@ollama.com"}


def test_a_model_the_ollama_server_runs_elsewhere_needs_the_confirmation(monkeypatch, tmp_path) -> None:
    """A copy of a cloud model (ollama cp gpt-oss:120b-cloud gpt-oss:120b) reads local by its name: the engine asks
    the server, which answers that ollama.com runs it."""
    import manage.rag.providers.ollama_server as server

    _fake_connectors(monkeypatch, tmp_path)
    monkeypatch.setattr(
        server, "runs_at", lambda base_url, model: "https://ollama.com:443" if model == "gpt-oss:120b" else None
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    start = {"provider": "ollama", "base_url": "http://localhost:11434", "model_name": "gpt-oss:120b"}
    ok, message = manager.initialize_system(**start, vector_engine="lancedb")
    assert not ok and "Ollama at ollama.com" in message
    manager.confirm("ollama@ollama.com")
    ok, message = manager.initialize_system(**start, vector_engine="lancedb")
    assert ok, message
    assert manager.recipients() == {"ollama@ollama.com"} and manager.model_remote_host == "https://ollama.com:443"


def test_a_silent_ollama_server_never_reads_as_running_the_model_here(monkeypatch, tmp_path) -> None:
    """A server that does not say where it runs the model (late, unreachable) refuses the start: a copy of a cloud
    model would otherwise read as a model of this machine, and Data > Clean would send it every value."""
    import manage.rag.providers.ollama_server as server

    _fake_connectors(monkeypatch, tmp_path)

    def silent(base_url, model):
        raise server.NoAnswer(model)

    monkeypatch.setattr(server, "runs_at", silent)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    ok, message = manager.initialize_system(
        provider="ollama", base_url="http://localhost:11434", model_name="gpt-oss:120b", vector_engine="lancedb"
    )
    assert not ok and "did not say where it runs gpt-oss:120b" in message
    assert not manager.recipients()


def test_a_cloud_model_behind_an_ollama_outside_the_network_names_both() -> None:
    """The server at the address receives the prompts too: it was shown as the embedding provider only."""
    from app_pages.rag_sidebar import _recipients

    outside = "https://ollama.example.com"
    cfg = {"provider": "ollama", "base_url": outside, "model": "glm-4.6:cloud", "embedding": "nomic-embed-text"}
    assert _recipients(cfg) == ["ollama@ollama.com", "ollama@ollama.example.com"]
    both = {"ollama@ollama.com", "ollama@ollama.example.com"}
    assert rm.RAGManager.recipients_of("ollama", outside, model_name="glm-4.6:cloud") == both

def test_settings_names_an_ollama_cloud_model_as_a_recipient() -> None:
    from app_pages.rag_sidebar import _notice, _recipients

    cfg = {
        "provider": "ollama",
        "base_url": "http://localhost:11434",
        "model": "glm-4.6:cloud",
        "embedding": "nomic-embed-text",
    }
    assert _recipients(cfg) == ["ollama@ollama.com"]  # the embeddings stay on this machine
    assert "summary of each column" in _notice(["ollama@ollama.com"], cfg)
    assert _recipients({**cfg, "model": "llama3.2"}) == []


def test_a_refused_start_leaves_the_running_engine_as_it_was(monkeypatch, tmp_path) -> None:
    # the provider fields were written before the checks: a refused switch relabelled the running
    # engine, and a later withdrawal of its real provider missed it
    manager = _engine(monkeypatch, tmp_path, "gemini")
    ok, message = _start(manager, "openai")
    assert not ok and "OpenAI" in message
    assert manager.initialized and manager.provider == "gemini"
    assert manager.recipients() == {"gemini"}
    assert manager.withdraw_consent("gemini") is True


def _state(manager: rm.RAGManager) -> dict[str, object]:
    """What an engine says it is: each plain value as it is, each set, list or dict as a copy of what it holds, any
    other object (a chat model, the index) by its identity."""
    state: dict[str, object] = {}
    for name, value in vars(manager).items():
        if isinstance(value, (str, int, float, bool, type(None), tuple, frozenset)):
            state[name] = value
        elif isinstance(value, (set, list, dict)):
            state[name] = value.copy()
        else:
            state[name] = id(value)
    return state


def test_a_start_refused_while_another_holds_the_index_leaves_the_running_engine_as_it_was(
    monkeypatch, tmp_path, caplog
) -> None:
    """A start of an index that another tab's start holds is refused at its first look at it, before it touches
    anything: the engine that runs keeps its provider, its recipients, its connections and why it stopped, and the
    record has no line of a start that never ran. All of it is set further down, under the hold: a line moved above
    it would relabel the running engine (a withdrawal of its real provider would then miss it), forget why an
    engine stopped, or record a start that never ran."""
    import logging

    from utils.logging_config import AUDIT_LOGGER

    manager = _engine(monkeypatch, tmp_path, "gemini")
    place = manager.vector_store.backend.manifest_dir
    manager.confirm("openai")  # the switch passes every check before the index
    before = _state(manager)
    with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER), rm.PlaceHold(place):  # another tab's start
        caplog.clear()  # the record so far: the confirmation and the running engine's own start
        assert _start(manager, "openai") == (False, rm.INDEX_BUSY)
    assert _state(manager) == before
    assert [r for r in caplog.records if r.name == AUDIT_LOGGER] == []
    assert manager.provider == "gemini" and manager.recipients() == {"gemini"}
    assert manager.withdraw_consent("gemini") is True  # its own provider withdrawn: the engine stops

    stopped = manager.stop_reason
    assert stopped and not manager.initialized
    before = _state(manager)
    with rm.PlaceHold(place):
        assert _start(manager, "openai") == (False, rm.INDEX_BUSY)
    assert _state(manager) == before and manager.stop_reason == stopped  # Settings still says why it stopped


def test_a_failed_or_interrupted_start_keeps_no_connection(monkeypatch, tmp_path) -> None:
    manager = _engine(monkeypatch, tmp_path, "gemini")

    def no_answer(self, texts, dataset_columns=None):
        raise rm.ProviderError("quota exceeded")

    monkeypatch.setattr(rm.RAGManager, "_analyze_global_context", no_answer)
    ok, message = _start(manager, "gemini")
    assert not ok and "did not answer" in message
    assert not manager.initialized and not manager.holds_connections()

    class Rerun(BaseException):  # Streamlit stops a run with a BaseException: `except Exception` misses it
        pass

    def interrupted(self, texts, dataset_columns=None):
        raise Rerun

    monkeypatch.setattr(rm.RAGManager, "_analyze_global_context", interrupted)
    with pytest.raises(Rerun):
        _start(manager, "gemini")
    assert not manager.holds_connections()


def _concept_chats(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Each start's chat model records what it is sent, one list per start. Asked for concepts, it names one for each
    participant code of the protocol among the passages it is given, as a model may name a protocol's own score."""
    import json
    import re

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from tests.test_vectorstores import WordHashEmbeddings

    sent: list[list[str]] = []

    def create(cls, **kwargs):
        prompts: list[str] = []
        sent.append(prompts)

        class Concepts(FakeListChatModel):
            def _call(self, messages, stop=None, run_manager=None, **kw):
                text = "\n".join(str(m.content) for m in messages)
                prompts.append(text)
                if text.startswith("Role: Expert Data Engineer."):  # the mapping (prompts/map_formulas.py)
                    return json.dumps({"suggestions": []})
                codes = sorted(set(re.findall(r"participant code (PX\d{3})", text)))
                return json.dumps([{"name": f"Composite score of {c}", "formula": "2 * creatinine + age"} for c in codes])

        return Concepts(responses=["{}"]), WordHashEmbeddings()

    monkeypatch.setattr(rm.ConnectorFactory, "create_connectors", classmethod(create))
    return sent


def test_a_start_sends_no_concept_an_earlier_run_drew_from_its_documents(monkeypatch, tmp_path) -> None:
    """The AI suggestions keep the concepts a chat model draws from the library's passages, so that the same request
    does not ask for them twice. Nothing dropped them: after a start with the protocol, a start in the same tab with
    the protocol set aside (another chat model, a cloud one perhaps) answered the same request from the concepts
    kept, and sent its chat model what the first had drawn from the protocol. Each stop and each start drops them."""
    from tests.test_rag_vector_integration import PROTOCOL, TEXTS

    manager = _engine(monkeypatch, tmp_path, "ollama")
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    (tmp_path / "docs" / "protocol.pdf").write_text("%PDF protocol.pdf", encoding="utf-8")
    chats = _concept_chats(monkeypatch)

    def started_on(files: list[str]) -> list[str]:
        ok, message = manager.initialize_system(
            provider="ollama", model_name="model", vector_engine="lancedb", selected_files=files
        )
        assert ok, message
        return chats[-1]

    def concepts_asked(prompts: list[str]) -> int:
        return sum("Context from Documents:" in prompt for prompt in prompts)

    first = started_on(["kidney.pdf", "protocol.pdf"])
    assert manager.suggest_computed_variables(["creatinine", "age"])[1] is None
    assert concepts_asked(first) == 1 and "participant code PX" in first[0]
    assert "Composite score of PX" in first[-1]  # the protocol's concepts, sent to be mapped

    second = started_on(["kidney.pdf"])  # the protocol set aside
    assert manager.suggest_computed_variables(["creatinine", "age"])[1] is None
    assert concepts_asked(second) == 1  # asked again, from this run's passages
    assert not any("PX0" in prompt for prompt in second)  # nothing of the protocol: no passage, no concept of it
    manager.suggest_computed_variables(["creatinine", "age"])
    assert concepts_asked(second) == 1  # kept while the run lasts

    manager.stop("the data-sharing confirmation was withdrawn")
    assert manager.concept_cache == {}


def test_an_unknown_provider_needs_the_confirmation(tmp_path) -> None:
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="custom")
    ok, message = manager.initialize_system(
        provider="custom", model_name="m", embedding_provider="custom"
    )
    assert not ok and "explicit confirmation" in message  # only the local providers are exempt


def test_a_providers_own_list_is_asked_with_the_key_given_else_the_servers(monkeypatch, tmp_path) -> None:
    """Settings offers a cloud provider's own list of chat models in place of the declared ones: the engine asks the
    provider's connector with the key it is given (the one typed in Settings for that provider), else the server's,
    and tells no list (None) from a list. Neither the key nor the address of the manager's own engine is used: they
    may be another provider's (a key typed for Claude went to the Ollama address of an earlier engine)."""
    seen: list = []
    answers = iter([["their-model", "their-other-model"], [], None])

    def connector(cls, cfg, *, for_models=False):
        seen.append((cfg, for_models))
        return SimpleNamespace(listed_models=lambda: next(answers))

    monkeypatch.setattr(rm.ConnectorFactory, "get_llm_connector", classmethod(connector))
    monkeypatch.setenv("GOOGLE_API_KEY", "PLANTED-SERVER-KEY-0123456789")
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="ollama", api_key="sk-ant-of-the-engine")
    manager.base_url = "http://gpu-box.lan:11434"  # left by an earlier Ollama engine
    assert manager.listed_models("gemini", "AIza-typed") == ["their-model", "their-other-model"]
    cfg, for_models = seen[0]
    assert cfg.api_key == "AIza-typed" and cfg.base_url is None  # the typed key, to Google and no other
    assert for_models  # built to be asked its list: the log does not read as an engine being set up
    assert manager.listed_models("gemini") is None  # a list that names no model is no list
    assert seen[1][0].api_key == "PLANTED-SERVER-KEY-0123456789"  # the server's, never the engine's own key
    assert seen[1][0].base_url is None
    assert manager.listed_models("gemini") is None

    def broken(cls, cfg, *, for_models=False):
        raise RuntimeError("the SDK is not installed")

    monkeypatch.setattr(rm.ConnectorFactory, "get_llm_connector", classmethod(broken))
    assert manager.listed_models("gemini") is None
    assert manager.listed_models("cohere") is None  # a name this version does not offer: no list, no exception


def test_a_connector_built_for_its_list_is_not_logged_as_an_engine(caplog) -> None:
    """Settings asks a provider's list at most once a minute for a key: the server's log named an engine being set
    up each time, with a model that was only the provider's first."""
    import logging

    cfg = rm.ProviderConfig(provider=rm.ProviderType.OLLAMA, base_url="http://localhost:11434")
    with caplog.at_level(logging.DEBUG, logger="manage.rag.factory"):
        rm.ConnectorFactory.get_llm_connector(cfg, for_models=True)
        assert [r.levelno for r in caplog.records] == [logging.DEBUG]
        assert "Instantiating" not in caplog.text
        rm.ConnectorFactory.get_llm_connector(cfg)
    assert [r.levelno for r in caplog.records] == [logging.DEBUG, logging.INFO]
    assert "Instantiating LLM connector for provider: ollama" in caplog.text


def test_a_recipient_is_confirmed_alone_or_with_others(tmp_path) -> None:
    """Settings asks a cloud provider which models the server's key may use once the session has confirmed that data
    may be sent to it: in a confirmation of its own, or in one that names it with others (Claude and its embedder)."""
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="ollama")
    assert not manager.has_confirmed("gemini")
    manager.confirm("anthropic", "gemini")
    assert manager.has_confirmed("gemini") and manager.has_confirmed("anthropic")
    assert not manager.has_confirmed("openai")
    manager.withdraw_consent("anthropic")  # the confirmation that named both goes
    assert not manager.has_confirmed("gemini")


def test_cloud_embeddings_count_as_cloud(tmp_path) -> None:
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="ollama")
    manager.embedding_provider = "openai"  # the embedding provider embeds every question
    manager.embedding_base_url = None
    assert manager.uses_cloud() and manager.recipients() == {"openai"}


def test_no_prompt_carries_the_extremes_of_a_column(tmp_path) -> None:
    # refining the variable map sent the minimum, maximum and mean of every numeric column, and later
    # prompts sent the whole map with them, though the notice says the extremes are never sent
    prompts: list[str] = []

    def invoke(prompt: str):
        prompts.append(prompt)
        return SimpleNamespace(content="{}")

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    manager.initialized = True
    manager.adherence_guidance = ""
    manager.llm = SimpleNamespace(invoke=invoke)
    stats = {"min": 31.5, "max": 912.0, "mean": 88.4}
    taxonomy = {"creatinine": {"description": "serum creatinine", "stats": stats}}
    columns_info = [{"name": "creatinine", "stats": {"min": 31.5, "max": 912.0, "p50": 88.0}}]
    manager.refine_variable_taxonomy(taxonomy, {"creatinine": "it is in umol/L"}, columns_info)
    imported = {"age": {"stats": {"min": 18, "max": 101}}}  # a map imported from a file
    manager.variable_taxonomy = taxonomy | imported
    manager._map_formulas_to_data([{"name": "eGFR"}], ["creatinine", "age"], False, 3)
    manager._get_theoretical_formulas("eGFR", "Go To Target", "context", 3, ["creatinine"])
    assert len(prompts) == 3
    for prompt in prompts:
        for extreme in ("912", "31.5", "88.4", "101"):
            assert extreme not in prompt, (extreme, prompt[:300])
    assert '"p50": 88.0' in prompts[0]  # the percentiles of the notice still reach the model


def test_the_suggestions_take_nothing_of_another_study_from_the_open_map(tmp_path) -> None:
    """A map stays open when another dataset is opened, and a saved version belongs to none. The AI suggestions sent
    the whole map: the variables of the study it was drawn from, with their percentiles, went to the chat provider.
    Each question now takes from it what it says of the columns asked about, and nothing when the user unticks it."""
    prompts: list[str] = []

    def invoke(prompt: str):
        prompts.append(prompt)
        return SimpleNamespace(content="[]")

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    manager.initialized = True
    manager.adherence_guidance = ""
    manager.llm = SimpleNamespace(invoke=invoke)
    manager.vector_store = SimpleNamespace(similarity_search=lambda query, k=5: [])
    manager.variable_taxonomy = {
        "age": {
            "description": "age at the HIV clinic",
            "relationships": ["viral_load"],
            "stats": {"p5": 23.0, "p50": 41.0},
        },
        "viral_load": {"description": "copies per ml", "stats": {"p95": 73000.0}},
    }
    assert manager.suggest_computed_variables(["age", "sbp"])[1] is None
    concepts, mapping = prompts
    for prompt in (concepts, mapping):
        assert "age at the HIV clinic" in prompt  # what the shared column's name means
        for other in ("viral_load", "copies per ml", "73000", "23.0", "41.0"):
            assert other not in prompt, (other, prompt[:300])

    assert manager.suggest_computed_variables(["sbp"])[1] is None  # the map says nothing of this one
    assert manager.suggest_computed_variables(["age", "sbp"], use_taxonomy=False)[1] is None
    assert len(prompts) == 6
    assert not [p for p in prompts[2:] if "HIV" in p or "axonomy" in p or "TAXONOMY" in p]


def test_the_concepts_drawn_with_one_map_are_not_used_with_another(tmp_path) -> None:
    """The concepts of a request are kept for the next one like it. They were used again once another map was open:
    the second question held what the chat model had drawn from the first map's words."""
    prompts: list[str] = []

    def invoke(prompt: str):
        prompts.append(prompt)
        drawn = "HIV clinic score" if "HIV" in prompt else "another score"
        return SimpleNamespace(content=f'[{{"name": "{drawn}"}}]')

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    manager.initialized = True
    manager.adherence_guidance = ""
    manager.llm = SimpleNamespace(invoke=invoke)
    manager.vector_store = SimpleNamespace(similarity_search=lambda query, k=5: [])

    def asked(description: str, **kwargs) -> list[str]:
        """The questions of a request on ``age``, which the open map describes so."""
        prompts.clear()
        manager.variable_taxonomy = {
            "age": {"description": description, "stats": {"p50": 41.0}},
            "sbp": {"description": description},  # not asked about
        }
        assert manager.suggest_computed_variables(["age"], **kwargs)[1] is None
        return list(prompts)

    assert len(asked("age at the HIV clinic")) == 2
    (mapping,) = asked("age at the HIV clinic")  # the same request again: its concepts are kept
    assert "HIV clinic score" in mapping
    for description in ("age at the stroke unit", "age, in years"):  # another map, or this one refined
        questions = asked(description)
        assert len(questions) == 2 and not [q for q in questions if "HIV" in q]
    assert len(asked("age at the HIV clinic", use_taxonomy=False)) == 2  # drawn with no map at all
    (mapping,) = asked("age, in years", use_taxonomy=False)  # and so the same whatever the map says
    assert "HIV" not in mapping


class _Files:
    """A fake of Google's file API: the uploaded file goes through ``states`` (one per check); what was uploaded, how,
    and the names Google is asked to delete are kept."""

    def __init__(self, states: list[str], *, fail_upload: bool = False) -> None:
        self.states, self.fail_upload = list(states), fail_upload
        self.uploads: list[tuple[object, object]] = []  # (the file argument, the config)
        self.deleted: list[str] = []

    def _stored(self, name: str) -> SimpleNamespace:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return SimpleNamespace(
            name=name, state=SimpleNamespace(name=state), uri="u", mime_type="application/pdf"
        )

    def upload(self, file, config=None):
        self.uploads.append((file, config))
        if self.fail_upload:  # the answer lost after Google stored the file
            raise ConnectionError("connection reset")
        return self._stored(f"files/{config.name}")

    def get(self, name):
        return self._stored(name)

    def delete(self, name):
        self.deleted.append(name)


def _gemini(generate_content, files: _Files):
    """A Gemini chat connector whose client is a fake."""
    pytest.importorskip("google.genai", reason="the Gemini SDK is in the optional 'ai' extra")
    from manage.rag.providers import gemini
    from manage.rag.schemas import ProviderConfig

    connector = gemini.GeminiChatConnector(
        config=ProviderConfig(provider="gemini", model_name="models/gemini-flash-lite-latest")
    )
    connector.client = SimpleNamespace(
        files=files, models=SimpleNamespace(generate_content=generate_content)
    )
    return connector


def _pdf(tmp_path, name: str = "patient_smith_report.pdf") -> str:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4")
    return str(path)


def test_gemini_reads_the_pdf_file_and_google_is_asked_to_delete_it(tmp_path) -> None:
    asked: list[dict] = []

    def generate_content(**kwargs):
        asked.append(kwargs)
        return SimpleNamespace(text='{"nodes": []}')

    files = _Files(["PROCESSING", "ACTIVE"])
    progress: list[str] = []
    answer = _gemini(generate_content, files).read_document(
        _pdf(tmp_path),
        "the graph",
        lambda pct, message: progress.append(message),
        as_json=True,
        temperature=0.2,
    )
    assert answer == '{"nodes": []}'
    # sent as a stream under a name chosen here: Google is sent neither the file's name nor its path
    ((stream, config),) = files.uploads
    assert not isinstance(stream, str) and hasattr(stream, "read")
    assert len(config.name) == 32 and config.mime_type == "application/pdf"
    assert "patient" not in config.name and files.deleted == [f"files/{config.name}"]
    (call,) = asked
    assert call["model"] == "gemini-flash-lite-latest"  # without "models/"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].temperature == 0.2
    assert [p.text for p in call["contents"][0].parts if p.text] == ["the graph"]
    assert progress == [
        "Uploading the file to Google Gemini...",
        "Google is processing the file...",
        "Waiting for the model's answer...",
    ]  # no file name: the caller says which document


def test_google_is_asked_to_delete_the_pdf_whatever_happens(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manage.rag.providers import gemini

    def overloaded(**kwargs):
        raise RuntimeError("model overloaded")

    def chosen(files: _Files) -> str:
        return f"files/{files.uploads[0][1].name}"

    files = _Files(["ACTIVE"])
    with pytest.raises(RuntimeError, match="overloaded"):
        _gemini(overloaded, files).read_document(_pdf(tmp_path), "p")
    assert files.deleted == [chosen(files)]  # the PDF itself was sent: Google is asked to delete it anyway
    files = _Files(["FAILED"])
    with pytest.raises(RuntimeError, match="File processing failed by Google"):
        _gemini(overloaded, files).read_document(_pdf(tmp_path), "p")
    assert files.deleted == [chosen(files)]
    # the upload failing after Google stored the file: its name is known, so it is deleted too
    files = _Files(["ACTIVE"], fail_upload=True)
    with pytest.raises(ConnectionError):
        _gemini(overloaded, files).read_document(_pdf(tmp_path), "p")
    assert files.deleted == [chosen(files)]
    # a file Google is still processing after five minutes: given up (the loop used to wait for ever)
    monkeypatch.setattr(gemini, "_PROCESSING_SECONDS", 0.0)
    files = _Files(["PROCESSING"])
    with pytest.raises(RuntimeError, match="still processing the file after five minutes"):
        _gemini(overloaded, files).read_document(_pdf(tmp_path), "p")
    assert files.deleted == [chosen(files)]


def test_a_file_ready_at_the_last_check_is_read(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from manage.rag.providers import gemini

    clock = iter([0.0, 1.0, 299.0, 301.0])  # the deadline, then one check before it
    monkeypatch.setattr(gemini.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(gemini, "_POLL_SECONDS", 0.0)
    files = _Files(["PROCESSING", "PROCESSING", "ACTIVE"])
    answer = _gemini(lambda **kwargs: SimpleNamespace(text="ok"), files).read_document(
        _pdf(tmp_path), "p"
    )
    assert answer == "ok"


def test_the_graph_extraction_sends_the_file_only_to_a_provider_that_declares_it(tmp_path) -> None:
    from manage.rag.providers import file_readers

    assert file_readers() == {"gemini"}
    calls: list[tuple[str, dict]] = []

    class Reader:  # a connector that reads files: what the extraction asks it
        def read_document(self, path, prompt, progress=None, **kwargs):
            calls.append((path, kwargs))
            return '{"nodes": [], "edges": []}'

    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    manager.initialized = True
    manager.llm = Reader()
    graph, error = manager.extract_custom_graph_from_doc("paper.pdf")
    assert error is None and graph == {"nodes": [], "edges": []}
    assert calls == [(str(tmp_path / "paper.pdf"), {"as_json": True, "temperature": 0.2})]


def test_the_consent_notice_says_what_document_insight_sends_each_provider() -> None:
    from app_pages.rag_sidebar import _notice

    gemini = _notice(["gemini"], {"provider": "gemini"})
    assert (
        "the PDF file itself while its graph is extracted, with the details it holds (such as its title and "
        "author) but not its file name; the app then asks Google Gemini to delete it" in gemini
    )
    for provider in ("gemini", "openai", "mistral", "anthropic", "ollama"):
        notice = _notice([provider], {"provider": provider})
        assert "each passage with its PDF's name), the names of the PDFs you ask Document insight about" in notice
        assert "never the folder a PDF is in" in notice
        if provider == "gemini":
            continue
        assert "the PDF file itself" not in notice
        assert (
            "the text of the first 30 pages that have text of each PDF whose graph you extract, 35,000 characters at "
            "most, whether the PDF is indexed or not" in notice
        )


def test_the_notice_says_that_rows_are_counted_not_people() -> None:
    """The 5 is a count of rows: a value on 5 visits of one person is sent, which the notice said nowhere."""
    from app_pages.rag_sidebar import _notice

    for provider in ("gemini", "openai", "anthropic", "ollama"):
        notice = _notice([provider], {"provider": provider})
        assert (
            "the first and last year of date columns, and of numbers written as dates (19620115). Rows are counted, "
            "not people: a value written on 5 visits of one person is sent, and so is a name in a study of 30 people "
            "or fewer." in notice
        )
        assert "only values held by at least 5 rows (rows, not people, as above), without their counts" in notice


def test_the_notice_says_which_columns_send_no_value() -> None:
    """The summary sends no value of free text or of a column of names, codes or dates on visits, as Clean sends none;
    a numeric column of 10 values or fewer is described by its values, not its percentiles. It said "none for a column
    of names on visits" with no word of the number of people: with 30 people or fewer, five names on 6 visits each
    were sent with their counts."""
    from app_pages.rag_sidebar import _notice

    notice = _notice(["gemini"], {"provider": "gemini"})
    assert (
        "percentiles of numeric columns of more than 10 values, rounded to two significant digits of the largest "
        "(never the minimum or the maximum, and none for a number named as a date, such as `dob`)" in notice
    )
    assert (
        "only values shared by at least 5 rows, and none for free text or an identifier (more than 30 values, most "
        "of them rare: a name, a participant code or a date of birth written on each visit of more than 30 people)"
        in notice
    )
    assert (
        "never free text or an identifier (a name, a participant code or a date of birth written on each visit of "
        "more than 30 people)." in notice
    )


def test_the_passages_sent_name_their_document_never_its_path() -> None:
    """The chat, the questions about chosen documents and the search for formulas sent each passage with its path on
    the server, which named the user's account and the server's folders."""
    from manage import rag_computed_vars, rag_documents

    docs = [
        SimpleNamespace(
            metadata={"source": r"C:\srv\data\users\alice\documents\Smith_J.pdf", "page": 3},
            page_content="eGFR falls with age.",
        )
    ]
    for passages in (rm._passages, rag_documents._passages, rag_computed_vars._passages):
        sent = passages(docs)
        assert "Smith_J.pdf" in sent and "eGFR falls with age." in sent
        assert "alice" not in sent and "srv" not in sent and "documents" not in sent


def test_no_prompt_holds_the_folder_of_a_pdf(monkeypatch, tmp_path) -> None:
    """What the engine's chains send the model, recorded: the chat, a question about chosen documents and the search
    for formulas name each PDF, and none holds any part of the folder the PDFs are kept in."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from tests.test_vectorstores import WordHashEmbeddings

    sent: list[str] = []

    class Recording(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            sent.append("\n".join(str(m.content) for m in messages))
            return super()._call(messages, stop, run_manager, **kwargs)

    _fake_connectors(monkeypatch, tmp_path)
    monkeypatch.setattr(
        rm.ConnectorFactory,
        "create_connectors",
        classmethod(lambda cls, **kwargs: (Recording(responses=["{}"] * 20), WordHashEmbeddings())),
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    manager.confirm(*rm.RAGManager.recipients_of("ollama", None, "ollama"))
    ok, message = _start(manager, "ollama")
    assert ok, message

    manager.qa_chain.invoke({"input": "How is kidney function estimated from creatinine?"})
    chat = sent[-1]
    manager.chat_with_specific_doc(["kidney.pdf"], "How is kidney function estimated?")
    question = sent[-1]
    manager.suggest_computed_variables(["creatinine", "age"], search_hint="kidney function")
    assert "kidney.pdf" in chat and "kidney.pdf" in question
    assert any("SOURCE: kidney.pdf" in prompt for prompt in sent)  # the formula search read a passage
    assert not any(tmp_path.name in prompt or str(docs) in prompt for prompt in sent)


def test_the_documents_left_out_of_a_graph_are_named_with_the_reason(tmp_path) -> None:
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    graphs = {"a.pdf": ({"nodes": [{"id": "egfr", "label": "eGFR"}], "edges": []}, None)}
    failure = "Google was still processing the file after five minutes."
    manager.extract_custom_graph_from_doc = lambda doc, progress_callback=None: graphs.get(
        doc, (None, failure)
    )
    skipped: list[tuple[str, str]] = []
    graph, error = manager.extract_merged_graph_from_docs(["a.pdf", "b.pdf"], skipped=skipped)
    assert error is None and [n["id"] for n in graph["nodes"]] == ["egfr"]
    assert skipped == [("b.pdf", failure)]
    # none gives a graph: an error naming each, not an empty graph
    graph, error = manager.extract_merged_graph_from_docs(["b.pdf", "c.pdf"])
    assert graph is None and error == f"No graph could be extracted: b.pdf: {failure}; c.pdf: {failure}"


def test_a_provider_s_error_reaches_the_page_without_a_key(tmp_path) -> None:
    def leaky(*args, **kwargs):
        key = "AIza" + "SyA1234567890abcdefghijklmnopqrstuv"  # a Google key's shape: 35 characters after AIza
        raise RuntimeError(f"403 for https://generativelanguage.googleapis.com/?key={key}")

    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="gemini")
    manager.initialized = True
    manager.llm = SimpleNamespace(read_document=leaky)
    graph, error = manager.extract_custom_graph_from_doc("paper.pdf")
    assert graph is None and "403" in error and "AIzaSy" not in error


def test_claude_never_uploads_the_pdf(tmp_path) -> None:
    # Anthropic's client has a files API too: the graph extraction uploaded each PDF to Anthropic and left it
    # there, though only the passages of a question are meant to reach Claude
    uploads: list[str] = []
    read: list[str] = []
    prompts: list[str] = []
    client = SimpleNamespace(files=SimpleNamespace(upload=lambda file: uploads.append(file)))

    def invoke(prompt: str):
        prompts.append(prompt)
        return SimpleNamespace(content="[]")

    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="anthropic")
    manager.initialized = True
    manager.llm = SimpleNamespace(
        client=client, invoke=invoke, read_document=lambda path, *args, **kwargs: read.append(path)
    )
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")
    manager.extract_custom_graph_from_doc("paper.pdf")
    assert uploads == [] and read == []  # the text path (or nothing, when no text could be read)


def test_an_engine_without_a_provider_uses_the_server_s_and_sends_nothing(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RAGManager() was Google Gemini's, a cloud provider nobody chose: it is the server's (CMP_AI_PROVIDER), local
    Ollama by default, and a cloud one named there still needs the session's confirmation."""
    from utils import settings as cfg

    monkeypatch.delenv("CMP_AI_PROVIDER", raising=False)
    cfg.reset_settings()
    assert rm.RAGManager(documents_dir=str(tmp_path)).provider == "ollama"
    monkeypatch.setenv("CMP_AI_PROVIDER", "gemini")
    cfg.reset_settings()
    manager = rm.RAGManager(documents_dir=str(tmp_path))
    assert manager.provider == "gemini" and manager.confirmed == set()
    ok, message = manager.initialize_system()  # its declared models, once confirmed
    assert not ok and "explicit confirmation" in message
    cfg.reset_settings()


CLOUD_QDRANT = "https://abc.cloud.qdrant.io:6333"


def test_a_qdrant_server_outside_the_network_needs_the_confirmation(monkeypatch, tmp_path) -> None:
    """It keeps the text of every indexed PDF and receives the vector of every search: nothing reaches it, not even
    the index's creation, until the session confirms it; unticking stops the engine that uses it."""
    from manage.vectorstores import VECTOR_STORES

    _fake_connectors(monkeypatch, tmp_path)
    monkeypatch.setenv("CMP_QDRANT_URL", CLOUD_QDRANT)  # a server the deployment offers: confirmed all the same
    opened: list[str] = []

    def stand_in(engine, **kwargs):  # an embedded index in place of the server, recorded
        opened.append(kwargs.get("qdrant_url"))
        return VECTOR_STORES.get("lancedb").open(tmp_path / "lance")

    monkeypatch.setattr(rm, "open_index", stand_in)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")

    def start():
        return manager.initialize_system(
            provider="ollama", model_name="m", embedding_model="e", vector_engine="qdrant", qdrant_url=CLOUD_QDRANT
        )

    ok, message = start()
    assert not ok and "Qdrant at abc.cloud.qdrant.io" in message and opened == []
    assert rm.RAGManager.recipients_of("ollama", qdrant_url=CLOUD_QDRANT) == {"qdrant@abc.cloud.qdrant.io"}
    manager.confirm("qdrant@abc.cloud.qdrant.io")
    ok, message = start()
    assert ok, message
    assert opened == [CLOUD_QDRANT] and manager.recipients() == {"qdrant@abc.cloud.qdrant.io"}
    assert manager.cloud_consent and manager.uses_cloud()
    assert manager.withdraw_consent("qdrant@abc.cloud.qdrant.io") and not manager.initialized


def test_lancedb_asked_for_never_falls_to_an_unconfirmed_qdrant_server(monkeypatch, tmp_path) -> None:
    from core.registry import Availability
    from manage.vectorstores import VECTOR_STORES

    _fake_connectors(monkeypatch, tmp_path)
    monkeypatch.setenv("CMP_QDRANT_URL", CLOUD_QDRANT)  # a server the deployment offers: confirmed all the same
    monkeypatch.setattr(
        VECTOR_STORES, "availability", lambda name: Availability(name != "lancedb", "not installed")
    )
    monkeypatch.setattr(rm, "open_index", lambda *a, **k: pytest.fail("the server was opened"))
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    ok, message = manager.initialize_system(
        provider="ollama", model_name="m", embedding_model="e", vector_engine="lancedb", qdrant_url=CLOUD_QDRANT
    )
    assert not ok and "explicit confirmation" in message and "Qdrant at abc.cloud.qdrant.io" in message


def test_the_notice_says_what_a_qdrant_server_receives_and_nothing_else() -> None:
    from app_pages.rag_sidebar import _names, _notice, _recipients, _roles

    local = {"provider": "ollama", "base_url": "http://localhost:11434"}
    server = {"vector_engine": "qdrant", "qdrant_url": CLOUD_QDRANT}
    assert _recipients(local, server) == ["qdrant@abc.cloud.qdrant.io"]
    assert _recipients(local, {"vector_engine": "qdrant", "qdrant_url": "http://qdrant:6333"}) == []
    assert _recipients(local, {"vector_engine": "lancedb", "qdrant_url": CLOUD_QDRANT}) == []
    notice = _notice(["qdrant@abc.cloud.qdrant.io"], local, server)
    assert "Qdrant at abc.cloud.qdrant.io, your vector database:" in notice
    assert "summary of each column" not in notice and "chat messages" not in notice  # it receives neither
    gemini = {"provider": "gemini"}
    both = _recipients(gemini, server)
    assert both == ["gemini", "qdrant@abc.cloud.qdrant.io"]
    assert _names(both, _roles(gemini, server)[1]) == "Google Gemini and Qdrant at abc.cloud.qdrant.io"
    notice = _notice(both, gemini, server)
    assert "summary of each column" in notice and "your vector database" in notice
    assert "for the embeddings" not in notice  # Qdrant is not taken for an embedding provider


def _stand_in(monkeypatch, tmp_path) -> list[str | None]:
    """An embedded LanceDB index in place of the one chosen; records the Qdrant address it was opened with."""
    from manage.vectorstores import VECTOR_STORES

    opened: list[str | None] = []

    def stand_in(engine, **kwargs):
        opened.append(kwargs.get("qdrant_url"))
        return VECTOR_STORES.get("lancedb").open(tmp_path / "lance")

    monkeypatch.setattr(rm, "open_index", stand_in)
    return opened


@pytest.mark.parametrize(
    ("asked", "env"),
    [
        ("", {"CMP_QDRANT_URL": CLOUD_QDRANT}),  # the field emptied: embedded, as it says
        (None, {"CMP_QDRANT_URL": CLOUD_QDRANT, "CMP_VECTOR_STORE": "lancedb"}),
    ],
)
def test_the_engine_uses_the_server_the_settings_show(monkeypatch, tmp_path, asked, env) -> None:
    """The confirmation names the server the engine will use, chosen before anything is sent: an emptied address is
    embedded Qdrant, and LanceDB set by the server needs no confirmation for a server it never contacts."""
    _fake_connectors(monkeypatch, tmp_path)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    opened = _stand_in(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    engine = "qdrant" if asked == "" else None
    ok, message = manager.initialize_system(
        provider="ollama", model_name="m", embedding_model="e", vector_engine=engine, qdrant_url=asked
    )
    assert ok, message
    assert opened == [None] and manager.recipients() == frozenset() and manager.qdrant_url is None


def test_the_engine_keeps_its_index_in_the_workspace_of_the_user_it_was_given(monkeypatch, tmp_path) -> None:
    """The session gives the engine its user's scope (ui.services.ai_engine): the index is opened in that user's
    folder and named after that account, never after another or in the shared folder."""
    from core.workspace import UserScope
    from manage.vectorstores import VECTOR_STORES

    _fake_connectors(monkeypatch, tmp_path)
    opened: list[dict] = []

    def stand_in(engine, **kwargs):
        opened.append(kwargs)
        return VECTOR_STORES.get("lancedb").open(tmp_path / "lance")

    monkeypatch.setattr(rm, "open_index", stand_in)
    alice = UserScope.for_user("alice")
    manager = rm.RAGManager(provider="ollama", scope=alice)
    ok, message = manager.initialize_system(
        provider="ollama", model_name="m", embedding_model="e", vector_engine="lancedb"
    )
    assert ok, message
    assert [(found["base_dir"], found["username"]) for found in opened] == [(alice.vectors_dir(), "alice")]


def test_the_running_engine_names_each_recipient_by_its_role() -> None:
    from app_pages.rag_sidebar import _engine_recipients, _names
    from manage.ai_payload import provider_label

    gemini = SimpleNamespace(
        provider="gemini", base_url=None, embedding_provider="gemini", embedding_base_url=None, qdrant_url=CLOUD_QDRANT
    )
    order, embedding = _engine_recipients(gemini)
    assert order == ["gemini", "qdrant@abc.cloud.qdrant.io"] and embedding is None
    assert "(embeddings)" not in _names(order, embedding)
    claude = SimpleNamespace(
        provider="anthropic",
        base_url=None,
        embedding_provider="openai",
        embedding_base_url=None,
        qdrant_url=CLOUD_QDRANT,
    )
    order, embedding = _engine_recipients(claude)
    assert order == ["anthropic", "openai", "qdrant@abc.cloud.qdrant.io"] and embedding == "openai"
    names = _names(order, embedding)
    assert f"{provider_label('openai')} (embeddings)" in names and names.endswith("Qdrant at abc.cloud.qdrant.io")


def test_an_address_without_a_scheme_is_opened_as_the_client_reads_it(monkeypatch, tmp_path) -> None:
    """With a key, the client reaches an address written without a scheme over https: the engine names it so."""
    _fake_connectors(monkeypatch, tmp_path)
    monkeypatch.setenv("CMP_QDRANT_URL", CLOUD_QDRANT)  # a server the deployment offers: confirmed all the same
    opened = _stand_in(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    manager.confirm("qdrant@abc.cloud.qdrant.io")
    ok, message = manager.initialize_system(
        provider="ollama",
        model_name="m",
        embedding_model="e",
        vector_engine="qdrant",
        qdrant_url="abc.cloud.qdrant.io:6333",
        qdrant_api_key="TYPED-KEY",
    )
    assert ok, message
    assert opened == ["https://abc.cloud.qdrant.io:6333"] and manager.qdrant_url == opened[0]
