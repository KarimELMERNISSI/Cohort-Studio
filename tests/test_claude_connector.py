"""Anthropic Claude connector: message translation, request, response, errors, factory and RAG manager wiring."""

import io
import logging
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import manage.rag_manager as rm
from manage.rag import ConnectorFactory, ProviderConfig, ProviderType
from manage.rag.providers.claude import CLAUDE_MODELS, ClaudeChatConnector, to_anthropic_messages
from manage.rag.providers.ollama import OllamaEmbeddingConnector
from manage.rag.providers.openai import OpenAIEmbeddingConnector
from utils.logging_config import configure_logging


class FakeMessages:
    def __init__(self, fail: bool = False) -> None:
        self.requests: list[dict] = []
        self.fail = fail

    def create(self, **request):
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("overloaded")
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="..."),
                SimpleNamespace(type="text", text="Hello"),
            ],
            model=request["model"],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        )


def _connector(fail: bool = False) -> tuple[ClaudeChatConnector, FakeMessages]:
    connector = ClaudeChatConnector(
        config=ProviderConfig(provider=ProviderType.ANTHROPIC, model_name="claude-fable-5-1")
    )
    messages = FakeMessages(fail=fail)
    connector.client = SimpleNamespace(messages=messages)
    return connector, messages


def _sdk_and_its_http():
    """The anthropic SDK and the HTTP library it is built on: its own client class wraps that library's."""
    anthropic = pytest.importorskip(
        "anthropic", reason="the Claude SDK is in the optional 'ai' extra"
    )
    wrapped = type(anthropic.Anthropic(api_key="made-up")._client).__mro__
    return anthropic, pytest.importorskip(
        next(c.__module__.split(".")[0] for c in wrapped if "anthropic" not in c.__module__)
    )


def test_messages_are_translated_for_the_messages_api() -> None:
    system, turns = to_anthropic_messages(
        [
            SystemMessage("You are a clinical research assistant."),
            SystemMessage("Answer from the documents."),
            HumanMessage("First question"),
            HumanMessage([{"type": "text", "text": "with a second part"}]),
            AIMessage("An answer"),
            HumanMessage("Follow-up"),
        ]
    )
    assert system == "You are a clinical research assistant.\n\nAnswer from the documents."
    assert [t["role"] for t in turns] == [
        "user",
        "assistant",
        "user",
    ]  # alternating, same-role turns merged
    assert turns[0]["content"] == "First question\n\nwith a second part"
    _, starts_with_assistant = to_anthropic_messages([AIMessage("Hi")])
    assert starts_with_assistant[0]["role"] == "user"  # the API needs a user turn first


def test_request_and_response() -> None:
    connector, fake = _connector()
    result = connector.invoke(
        [SystemMessage("Be brief."), HumanMessage("Define NNT.")], stop=["END"]
    )
    request = fake.requests[0]
    assert request["model"] == "claude-fable-5-1" and request["max_tokens"] == 4096
    assert request["system"] == "Be brief." and request["messages"] == [
        {"role": "user", "content": "Define NNT."}
    ]
    assert request["stop_sequences"] == ["END"]
    assert "temperature" not in request  # Claude models choose their own sampling
    assert result.content == "Hello"  # text blocks only
    assert result.response_metadata["output_tokens"] == 3


def test_works_inside_an_lcel_chain() -> None:
    connector, fake = _connector()
    chain = (
        ChatPromptTemplate.from_messages([("system", "Context: {context}"), ("human", "{input}")])
        | connector
        | StrOutputParser()
    )
    assert chain.invoke({"context": "eGFR", "input": "What is it?"}) == "Hello"
    assert fake.requests[0]["system"] == "Context: eGFR"


def test_errors_and_missing_key() -> None:
    connector, _ = _connector(fail=True)
    assert connector.invoke("hi").content == "Error: Claude API Error: overloaded"
    no_key = ClaudeChatConnector(config=ProviderConfig(provider=ProviderType.ANTHROPIC))
    assert no_key.client is None
    assert no_key.invoke("hi").content == "Error: Anthropic API key is missing."
    assert no_key.get_available_models() == list(CLAUDE_MODELS)
    assert (
        no_key.listed_models() is None
    )  # not asked: Settings offers the declared models, and says so
    assert no_key._llm_type == "anthropic-claude"


def _lists(connector: ClaudeChatConnector, listing, asked: list[dict] | None = None) -> None:
    """Anthropic's model list answered by ``listing(limit)``, as the models its pages hold; the options the list is
    asked under go to ``asked``."""

    def with_options(**options):
        if asked is not None:
            asked.append(options)
        return SimpleNamespace(models=SimpleNamespace(list=listing))

    connector.client = SimpleNamespace(with_options=with_options)


def test_no_list_is_told_from_anthropics_list() -> None:
    """Settings offers Anthropic's list in place of the declared models: it has to know when Anthropic gave none."""
    connector, _ = _connector()
    listed = [SimpleNamespace(id="claude-9-example"), SimpleNamespace(id="claude-haiku-5-5")]
    asked: list[dict] = []
    _lists(connector, lambda limit: iter(listed), asked)
    assert connector.listed_models() == [
        "claude-9-example",
        "claude-haiku-5-5",
    ]  # Anthropic's order
    # ten seconds and one attempt, as Google's list: the chat client's own limits would hold Settings for minutes
    assert asked == [{"timeout": 10.0, "max_retries": 0}]
    assert connector.get_available_models() == ["claude-9-example", "claude-haiku-5-5"]

    def refuses(limit):
        raise RuntimeError("401 invalid x-api-key")

    for listing in (refuses, lambda limit: iter(())):
        _lists(connector, listing)
        assert connector.listed_models() is None
        assert connector.get_available_models() == list(CLAUDE_MODELS)


def test_the_list_is_asked_once_under_its_own_time_limit_through_the_installed_sdk() -> None:
    """Through the anthropic SDK itself, on a transport that answers in Anthropic's place: the requests the connector
    makes (the host, the page asked and the one that follows, the key in a header and not in the address, ten seconds
    each), and its one attempt when the host does not answer. The chat client is built for a minute and three more
    attempts: asked so, a network that drops the request held the Settings page for four minutes. A list whose
    second page does not come is no list: half a list would be offered as the whole."""
    anthropic, http = _sdk_and_its_http()
    key, seen = "sk-ant-CANARY-0123456789", []

    def page(names: list[str], more: bool) -> dict:
        models = [
            {
                "type": "model",
                "id": name,
                "display_name": name,
                "created_at": "2026-01-01T00:00:00Z",
            }
            for name in names
        ]
        return {"data": models, "has_more": more, "first_id": names[0], "last_id": names[-1]}

    def answers(request):
        seen.append(request)
        if request.url.params.get("after_id") == "claude-haiku-5-5":
            return http.Response(200, json=page(["claude-8-example"], False))
        return http.Response(200, json=page(["claude-9-example", "claude-haiku-5-5"], True))

    def silent(request):
        seen.append(request)
        raise http.ConnectTimeout("no answer", request=request)

    def breaks_off(request):
        return silent(request) if "after_id" in request.url.params else answers(request)

    connector = ClaudeChatConnector(config=ProviderConfig(provider=ProviderType.ANTHROPIC))
    whole = ["claude-9-example", "claude-haiku-5-5", "claude-8-example"]
    for handler, listed, requests in (
        (answers, whole, 2),
        (silent, None, 1),
        (breaks_off, None, 2),
    ):
        seen.clear()
        offline = http.Client(transport=http.MockTransport(handler))
        connector.client = anthropic.Anthropic(
            api_key=key, timeout=60.0, max_retries=3, http_client=offline
        )
        assert connector.listed_models() == listed
        assert len(seen) == requests  # one attempt for each page
        for request in seen:
            assert request.url.host == "api.anthropic.com" and request.url.path == "/v1/models"
            assert request.url.params["limit"] == "100"
            assert key not in str(request.url) and any(
                key in value for value in request.headers.values()
            )
            assert request.extensions["timeout"]["read"] == 10.0
        assert [r.url.params.get("after_id") for r in seen] == [None, "claude-haiku-5-5"][:requests]


def test_the_log_at_debug_holds_no_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CMP_LOG_LEVEL=DEBUG``: at that level the SDK writes each request whole, so the server's log kept the prompt,
    with the passages of documents and the data it holds."""
    anthropic, http = _sdk_and_its_http()
    written, root = io.StringIO(), logging.getLogger()
    monkeypatch.setattr("utils.logging_config._configured", threading.Event())
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler(written)])
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(logging.getLogger("anthropic"), "level", logging.NOTSET)
    configure_logging("DEBUG")
    asked: list[str] = []

    def answer(request):
        asked.append(request.content.decode("utf-8"))
        reply = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-fable-5-1",
            "content": [{"type": "text", "text": "Seen"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return http.Response(200, json=reply)

    connector, _ = _connector()
    connector.client = anthropic.Anthropic(
        api_key="made-up", http_client=http.Client(transport=http.MockTransport(answer))
    )
    logging.getLogger("tests.at_debug").debug("a line at DEBUG")
    assert connector.invoke("participant PX007, of Ward 9B").content == "Seen"
    assert len(asked) == 1 and "PX007" in asked[0]
    assert "a line at DEBUG" in written.getvalue() and "PX007" not in written.getvalue()


def test_an_error_anthropic_answers_is_logged_by_its_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The words of the reply are for the user who asked, never for the log. The SDK quotes them in version 2.12,
    which the log's helper hides, and writes them bare in 2.17: what the log holds must not follow the SDK's way of
    writing. A request that got no answer keeps the SDK's own words."""
    anthropic, http = _sdk_and_its_http()
    words = "prompt is too long: participant PX007, of Ward 9B"

    def refused(request):
        error = {"type": "invalid_request_error", "message": words}
        return http.Response(400, json={"type": "error", "error": error})

    def silent(request):
        raise http.ConnectError("no route", request=request)

    def logged(handler) -> tuple[str, list[str]]:
        caplog.clear()
        connector, _ = _connector()
        offline = http.Client(transport=http.MockTransport(handler))
        connector.client = anthropic.Anthropic(
            api_key="made-up", max_retries=0, http_client=offline
        )
        shown = connector.invoke("a question").content
        assert connector.listed_models() is None
        return shown, [r.getMessage() for r in caplog.records if r.name.endswith(".claude")]

    shown, lines = logged(refused)
    assert words in shown and "PX007" not in caplog.text
    assert lines == [
        "Claude API error: BadRequestError (HTTP 400 Bad Request)",
        "Claude model list unavailable: BadRequestError (HTTP 400 Bad Request)",
    ]
    _, lines = logged(silent)
    assert len(lines) == 2 and all(": APIConnectionError: Connection " in line for line in lines)


def test_factory_pairs_claude_with_another_embedding_provider() -> None:
    llm, emb = ConnectorFactory.create_connectors(provider="anthropic", api_key="sk-test")
    assert isinstance(llm, ClaudeChatConnector) and isinstance(emb, OllamaEmbeddingConnector)
    assert (
        llm.config.model_name == "claude-fable-5-1"
        and emb.config.embedding_model == "nomic-embed-text:latest"
    )
    llm, emb = ConnectorFactory.create_connectors(
        provider="anthropic",
        api_key="sk-test",
        embedding_provider="openai",
        embedding_api_key="sk-openai",
        embedding_model="text-embedding-3-small",
    )
    assert isinstance(emb, OpenAIEmbeddingConnector) and emb.config.api_key == "sk-openai"
    with pytest.raises(ValueError, match="no embedding API"):
        ConnectorFactory.get_embedding_connector(
            ProviderConfig(provider=ProviderType.ANTHROPIC, api_key="sk-test")
        )


def test_rag_manager_requires_consent_and_keys(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    manager = rm.RAGManager(documents_dir=str(tmp_path), provider="anthropic")
    ok, message = manager.initialize_system(provider="anthropic", model_name="claude-fable-5-1")
    assert not ok and "explicit confirmation" in message
    manager.confirm("anthropic")
    ok, message = manager.initialize_system(provider="anthropic", model_name="claude-fable-5-1")
    assert not ok and message == "Anthropic API Key is required."
    manager.api_key = "sk-test"
    ok, message = manager.initialize_system(provider="anthropic", embedding_provider="anthropic")
    assert not ok and "no embedding API" in message
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    manager.confirm("anthropic", "openai")  # the embedding provider needs the confirmation too
    ok, message = manager.initialize_system(provider="anthropic", embedding_provider="openai")
    assert not ok and message == "Openai API Key is required for the embeddings."


def test_rag_manager_passes_the_embedding_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Claude answers, Ollama embeds: the factory gets the embedding provider and the index records it."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import utils.data_paths as dp
    from manage.vectorstores.qdrant_index import release_clients
    from tests.test_rag_vector_integration import StockedLoader
    from tests.test_vectorstores import WordHashEmbeddings

    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("CMP_VECTOR_STORE", raising=False)
    calls: list[dict] = []

    def fake_create(cls, **kwargs):
        calls.append(kwargs)
        return FakeListChatModel(responses=["ok"] * 5), WordHashEmbeddings()

    monkeypatch.setattr(rm, "PDFDocumentLoader", StockedLoader)
    monkeypatch.setattr(rm.ConnectorFactory, "create_connectors", classmethod(fake_create))
    monkeypatch.setattr(
        rm.RAGManager,
        "_analyze_global_context",
        lambda self, texts, dataset_columns=None: {"roles": {}},
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    manager = rm.RAGManager(documents_dir=str(docs), provider="anthropic", api_key="sk-test")
    manager.confirm("anthropic")
    ok, message = manager.initialize_system(
        provider="anthropic",
        model_name="claude-fable-5-1",
        embedding_model="nomic-embed-text:latest",
        embedding_base_url="http://localhost:11434",
        vector_engine="lancedb",
    )
    release_clients()
    assert ok, message
    assert (
        calls[0]["embedding_provider"] == "ollama"
        and calls[0]["embedding_base_url"] == "http://localhost:11434"
    )
    assert calls[0]["api_key"] == "sk-test" and calls[0]["embedding_api_key"] is None
    assert manager.vector_store.manifest.embedding == "ollama:nomic-embed-text:latest"
    assert manager.embedding_provider == "ollama"

    # Settings reads the index under the same name: the embedding provider it selects beside Claude, never Claude
    import app_pages.rag_sidebar as sidebar

    monkeypatch.setattr(sidebar, "_documents_dir", lambda: str(docs))
    built, library = manager.vector_store.manifest, ["bmi.pdf", "kidney.pdf"]
    cfg = {
        "provider": "anthropic",
        "embedding_provider": "ollama",
        "embedding": "nomic-embed-text:latest",
    }
    assert sidebar._reuses(built, library, cfg)
    assert not sidebar._reuses(built, library, cfg | {"embedding_provider": None})
