"""The Gemini chat models offered in Settings: the ones Google lists for the key, without the specialised models
(image, speech, robotics); while Google has given no list, the ones that fit the app's uses, Flash-Lite included (cheap
and fast)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")

from manage.rag.providers.gemini import (
    GEMINI_CHAT_MODELS,
    GeminiChatConnector,
    GeminiEmbeddingConnector,
    is_chat_model,
)
from manage.rag.schemas import ProviderConfig, ProviderType
from utils.logging_config import exception_said

CHAT = ["generateContent", "countTokens"]
OTHER = "gemini-9.9-example"  # a chat model the application does not declare


def _connector(listing) -> GeminiChatConnector:
    """A connector whose client lists models as ``listing(config)`` does, in place of the SDK's."""
    connector = GeminiChatConnector(config=ProviderConfig(provider=ProviderType.GEMINI))
    connector.client = SimpleNamespace(models=SimpleNamespace(list=listing))
    return connector


def test_the_offered_models_include_flash_lite() -> None:
    assert GEMINI_CHAT_MODELS[0] == "gemini-3.8-flash"  # the default stays first
    for model in ("gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"):
        assert model in GEMINI_CHAT_MODELS
    assert len(GEMINI_CHAT_MODELS) <= 10  # a short list of the models that fit the app's uses
    assert not any(m.startswith(("gemini-1.5", "gemini-2.0")) for m in GEMINI_CHAT_MODELS)  # no longer served
    assert len(set(GEMINI_CHAT_MODELS)) == len(GEMINI_CHAT_MODELS)


@pytest.mark.parametrize(
    ("model", "sent"),
    [
        ("gemini-3.8-flash", None),
        ("models/gemini-4-hydrogen", None),
        ("gemini-9.9-example", None),  # one the application does not know: Google's next ones may refuse it
        ("gemma-9-example", None),
        ("gemini-2.5-flash", None),  # Google answers it with a newer model
        ("gemini-2.5-flash-lite", 0.7),
        ("models/gemma-4-31b-it", 0.7),
    ],
)
def test_the_temperature_goes_only_to_the_models_that_take_it(
    tmp_path, model: str, sent: float | None
) -> None:
    """It was sent to every model: Google's ignore it since 3.5 Flash, and nothing said so."""
    pytest.importorskip("google.genai", reason="the Gemini SDK is in the optional 'ai' extra")
    asked = []

    def generate_content(model, contents, config):
        asked.append(config.temperature)
        return SimpleNamespace(text="an answer")

    config = ProviderConfig(provider=ProviderType.GEMINI, model_name=model, temperature=0.7)
    connector = GeminiChatConnector(config=config)
    stored = SimpleNamespace(state=SimpleNamespace(name="ACTIVE"), uri="files/a", mime_type="text/plain")
    files = SimpleNamespace(upload=lambda **given: stored, delete=lambda **given: None)
    connector.client = SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content), files=files
    )
    assert connector.invoke("a question").content == "an answer"
    document = tmp_path / "document.txt"
    document.write_text("a text", encoding="utf-8")
    assert connector.read_document(str(document), "a question", temperature=0.2) == "an answer"
    assert connector.read_document(str(document), "a question") == "an answer"
    assert asked == [sent, None if sent is None else 0.2, sent]


def test_the_settings_page_offers_the_provider_list() -> None:
    from manage.rag.providers import declared

    assert declared("gemini").chat_models == GEMINI_CHAT_MODELS  # Settings reads the declaration


def test_the_model_list_keeps_the_chat_models_only() -> None:
    assert is_chat_model("gemini-3.5-flash-lite", CHAT) and is_chat_model("gemma-4-31b-it", CHAT)
    for name in ("gemini-3.8-flash-tts", "gemini-3.1-flash-image", "gemini-robotics-er-2-preview", "lyria-3.5"):
        assert not is_chat_model(name, CHAT)
    assert not is_chat_model("gemini-embedding-2", ["embedContent"])


def test_the_listed_models_come_from_the_api_when_it_answers() -> None:
    asked: list[dict] = []
    listed = [
        SimpleNamespace(name=f"models/{OTHER}", supported_actions=CHAT),
        SimpleNamespace(name="models/gemini-flash-lite-latest", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.8-flash-tts", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-embedding-2", supported_actions=["embedContent"]),
        SimpleNamespace(name=f"models/{OTHER}", supported_actions=CHAT),  # named twice: offered once
    ]
    connector = _connector(lambda config: asked.append(config) or listed)
    # Google's order, its chat models only: a model the application does not declare is one of them
    assert connector.listed_models() == [OTHER, "gemini-flash-lite-latest"]
    assert connector.get_available_models() == [OTHER, "gemini-flash-lite-latest"]
    # under a time limit, in milliseconds (the SDK sets none of its own), and at one attempt
    asked_so = {"timeout": 10_000, "retry_options": {"attempts": 1}}
    assert all(config["http_options"] == asked_so for config in asked) and len(asked) == 2


def test_no_list_is_told_from_a_list() -> None:
    """Settings offers Google's list in place of the declared models: it has to know when Google gave none. Before,
    the declared models came back in both cases."""
    no_key = GeminiChatConnector(config=ProviderConfig(provider=ProviderType.GEMINI))
    assert no_key.client is None and no_key.listed_models() is None
    assert no_key.get_available_models() == list(GEMINI_CHAT_MODELS)

    def refuses(config):
        raise RuntimeError("403 PERMISSION_DENIED")

    def breaks_off(config):  # the pager asks for the next page while the list is read
        yield SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=CHAT)
        raise TimeoutError("the second page did not come")

    only_speech = [SimpleNamespace(name="models/gemini-3.8-flash-tts", supported_actions=CHAT)]
    for listing in (refuses, breaks_off, lambda config: only_speech, lambda config: []):
        assert _connector(listing).listed_models() is None  # half a list, or one with no chat model, is no list
        assert _connector(listing).get_available_models() == list(GEMINI_CHAT_MODELS)


def test_a_text_is_embedded_by_the_chosen_model_or_not_at_all() -> None:
    """
    A passage that Google refused, for a limit reached, was embedded by another Gemini model, and the index named the
    chosen one: the vectors of two models are not comparable. The error is the chosen model's own (it was "not found",
    of a model nobody chose).
    """
    chosen = "models/gemini-embedding-001"
    connector = GeminiEmbeddingConnector(
        ProviderConfig(provider=ProviderType.GEMINI, embedding_model=chosen)
    )
    asked = []
    # the two shapes in which google-genai gives an answer with no vector: no item, or an item that holds none
    empty = {"no item": [], "an item without values": [SimpleNamespace(values=None)]}

    def embed_content(model, contents):
        asked.append(model)
        if contents == "refused":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(embeddings=empty.get(contents, [SimpleNamespace(values=[0.5, 1.0])]))

    connector.client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    assert connector.embed_documents(["a", "b"]) == [[0.5, 1.0]] * 2
    for text, said in (("refused", "429"), *((text, "without a vector") for text in empty)):
        with pytest.raises(RuntimeError, match=said):
            connector.embed_documents(["a", text, "b"])
        with pytest.raises(RuntimeError, match=said):
            connector.embed_query(text)
    assert set(asked) == {chosen}


def test_the_embedding_models_offered_are_those_google_serves() -> None:
    """text-embedding-005 was offered; the Gemini API lists it in neither of its versions (read on 9 December 2026)."""
    from manage.rag.providers import declared

    served = ("models/gemini-embedding-2", "models/gemini-embedding-001")
    assert declared("gemini").embedding_models == served
    no_key = GeminiEmbeddingConnector(ProviderConfig(provider=ProviderType.GEMINI))
    assert no_key.get_available_models() == list(served)


def test_a_refusal_is_logged_without_what_it_quotes(caplog: pytest.LogCaptureFixture) -> None:
    """A provider's refusal can quote what it was sent: the log keeps its kind and its text without the quoted
    strings (exception_said); a key left unquoted is taken out by the log handlers (redact_secrets, tested with
    them)."""

    def refuses(config):
        raise RuntimeError("API key 'CANARY-QUOTED-VALUE' not valid for the project \"canary-project\"")

    with caplog.at_level("WARNING", logger="manage.rag.providers.gemini"):
        assert _connector(refuses).listed_models() is None
    assert "Could not fetch Gemini models list: RuntimeError" in caplog.text
    assert "CANARY" not in caplog.text and "canary-project" not in caplog.text


def test_an_error_google_answers_is_logged_by_its_status(caplog: pytest.LogCaptureFixture) -> None:
    """Through google-genai itself. The words of the reply are for the user who asked: it can repeat what it was sent.
    The log gets the error's kind, status and code, in the connector's own lines and in any line that writes the
    exception it raises again."""
    genai = pytest.importorskip("google.genai", reason="the Gemini SDK is in the optional 'ai' extra")
    httpx = pytest.importorskip("httpx")
    words = "the prompt is too long: participant PX007, of Ward 9B"

    def refuse(request):
        error = {"code": 400, "message": words, "status": "INVALID_ARGUMENT"}
        return httpx.Response(400, json={"error": error})

    config = ProviderConfig(provider=ProviderType.GEMINI, max_retries=1)
    chat, embeddings = GeminiChatConnector(config=config), GeminiEmbeddingConnector(config)
    options = {"httpx_client": httpx.Client(transport=httpx.MockTransport(refuse))}
    chat.client = embeddings.client = genai.Client(api_key="made-up", http_options=options)
    assert words in chat.invoke("a question").content
    assert chat.listed_models() is None
    with pytest.raises(Exception, match="participant PX007") as raised:
        embeddings.embed_query("a question")
    said = "ClientError (HTTP 400 Bad Request, INVALID_ARGUMENT)"
    assert exception_said(raised.value) == said
    lines = [r.getMessage() for r in caplog.records if r.name == "manage.rag.providers.gemini"]
    assert len(lines) == 3 and all(said in line for line in lines)  # one for each request
    assert "PX007" not in caplog.text


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GOOGLE_GEMINI_BASE_URL", "https://gateway.example.org"),
        ("GOOGLE_GENAI_API_VERSION", "v1beta"),
        ("GOOGLE_GENAI_USE_VERTEXAI", "true"),
        ("GOOGLE_GENAI_USE_ENTERPRISE", "true"),
    ],
)
def test_a_variable_set_for_another_program_moves_no_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variable: str, value: str
) -> None:
    """
    google-genai reads its address, its service and its API version in the server's environment: a question, the
    passages of an index, a PDF file and the key went to another host, or to Google Cloud's service.
    """
    genai = pytest.importorskip("google.genai", reason="the Gemini SDK is in the optional 'ai' extra")
    httpx = pytest.importorskip("httpx")
    seen = []

    def google(request):
        seen.append(f"{request.url.host}{request.url.path}")
        if "/upload/" in request.url.path:  # the answer says where the file's bytes go, then that they came
            stored = {"name": "files/a", "uri": "files/a", "mimeType": "text/plain", "state": "ACTIVE"}
            told = {"x-goog-upload-url": str(request.url), "x-goog-upload-status": "final"}
            return httpx.Response(200, headers=told, json={"file": stored})
        said = {"content": {"role": "model", "parts": [{"text": "an answer"}]}}
        vector = {"values": [0.5, 1.0]}
        reply = {"candidates": [said], "embedding": vector, "embeddings": [vector], "models": []}
        return httpx.Response(200, json=reply)

    real = genai.Client

    def build(**asked):
        options = dict(asked.pop("http_options", None) or {})
        options["httpx_client"] = httpx.Client(transport=httpx.MockTransport(google))
        return real(**asked, http_options=options)

    monkeypatch.setattr(genai, "Client", build)  # the module the connectors call
    monkeypatch.setenv(variable, value)
    config = ProviderConfig(provider=ProviderType.GEMINI, api_key="made-up", max_retries=1)
    chat = GeminiChatConnector(config=config)
    assert chat.invoke("a question").content == "an answer"
    assert GeminiEmbeddingConnector(config).embed_query("a question") == [0.5, 1.0]
    assert chat.listed_models() is None  # asked, and no model named
    document = tmp_path / "document.txt"
    document.write_text("a text", encoding="utf-8")
    assert chat.read_document(str(document), "a question") == "an answer"
    assert len(seen) == 7  # the three above; the file announced, its bytes, the question, the file's deletion
    google_s = "generativelanguage.googleapis.com"
    for address in seen:
        assert address.startswith((f"{google_s}/v1/", f"{google_s}/upload/v1/")), address


def test_the_list_is_read_through_the_installed_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through google-genai itself, on a transport that answers in Google's place, with the client the connector
    builds for a key: the requests it makes (the host, the API version, the page asked and the one that follows, the
    key in a header and not in the address, the time limit of each), the answer as the SDK reads it (the methods a
    model supports), and its one attempt when Google answers that it is unavailable."""
    genai = pytest.importorskip("google.genai", reason="the Gemini SDK is in the optional 'ai' extra")
    httpx = pytest.importorskip("httpx")
    key, seen = "AIza-CANARY-0123456789", []

    def google(request):
        seen.append(request)
        if request.url.params.get("pageToken") == "page-two":
            models = [{"name": f"models/{OTHER}", "supportedGenerationMethods": ["generateContent"]}]
            return httpx.Response(200, json={"models": models})
        models = [
            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": CHAT},
            {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-3.8-flash-tts", "supportedGenerationMethods": ["generateContent"]},
        ]
        return httpx.Response(200, json={"models": models, "nextPageToken": "page-two"})

    def unavailable(request):
        seen.append(request)
        error = {"code": 503, "message": "The service is unavailable.", "status": "UNAVAILABLE"}
        return httpx.Response(503, json={"error": error})

    real = genai.Client

    def answered_by(handler):
        """genai.Client as the connector calls it, on a transport that answers here: what the connector sets on its
        client (a version, a retry rule) is then part of what is asserted."""

        def build(**asked):
            options = dict(asked.pop("http_options", None) or {})
            options["httpx_client"] = httpx.Client(transport=httpx.MockTransport(handler))
            return real(**asked, http_options=options)

        return build

    for handler, listed, requests in ((google, ["gemini-3.5-flash", OTHER], 2), (unavailable, None, 1)):
        seen.clear()
        monkeypatch.setattr(genai, "Client", answered_by(handler))  # the module the connector calls
        connector = GeminiChatConnector(config=ProviderConfig(provider=ProviderType.GEMINI, api_key=key))
        assert connector.listed_models() == listed
        assert len(seen) == requests  # one attempt for each page
        for request in seen:
            assert request.url.host == "generativelanguage.googleapis.com"
            assert request.url.path == "/v1/models" and request.url.params["pageSize"] == "200"
            assert request.headers["x-goog-api-key"] == key and key not in str(request.url)
            assert request.extensions["timeout"]["read"] == 10.0  # seconds, of the 10,000 ms asked
        assert [r.url.params.get("pageToken") for r in seen] == [None, "page-two"][:requests]
