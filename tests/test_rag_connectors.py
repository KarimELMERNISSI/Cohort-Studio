"""
Unit Tests for RAG Connectors and Document Loaders.

Validates provider configuration, factory instantiation, error resilience,
and native PDF loader functionality across Gemini, Ollama, OpenAI, and Mistral.
"""

import logging

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
from langchain_core.messages import HumanMessage

from manage.rag import (
    ConnectorFactory,
    PDFDocumentLoader,
    ProviderConfig,
    ProviderType,
    RAGConfig,
)
from manage.rag.providers.gemini import GeminiChatConnector, GeminiEmbeddingConnector
from manage.rag.providers.mistral import MistralChatConnector, MistralEmbeddingConnector
from manage.rag.providers.ollama import OllamaChatConnector, OllamaEmbeddingConnector
from manage.rag.providers.openai import OpenAIChatConnector, OpenAIEmbeddingConnector
from utils.logging_config import exception_said

# what a server's error reply can repeat of the request it refused, in the forms a reply takes: Ollama's own
# JSON, and the plain text or the page of a proxy in front of it, which quote nothing
ECHO = "participant PX007, eGFR 41"
REPLIES = [
    pytest.param('{"error": "the prompt is too long: ' + ECHO + '"}', id="JSON"),
    pytest.param(f"the prompt is too long: {ECHO}", id="plain text"),
    pytest.param(
        f"<html><body><h1>502 Bad Gateway</h1><p>upstream said: {ECHO}</p></body></html>", id="a proxy's page"
    ),
]


class TestRAGSchemas:
    """Tests for Pydantic configuration schemas."""

    def test_provider_config_defaults(self):
        cfg = ProviderConfig()  # local, as the application: no longer Google Gemini, a cloud provider nobody chose
        assert cfg.provider == ProviderType.OLLAMA
        assert cfg.model_name == "llama3.2:latest"
        assert cfg.embedding_model == "nomic-embed-text:latest"
        assert cfg.temperature == 0.3
        assert cfg.max_retries == 3

    def test_a_provider_s_configuration_takes_its_own_models(self):
        gemini = ProviderConfig(provider=ProviderType.GEMINI)  # not the fields' defaults, Ollama's names
        assert (gemini.model_name, gemini.embedding_model) == (
            "gemini-3.8-flash",
            "models/gemini-embedding-2",
        )
        assert ProviderConfig(provider="custom").model_name == "gpt-4o-mini"  # OpenAI's protocol
        given = ProviderConfig(provider="gemini", model_name="gemini-2.5-pro")
        assert given.model_name == "gemini-2.5-pro"

    def test_base_url_sanitization(self):
        cfg = ProviderConfig(
            provider=ProviderType.OLLAMA,
            base_url="http://localhost:11434/"
        )
        assert cfg.base_url == "http://localhost:11434"

    def test_rag_config_validation(self):
        rag_cfg = RAGConfig()
        assert rag_cfg.chunk_size == 1000
        assert rag_cfg.chunk_overlap == 200
        assert rag_cfg.top_k == 8
        assert rag_cfg.adherence_score == 0.5


class TestConnectorFactory:
    """Tests for connector factory instantiation across providers."""

    def test_gemini_factory(self):
        cfg = ProviderConfig(provider=ProviderType.GEMINI, api_key="fake-key")
        llm = ConnectorFactory.get_llm_connector(cfg)
        emb = ConnectorFactory.get_embedding_connector(cfg)
        assert isinstance(llm, GeminiChatConnector)
        assert isinstance(emb, GeminiEmbeddingConnector)
        assert llm._llm_type == "gemini-genai-v2"

    def test_ollama_factory(self):
        cfg = ProviderConfig(
            provider=ProviderType.OLLAMA,
            model_name="llama3.2:latest",
            embedding_model="nomic-embed-text:latest"
        )
        llm = ConnectorFactory.get_llm_connector(cfg)
        emb = ConnectorFactory.get_embedding_connector(cfg)
        assert isinstance(llm, OllamaChatConnector)
        assert isinstance(emb, OllamaEmbeddingConnector)
        assert llm._llm_type == "ollama-local"
        assert emb.base_url == "http://localhost:11434"

    def test_openai_factory(self):
        cfg = ProviderConfig(provider=ProviderType.OPENAI, api_key="sk-fake")
        llm = ConnectorFactory.get_llm_connector(cfg)
        emb = ConnectorFactory.get_embedding_connector(cfg)
        assert isinstance(llm, OpenAIChatConnector)
        assert isinstance(emb, OpenAIEmbeddingConnector)
        assert llm._llm_type == "openai-chat"

    def test_mistral_factory(self):
        cfg = ProviderConfig(provider=ProviderType.MISTRAL, api_key="fake-key")
        llm = ConnectorFactory.get_llm_connector(cfg)
        emb = ConnectorFactory.get_embedding_connector(cfg)
        assert isinstance(llm, MistralChatConnector)
        assert isinstance(emb, MistralEmbeddingConnector)
        assert llm._llm_type == "mistral-chat"

    def test_create_connectors_convenience(self):
        llm, emb = ConnectorFactory.create_connectors(
            provider="ollama",
            model_name="mistral:latest",
            embedding_model="bge-m3:latest"
        )
        assert isinstance(llm, OllamaChatConnector)
        assert isinstance(emb, OllamaEmbeddingConnector)
        assert llm.config.model_name == "mistral:latest"


class TestOllamaConnectorResilience:
    """Tests failure resilience when Ollama server is unreachable."""

    def test_ollama_unreachable_graceful_fail(self):
        cfg = ProviderConfig(
            provider=ProviderType.OLLAMA,
            base_url="http://127.0.0.1:9999",  # Unused port
            timeout_seconds=1.0,
        )
        llm = OllamaChatConnector(config=cfg)
        result = llm._generate([HumanMessage(content="Hello")])
        assert len(result.generations) == 1
        output_text = result.generations[0].message.content
        assert "Error" in output_text or "Connection" in output_text

    def test_ollama_lists_no_model_when_unreachable(self):
        """No list is answered in the server's place: Settings offers the declared models then, and knows that the
        list is not the server's. Before, a built-in list was answered, which the page took for the server's own."""
        cfg = ProviderConfig(
            provider=ProviderType.OLLAMA,
            base_url="http://127.0.0.1:9999",
        )
        llm = OllamaChatConnector(config=cfg)
        assert llm.get_available_models() == []

    def test_ollama_lists_the_models_its_server_holds(self, monkeypatch):
        import httpx

        held = {"models": [{"name": "phi-example:14b"}, {"name": ""}, {"name": "llama3.2:latest"}]}
        answers = [httpx.Response(200, json=held), httpx.Response(200, json={"models": []}), httpx.Response(500)]
        client = httpx.Client
        monkeypatch.setattr(
            httpx, "Client", lambda **how: client(transport=httpx.MockTransport(lambda request: answers.pop(0)))
        )
        cfg = ProviderConfig(provider=ProviderType.OLLAMA, base_url="http://ollama.example:11434")
        llm = OllamaChatConnector(config=cfg)
        assert llm.get_available_models() == ["phi-example:14b", "llama3.2:latest"]
        assert llm.get_available_models() == []  # a server that holds no model
        assert llm.get_available_models() == []  # an answer that is not a list
        assert answers == []

    @pytest.mark.parametrize(
        ("status", "said"), [(500, "500 Internal Server Error"), (404, "404 Not Found"), (599, "599")]
    )
    @pytest.mark.parametrize("body", REPLIES)
    def test_ollama_error_reply_reaches_the_user_and_not_the_log(self, monkeypatch, caplog, status, said, body):
        """An Ollama server's error reply can repeat what it was sent, and a prompt holds passages of documents
        and values of the data. The connector wrote the reply whole into the server's log: the log now gets the
        status with its standard phrase, never the words the server wrote beside it, and the user who asked
        still reads the reply. A reply that is not JSON is tried too: what hides an exception's values hides
        what is quoted, and such a reply quotes nothing."""
        import httpx

        reply = httpx.Response(status, text=body, extensions={"reason_phrase": b"PX007 is too long"})
        client = httpx.Client
        monkeypatch.setattr(
            httpx, "Client", lambda **how: client(transport=httpx.MockTransport(lambda request: reply))
        )
        cfg = ProviderConfig(provider=ProviderType.OLLAMA, base_url="http://ollama.example:11434")
        with caplog.at_level(logging.DEBUG):
            result = OllamaChatConnector(config=cfg)._generate([HumanMessage(content="Hello")])
        assert ECHO in result.generations[0].message.content
        # the connector's own lines: the HTTP library's logger is not the application's
        logged = [r.getMessage() for r in caplog.records if r.name == "manage.rag.providers.ollama"]
        assert f"Ollama answered HTTP {said}" in logged
        assert not any("PX007" in line or "eGFR" in line for line in logged)

    def test_ollama_error_reply_reaches_the_user_without_api_keys(self, monkeypatch):
        """The Documents chat shows the connector's answer as it is, so the connector alone hides a key that a
        reply quotes (a gateway in front of the server, naming the header it refused)."""
        import httpx

        body = "the gateway refused x-api-key: zq-made-up-value for this model"
        client = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **how: client(transport=httpx.MockTransport(lambda request: httpx.Response(401, text=body))),
        )
        cfg = ProviderConfig(provider=ProviderType.OLLAMA, base_url="http://ollama.example:11434")
        answer = OllamaChatConnector(config=cfg)._generate([HumanMessage(content="Hello")]).generations[0]
        assert "Ollama HTTP 401: the gateway refused x-api-key: [redacted] for this model" in answer.message.content
        assert "zq-made-up-value" not in answer.message.content

    @pytest.mark.parametrize("body", [*REPLIES, pytest.param(f"the model's input is too long: {ECHO}", id="an apostrophe")])
    def test_ollama_embedding_error_reply_reaches_the_user_and_not_the_log(self, monkeypatch, caplog, body):
        """An embedding request carries passages of the documents (at a start) or the user's question (at a
        search), and a server's error reply can repeat them. The connector raises with the reply, which a start
        shows to the user who asked; every log line writes that exception without what it quotes, so the reply
        is quoted: in plain text or as a page it was written whole."""
        import httpx

        client = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **how: client(transport=httpx.MockTransport(lambda request: httpx.Response(400, text=body))),
        )
        cfg = ProviderConfig(provider=ProviderType.OLLAMA, base_url="http://ollama.example:11434")
        embedder = OllamaEmbeddingConnector(config=cfg)
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(RuntimeError) as question:
                embedder.embed_query("the eGFR of participant PX007")
            with pytest.raises(RuntimeError) as passages:
                embedder.embed_documents(["participant PX007, eGFR 41, visit 3"])
        for raised in (question, passages):
            assert ECHO in str(raised.value)  # what a start shows the user who asked
            assert exception_said(raised.value).startswith("RuntimeError: Ollama embedding failed (400): ")
            assert "PX007" not in exception_said(raised.value) and "eGFR" not in exception_said(raised.value)
        logged = [r.getMessage() for r in caplog.records if r.name == "manage.rag.providers.ollama"]
        assert len(logged) == 2 and all("Ollama embedding failed (400)" in line for line in logged)
        assert not any("PX007" in line or "eGFR" in line for line in logged)

    def test_ollama_embedding_error_reply_is_shown_without_api_keys(self, monkeypatch):
        """The reply is shown in quotes, and a reply that holds both kinds of quote has its own single quotes
        escaped by the quoting; a key field written in them is then no longer read as one. So the keys are hidden
        first, and the user who started the engine reads the reply without them."""
        import httpx

        body = "{'x-api-key': 'zq-made-up-value'} refused \"" + ECHO + '"'
        client = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **how: client(transport=httpx.MockTransport(lambda request: httpx.Response(400, text=body))),
        )
        cfg = ProviderConfig(provider=ProviderType.OLLAMA, base_url="http://ollama.example:11434")
        embedder = OllamaEmbeddingConnector(config=cfg)
        with pytest.raises(RuntimeError) as question:
            embedder.embed_query("the eGFR of participant PX007")
        with pytest.raises(RuntimeError) as passages:
            embedder.embed_documents(["participant PX007, eGFR 41, visit 3"])
        for raised in (question, passages):
            assert "zq-made-up-value" not in str(raised.value)
            assert "[redacted]" in str(raised.value) and ECHO in str(raised.value)
            assert "PX007" not in exception_said(raised.value) and "zq-made-up" not in exception_said(raised.value)


class TestPDFDocumentLoader:
    """Tests for native pypdf loader."""

    def test_nonexistent_path_returns_empty(self):
        loader = PDFDocumentLoader("non_existent_folder_xyz_123")
        docs = loader.load()
        assert docs == []

    def test_non_pdf_file_returns_empty(self, tmp_path):
        txt_file = tmp_path / "sample.txt"
        txt_file.write_text("Hello world", encoding="utf-8")
        loader = PDFDocumentLoader(txt_file)
        docs = loader.load()
        assert docs == []

    def test_a_page_names_its_file_never_its_folder(self, tmp_path, monkeypatch):
        """The source travels with every passage, to the index (a Qdrant server) and the prompts: the folder names the
        user's account and the server's layout."""
        from types import SimpleNamespace

        import manage.rag.document_loader as loader_module

        pdf = tmp_path / "users" / "alice" / "documents" / "Smith_J.pdf"
        pdf.parent.mkdir(parents=True)
        pdf.write_bytes(b"%PDF-1.4")
        page = SimpleNamespace(extract_text=lambda: "eGFR falls with age.")
        monkeypatch.setattr(loader_module, "PdfReader", lambda path: SimpleNamespace(pages=[page]))
        docs = PDFDocumentLoader(pdf.parent).load_single_pdf(str(pdf))
        assert [d.metadata["source"] for d in docs] == ["Smith_J.pdf"]
        assert "alice" not in str(docs[0].metadata)
