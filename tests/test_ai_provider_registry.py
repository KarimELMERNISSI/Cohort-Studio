"""The AI providers as a connector family (M5b): declared without langchain or an SDK, so that the registry and its
contract run without the optional 'ai' group; the declarations say what the lists they replace said."""

import pytest

from core.registry import Availability
from manage.rag.providers import AI_PROVIDERS
from tests import connector_contract as contract

NAMES = ("ollama", "gemini", "openai", "mistral", "anthropic")


def test_the_stored_names_never_change() -> None:
    # kept in the users' preferences (ai_provider, ai_claude_embedding_provider, the models by provider)
    contract.check_names(AI_PROVIDERS, NAMES)
    assert AI_PROVIDERS.valid() == ("auto", *NAMES)


def test_the_registry_keeps_the_connector_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    contract.check_availability(AI_PROVIDERS, monkeypatch)
    contract.check_classes(AI_PROVIDERS)
    contract.check_precedence(AI_PROVIDERS)
    contract.check_unknown_setting(AI_PROVIDERS)
    contract.check_unknown_names(AI_PROVIDERS)


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("ollama", "langchain_core"),
        ("gemini", "google.genai"),
        ("openai", "openai"),
        ("mistral", "openai"),
        ("anthropic", "anthropic"),
    ],
)
def test_a_missing_package_names_its_group(
    name: str, module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract.check_missing_package(AI_PROVIDERS, name, module, monkeypatch)


def test_listing_the_providers_loads_neither_langchain_nor_an_sdk() -> None:
    contract.check_light(
        "manage.rag.providers:AI_PROVIDERS",
        never_loaded=("langchain_core", "google.genai", "anthropic", "openai", "streamlit"),
    )


def test_each_provider_declares_what_the_application_needs() -> None:
    for name in NAMES:
        provider = AI_PROVIDERS.get(name)
        assert provider.chat_models and provider.chat_connector.count(":") == 1, name
        assert provider.cloud == (provider.key_variable is not None), name
        assert provider.cloud == (provider.api_base or "").startswith("https://"), name
        assert (provider.embedding_connector is None) == (not provider.embeds()), name
    embedders = [name for name in NAMES if AI_PROVIDERS.get(name).embeds()]
    assert embedders == [
        "ollama",
        "gemini",
        "openai",
        "mistral",
    ]  # Claude answers; another provider embeds
    assert [name for name in NAMES if not AI_PROVIDERS.get(name).cloud] == ["ollama"]
    assert (
        AI_PROVIDERS.select(check=lambda name: Availability(True)).chosen == "ollama"
    )  # local first


def test_the_declarations_keep_what_users_and_settings_rely_on() -> None:
    """The lists the declarations replaced (golden test of 168ad63), pinned: the defaults are the first of each list,
    the settings that hold the keys keep their names, and the consent and the embedding fall-back depend on them."""
    pins = {
        name: (p.cloud, p.key_variable, p.chat_models[0], p.embedding_models[:1])
        for name in NAMES
        for p in [AI_PROVIDERS.get(name)]
    }
    assert pins == {
        "ollama": (False, None, "llama3.2:latest", ("nomic-embed-text:latest",)),
        "gemini": (True, "GOOGLE_API_KEY", "gemini-3.8-flash", ("models/gemini-embedding-2",)),
        "openai": (True, "OPENAI_API_KEY", "gpt-4o-mini", ("text-embedding-3-small",)),
        "mistral": (True, "MISTRAL_API_KEY", "mistral-small-latest", ("mistral-embed",)),
        "anthropic": (True, "ANTHROPIC_API_KEY", "claude-fable-5-1", ()),
    }


def test_the_readers_go_through_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from manage.ai_payload import local_providers, provider_label, recipient
    from manage.rag.providers import cloud_providers, embedding_providers, server_key

    assert cloud_providers() == {"gemini", "openai", "mistral", "anthropic"}
    assert local_providers() == {"ollama"}
    assert embedding_providers() == ("ollama", "gemini", "openai", "mistral")
    assert provider_label("anthropic") == "Anthropic Claude" and provider_label("zz9") == "zz9"
    assert (
        recipient("custom", None, None) == "custom"
    )  # a provider not declared local needs the confirmation
    monkeypatch.setenv("MISTRAL_API_KEY", "planted-mistral-key")
    assert server_key("Mistral") == "planted-mistral-key" and server_key("ollama") is None


def test_the_server_s_provider_is_a_preselection(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CMP_AI_PROVIDER: local Ollama by default; a provider named in any case; a value that names none is refused
    (start-up stops on it first), and a provider that cannot run here gives the local default and says why, never
    with the value (a pasted key?)."""
    import logging

    from manage.rag.providers import default_provider, provider_setting, select_provider
    from utils import settings as cfg

    def server(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv("CMP_AI_PROVIDER", raising=False)
        else:
            monkeypatch.setenv("CMP_AI_PROVIDER", value)
        cfg.reset_settings()

    # the setting as the selection reads it, whatever is installed
    server(None)
    assert provider_setting() == "auto"
    server(" Mistral ")
    assert provider_setting() == "mistral"
    server("sk-pasted-by-mistake")
    with pytest.raises(cfg.SettingsError, match="CMP_AI_PROVIDER is not an AI provider") as refused:
        provider_setting()
    assert "sk-pasted" not in str(refused.value)
    # the choice, every provider able to run (the minimal install has none)
    monkeypatch.setattr(AI_PROVIDERS, "availability", lambda name: Availability(True))
    server(None)
    assert default_provider() == "ollama"
    server(" Mistral ")
    assert default_provider() == "mistral"
    chosen = select_provider(preference="gemini")
    assert (chosen.chosen, chosen.source) == ("gemini", "preference")
    assert select_provider(session="anthropic", preference="gemini").chosen == "anthropic"
    # a provider that cannot run here: the local default, said
    caplog.clear()
    monkeypatch.setattr(
        AI_PROVIDERS,
        "availability",
        lambda name: Availability(name == "ollama", "openai is not installed", "ai"),
    )
    with caplog.at_level(logging.WARNING):
        assert default_provider() == "ollama"
    assert "`mistral` is not available here" in caplog.text
    # none can run here: Ollama named all the same, never a cloud provider nobody chose
    monkeypatch.setattr(
        AI_PROVIDERS, "availability", lambda name: Availability(False, "not installed", "ai")
    )
    assert default_provider() == "ollama"
    cfg.reset_settings()


def test_the_default_models_are_declared_in_one_place() -> None:
    """The factory, the engine (which names the index after the embedding model) and a provider's configuration read
    the same defaults: the first models each provider declares; a custom endpoint, OpenAI's."""
    from manage.rag.providers import default_models

    assert default_models("ollama") == ("llama3.2:latest", "nomic-embed-text:latest")
    assert default_models("gemini") == ("gemini-3.8-flash", "models/gemini-embedding-2")
    # Claude has no embedding API: local Ollama embeds for it, unless another provider is given
    assert default_models("anthropic") == ("claude-fable-5-1", "nomic-embed-text:latest")
    assert default_models("anthropic", "openai") == ("claude-fable-5-1", "text-embedding-3-small")
    assert default_models("custom") == ("gpt-4o-mini", "text-embedding-3-small")
    with pytest.raises(LookupError):
        default_models("cohere")


def test_a_providers_own_list_takes_the_place_of_the_declared_models() -> None:
    """Settings offers what the provider lists for the key and nothing else: a declared model it does not list
    would be refused at the first question. The declared models it lists come first, in the declared order, so
    that the default is one of them; without a list, the declared models."""
    from manage.rag.providers import declared, offered_models

    models = list(declared("gemini").chat_models)
    assert offered_models("gemini") == models
    assert offered_models("gemini", None) == models and offered_models("gemini", []) == models
    kept, other = (
        models[2],
        "gemini-9.9-example",
    )  # one declared model the provider lists, one it adds
    assert offered_models("gemini", [other, models[-1], kept, other]) == [kept, models[-1], other]
    assert offered_models("gemini", [other]) == [
        other
    ]  # no declared model is served: none is offered
    assert offered_models("gemini", tuple(reversed(models))) == models  # the declared order
    assert offered_models("custom", ["their-model"]) == [
        "their-model"
    ]  # OpenAI's declaration serves it
    with pytest.raises(LookupError):
        offered_models("cohere", ["command"])


def test_a_cloud_connector_lists_its_models_exactly_when_its_provider_declares_it() -> None:
    """``lists_models`` makes Settings ask a cloud provider which chat models the key may use: its chat connector
    answers (listed_models), and no other cloud connector does (the base one gives None: the declared models).
    Ollama's list is read from its server, by get_available_models."""
    pytest.importorskip("langchain_core", reason="the connectors need the optional 'ai' group")
    import importlib

    from manage.rag.base import BaseLLMConnector

    for name in NAMES:
        declaration = AI_PROVIDERS.get(name)
        if not declaration.cloud:
            continue
        module, cls = declaration.chat_connector.split(":")
        connector = getattr(importlib.import_module(module), cls)
        lists = connector.listed_models is not BaseLLMConnector.listed_models
        assert lists == declaration.lists_models, name


def test_a_connector_reads_files_exactly_when_its_provider_declares_it() -> None:
    """``sends_files`` routes Document insight and writes the consent notice: the chat connector of a provider that
    declares it reads files (read_document), and no other does (the base one raises, so nothing is sent)."""
    pytest.importorskip("langchain_core", reason="the connectors need the optional 'ai' group")
    import importlib

    from manage.rag.base import BaseLLMConnector
    from manage.rag.providers import file_readers

    for name in NAMES:
        declaration = AI_PROVIDERS.get(name)
        module, cls = declaration.chat_connector.split(":")
        connector = getattr(importlib.import_module(module), cls)
        reads = connector.read_document is not BaseLLMConnector.read_document
        assert reads == declaration.sends_files, name
    assert file_readers() == {"gemini"}


def test_the_factory_refuses_a_provider_it_does_not_offer() -> None:
    pytest.importorskip("langchain_core", reason="the connectors need the optional 'ai' group")
    from manage.rag import ConnectorFactory

    with pytest.raises(
        ValueError
    ):  # before, an unknown name became Gemini, a cloud provider nobody chose
        ConnectorFactory.create_connectors(provider="zz9-cloud")
    llm, embeddings = ConnectorFactory.create_connectors(provider="anthropic", api_key="k")
    assert type(llm).__name__ == "ClaudeChatConnector"
    assert (
        type(embeddings).__name__ == "OllamaEmbeddingConnector"
    )  # Claude's documents: local Ollama by default
