"""Fixtures of the page tests."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def listing(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """
    A cloud provider's answer to "which chat models may this key use?", given here: no page test reaches a provider.
    Settings asks it when a key is typed and, with the server's key, once the session has confirmed the provider: a
    made-up key typed in a test was sent to Google, where the AI group is installed. ``models`` holds the answer by
    provider (none: no list); ``asked`` the providers asked, each with the key the engine was given (None: the
    server's key). The page keeps a list an hour and a silence a minute, for every session of the process: both are
    forgotten before each test and after it (a list kept from one test would answer the next one's question, and
    the one after the last page test), and a test forgets them as time would (``an_hour_later``, ``a_minute_later``).
    """
    state = SimpleNamespace(
        models={}, asked=[], a_minute_later=lambda: None, an_hour_later=lambda: None
    )
    try:
        import app_pages.rag_sidebar as page
        from manage.rag_manager import RAGManager
    except ImportError:
        yield state  # without the optional 'ai' group the AI engine's card is not drawn: nothing is asked
        return

    def listed_models(
        self: RAGManager, provider: str, api_key: str | None = None
    ) -> list[str] | None:
        state.asked.append((provider, api_key))
        return state.models.get(provider)

    def an_hour_later() -> None:
        page._listed_models.clear()
        page._discover_cloud_models.clear()

    monkeypatch.setattr(RAGManager, "listed_models", listed_models)
    an_hour_later()
    state.a_minute_later = page._discover_cloud_models.clear
    state.an_hour_later = an_hour_later
    yield state
    an_hour_later()
