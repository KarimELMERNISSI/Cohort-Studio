"""
Library Search Mixin for RAGManager.

The search of the document library that a request of the AI engine makes before it asks the chat model, and
whether that search answered. This is part of the RAGManager class composition pattern: the mixins whose requests
search the library (taxonomy, computed variables) and RAGManager itself share it.
"""

import logging
import threading
from collections.abc import Callable
from typing import Any

from utils.logging_config import exception_said

logger = logging.getLogger(__name__)

# what a page shows under suggestions drawn without the document library (LibrarySearchMixin.library_searched)
LIBRARY_NOT_SEARCHED = "Your document library was not searched for these suggestions."
# and above a taxonomy generated without it: the page's working object, kept and saved, not suggestions
TAXONOMY_NOT_SEARCHED = "Your document library was not searched when this taxonomy was generated."
# AI quality's own search of the library, which gives the judge its context: without it nothing is scored
NOT_SCORED = (
    "Your document library could not be searched, so nothing was scored or recorded. Run the evaluation again; "
    "if it fails again, ask a CohortStudio administrator: the server's log names the error."
)


def passage_texts(docs: list[Any]) -> str:
    """The passages of a search one after the other, without their documents' names: what the requests about the
    dataset's variables put in their prompt."""
    return "\n\n".join(d.page_content for d in docs)


class LibrarySearchMixin:
    """
    What the engine's requests share when they search the document library.

    A search that is refused (the index changed since the engine started) or that fails (the embedding provider, the
    vector database) does not stop a request: the chat model is asked without passages. The engine records it in
    ``library_searched``, which the page reads right after its request to say so under what it shows.

    Methods:
        - _library_passages
    """

    # the document index of the running engine (RAGManager sets it at each start and stop)
    vector_store: Any

    @property
    def library_searched(self) -> bool | None:
        """Whether the search of the document library that this thread's last request made answered; None before any
        search, and after a request that was stopped before its search.

        It is kept for each thread. When the user touches a page while a request runs, Streamlit runs the page again
        at once, in a thread of its own; the first request goes on beside it, on the same engine, until its next look
        at the page, and what its search did must not be read as the next request's.
        """
        return getattr(self.__dict__.get("_searches"), "answered", None)

    @library_searched.setter
    def library_searched(self, answered: bool | None) -> None:
        self.__dict__.setdefault("_searches", threading.local()).answered = answered

    def _library_passages(
        self,
        query: str,
        request: str,
        joined: Callable[[list[Any]], str] = passage_texts,
        k: int = 5,
    ) -> str | None:
        """The library's ``k`` passages for ``query`` as ``joined`` writes them for a prompt, or None when the
        search was refused or failed.

        ``library_searched`` is False from the search's start and True once it has answered, so a request that is
        cut short in between never reads as searched. A search that raises is named in the server's log by
        ``request`` (the request in a few words: "the AI suggestions") and by the exception's kind, with the status of
        the reply it stands for or its words, what they quote hidden. The query is not written (it holds column names).
        When the engine was stopped meanwhile, the line says that instead: nothing is wrong with the library.
        """
        self.library_searched = False
        try:
            text = joined(self.vector_store.similarity_search(query, k=k))
        except Exception as e:
            # a stop of the engine took the library from a request that the user has left
            if self.vector_store is None:
                logger.info(
                    "The document library was not searched for %s: the AI engine was stopped",
                    request,
                )
                return None
            # for the administrator the handbook sends the user to: the page says only that the library was not searched
            logger.warning(
                "The search of the document library for %s was refused or failed: %s",
                request,
                exception_said(e),
            )
            return None
        self.library_searched = True
        return text
