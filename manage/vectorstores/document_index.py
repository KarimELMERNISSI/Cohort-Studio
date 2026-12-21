"""
Engine-agnostic document index used by the RAG code.

:class:`DocumentIndex` wraps a :class:`~manage.vectorstores.base.BaseVectorIndex` and the embedding
model. It exposes the LangChain vector-store calls the application uses (``similarity_search``,
``max_marginal_relevance_search``, ``as_retriever``), so the RAG code is identical whatever the
engine. Filtering by document is expressed as a list of sources.

A chunk is stored under its document's name, never its path on the server: a Qdrant server receives the index, and
the path names the user's account and the server's folders. A filter sent to a server names documents only; a local
index built by an earlier version, which stored paths, is matched by path too (the paths stay on this machine).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores.utils import maximal_marginal_relevance
from pydantic import ConfigDict

from core.workspace import file_name_of

from .base import (
    SEARCH_REFUSED,
    BaseVectorIndex,
    ChunkRow,
    DocumentStamp,
    Hit,
    IndexChanged,
    IndexManifest,
    PlaceHold,
    VectorStoreError,
)

ProgressCallback = Callable[[int, int], None]  # (chunks done, chunks total)


def _matching(sources: list[str] | None, *, remote: bool = False) -> list[str] | None:
    """
    The sources a filter matches: by the document's name, and on this machine also as given (a local index built by
    an earlier version stored paths). A server is sent names only: an index there named after the account, the only
    kind that held paths, is never reused.
    """
    if not sources:
        return sources
    names = {name for source in sources if (name := file_name_of(source))}
    if remote:
        # documents were asked for: none named is none found (no name holds a slash), never all of them
        return sorted(names) or ["/"]
    return sorted({*sources, *names})


def _named(document: Document) -> Document:
    """The chunk as the index stores it: its source is its document's name, never a path."""
    metadata = dict(document.metadata or {})
    if metadata.get("source"):
        metadata["source"] = file_name_of(metadata["source"]) or "Unknown"
    return Document(page_content=document.page_content, metadata=metadata)


def _page(value: Any) -> int:
    try:
        return int(value)
    except TypeError, ValueError:
        return -1


def chunk_id(document: Document, position: int) -> str:
    """Stable identifier of a chunk: same document, page, position and text give the same id."""
    md = document.metadata or {}
    key = f"{md.get('source', '')}|{md.get('page', '')}|{position}|{document.page_content}"
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()


def _to_document(hit: Hit) -> Document:
    return Document(page_content=hit.text, metadata={**hit.metadata, "score": round(hit.score, 4)})


class DocumentIndex:
    """Chunks of the user's documents in the selected engine, searched with the selected embedding model."""

    def __init__(self, backend: BaseVectorIndex, embeddings: Embeddings) -> None:
        self.backend = backend
        self.embeddings = embeddings
        # the manifest of this index as the start of the engine that answers from it left it, read while that start
        # held the place (None: no engine answers from it, as in Settings and in tests). Each search compares the
        # manifest with it, and so does the engine's own look (RAGManager.stop_if_index_changed)
        self.answers_for: IndexManifest | None = None

    # ------------------------------------------------------------------ information

    @property
    def engine(self) -> str:
        return self.backend.engine.value

    @property
    def location(self) -> str:
        return self.backend.location

    @property
    def manifest(self) -> IndexManifest | None:
        return self.backend.manifest()

    def count(self) -> int:
        return self.backend.count()

    def changed(self) -> bool:
        """
        Whether this index is no longer the one its engine was started on (``answers_for``): a start in another tab
        or session rebuilt it, is rebuilding it or left it half-way, or its manifest is gone or cannot be read.
        Read in the workspace, from the manifest that every start writes before it empties the index: no request is
        made. False for an index no engine answers from.
        """
        return self.answers_for is not None and self.manifest != self.answers_for

    def _refuse_if_changed(self) -> None:
        """Raise :class:`~manage.vectorstores.base.IndexChanged` when the index has changed (:meth:`changed`)."""
        if self.changed():
            raise IndexChanged(SEARCH_REFUSED)

    # ------------------------------------------------------------------ building

    @contextmanager
    def building(self) -> Iterator[PlaceHold]:
        """
        Hold this place's index for one start (:class:`~manage.vectorstores.base.PlaceHold`), and give the hold.
        While another start holds it, this one is refused at once with
        :class:`~manage.vectorstores.base.IndexBusy`, and changes neither the index nor its manifest. The engine
        takes its hold at its first look at the place instead, before it has made this index.

        A start's decision to reuse the index is held too: read while another start empties the index, a manifest
        still whole would be reused. The place is let go however the start ends, a failure or Streamlit stopping the
        run included.
        """
        with PlaceHold(self.backend.manifest_dir) as hold:
            yield hold

    def _embed(self, texts: list[str], retries: int, first: int) -> list[list[float]]:
        last: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                vectors = self.embeddings.embed_documents(texts)
                if len(vectors) != len(texts):
                    raise VectorStoreError(
                        f"{len(vectors)} vectors returned for {len(texts)} chunks"
                    )
                return vectors
            except Exception as exc:  # rate limits and transient network errors
                last = exc
                time.sleep(min(1.0 * attempt, 5.0))
        raise VectorStoreError(
            f"Embedding failed for chunks {first + 1}-{first + len(texts)} after {retries} attempts: {last}"
        )

    def _start_over(self, dim: int, embedding_label: str) -> None:
        """
        An empty index in place of the earlier one, under a manifest that reads unfinished until the build ends.

        A start reuses an index on the word of its manifest. So the earlier manifest stops naming its documents
        before the index is emptied, and the new one names them only once every chunk is stored (:meth:`build`): a
        build that fails or is cut short in between leaves an index that no start reuses, whatever it then holds.
        This holds for one build of a place at a time, which a hold of the place keeps within one server process: no
        build runs outside one (:meth:`build`).

        The manifest is kept, not deleted, because it says where the index is: on a Qdrant server it is this
        workspace's word that it built a collection there (``QdrantIndex`` reads it to find an index an earlier
        version named after the account), and Settings reads it to name a server that is no longer offered. For
        the same reason none is written before the first index of a place exists: written earlier, it would make
        the engine take a collection named after the account, perhaps another installation's, for its own, and
        delete it.
        """
        earlier = self.manifest
        if earlier is not None:
            self.backend.write_manifest(earlier.emptied())
        self.backend.reset(dim)
        self.backend.write_manifest(
            IndexManifest(
                engine=self.engine,
                embedding=embedding_label,
                dim=dim,
                chunks=0,
                location=self.location,  # after the reset: a Qdrant server's new collection
                complete=False,
            )
        )

    def build(
        self,
        chunks: Sequence[Document],
        *,
        embedding_label: str,
        documents: Sequence[DocumentStamp] = (),
        batch_size: int = 16,
        pause: float = 0.0,
        retries: int = 3,
        progress: ProgressCallback | None = None,
        hold: PlaceHold | None = None,
    ) -> IndexManifest:
        """
        Embed every chunk and replace the index; returns (and stores) the manifest.

        ``documents`` are the documents the chunks come from, each as it was when it was read: the manifest names
        them once the last chunk is stored, and reads unfinished until then (:meth:`_start_over`). Without them
        the manifest names no document, and no start reuses the index for a selection. A build that fails before
        its first chunks are embedded changes nothing: the earlier index and its manifest stay whole.

        ``hold`` is the hold of the start that builds, which must hold this place until the build ends: one of
        another place, or let go, is refused before anything is sent. Without one the build holds its place for its
        own length, and is refused with IndexBusy while another start holds it. No build runs outside a hold of its
        place, so two builds of one place never run at once in this process.
        """
        # worked out before the first chunk is embedded: an argument that is not a list of stamps sends nothing
        stamps = tuple(sorted(documents))
        if not all(isinstance(stamp, DocumentStamp) for stamp in stamps):
            raise TypeError("documents: one DocumentStamp per document the chunks come from")
        with self.building() if hold is None else nullcontext(hold) as held:
            if not held.holds(self.backend.manifest_dir):
                raise ValueError("hold: a hold of this index's place, held until the build ends")
            return self._fill(chunks, embedding_label, stamps, batch_size, pause, retries, progress)

    def _fill(
        self,
        chunks: Sequence[Document],
        embedding_label: str,
        stamps: tuple[DocumentStamp, ...],
        batch_size: int,
        pause: float,
        retries: int,
        progress: ProgressCallback | None,
    ) -> IndexManifest:
        """The body of :meth:`build`, while its place is held."""
        names = tuple(sorted({stamp.name for stamp in stamps}))
        total = len(chunks)
        dim: int | None = None
        for start in range(0, total, batch_size):
            batch = [_named(chunk) for chunk in chunks[start : start + batch_size]]
            vectors = self._embed([c.page_content for c in batch], retries, start)
            if dim is None:
                dim = len(vectors[0])
                self._start_over(dim, embedding_label)
            self.backend.add(
                [
                    ChunkRow(
                        id=chunk_id(doc, start + i),
                        text=doc.page_content,
                        vector=list(map(float, vec)),
                        source=str((doc.metadata or {}).get("source", "")),
                        page=_page((doc.metadata or {}).get("page")),
                        metadata=dict(doc.metadata or {}),
                    )
                    for i, (doc, vec) in enumerate(zip(batch, vectors, strict=True))
                ]
            )
            if progress:
                progress(min(start + len(batch), total), total)
            if pause:
                time.sleep(pause)
        if dim is None:  # no text at all: an empty index of the right dimension
            dim = len(self.embeddings.embed_query("dimension probe"))
            self._start_over(dim, embedding_label)
        self.backend.optimize()
        manifest = IndexManifest(
            engine=self.engine,
            embedding=embedding_label,
            dim=dim,
            chunks=self.backend.count(),
            documents=names,
            location=self.location,
            stamps=stamps,
        )
        self.backend.write_manifest(manifest)  # complete: every chunk is stored
        return manifest

    def check_compatible(self, embedding_label: str) -> IndexManifest:
        """
        Refuse to reuse an index built with another embedding model (its vectors are not comparable), and one that
        no manifest describes or that a build left unfinished: nothing says what such an index holds. Returns the
        manifest of the index it lets a start reuse.
        """
        manifest = self.manifest
        if manifest is None or not manifest.complete:
            raise VectorStoreError("No index to reuse yet: build it from your documents.")
        if manifest.embedding != embedding_label:
            raise VectorStoreError(
                f"The existing {manifest.engine} index was built with {manifest.embedding} "
                f"({manifest.dim} dimensions); the selected embedding model is {embedding_label}. "
                "Rebuild the index (turn off 'Reuse the existing index')."
            )
        return manifest

    # ------------------------------------------------------------------ searching
    #
    # What a search finds goes to the engine's chat model. An index whose engine runs (``answers_for``) is looked at
    # before the query, so that a changed one is sent nothing, not even the question to embed, and again after it:
    # a start writes the manifest of an emptied index before it empties the index, so a query that read anything
    # another start stored finds the manifest changed once it has run. A query that fails is looked at again too: a
    # start that empties the index under it (LanceDB drops the table, Qdrant deletes the collection) makes it fail
    # with the store's own error. Either way the search raises IndexChanged, and gives nothing it found.

    def _query(self, vector: list[float], k: int, sources: list[str] | None) -> list[Hit]:
        """The query between a search's two looks: what it found, once the index is known not to have changed."""
        try:
            hits = self.backend.query(vector, k, sources)
        except Exception:
            # emptied under the query by another start: its refusal, without the store's error, whose words (a path
            # of the index among them) a traceback of the refusal would show
            if self.changed():
                raise IndexChanged(SEARCH_REFUSED) from None
            raise
        self._refuse_if_changed()
        return hits

    def similarity_search(
        self, query: str, k: int = 4, sources: list[str] | None = None, **kwargs: Any
    ) -> list[Document]:
        """The ``k`` chunks nearest to ``query``; an index that changed since its engine started is refused."""
        self._refuse_if_changed()
        sources = _matching(sources, remote=self.backend.remote)
        vector = self.embeddings.embed_query(query)
        return [_to_document(h) for h in self._query(vector, k, sources)]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        sources: list[str] | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Relevant and diverse chunks: the ``k`` best of the ``fetch_k`` nearest, penalising near-duplicates. An index
        that changed since its engine started is refused."""
        self._refuse_if_changed()
        sources = _matching(sources, remote=self.backend.remote)
        vector = self.embeddings.embed_query(query)
        hits = self._query(vector, max(fetch_k, k), sources)
        candidates = [h for h in hits if h.vector is not None]
        if len(candidates) <= k or len(candidates) != len(hits):
            return [_to_document(h) for h in hits[:k]]
        picked = maximal_marginal_relevance(
            np.asarray(vector, dtype=float),
            [h.vector for h in candidates],
            lambda_mult=lambda_mult,
            k=k,
        )
        return [_to_document(candidates[i]) for i in picked]

    def as_retriever(
        self, search_type: str = "similarity", search_kwargs: dict | None = None, **_: Any
    ):
        kwargs = dict(search_kwargs or {})
        sources = kwargs.pop("sources", None)
        return IndexRetriever(
            index=self,
            search_type=search_type,
            k=int(kwargs.get("k", 4)),
            fetch_k=int(kwargs.get("fetch_k", 20)),
            lambda_mult=float(kwargs.get("lambda_mult", 0.5)),
            sources=sources,
        )


class IndexRetriever(BaseRetriever):
    """LangChain retriever over a :class:`DocumentIndex` (plain similarity or MMR)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any
    search_type: str = "similarity"
    k: int = 4
    fetch_k: int = 20
    lambda_mult: float = 0.5
    sources: list[str] | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self.search_type == "mmr":
            return self.index.max_marginal_relevance_search(
                query,
                k=self.k,
                fetch_k=self.fetch_k,
                lambda_mult=self.lambda_mult,
                sources=self.sources,
            )
        return self.index.similarity_search(query, k=self.k, sources=self.sources)


__all__ = ["DocumentIndex", "IndexRetriever", "chunk_id"]
