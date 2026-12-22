"""Vector-database connector: LanceDB and Qdrant behave the same behind DocumentIndex; engine recommendation."""

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import time
import traceback
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from core.workspace import path_lock
from manage.vectorstores import (
    SEARCH_REFUSED,
    ChunkRow,
    DocumentIndex,
    DocumentStamp,
    IndexBusy,
    IndexChanged,
    IndexManifest,
    MachineProfile,
    Mismatch,
    PlaceHold,
    VectorEngine,
    VectorStoreError,
    being_built,
    embedding_label,
    estimate_chunks,
    index_matches,
    index_mismatch,
    open_index,
    qdrant_embedded_warnings,
    recommend,
)
from manage.vectorstores.qdrant_index import release_clients

DIM = 64


def _stamps(*names: str) -> list[DocumentStamp]:
    """Documents as a start read them: the same stamp for the same name at each call."""
    return [DocumentStamp(name, 1_000 + len(name), 1_765_000_000_000_000_000) for name in names]


class WordHashEmbeddings(Embeddings):
    """Deterministic bag-of-words vectors: texts sharing words point in similar directions."""

    def __init__(self, label: str = "fake:words") -> None:
        self.label = label
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


CHUNKS = [
    Document(
        "Body mass index is weight divided by height squared",
        metadata={"source": "a/bmi.pdf", "page": 1},
    ),
    Document("BMI above 30 defines obesity in adults", metadata={"source": "a/bmi.pdf", "page": 2}),
    Document(
        "eGFR estimates kidney function from serum creatinine",
        metadata={"source": "b/kidney.pdf", "page": 4},
    ),
    Document(
        "Creatinine clearance and eGFR staging of chronic kidney disease",
        metadata={"source": "b/kidney.pdf", "page": 5},
    ),
    Document(
        "Blood pressure targets in hypertension trials",
        metadata={"source": "c/it's bp.pdf", "page": 1},
    ),
    Document(
        "Systolic blood pressure above 140 mmHg is hypertension",
        metadata={"source": "c/it's bp.pdf", "page": 2},
    ),
]


@pytest.fixture(params=[VectorEngine.LANCEDB, VectorEngine.QDRANT], ids=["lancedb", "qdrant"])
def index(request, tmp_path: Path):
    backend = open_index(request.param, base_dir=tmp_path / "vectors", username="alice")
    yield DocumentIndex(backend, WordHashEmbeddings())
    release_clients()


def test_build_count_and_manifest(index: DocumentIndex) -> None:
    progress: list[tuple[int, int]] = []
    documents = _stamps("bmi.pdf", "kidney.pdf", "it's bp.pdf")
    manifest = index.build(
        CHUNKS,
        embedding_label="fake:words",
        documents=documents,
        batch_size=4,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert index.count() == len(CHUNKS) == manifest.chunks
    assert manifest.dim == DIM and manifest.engine == index.engine
    assert progress == [(4, 6), (6, 6)]
    assert index.manifest == manifest  # stored next to the index
    # built to its end: it names its documents, each as it was read, and is reused for these
    assert manifest.complete and manifest.version == 2
    assert manifest.documents == ("bmi.pdf", "it's bp.pdf", "kidney.pdf")
    assert manifest.stamps == tuple(sorted(documents))
    assert index_matches(index.manifest, documents)


def test_search_finds_the_nearest_chunks(index: DocumentIndex) -> None:
    index.build(CHUNKS, embedding_label="fake:words")
    docs = index.similarity_search("kidney function eGFR creatinine", k=2)
    assert {d.metadata["source"] for d in docs} == {"kidney.pdf"}  # stored by name, never by path
    assert docs[0].metadata["page"] in (4, 5) and 0 < docs[0].metadata["score"] <= 1.0


def test_filter_by_document_including_quotes(index: DocumentIndex) -> None:
    index.build(CHUNKS, embedding_label="fake:words")
    only_bp = index.similarity_search("kidney", k=5, sources=["c/it's bp.pdf"])
    assert only_bp and {d.metadata["source"] for d in only_bp} == {"it's bp.pdf"}
    by_name = index.similarity_search("obesity", k=5, sources=["bmi.pdf"])
    assert {d.metadata["source"] for d in by_name} == {"bmi.pdf"}


def test_mmr_and_retriever(index: DocumentIndex) -> None:
    index.build(CHUNKS, embedding_label="fake:words")
    mmr = index.max_marginal_relevance_search("blood pressure hypertension kidney", k=3, fetch_k=6)
    assert len(mmr) == 3 and len({d.page_content for d in mmr}) == 3
    retriever = index.as_retriever(
        search_type="mmr", search_kwargs={"k": 2, "fetch_k": 6, "sources": ["a/bmi.pdf"]}
    )
    docs = retriever.invoke("body mass index obesity")
    assert len(docs) == 2 and all(d.metadata["source"] == "bmi.pdf" for d in docs)


def test_the_index_stores_no_folder_of_a_document(index: DocumentIndex) -> None:
    """A Qdrant server receives the index: a chunk names its document, never the folder it is in on the server."""
    folder = "/srv/cohortstudio/data/users/alice/documents"
    chunks = [
        Document(c.page_content, metadata={**c.metadata, "source": f"{folder}/{c.metadata['source'].split('/')[-1]}"})
        for c in CHUNKS
    ]
    index.build(chunks, embedding_label="fake:words")
    stored = index.similarity_search("kidney blood pressure obesity", k=len(CHUNKS))
    assert len(stored) == len(CHUNKS)
    assert not any("alice" in str(d.metadata) for d in stored)
    assert {d.metadata["source"] for d in stored} == {"bmi.pdf", "kidney.pdf", "it's bp.pdf"}
    # a filter still names a document by its path, as Document insight does
    kidney = index.similarity_search("eGFR", k=5, sources=[f"{folder}/kidney.pdf"])
    assert {d.metadata["source"] for d in kidney} == {"kidney.pdf"}


def test_an_index_built_by_an_earlier_version_is_still_filtered_by_path(index: DocumentIndex) -> None:
    """Its chunks hold the path (a rebuild drops it): a filter by path still finds them."""
    from manage.vectorstores.base import ChunkRow

    embeddings = WordHashEmbeddings()
    index.backend.reset(DIM)
    index.backend.add(
        [
            ChunkRow(
                id=f"old-{i}",
                text=c.page_content,
                vector=embeddings.embed_query(c.page_content),
                source=f"/srv/data/{c.metadata['source']}",
                page=int(c.metadata["page"]),
                metadata={**c.metadata, "source": f"/srv/data/{c.metadata['source']}"},
            )
            for i, c in enumerate(CHUNKS)
        ]
    )
    old = index.similarity_search("eGFR kidney", k=5, sources=["/srv/data/b/kidney.pdf"])
    assert old and {d.metadata["source"] for d in old} == {"/srv/data/b/kidney.pdf"}


def test_reopen_reuse_and_embedding_mismatch(index: DocumentIndex, tmp_path: Path) -> None:
    index.build(CHUNKS, embedding_label="fake:words")
    reopened = DocumentIndex(
        open_index(index.backend.engine, base_dir=tmp_path / "vectors", username="alice"),
        WordHashEmbeddings(),
    )
    assert reopened.count() == len(CHUNKS)
    reopened.check_compatible("fake:words")
    with pytest.raises(VectorStoreError, match="built with fake:words"):
        reopened.check_compatible("ollama:other-model")


def test_rebuild_replaces_the_index(index: DocumentIndex) -> None:
    index.build(CHUNKS, embedding_label="fake:words")
    index.build(CHUNKS[:2], embedding_label="fake:words")
    assert index.count() == 2


def test_embedding_failures_are_reported_not_skipped(index: DocumentIndex) -> None:
    class Failing(WordHashEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("rate limited")

    broken = DocumentIndex(index.backend, Failing())
    with pytest.raises(VectorStoreError, match="Embedding failed for chunks 1-6 after 2 attempts"):
        broken.build(CHUNKS, embedding_label="fake:words", batch_size=10, retries=2)


def test_recommendation_follows_machine_and_library() -> None:
    laptop = MachineProfile(cpu_count=8, memory_gb=16.0, available_gb=8.0, disk_free_gb=200.0)
    rec = recommend(laptop, chunks=5_000)
    assert rec.engine is VectorEngine.LANCEDB and rec.mode == "embedded"
    assert any("Exact search" in r for r in rec.reasons)
    server = recommend(laptop, chunks=5_000, qdrant_server=True)
    assert server.engine is VectorEngine.QDRANT and server.mode == "server"
    tiny_disk = recommend(MachineProfile(4, 4.0, 1.0, 0.01), chunks=200_000)
    assert tiny_disk.warnings and "free on disk" in tiny_disk.warnings[0]
    assert any("approximate (IVF)" in r for r in tiny_disk.reasons)
    big = qdrant_embedded_warnings(MachineProfile(4, 4.0, 1.0, 50.0), chunks=300_000)
    assert any("Qdrant server" in w for w in big) and any(
        "quarter of the free memory" in w for w in big
    )
    assert estimate_chunks([2_500_000]) == 1_000


def test_an_index_is_reused_only_for_the_documents_it_was_built_from() -> None:
    """Reused when it was built, to its end, from exactly these documents as they are now: their names, their
    sizes and their dates. Each other case has its own reason, which the start says as it rebuilds."""
    a, b, c = (DocumentStamp(name, 10 * i, 1_000 * i) for i, name in enumerate(("a.pdf", "b.pdf", "c.pdf"), 1))
    manifest = IndexManifest(
        engine="lancedb", embedding="ollama:x", dim=4, chunks=2, documents=("a.pdf", "b.pdf"), stamps=(a, b),
        built_at="2026-12-01T09:00:00",
    )  # fmt: skip
    assert index_matches(manifest, [b, a]) and index_mismatch(manifest, [b, a]) is None
    assert index_mismatch(manifest, [a]) is Mismatch.CHANGED  # a document was removed from the library
    assert index_mismatch(manifest, [a, b, c]) is Mismatch.CHANGED  # one was added
    # one was replaced under its name: another size, or the same size written at another time
    assert index_mismatch(manifest, [a, replace(b, size=21)]) is Mismatch.CHANGED
    assert index_mismatch(manifest, [a, replace(b, modified_ns=2_001)]) is Mismatch.CHANGED
    assert index_mismatch(None, [a]) is Mismatch.MISSING and not index_matches(None, [a])  # no index yet
    # a build emptied the index and did not reach its end: reused for nothing, not even for no document
    emptied = manifest.emptied()
    assert (emptied.documents, emptied.stamps, emptied.complete, emptied.chunks) == ((), (), False, 0)
    assert emptied.location == manifest.location and emptied.engine == manifest.engine
    # its date is that of the start that empties the index: the start Settings then speaks of
    assert emptied.built_at > manifest.built_at == "2026-12-01T09:00:00"
    assert index_mismatch(emptied, [a, b]) is Mismatch.UNFINISHED
    assert index_mismatch(emptied, []) is Mismatch.UNFINISHED and not index_matches(emptied, [])
    # a start has counted the index: one that holds another number of chunks than its build stored was emptied,
    # cut or added to since, and is not reused; the page, which counts nothing, goes by the manifest alone
    assert index_mismatch(manifest, [a, b], held=2) is None
    assert index_mismatch(manifest, [a, b], held=3) is index_mismatch(manifest, [a, b], held=1) is Mismatch.ALTERED
    assert index_mismatch(manifest, [a], held=3) is Mismatch.CHANGED  # the documents are weighed first
    assert index_mismatch(emptied, [a, b], held=0) is Mismatch.UNFINISHED


def test_an_index_built_before_sizes_and_dates_were_kept_is_not_reused() -> None:
    """An earlier version's manifest names its documents alone: it cannot say that they are still those, so its
    index is rebuilt once. A manifest that names no version is of the first."""
    stored = {"engine": "lancedb", "embedding": "ollama:x", "dim": 4, "chunks": 2, "documents": ["a.pdf"]}
    for earlier in (IndexManifest.from_dict({**stored, "version": 1}), IndexManifest.from_dict(stored)):
        assert earlier.version == 1 and earlier.complete and earlier.stamps == ()
        assert earlier.documents == ("a.pdf",)  # still read: the card counts them
        assert index_mismatch(earlier, _stamps("a.pdf")) is Mismatch.EARLIER
        assert not index_matches(earlier, [])
        # emptied by a build of this version, it is written as this version writes an unfinished one
        left = earlier.emptied()
        assert (left.version, left.complete, left.chunks) == (2, False, 0)
        assert index_mismatch(left, _stamps("a.pdf")) is Mismatch.UNFINISHED


def test_a_manifest_is_read_by_the_keys_and_the_kinds_of_value_it_stores() -> None:
    """The keys are stored: each keeps its kind of value. A later version's key is dropped, and a build reached its
    end only where the file says so: a file of version 2 or later that lacks ``complete`` reads unfinished. A text
    of digits is not a whole number: the file that holds one is no manifest."""
    stored = {"engine": "lancedb", "embedding": "ollama:x", "dim": 4, "chunks": 2, "version": 2, "complete": True}
    for key in ("dim", "chunks", "version"):
        with pytest.raises(TypeError):
            IndexManifest.from_dict(stored | {key: str(stored[key])})
    manifest = IndexManifest.from_dict(stored)
    assert (manifest.dim, manifest.chunks, manifest.version, manifest.complete) == (4, 2, 2, True)
    lacking = IndexManifest.from_dict({key: value for key, value in stored.items() if key != "complete"})
    assert not lacking.complete and index_mismatch(lacking, []) is Mismatch.UNFINISHED
    later = IndexManifest.from_dict(stored | {"version": 3, "digests": ["0f"]})
    assert later.version == 3 and later.complete and index_mismatch(later, []) is None


def test_the_embedding_model_is_named_in_one_place() -> None:
    """The engine builds an index under this name and Settings reads it there: "<provider>:<model>"."""
    assert embedding_label("ollama", "nomic-embed-text:latest") == "ollama:nomic-embed-text:latest"
    assert embedding_label("gemini", "models/gemini-embedding-2") == "gemini:models/gemini-embedding-2"


def test_a_manifest_keeps_each_document_as_it_was_read(tmp_path: Path) -> None:
    file = tmp_path / "kidney.pdf"
    file.write_bytes(b"%PDF-1.7 one")
    stamp = DocumentStamp.of(file)
    assert stamp == DocumentStamp("kidney.pdf", 12, file.stat().st_mtime_ns)
    assert DocumentStamp.of(tmp_path / "gone.pdf") is None  # a file that cannot be reached has none
    manifest = IndexManifest(
        engine="lancedb", embedding="ollama:x", dim=4, chunks=2, documents=("kidney.pdf",), stamps=(stamp,)
    )
    manifest.save(tmp_path / "index")
    assert IndexManifest.load(tmp_path / "index") == manifest
    stored = json.loads((tmp_path / "index" / "manifest.json").read_text(encoding="utf-8"))
    assert stored["stamps"] == [{"name": "kidney.pdf", "size": 12, "modified_ns": stamp.modified_ns}]
    assert stored["complete"] is True and stored["version"] == 2
    # written in one step: nothing is left beside it
    assert [p.name for p in (tmp_path / "index").iterdir()] == ["manifest.json"]
    # the file written again, with the same bytes: another date, another stamp
    os.utime(file, ns=(stamp.modified_ns + 5_000_000_000, stamp.modified_ns + 5_000_000_000))
    assert index_mismatch(manifest, [DocumentStamp.of(file)]) is Mismatch.CHANGED


# a manifest that is whole but for its stamps, which the test below completes
_WITH_STAMPS = '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "stamps": '


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "{",
        '{"engine": "lancedb"}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "stamps": [{"name": "a.pdf"}]}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "stamps": ["a.pdf"]}',
        # a value of another kind than its key's
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "version": null}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": "many"}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "version": 2, "complete": "false"}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "complete": null}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "documents": "a.pdf"}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "documents": [1]}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "built_at": 5}',
        '{"engine": "lancedb", "embedding": ["e"], "dim": 4, "chunks": 1}',
        # a whole number is one by its kind: not a text of digits, a decimal, a yes or no
        '{"engine": "lancedb", "embedding": "e", "dim": "4", "chunks": 1}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1.0}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": true}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "version": 2.0}',
        # numbers that Python's JSON reader accepts and that are no whole number
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": Infinity}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "version": 1e999}',
        # a list is one by its kind too: an object would be read by its keys
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "documents": {"a.pdf": 1}}',
        '{"engine": "lancedb", "embedding": "e", "dim": 4, "chunks": 1, "stamps": {"name": "a.pdf"}}',
        _WITH_STAMPS + '[{"name": 5, "size": 1, "modified_ns": 1}]}',
        _WITH_STAMPS + '[{"name": "a.pdf", "size": "1", "modified_ns": 1}]}',
        _WITH_STAMPS + '[{"name": "a.pdf", "size": 1, "modified_ns": 1.5}]}',
        # nested deeper than the JSON reader goes (named here: the text is too long for a test's name)
        pytest.param("[" * 100_000 + "]" * 100_000, id="nested too deep"),
    ],
)
def test_a_manifest_that_cannot_be_read_is_no_manifest(tmp_path: Path, text: str) -> None:
    """A file that is not a manifest describes no index: nothing is reused on its word, and reading it raises
    nothing (Settings reads every place's manifest to draw its page). The text "false" under ``complete`` is one:
    read as a yes or no, it would say that the build reached its end."""
    (tmp_path / "manifest.json").write_text(text, encoding="utf-8")
    assert IndexManifest.load(tmp_path) is None
    assert index_mismatch(IndexManifest.load(tmp_path), []) is Mismatch.MISSING


def test_a_manifest_is_replaced_in_one_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A start reuses an index on the word of its manifest, and on a Qdrant server the manifest says where the index
    is: a write that stops half-way leaves the earlier file whole, never a cut one."""
    a = DocumentStamp("a.pdf", 10, 1_000)
    earlier = IndexManifest(engine="lancedb", embedding="ollama:x", dim=4, chunks=2, documents=("a.pdf",), stamps=(a,))
    earlier.save(tmp_path)

    def fails(source, target) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as disk:
        disk.setattr("core.workspace.os.replace", fails)
        with pytest.raises(OSError, match="disk full"):
            earlier.emptied().save(tmp_path)
    assert IndexManifest.load(tmp_path) == earlier
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]  # the part written is not left beside it


PROTOCOL = [
    Document(
        f"Confidential protocol amendment {i}: participant code PX{i:03d}",
        metadata={"source": "protocol.pdf", "page": i},
    )
    for i in range(1, 7)
]
KIDNEY = CHUNKS[2:4]


class FailsFrom(WordHashEmbeddings):
    """Embeds its first batches, then fails at each attempt, as a provider that limits the rate does."""

    def __init__(self, batches: int) -> None:
        super().__init__()
        self.batches = batches

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.calls >= self.batches:
            raise RuntimeError("rate limited")
        return super().embed_documents(texts)


class CutShort(BaseException):
    """Stands for the end Streamlit gives a run at a click: not an Exception, so nothing on its way catches it."""


def _cut(done: int, total: int) -> None:
    raise CutShort


def _half_built(index: DocumentIndex, *, cut: bool) -> None:
    """A build of the protocol and the kidney paper that stores its first batch (four passages of the protocol),
    then stops: the provider fails at the second batch, or the run is cut short at the progress bar."""
    documents = _stamps("kidney.pdf", "protocol.pdf")
    if cut:
        with pytest.raises(CutShort):
            index.build(
                PROTOCOL + KIDNEY, embedding_label="fake:words", documents=documents, batch_size=4, progress=_cut
            )
    else:
        failing = DocumentIndex(index.backend, FailsFrom(1))
        with pytest.raises(VectorStoreError, match="Embedding failed for chunks 5-8 after 2 attempts"):
            failing.build(
                PROTOCOL + KIDNEY, embedding_label="fake:words", documents=documents, batch_size=4, retries=2
            )


@pytest.mark.parametrize("cut", [False, True], ids=["provider fails", "run cut short"])
def test_a_build_left_half_way_is_reused_by_no_start(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch, cut: bool
) -> None:
    """A rebuild empties the index once its first batch is embedded, and wrote the manifest at its end alone: one
    that stopped in between left the passages of its first batch under the manifest of the index before it, which a
    start with "Reuse the existing index" then took for that index. The manifest reads unfinished from the moment
    the index is emptied: no document is named, and nothing reuses it."""
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    kidney = _stamps("kidney.pdf")
    index.build(KIDNEY, embedding_label="fake:words", documents=kidney)
    assert index_matches(index.manifest, kidney)

    _half_built(index, cut=cut)
    left = index.manifest
    assert left is not None and (left.complete, left.documents, left.stamps, left.chunks) == (False, (), (), 0)
    assert left.embedding == "fake:words" and left.location == index.location
    assert index.count() == 4  # the first batch of the build that stopped
    stored = index.similarity_search("protocol amendment participant code", k=10)
    assert {d.metadata["source"] for d in stored} == {"protocol.pdf"}
    assert index_mismatch(left, kidney) is Mismatch.UNFINISHED
    with pytest.raises(VectorStoreError, match="No index to reuse yet"):
        index.check_compatible("fake:words")

    again = index.build(KIDNEY, embedding_label="fake:words", documents=kidney)  # the next build is whole again
    assert again.complete and index.manifest == again and index_matches(index.manifest, kidney)
    assert index.count() == 2
    assert {d.metadata["source"] for d in index.similarity_search("protocol amendment", k=10)} == {"kidney.pdf"}


def test_a_build_that_fails_before_its_first_chunks_changes_nothing(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index is emptied once the first batch is embedded: a provider that fails before that leaves the earlier
    index whole under its manifest, and a start reuses it as before."""
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    kidney = _stamps("kidney.pdf")
    built = index.build(KIDNEY, embedding_label="fake:words", documents=kidney)
    failing = DocumentIndex(index.backend, FailsFrom(0))
    with pytest.raises(VectorStoreError, match="Embedding failed for chunks 1-4"):
        failing.build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"), batch_size=4)
    assert index.manifest == built and index.count() == 2
    assert index_matches(index.manifest, kidney)
    index.check_compatible("fake:words")


def test_the_list_of_documents_is_emptied_before_the_index(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest stops naming its documents before the index is emptied: a run cut short between the two leaves a
    whole index that reads unfinished, and is rebuilt; never an emptied index under the list of what it held."""
    kidney = _stamps("kidney.pdf")
    built = replace(
        index.build(KIDNEY, embedding_label="fake:words", documents=kidney), built_at="2026-12-01T09:00:00"
    )
    index.backend.write_manifest(built)  # as an index built on an earlier day
    seen: list[IndexManifest | None] = []

    def cut_at_the_reset(dim: int) -> None:
        seen.append(index.manifest)
        raise CutShort

    monkeypatch.setattr(index.backend, "reset", cut_at_the_reset)
    with pytest.raises(CutShort):
        index.build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"), batch_size=4)
    left = index.manifest
    assert seen == [left]  # written before the reset, and nothing after it
    assert left == replace(built.emptied(), built_at=left.built_at)
    assert left.built_at > built.built_at  # the moment of the start that was cut, not of the index before it
    assert left.location == built.location and index.count() == 2  # the index itself was not reached
    assert index_mismatch(left, kidney) is Mismatch.UNFINISHED


def test_a_build_given_names_for_its_documents_sends_nothing(index: DocumentIndex) -> None:
    """The documents of a build are stamps. What it is given is looked at before the first chunk is embedded: a
    caller's mistake reaches no embedding provider, and leaves the earlier index and its manifest as they were."""
    kidney = _stamps("kidney.pdf")
    built = index.build(KIDNEY, embedding_label="fake:words", documents=kidney)
    embeddings = WordHashEmbeddings()
    with pytest.raises(TypeError, match="one DocumentStamp per document"):
        DocumentIndex(index.backend, embeddings).build(
            PROTOCOL, embedding_label="fake:words", documents=["protocol.pdf"]  # type: ignore[list-item]
        )
    assert embeddings.calls == 0
    assert index.manifest == built and index.count() == 2


def test_a_place_is_held_by_one_start_at_a_time(index: DocumentIndex) -> None:
    """A start holds its place to the end of its build: another start of the place, through another DocumentIndex
    over it (another tab's), is refused at once; Settings reads the lock without taking it; the place is let go once,
    however the start ends, cut short by Streamlit included."""
    place = index.backend.manifest_dir
    other = DocumentIndex(index.backend, WordHashEmbeddings())
    with index.building() as hold:
        assert being_built(place) and being_built(place / "x" / "..")  # one place, however it is written
        assert hold.holds(place) and hold.holds(place / "x" / "..")
        if os.name == "nt":  # a Windows folder whatever the case of its letters
            assert being_built(Path(str(place).upper())) and hold.holds(Path(str(place).upper()))
        with pytest.raises(IndexBusy, match="in another tab or session, is building this index"):
            with other.building():
                pytest.fail("a second start of the place ran")
        assert being_built(place) and hold.holds(place)  # the refusal does not let the first start's hold go
        # the lock of the place is not that of a file in it: the build can still read a file of the place and
        # write it again under the file's own lock
        held_for_a_file = path_lock(Path(os.path.normcase(os.path.abspath(place))) / "manifest.json")
        assert held_for_a_file.acquire(blocking=False)
        held_for_a_file.release()
    assert not being_built(place) and not hold.holds(place)
    with other.building() as later:
        hold.release()  # let go once: a second time does not let a later start's hold go
        assert being_built(place) and later.holds(place)

    def cut_short() -> None:  # a start that Streamlit cuts short while it holds its place
        with index.building():
            raise CutShort

    with pytest.raises(CutShort):
        cut_short()
    with other.building():  # let go after the cut
        assert being_built(place)
    assert not being_built(place)


def test_a_build_runs_only_under_a_hold_of_its_place(index: DocumentIndex, tmp_path: Path) -> None:
    """A build ran whether or not its start held the place: a later caller that took no hold (the runners, the
    study assistant) could build beside another start's build. A build is given its start's hold, and refuses one of
    another place, or one let go, before anything is sent; without one it holds its place for its own length, and is
    refused while another start holds it."""
    built = index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    place = index.backend.manifest_dir
    assert not being_built(place)  # it held its place for its length only
    embeddings = WordHashEmbeddings()
    other = DocumentIndex(index.backend, embeddings)
    with PlaceHold(tmp_path / "another place") as elsewhere:
        with pytest.raises(ValueError, match="a hold of this index's place"):
            other.build(PROTOCOL, embedding_label="fake:words", hold=elsewhere)
    with pytest.raises(ValueError, match="a hold of this index's place"):
        other.build(PROTOCOL, embedding_label="fake:words", hold=elsewhere)  # let go
    with index.building():  # another start holds the place
        with pytest.raises(IndexBusy):
            other.build(PROTOCOL, embedding_label="fake:words")
    assert embeddings.calls == 0 and index.manifest == built and index.count() == 2

    with other.building() as hold:  # a start's hold, given to its build and kept after it
        other.build(PROTOCOL, embedding_label="fake:words", hold=hold)
        assert hold.holds(place)
    assert not being_built(place) and index.count() == len(PROTOCOL)


class Asked(WordHashEmbeddings):
    """Counts the questions it embeds too: a search refused before its query sends the provider nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.questions = 0

    def embed_query(self, text: str) -> list[float]:
        self.questions += 1
        return super().embed_query(text)


QUESTION = "protocol amendment participant code kidney eGFR"


def _searches(index: DocumentIndex) -> dict[str, Callable[[], list[Document]]]:
    """Each way the engine searches its index: the chats' retriever goes through the search of marginal relevance."""
    return {
        "similarity": lambda: index.similarity_search(QUESTION, k=10),
        "marginal relevance": lambda: index.max_marginal_relevance_search(QUESTION, k=2, fetch_k=10),
        "retriever": lambda: index.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 10}).invoke(
            QUESTION
        ),
    }


@pytest.mark.parametrize(
    "changed_by", ["a rebuild", "a build left half-way", "its manifest removed", "its manifest unreadable"]
)
def test_a_search_of_an_index_changed_since_its_engine_started_is_refused(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch, changed_by: str
) -> None:
    """An engine answered from whatever a start in another tab built in the one index of the place, and sent it to its
    chat model, until its next look stopped it (once per run of a page). Each search compares the manifest with the
    one its engine started on: an index changed since is sent nothing, not even the question, and gives nothing."""
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    embeddings = Asked()
    engine = DocumentIndex(index.backend, embeddings)  # the index of the engine, in this tab
    engine.answers_for = index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    for search in _searches(engine).values():
        assert search()  # nothing changed: found as before
    assert not engine.changed()

    if changed_by == "a rebuild":  # by another tab's start, through its own DocumentIndex over the place
        index.build(PROTOCOL + KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf", "protocol.pdf"))
    elif changed_by == "a build left half-way":
        _half_built(index, cut=False)
    elif changed_by == "its manifest removed":
        (index.backend.manifest_dir / "manifest.json").unlink()
    else:
        (index.backend.manifest_dir / "manifest.json").write_text("{", encoding="utf-8")
    assert engine.changed()
    asked = embeddings.questions
    for way, search in _searches(engine).items():
        with pytest.raises(IndexChanged) as refused:
            search()
        assert str(refused.value) == SEARCH_REFUSED, way
        assert isinstance(refused.value, VectorStoreError), way  # what catches a store's error catches it
    assert embeddings.questions == asked  # the question itself was not sent


@pytest.mark.parametrize("way", ["similarity", "marginal relevance", "retriever"])
def test_a_search_gives_nothing_it_found_once_another_start_has_changed_the_index(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """A start in another tab can rebuild the index while a search's query runs, and the query then reads that start's
    passages. The search looks at the manifest again once its query has run, and gives none of them."""
    engine = DocumentIndex(index.backend, WordHashEmbeddings())
    engine.answers_for = index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    query, read = index.backend.query, []

    def while_another_tab_rebuilds(vector: list[float], k: int, sources: list[str] | None = None):
        if not read:  # the first query: another tab's start rebuilds the index before it reads
            index.build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"))
        hits = query(vector, k, sources)
        read.append({hit.metadata["source"] for hit in hits})
        return hits

    monkeypatch.setattr(index.backend, "query", while_another_tab_rebuilds)
    with pytest.raises(IndexChanged):
        _searches(engine)[way]()
    assert read == [{"protocol.pdf"}]  # what the query read, and the search did not give


@pytest.mark.parametrize("way", ["similarity", "marginal relevance", "retriever"])
def test_a_search_whose_query_fails_as_another_start_empties_the_index_is_refused(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """A start in another tab can empty the index under a search's query (LanceDB drops the table the query opened,
    Qdrant deletes the collection it named), and the query then fails with the store's own error, whose words can
    name the account's folder. The search looks at the index again and refuses, as after a query that ran; a query
    that fails on an index nobody changed raises its own error, as before."""
    engine = DocumentIndex(index.backend, WordHashEmbeddings())
    engine.answers_for = index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))

    def emptied_under_it(vector: list[float], k: int, sources: list[str] | None = None):
        index.build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"))
        raise RuntimeError("lance error: Not found")  # the table the query had opened

    monkeypatch.setattr(index.backend, "query", emptied_under_it)
    with pytest.raises(IndexChanged) as refused:
        _searches(engine)[way]()
    assert str(refused.value) == SEARCH_REFUSED
    # without the store's error: a traceback of the refusal shows none of its words
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
    assert "lance error" not in "".join(traceback.format_exception(refused.value))

    def fails(vector: list[float], k: int, sources: list[str] | None = None):
        raise RuntimeError("the store's own failure")

    engine.answers_for = index.manifest  # an engine started on the index as it is now
    monkeypatch.setattr(index.backend, "query", fails)
    with pytest.raises(RuntimeError, match="the store's own failure"):
        _searches(engine)[way]()


def test_an_index_no_engine_answers_from_is_searched_without_a_look(
    index: DocumentIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index no engine was started on (``answers_for`` is None: Settings and the tests open one) is searched as it
    is: its manifest is not read, and a rebuild changes nothing for its searches."""
    index.build(KIDNEY, embedding_label="fake:words")
    index.build(PROTOCOL, embedding_label="fake:words")

    def not_read() -> IndexManifest | None:
        pytest.fail("the manifest of an index no engine answers from was read")

    monkeypatch.setattr(index.backend, "manifest", not_read)
    assert index.answers_for is None and not index.changed()
    for search in _searches(index).values():
        assert search()


def test_an_index_that_no_manifest_describes_is_not_reused(index: DocumentIndex) -> None:
    """Chunks under no manifest (an earlier version's first build that stopped half-way left some): nothing says
    what they are, and the engine no longer takes them on trust."""
    index.backend.reset(DIM)
    index.backend.add(
        [
            ChunkRow(id="left", text="left by a build", vector=WordHashEmbeddings().embed_query("left"), source="x.pdf")
        ]
    )
    assert index.count() == 1 and index.manifest is None
    with pytest.raises(VectorStoreError, match="No index to reuse yet"):
        index.check_compatible("fake:words")


def test_a_server_is_sent_document_names_only(index: DocumentIndex, monkeypatch) -> None:
    """A filter goes to the server with the search: it names documents, never the folder they are in."""
    index.build(CHUNKS, embedding_label="fake:words")
    sent: list[list[str] | None] = []
    query = index.backend.query
    monkeypatch.setattr(
        index.backend, "query", lambda vector, k, sources=None: sent.append(sources) or query(vector, k, sources)
    )
    monkeypatch.setattr(type(index.backend), "remote", property(lambda self: True))
    docs = index.similarity_search("eGFR", k=5, sources=["/srv/data/users/alice/documents/kidney.pdf"])
    assert sent == [["kidney.pdf"]] and {d.metadata["source"] for d in docs} == {"kidney.pdf"}


def test_a_server_filter_naming_no_file_finds_nothing(index: DocumentIndex, monkeypatch) -> None:
    """Documents were asked for and none is named: nothing is found, never the whole library."""
    index.build(CHUNKS, embedding_label="fake:words")
    monkeypatch.setattr(type(index.backend), "remote", property(lambda self: True))
    assert index.similarity_search("eGFR", k=5, sources=["/srv/data/"]) == []


def test_each_place_keeps_its_own_manifest(tmp_path: Path, monkeypatch) -> None:
    """A Qdrant server's index and the embedded one are described apart: going back to a server never reuses its
    index under another place's manifest (another model's vectors, other documents)."""
    from qdrant_client import QdrantClient

    from manage.vectorstores import qdrant_index as qi

    clients: dict[str, QdrantClient] = {}
    monkeypatch.setattr(
        qi,
        "_client",
        lambda *, path=None, url=None, api_key=None: clients.setdefault(
            str(path or url), QdrantClient(location=":memory:")
        ),
    )
    directory = tmp_path / "vectors" / "qdrant"
    server = "https://a.example.org:6333"
    on_server = DocumentIndex(qi.QdrantIndex.open(directory, username="alice", url=server), WordHashEmbeddings())
    on_server.build(CHUNKS[:2], embedding_label="fake:A", documents=_stamps("bmi.pdf"))
    embedded = DocumentIndex(qi.QdrantIndex.open(directory, username="alice"), WordHashEmbeddings())
    embedded.build(CHUNKS, embedding_label="fake:B", documents=_stamps("bmi.pdf", "kidney.pdf", "it's bp.pdf"))
    again = qi.QdrantIndex.open(directory, username="alice", url=server)
    assert (again.manifest().embedding, again.manifest().chunks) == ("fake:A", 2)
    assert (embedded.manifest.embedding, embedded.manifest.chunks) == ("fake:B", len(CHUNKS))


SERVER = "https://a.example.org:6333"


@pytest.fixture
def on_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A Qdrant server, stood for by a client in memory: the engine's folder in the workspace, the client, and a
    way to open the user's index on that server."""
    from qdrant_client import QdrantClient

    from manage.vectorstores import qdrant_index as qi

    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(qi, "_client", lambda *, path=None, url=None, api_key=None: client)
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    directory = tmp_path / "vectors" / "qdrant"

    def opened(embeddings: Embeddings | None = None) -> DocumentIndex:
        backend = qi.QdrantIndex.open(directory, username="alice", url=SERVER)
        return DocumentIndex(backend, embeddings or WordHashEmbeddings())

    yield directory, client, opened
    client.close()


def _collections(client) -> set[str]:
    return {c.name for c in client.get_collections().collections}


def test_a_first_build_on_a_server_leaves_a_collection_it_did_not_build(on_server) -> None:
    """Two installations can share a server and a user name. A collection is this installation's only where its
    workspace names it: one named after the account that no file of the workspace names is the other's, and stays,
    whether the build ends or stops half-way."""
    from qdrant_client import models

    from manage.vectorstores.qdrant_index import server_folder, user_collection

    directory, client, opened = on_server
    theirs = user_collection("alice")
    client.create_collection(theirs, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    index = opened()
    _half_built(index, cut=False)
    assert theirs in _collections(client) and not index.backend.named_after_account
    left = IndexManifest.load(server_folder(directory, SERVER))
    assert left is not None and not left.complete  # written once this installation's own collection existed
    opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert theirs in _collections(client) and len(_collections(client)) == 2


@pytest.mark.parametrize("cut", [False, True], ids=["provider fails", "run cut short"])
def test_a_build_left_half_way_on_a_server_stays_named_in_the_workspace(on_server, cut: bool) -> None:
    """A Qdrant server keeps the passages a build stored before it stopped. The workspace still says where: the
    manifest is kept, unfinished, with the server and the collection that build wrote, so that Settings can name
    them once the server is no longer offered; the collection of the index before it is deleted, as by any
    rebuild."""
    from manage.vectorstores.qdrant_index import server_indexes

    directory, client, opened = on_server
    kidney = _stamps("kidney.pdf")
    opened().build(KIDNEY, embedding_label="fake:words", documents=kidney)
    (before,) = _collections(client)
    assert [(url, name, m.complete) for url, name, m in server_indexes(directory)] == [(SERVER, before, True)]

    _half_built(opened(), cut=cut)
    (now,) = _collections(client)  # the collection of the index before is gone
    assert now != before
    ((url, name, left),) = server_indexes(directory)
    assert (url, name) == (SERVER, now) and not left.complete and left.documents == ()
    index = opened()
    assert index.count() == 4 and index_mismatch(index.manifest, kidney) is Mismatch.UNFINISHED
    assert not index.backend.named_after_account


def test_an_index_named_after_the_account_is_still_deleted_by_a_build_that_stops(on_server) -> None:
    """An earlier version named a server's collection after the account, and only its manifest says that this
    workspace built it (it has no pointer): the manifest is still there when the rebuild empties the index, so the
    collection is found and deleted, even by a build that then stops half-way. One that fails before its first
    chunks are embedded leaves it, known as before."""
    from qdrant_client import models

    from manage.vectorstores.qdrant_index import server_folder, user_collection

    directory, client, opened = on_server
    earliest = user_collection("alice")
    client.create_collection(earliest, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    folder = server_folder(directory, SERVER)
    folder.mkdir(parents=True)
    stored = {
        "engine": "qdrant", "embedding": "fake:words", "dim": DIM, "chunks": 2, "documents": ["kidney.pdf"],
        "location": f"{SERVER} ({earliest})", "built_at": "2026-05-04T10:00:00", "version": 1,
    }  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps(stored), encoding="utf-8")
    assert opened().backend.named_after_account

    with pytest.raises(VectorStoreError, match="Embedding failed for chunks 1-4"):
        opened(FailsFrom(0)).build(PROTOCOL, embedding_label="fake:words", batch_size=4, retries=2)
    assert _collections(client) == {earliest} and opened().backend.named_after_account
    assert IndexManifest.load(folder) == IndexManifest.from_dict(stored)  # nothing was touched

    _half_built(opened(), cut=False)
    assert earliest not in _collections(client) and len(_collections(client)) == 1
    assert not opened().backend.named_after_account and not IndexManifest.load(folder).complete


def _sources(client) -> set[str]:
    """The document of every passage the server holds, whatever its collection."""
    return {point.payload["source"] for name in _collections(client) for point in client.scroll(name, limit=100)[0]}


@pytest.mark.parametrize("step", ["delete", "name", "create", "create, its reply lost", "payload index"])
def test_a_rebuild_that_fails_on_a_server_leaves_nothing_there_for_good(
    on_server, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """A rebuild made the new collection, named it in the workspace, then deleted the earlier one. When that delete
    failed, the start failed, and the next one deleted the collection named last, which was empty: the earlier one
    stayed on the server with its passages, and no file of the workspace named it. Whatever step fails now, the
    workspace names each collection the server holds, and the next start leaves its own alone."""
    from manage.vectorstores import qdrant_index as qi

    directory, client, opened = on_server
    opened().build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"))
    (before,) = _collections(client)
    create = client.create_collection

    def fails(*args, **kwargs):
        raise TimeoutError

    def makes_it_and_fails(*args, **kwargs):
        create(*args, **kwargs)
        raise TimeoutError

    with monkeypatch.context() as failing:
        if step == "name":
            failing.setattr(qi, "write_atomic", fails)
        elif step == "delete":
            failing.setattr(client, "delete_collection", fails)
        elif step == "payload index":
            failing.setattr(client, "create_payload_index", fails)
        else:
            failing.setattr(client, "create_collection", fails if step == "create" else makes_it_and_fails)
        with pytest.raises(VectorStoreError, match=f"Qdrant error at {re.escape(SERVER)}: no answer"):
            opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))

    ((url, recorded, left),) = qi.server_indexes(directory)
    assert url == SERVER and not left.complete
    assert _collections(client) <= {recorded, opened().backend.active_collection}
    if step == "delete":  # nothing is made beside the one that is still there
        assert _collections(client) == {before} == {recorded} and _sources(client) == {"protocol.pdf"}
    else:
        assert _sources(client) == set()

    opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    (now,) = _collections(client)
    assert now != before and _sources(client) == {"kidney.pdf"}
    assert [(url, name, m.complete) for url, name, m in qi.server_indexes(directory)] == [(SERVER, now, True)]


def test_a_collection_only_the_manifest_names_is_deleted_by_a_rebuild(on_server) -> None:
    """The state an earlier version left when it could not delete a collection: the pointer names an empty one, and
    only the manifest names the one that holds the passages. A rebuild deletes both."""
    from qdrant_client import models

    from manage.vectorstores.qdrant_index import POINTER_NAME, server_folder

    directory, client, opened = on_server
    opened().build(PROTOCOL, embedding_label="fake:words", documents=_stamps("protocol.pdf"))
    empty = "cmp_" + "ab" * 16
    client.create_collection(empty, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    (server_folder(directory, SERVER) / POINTER_NAME).write_text(empty, encoding="utf-8")
    opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert len(_collections(client)) == 1 and empty not in _collections(client)
    assert _sources(client) == {"kidney.pdf"}


@pytest.mark.parametrize(
    "damaged",
    [b"", b"\x00" * 36, b"\xff\xfe\x00", b"cmp_alice_chunks/../other", b"theirs"],
    ids=["emptied", "zeros", "not a text", "not a name", "not a name of this application"],
)
def test_a_damaged_pointer_never_stands_for_the_collection_named_after_the_account(on_server, damaged: bytes) -> None:
    """The pointer was written in place, so a power cut could leave it empty, and an empty one was read as none: the
    collection named after the account was then the index. The next rebuild deleted that one, perhaps another
    installation's, and left this workspace's own on the server. The manifest says which is its own."""
    from qdrant_client import models

    from manage.vectorstores.qdrant_index import POINTER_NAME, server_folder, user_collection

    directory, client, opened = on_server
    theirs = user_collection("alice")
    client.create_collection(theirs, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    protocol = _stamps("protocol.pdf")
    opened().build(PROTOCOL, embedding_label="fake:words", documents=protocol)
    (ours,) = _collections(client) - {theirs}
    (server_folder(directory, SERVER) / POINTER_NAME).write_bytes(damaged)
    index = opened()
    assert index.backend.active_collection == ours and not index.backend.named_after_account
    assert index_mismatch(index.manifest, protocol, held=index.count()) is None  # the index is still found
    index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert theirs in _collections(client) and ours not in _collections(client)
    assert len(_collections(client)) == 2 and _sources(client) == {"kidney.pdf"}


OTHER = "https://b.example.org:6333"
LEFT = "cmp_alice_chunks_ab12cd34"  # as 2.4.0 and 2.4.1 named a collection of the account "alice"
BUILT = "cmp_alice_chunks_00ff00ff"
TYPED = "a.example.org:6333"  # SERVER as it could be typed then: https with a key, http without one
EMBEDDED = "/srv/data/users/alice/vectors/qdrant/storage"  # where an embedded index's manifest says it is


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two Qdrant servers and the embedded one, each stood for by a client in memory that keeps the names it is given;
    the engine's folder in the workspace, the clients, and a way to open the user's index in a place."""
    from qdrant_client import QdrantClient

    from manage.vectorstores import qdrant_index as qi

    class Stood(QdrantClient):
        def __init__(self) -> None:
            super().__init__(location=":memory:")
            self.told: list[str] = []
            self.lists = 0  # how many times its list of collections was asked for

        def collection_exists(self, collection_name: str, **kwargs) -> bool:
            self.told.append(collection_name)
            return super().collection_exists(collection_name, **kwargs)

        def get_collections(self, **kwargs):
            self.lists += 1
            return super().get_collections(**kwargs)

    clients = {SERVER: Stood(), OTHER: Stood(), "": Stood()}
    monkeypatch.setattr(qi, "_client", lambda *, path=None, url=None, api_key=None: clients[url or ""])
    directory = tmp_path / "vectors" / "qdrant"

    def opened(url: str = "") -> DocumentIndex:
        return DocumentIndex(qi.QdrantIndex.open(directory, username="alice", url=url), WordHashEmbeddings())

    yield directory, clients, opened
    for client in clients.values():
        client.close()


def _of_2_4_1(directory: Path, *, location: str = "", pointer: str = "") -> None:
    """What 2.4.0 and 2.4.1 kept for every place, in the engine's folder: the manifest of the last build that reached
    its end (none without a location), and a pointer to the collection of the last one begun."""
    directory.mkdir(parents=True, exist_ok=True)
    if location:
        stored = {
            "engine": "qdrant", "embedding": "fake:words", "dim": DIM, "chunks": 2, "documents": ["kidney.pdf"],
            "location": location, "built_at": "2026-12-01T10:00:00",
        }  # fmt: skip
        (directory / "manifest.json").write_text(json.dumps(stored), encoding="utf-8")
    if pointer:
        (directory / "collection.txt").write_text(pointer, encoding="utf-8")


def _filled(client, name: str) -> None:
    """A collection of an earlier version on a server: a passage of the protocol, with its PDF's path."""
    from qdrant_client import models

    client.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    payload = {"text": "a passage", "source": "/srv/data/users/alice/documents/protocol.pdf"}
    client.upsert(name, points=[models.PointStruct(id=1, vector=[1.0] * DIM, payload=payload)])


@pytest.mark.parametrize(
    ("location", "pointer", "servers", "unplaced"),
    [
        ("", LEFT, [], {LEFT: ""}),
        (f"{SERVER} ({BUILT})", LEFT, [(SERVER, BUILT)], {LEFT: ""}),
        (EMBEDDED, LEFT, [], {LEFT: ""}),
        (f"{SERVER} ({BUILT})", BUILT, [(SERVER, BUILT)], {}),
        (f"{SERVER} ({BUILT})", "", [(SERVER, BUILT)], {}),
        (EMBEDDED, "chunks_ab12cd34", [], {}),
        (f"{TYPED} ({BUILT})", BUILT, [], {BUILT: TYPED}),
        (f"{TYPED} ({BUILT})", LEFT, [], {BUILT: TYPED, LEFT: ""}),
        (f"{SERVER} (cmp_alice/../../other)", LEFT, [], {LEFT: ""}),
    ],
    ids=[
        "a first build stopped", "a rebuild stopped", "a server's build stopped after an embedded index",
        "an index built to its end", "its pointer gone already", "an embedded index",
        "an address without its scheme", "the same, a rebuild stopped", "a name that no version gives",
    ],
)  # fmt: skip
def test_an_upgrade_keeps_the_name_of_each_collection_left_on_a_server(
    places, location: str, pointer: str, servers: list[tuple[str, str]], unplaced: dict[str, str]
) -> None:
    """2.4.0 and 2.4.1 wrote the pointer as a build began and the manifest at its end, one of each for every place. The
    pointer of a build that stopped was dropped with the manifest's move, or written over by the next embedded build:
    its collection stayed on a server, with passages and named after the account, and no file said its name. An address
    typed without its scheme is one of two servers: the manifest does not say which, and its address is kept."""
    from manage.vectorstores.qdrant_index import (
        UNPLACED,
        adopt_earlier_index,
        server_indexes,
        unplaced_collections,
    )

    directory, clients, opened = places
    _of_2_4_1(directory, location=location, pointer=pointer)
    for _ in range(2):  # each draw of Settings looks again
        adopt_earlier_index(directory)
        assert [(url, name) for url, name, _ in server_indexes(directory)] == servers
        assert unplaced_collections(directory) == unplaced
        assert (directory / UNPLACED).exists() == bool(unplaced)  # an embedded index's name is not kept there
    opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))  # an embedded build
    assert [(url, name) for url, name, _ in server_indexes(directory)] == servers
    assert unplaced_collections(directory) == unplaced
    assert not clients[SERVER].told and not clients[OTHER].told


@pytest.mark.parametrize(
    ("location", "pointer", "servers", "unplaced"),
    [
        (f"{SERVER} ({BUILT})", LEFT, [(SERVER, BUILT)], {LEFT: ""}),
        (f"{SERVER} ({BUILT})", BUILT, [(SERVER, BUILT)], {}),
        (f"{TYPED} ({BUILT})", BUILT, [], {BUILT: TYPED}),
    ],
    ids=["a rebuild stopped", "an index built to its end", "an address without its scheme"],
)
def test_an_upgrade_cut_short_loses_no_name(
    places,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    pointer: str,
    servers: list[tuple[str, str]],
    unplaced: dict[str, str],
) -> None:
    """A name is written in its new place, with its address, before the old files go: cut in between, the next look
    ends the move."""
    from manage.vectorstores.qdrant_index import (
        adopt_earlier_index,
        server_indexes,
        unplaced_collections,
    )

    directory, _, _ = places
    _of_2_4_1(directory, location=location, pointer=pointer)
    unlink = Path.unlink
    for goes in (0, 1):  # cut before the first old file goes, then before the second
        gone: list[Path] = []

        def cut_after(self: Path, missing_ok: bool = False, gone: list[Path] = gone, goes: int = goes) -> None:
            if len(gone) == goes:
                raise CutShort
            gone.append(self)
            unlink(self, missing_ok=missing_ok)

        with monkeypatch.context() as cutting:
            cutting.setattr(Path, "unlink", cut_after)
            with pytest.raises(CutShort):
                adopt_earlier_index(directory)
        assert unplaced_collections(directory) == unplaced
        assert [(url, name) for url, name, _ in server_indexes(directory)] == servers
    adopt_earlier_index(directory)
    assert unplaced_collections(directory) == unplaced
    assert not (directory / "manifest.json").exists() and not (directory / "collection.txt").exists()


def test_a_second_tab_never_removes_the_files_of_a_build(places, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two tabs at the first start after an upgrade. One had read the old files when the other moved them and built the
    embedded index, whose files take the same places: the first then removed the new ones for the old, and the index
    had to be built again. One moves them at a time."""
    import threading

    from manage.vectorstores import qdrant_index as qi

    directory, _, opened = places
    _of_2_4_1(directory, location=f"{SERVER} ({BUILT})", pointer=LEFT)
    read = qi._read
    tabs: list[threading.Thread] = []

    def other_tab() -> None:
        opened().build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))

    def read_then_wait(pointer: Path) -> str:
        name = read(pointer)
        if not tabs:  # the first tab has read both old files: the other one starts, and has half a second to build
            tabs.append(threading.Thread(target=other_tab))
            tabs[0].start()
            tabs[0].join(0.5)
        return name

    monkeypatch.setattr(qi, "_read", read_then_wait)
    qi.adopt_earlier_index(directory)
    tabs[0].join()
    index = opened()
    assert index.count() == 2 and index.manifest is not None and index.manifest.complete
    assert qi.unplaced_collections(directory) == {LEFT: ""}


def test_the_index_of_an_earlier_version_put_back_for_a_while_is_named_too(places) -> None:
    """An earlier version put back over this one builds on the server again, in its own files: this version keeps its
    own index of that server, and the other's collection by name, with the server, until a rebuild there deletes both."""
    from manage.vectorstores.qdrant_index import server_indexes, unplaced_collections

    directory, clients, opened = places
    opened(SERVER).build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    (ours,) = _collections(clients[SERVER])
    _of_2_4_1(directory, location=f"{SERVER} ({LEFT})", pointer=LEFT)
    _filled(clients[SERVER], LEFT)
    index = opened(SERVER)
    assert index.backend.active_collection == ours and index.count() == 2
    assert [(url, name) for url, name, _ in server_indexes(directory)] == [(SERVER, ours)]
    assert unplaced_collections(directory) == {LEFT: SERVER}
    index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert len(_collections(clients[SERVER])) == 1 and _sources(clients[SERVER]) == {"kidney.pdf"}
    assert unplaced_collections(directory) == {}


def test_a_rebuild_deletes_what_an_earlier_version_left_on_its_server_and_tells_no_other(places) -> None:
    """Which server holds a collection that only the pointer named is not known: it may not be the manifest's. A
    rebuild looks for it in the server's own list, so that a server that does not hold it is not told a name made of
    the account's, and deletes it where it is. A collection that this workspace does not name stays, even one named
    after the same account: another installation may use the server."""
    from manage.vectorstores.qdrant_index import unplaced_collections

    directory, clients, opened = places
    theirs = "cmp_alice_chunks_99999999"
    _of_2_4_1(directory, location=f"{SERVER} ({BUILT})", pointer=LEFT)
    for url, ours in ((SERVER, BUILT), (OTHER, LEFT)):
        _filled(clients[url], ours)
        _filled(clients[url], theirs)
    kidney = _stamps("kidney.pdf")
    opened(SERVER).build(KIDNEY, embedding_label="fake:words", documents=kidney)
    assert BUILT not in _collections(clients[SERVER]) and len(_collections(clients[SERVER])) == 2
    assert LEFT not in clients[SERVER].told and unplaced_collections(directory) == {LEFT: ""}  # still named
    opened(OTHER).build(KIDNEY, embedding_label="fake:words", documents=kidney)
    assert LEFT not in _collections(clients[OTHER]) and len(_collections(clients[OTHER])) == 2
    assert all(theirs in _collections(clients[url]) for url in (SERVER, OTHER))
    assert unplaced_collections(directory) == {}
    asked = clients[OTHER].lists  # no name is kept any more: a build has nothing to look for in the server's list
    opened(OTHER).build(KIDNEY, embedding_label="fake:words", documents=kidney)
    assert clients[OTHER].lists == asked


def test_an_index_at_an_address_without_its_scheme_is_found_on_its_server(places) -> None:
    """2.4.1 kept the address as typed, and its client read it as https with a key, as http without one. Taken for the
    http one, the index of an https server was never looked for there, and stayed."""
    from manage.vectorstores.qdrant_index import unplaced_collections

    directory, clients, opened = places
    _of_2_4_1(directory, location=f"{TYPED} ({BUILT})", pointer=BUILT)
    _filled(clients[SERVER], BUILT)
    opened(SERVER).build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert _sources(clients[SERVER]) == {"kidney.pdf"} and unplaced_collections(directory) == {}


def test_the_names_kept_at_two_moments_add_up_and_go_one_by_one(places) -> None:
    """An earlier version put back twice, and stopped half-way each time: both names are kept, and a rebuild that
    finds one of them forgets that one alone."""
    from manage.vectorstores.qdrant_index import adopt_earlier_index, unplaced_collections

    directory, clients, opened = places
    for pointer in (LEFT, BUILT):
        _of_2_4_1(directory, pointer=pointer)
        adopt_earlier_index(directory)
    assert unplaced_collections(directory) == {BUILT: "", LEFT: ""}
    _filled(clients[OTHER], BUILT)
    opened(OTHER).build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert unplaced_collections(directory) == {LEFT: ""} and _sources(clients[OTHER]) == {"kidney.pdf"}


def test_what_is_known_of_an_index_without_its_server_is_kept_until_it_is_deleted(places) -> None:
    """The manifest of 2.4.1 is the only record of the documents an index on a server holds, and since when. That of
    an address typed without its scheme went as Settings was opened, before any click: the name alone was kept."""
    from manage.vectorstores.base import IndexManifest
    from manage.vectorstores.qdrant_index import (
        UNPLACED,
        adopt_earlier_index,
        unplaced_collections,
        unplaced_folder,
    )

    directory, clients, opened = places
    _of_2_4_1(directory, location=f"{TYPED} ({BUILT})", pointer=LEFT)
    adopt_earlier_index(directory)
    built, stopped = (unplaced_folder(directory, name) for name in (BUILT, LEFT))
    record = IndexManifest.load(built)
    assert record is not None and (record.documents, record.chunks) == (("kidney.pdf",), 2)
    assert record.built_at == "2026-12-01T10:00:00"
    assert IndexManifest.load(stopped) is None  # nothing says what a build that stopped had stored
    whole = (built / "manifest.json").read_bytes()
    (built / "manifest.json").write_bytes(b"\0" * 40)  # damaged: the name does not go with it
    assert unplaced_collections(directory) == {BUILT: "", LEFT: ""}
    (built / "manifest.json").write_bytes(whole)
    _filled(clients[SERVER], BUILT)
    opened(SERVER).build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    assert unplaced_collections(directory) == {LEFT: ""} and list((directory / UNPLACED).iterdir()) == [stopped]


@pytest.mark.parametrize("refused", ["the list", "the delete"])
def test_a_collection_left_on_a_server_stays_named_until_it_is_deleted(
    places, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, refused: str
) -> None:
    """A key may not list the collections: the start goes on, the log says that the list was not had, and the name is
    kept. A delete that fails ends the start, as for the collection in use, and the next one deletes it."""
    from manage.vectorstores.qdrant_index import unplaced_collections

    directory, clients, opened = places
    client = clients[SERVER]
    _of_2_4_1(directory, pointer=LEFT)
    _filled(client, LEFT)

    def refuses(*args, **kwargs):
        raise TimeoutError

    def build() -> None:
        opened(SERVER).build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))

    with monkeypatch.context() as refusing, caplog.at_level("INFO", logger="manage.vectorstores.qdrant_index"):
        refusing.setattr(client, "get_collections" if refused == "the list" else "delete_collection", refuses)
        if refused == "the list":
            build()
        else:
            with pytest.raises(VectorStoreError, match="no answer"):
                build()
    assert "A Qdrant request failed (TimeoutError)" in caplog.messages
    assert unplaced_collections(directory) == {LEFT: ""} and LEFT in _collections(client)
    build()
    assert unplaced_collections(directory) == {} and _sources(client) == {"kidney.pdf"}


def test_a_name_that_cannot_be_read_for_a_moment_is_not_lost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A list of the names in one file, read wrong while another program held it (a backup, an antivirus), was written
    again without them. Each has a folder: keeping one more touches no other. Its name is short, whatever the
    account's: with the collection's, a long account's path was over Windows' limit, and Settings stopped."""
    from manage.vectorstores.qdrant_index import (
        UNPLACED,
        adopt_earlier_index,
        unplaced_collections,
    )

    assert unplaced_collections(tmp_path) == {}
    _of_2_4_1(tmp_path, pointer=LEFT)
    adopt_earlier_index(tmp_path)
    (folder,) = (tmp_path / UNPLACED).iterdir()
    assert len(folder.name) == 16
    kept = folder / "collection.txt"
    read = Path.read_text

    def held(self: Path, *args, **kwargs) -> str:
        if self == kept:
            raise PermissionError
        return read(self, *args, **kwargs)

    with monkeypatch.context() as other_program:
        other_program.setattr(Path, "read_text", held)
        _of_2_4_1(tmp_path, location=f"{TYPED} ({BUILT})")
        adopt_earlier_index(tmp_path)
        assert unplaced_collections(tmp_path) == {BUILT: TYPED}
    assert unplaced_collections(tmp_path) == {BUILT: TYPED, LEFT: ""}
    for damaged in (b"\xff\xfe\x00", b"", b"../other"):  # it names nothing, and stops nothing
        kept.write_bytes(damaged)
        assert unplaced_collections(tmp_path) == {BUILT: TYPED}


@pytest.fixture
def embedded(tmp_path: Path):
    """The user's embedded Qdrant index, with the real client: the folder of its files, and a way to open it as a start
    does."""

    def opened() -> DocumentIndex:
        return DocumentIndex(open_index(VectorEngine.QDRANT, base_dir=tmp_path, username="alice"), WordHashEmbeddings())

    yield tmp_path / "qdrant" / "storage", opened
    release_clients()


def _files(storage: Path) -> dict[str, bytes]:
    """The file of passages of each collection in an embedded index's folder, whether the client lists it or not."""
    return {file.parent.name: file.read_bytes() for file in storage.rglob("*.sqlite")}


def test_an_embedded_rebuild_leaves_no_file_of_an_earlier_index(embedded) -> None:
    """On Windows the client takes a deleted collection out of its list and leaves its file, which it has open: the
    passages of a document taken away stayed on the disk, rebuild after rebuild. A collection that an earlier version
    had begun, which no file names, was read at each start. The folder is this index's alone: a rebuild removes them
    all, and leaves the client's lock file, without which a second program could open the folder meanwhile."""
    storage, opened = embedded
    opened().build(PROTOCOL, embedding_label="fake:words")
    lock = (storage / ".lock").stat().st_ino
    _filled(opened().backend._client(), "chunks_0a0a0a0a")  # begun by an earlier version
    left = storage / "collection" / "chunks_0b0b0b0b" / "storage.sqlite"  # and one that it deleted
    left.parent.mkdir()
    left.write_bytes(b"protocol.pdf")
    for documents, new_start in ((KIDNEY, False), (PROTOCOL, False), (KIDNEY, True)):
        if new_start:
            release_clients()
        index = opened()
        index.build(documents, embedding_label="fake:words")
        files = _files(storage)
        assert set(files) == {index.backend.active_collection} == _collections(index.backend._client())
        (stored,) = files.values()
        assert (b"kidney.pdf" in stored, b"protocol.pdf" in stored) == (documents is KIDNEY, documents is PROTOCOL)
        assert index.count() == len(documents) and (storage / ".lock").stat().st_ino == lock


def test_an_embedded_index_on_another_disk_through_a_link_is_rebuilt_as_any_other(embedded, tmp_path: Path) -> None:
    """A link is not removed as a folder is: every earlier collection stayed there, one more at each rebuild."""
    storage, opened = embedded
    elsewhere = tmp_path / "another disk"
    elsewhere.mkdir()
    storage.parent.mkdir(parents=True)
    if os.name == "nt":
        import _winapi  # ty: ignore[unresolved-import]

        _winapi.CreateJunction(str(elsewhere), str(storage))
    else:
        storage.symlink_to(elsewhere, target_is_directory=True)
    index = opened()
    for documents in (PROTOCOL, KIDNEY):
        index.build(documents, embedding_label="fake:words")
        assert set(_files(elsewhere)) == {index.backend.active_collection} and index.count() == len(documents)


# pytest keeps a warning together with its object, and the coverage plugin has it keep this one: the connection, and so
# its file, stayed open in every run that measured coverage
@pytest.mark.filterwarnings("ignore:unclosed database:ResourceWarning")
@pytest.mark.parametrize("damage", ["the list, full of zeros", "the list, cut", "a file of passages"])
def test_an_embedded_index_that_a_power_cut_damaged_is_built_again(embedded, damage: str) -> None:
    """A start opened the earlier index before it replaced it: files that could not be read any more stopped each one,
    for good, with a sentence about an address and a port. They hold no index, and a build needs nothing of them."""
    storage, opened = embedded
    opened().build(PROTOCOL, embedding_label="fake:words")
    _filled(opened().backend._client(), "chunks_0a0a0a0a")  # read after the index's own, which is open by then
    release_clients()
    listed, passages = storage / "meta.json", storage / "collection" / "chunks_0a0a0a0a" / "storage.sqlite"
    if damage == "a file of passages":
        passages.write_bytes(bytes(passages.stat().st_size))
    else:
        listed.write_bytes(bytes(listed.stat().st_size) if "zeros" in damage else listed.read_bytes()[:40])
    index = opened()
    assert not index.backend.exists() and index.count() == 0  # what a start looks at before it reuses an index
    index.build(KIDNEY, embedding_label="fake:words")
    assert index.count() == len(KIDNEY) and set(_files(storage)) == {index.backend.active_collection}


def test_an_embedded_index_that_another_program_has_open_is_left_as_it_is(embedded) -> None:
    """A second server over the same data folder, say: a look at the index and a start are refused, and no file of it
    is removed (Linux would remove an open one)."""
    from qdrant_client import QdrantClient

    storage, opened = embedded
    opened().build(PROTOCOL, embedding_label="fake:words")
    release_clients()
    other_program = QdrantClient(path=str(storage))
    try:
        with pytest.raises(VectorStoreError, match="could not be opened at the embedded Qdrant"):
            opened().backend.exists()
        with pytest.raises(VectorStoreError, match="could not be opened at the embedded Qdrant"):
            opened().build(KIDNEY, embedding_label="fake:words")
        (stored,) = _files(storage).values()
        assert b"protocol.pdf" in stored and b"kidney.pdf" not in stored
    finally:
        other_program.close()


@pytest.mark.parametrize(
    "error",
    [PermissionError(), sqlite3.OperationalError("unable to open database file"), MemoryError(), ImportError()],
)
def test_an_embedded_index_that_cannot_be_opened_for_now_is_not_a_damaged_one(
    embedded, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Taken for damaged, a good index would be removed, and every passage sent to be embedded again, by a cloud
    service perhaps. The start stops at its first look, and the next one finds the index."""
    from manage.vectorstores import qdrant_index as qi

    def refused(**kwargs):
        raise error

    monkeypatch.setattr(qi, "_client", refused)
    with pytest.raises(VectorStoreError, match="could not be opened at the embedded Qdrant"):
        embedded[1]().backend.exists()


@pytest.mark.parametrize("seconds", [0.1, 1.0, 99.0], ids=["for a moment", "for a second", "for longer"])
@pytest.mark.parametrize("held", ["the list of collections", "the earlier files"])
def test_a_file_of_the_embedded_index_that_another_program_has_open(
    embedded, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, held: str, seconds: float
) -> None:
    """An antivirus reads a file as soon as it is written, and Windows then neither replaces nor removes it: a start
    failed now and then as the client wrote its list of collections. Each step is tried again for a second and more. For
    longer, the start fails on the list, and leaves the earlier files, which the log says: they hold the passages of
    documents taken away since, and the next start removes them, whether it builds the index or not."""
    from manage.vectorstores import qdrant_index as qi

    storage, opened = embedded
    opened().build(PROTOCOL, embedding_label="fake:words")
    replace, remove, sleep, refused, waited = os.replace, shutil.rmtree, time.sleep, [], []

    def sleeps(pause: float) -> None:  # counted, and waited: Windows can hold a file here too
        waited.append(pause)
        sleep(pause)

    def replaces(source, target, **kwargs) -> None:
        if held == "the list of collections" and Path(target).name == "meta.json" and sum(waited) < seconds:
            refused.append(target)
            raise PermissionError
        replace(source, target, **kwargs)

    def removes(folder, *args, **kwargs) -> None:
        if held == "the earlier files" and sum(waited) < seconds:
            refused.append(folder)
            return
        remove(folder, *args, **kwargs)

    fails = held == "the list of collections" and seconds == 99
    index = opened()
    with monkeypatch.context() as other_program:
        other_program.setattr(os, "replace", replaces)
        other_program.setattr(shutil, "rmtree", removes)
        other_program.setattr(qi, "time", SimpleNamespace(sleep=sleeps))
        with pytest.raises(VectorStoreError, match="the embedded Qdrant") if fails else nullcontext():
            index.build(KIDNEY, embedding_label="fake:words", documents=_stamps("kidney.pdf"))
    said = "Files of the earlier embedded Qdrant index could not be removed: another program has them open"
    assert refused and (said in caplog.messages) == (held == "the earlier files" and seconds == 99)
    assert index.backend.active_collection not in {Path(asked).name for asked in refused}  # never the one in use
    assert index_matches(index.manifest, _stamps("kidney.pdf")) == (not fails)
    if not fails:  # it answers from the new index alone
        assert {hit.metadata["source"] for hit in index.similarity_search("participant kidney", k=9)} == {"kidney.pdf"}
    if held == "the earlier files":  # what a start asks before it reuses the index
        assert opened().backend.exists() and opened().count() == len(KIDNEY)
        assert set(_files(storage)) == {index.backend.active_collection}
    opened().build(KIDNEY, embedding_label="fake:words")
    assert set(_files(storage)) == {index.backend.active_collection}
