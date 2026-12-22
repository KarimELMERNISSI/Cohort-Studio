"""RAGManager end to end on both vector databases: build, chat on one document, reuse, rebuild after a change of
the library, embedding guard, the selection of the documents to index, and what a start reuses: an index built to
its end from the documents of that start as they are now, and no other."""

import json
import logging
import os
import threading
from pathlib import Path

import pytest

pytest.importorskip("langchain_core", reason="the AI stack is in the optional 'ai' extra")
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import manage.rag_manager as rm
import utils.data_paths as dp
from manage.rag.document_loader import PDFDocumentLoader
from manage.vectorstores import (
    INDEX_BUSY,
    INDEX_CHANGED,
    INDEX_UNREADABLE,
    SEARCH_REFUSED,
    ChunkRow,
    DocumentStamp,
    IndexChanged,
    IndexManifest,
    Mismatch,
    being_built,
    build_lock,
)
from manage.vectorstores.base import MANIFEST_NAME
from manage.vectorstores.qdrant_index import QdrantIndex, release_clients, server_folder
from tests.test_vectorstores import CutShort, WordHashEmbeddings

# the fixture replaces it; one test needs it back
ANALYSE_CONTEXT = rm.RAGManager._analyze_global_context

TEXTS = {
    "bmi.pdf": [
        "Body mass index is weight divided by height squared",
        "BMI above 30 defines obesity",
    ],
    "kidney.pdf": [
        "eGFR estimates kidney function from creatinine",
        "Chronic kidney disease staging uses eGFR",
    ],
}


class FakeLoader:
    """Stands for PDFDocumentLoader. The library is the PDFs its folder holds, as for the loader itself; what each
    one says is ``TEXTS`` (one Document per page, ``source`` is the file path), and a file ``TEXTS`` does not name
    holds no text, as a scan of pages does."""

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def pdf_files(self, recursive: bool = True) -> list[Path]:
        return sorted(Path(self.directory).glob("**/*.pdf" if recursive else "*.pdf"))

    def load_single_pdf(self, path: str | Path) -> list[Document]:
        return [
            Document(text, metadata={"source": str(path), "page": page})
            for page, text in enumerate(TEXTS.get(Path(path).name, []), start=1)
        ]

    def load(self, recursive: bool = True) -> list[Document]:
        return [page for path in self.pdf_files(recursive) for page in self.load_single_pdf(path)]


class StockedLoader(FakeLoader):
    """The stand-in over a folder that holds the library's files: each is written when the folder is first read,
    and left as it is afterwards. For the tests that start an engine and do not look at its library."""

    def __init__(self, directory: str) -> None:
        super().__init__(directory)
        for name in TEXTS:
            if not (path := Path(directory, name)).exists():
                path.write_text(f"%PDF {name}", encoding="utf-8")


def _put(manager, name: str, content: str = "") -> Path:
    """A PDF of the library, written now: its bytes stand for the file, ``TEXTS`` for what it says."""
    path = Path(manager.documents_dir, name)
    path.write_text(content or f"%PDF {name}", encoding="utf-8")
    return path


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.delenv("CMP_VECTOR_STORE", raising=False)
    monkeypatch.delenv("CMP_QDRANT_URL", raising=False)
    docs = tmp_path / "docs"
    docs.mkdir()
    # the library's files: the engine reads each one's size and date before its text
    for name in TEXTS:
        (docs / name).write_text(f"%PDF {name}", encoding="utf-8")
    embeddings = WordHashEmbeddings()
    monkeypatch.setattr(rm, "PDFDocumentLoader", FakeLoader)
    monkeypatch.setattr(
        rm.ConnectorFactory,
        "create_connectors",
        classmethod(
            lambda cls, **kw: (
                FakeListChatModel(responses=["answer from the documents"] * 20),
                embeddings,
            )
        ),
    )
    monkeypatch.setattr(
        rm.RAGManager,
        "_analyze_global_context",
        lambda self, texts, dataset_columns=None: {"domain": "Nephrology", "roles": {}},
    )
    manager = rm.RAGManager(documents_dir=str(docs), provider="ollama")
    manager.embeddings_used = embeddings
    yield manager
    release_clients()


def _init(
    manager,
    engine: str,
    *,
    reuse: bool,
    embedding: str = "nomic-embed-text:latest",
    files: list[str] | None = None,
    progress=None,
    url: str | None = None,
):
    return manager.initialize_system(
        provider="ollama",
        model_name="llama3.2:latest",
        embedding_model=embedding,
        use_existing_db=reuse,
        vector_engine=engine,
        selected_files=files,
        progress_callback=progress,
        qdrant_url=url,
    )


@pytest.mark.parametrize("engine", ["lancedb", "qdrant"])
def test_rag_runs_on_both_vector_databases(manager, engine: str) -> None:
    ok, message = _init(manager, engine, reuse=False)
    assert ok, message
    assert f"{engine} index" in message and manager.vector_engine == engine
    assert manager.vector_store.count() == 4
    assert manager.vector_store.manifest.embedding == "ollama:nomic-embed-text:latest"

    hits = manager.vector_store.similarity_search("kidney eGFR", k=2)
    assert {os.path.basename(d.metadata["source"]) for d in hits} == {"kidney.pdf"}
    assert (
        manager.chat_with_specific_doc("bmi.pdf", "What defines obesity?")
        == "answer from the documents"
    )

    calls = manager.embeddings_used.calls
    ok, message = _init(
        manager, engine, reuse=True
    )  # reuses the index: no new embedding of documents
    assert ok, message
    assert manager.embeddings_used.calls == calls
    assert manager.vector_store.count() == 4

    ok, message = _init(manager, engine, reuse=True, embedding="mxbai-embed-large:latest")
    assert not ok and "built with ollama:nomic-embed-text:latest" in message


def test_a_chat_model_that_cannot_answer_stops_the_initialisation(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok, message = _init(manager, "lancedb", reuse=False)
    assert ok and manager.initialized, message

    gone = "API Error (Gemini): 404 NOT_FOUND. This model is no longer available to new users."
    monkeypatch.setattr(rm.RAGManager, "_analyze_global_context", ANALYSE_CONTEXT)
    monkeypatch.setattr(
        rm.ConnectorFactory,
        "create_connectors",
        classmethod(
            lambda cls, **kw: (FakeListChatModel(responses=[gone]), manager.embeddings_used)
        ),
    )
    ok, message = _init(manager, "lancedb", reuse=True)
    assert (
        not ok and "llama3.2:latest did not answer" in message and "no longer available" in message
    )
    assert not manager.initialized  # the engine was rebuilt with the model that cannot answer


def test_a_refused_key_is_not_shown(manager, monkeypatch: pytest.MonkeyPatch) -> None:
    # the shape of a Google key, built here so that no secret scanner sees one
    key = "AIza" + "Sy0abcDEF_ghi-JKL" * 2 + "m"

    def refuse(texts):
        raise RuntimeError(f"403 PERMISSION_DENIED. Consumer 'api_key:{key}' has been suspended.")

    monkeypatch.setattr(manager.embeddings_used, "embed_documents", refuse)
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    ok, message = _init(manager, "lancedb", reuse=False)
    assert not ok and "has been suspended" in message and key not in message


@pytest.mark.parametrize("engine", ["lancedb", "qdrant"])
def test_an_index_is_rebuilt_when_the_library_changes(
    manager, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok, message = _init(manager, engine, reuse=False)
    assert ok, message

    monkeypatch.setitem(TEXTS, "anaemia.pdf", ["Haemoglobin below 13 g/dL defines anaemia in men"])
    _put(manager, "anaemia.pdf")
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True)  # a document added: rebuilt, not reused
    assert ok, message
    assert manager.embeddings_used.calls > calls
    assert manager.vector_store.count() == 5
    assert manager.vector_store.manifest.documents == ("anaemia.pdf", "bmi.pdf", "kidney.pdf")

    monkeypatch.delitem(TEXTS, "bmi.pdf")
    Path(manager.documents_dir, "bmi.pdf").unlink()
    ok, message = _init(manager, engine, reuse=True)  # a document removed: rebuilt without it
    assert ok, message
    assert manager.vector_store.count() == 3
    assert manager.vector_store.manifest.documents == ("anaemia.pdf", "kidney.pdf")


def test_a_selection_indexes_its_documents_only(manager) -> None:
    """Settings gives the engine the names selected under "Documents to index": these are indexed and no other,
    and a start with another selection rebuilds the index. No selection (None) is the whole library."""
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    assert manager.vector_store.manifest.documents == ("kidney.pdf",)
    assert manager.vector_store.count() == 2
    hits = manager.vector_store.similarity_search("body mass index obesity", k=4)
    assert {os.path.basename(d.metadata["source"]) for d in hits} == {"kidney.pdf"}

    # no selection: the library, and an index rebuilt for it, not reused
    ok, message = _init(manager, "lancedb", reuse=True, files=None)
    assert ok, message
    assert manager.vector_store.manifest.documents == ("bmi.pdf", "kidney.pdf")
    assert manager.vector_store.count() == 4


def test_an_empty_selection_starts_nothing_and_leaves_the_engine_as_it_was(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every document deselected, Settings gives a selection that names none. The engine read it as no
    selection: it loaded the whole library and had each PDF embedded, the documents the user had set aside
    among them. It starts nothing: no document is read, no server is asked and no connector is built, and the
    engine that runs keeps its index and its connections."""
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    running = (manager.vector_store, manager.llm)
    embedded = manager.embeddings_used.calls

    def reached(*args, **kwargs):
        raise AssertionError("an empty selection reached the library, a server or a connector")

    monkeypatch.setattr(rm, "PDFDocumentLoader", reached)
    monkeypatch.setattr(rm.ConnectorFactory, "create_connectors", classmethod(reached))
    monkeypatch.setattr("manage.rag.providers.ollama_server.runs_at", reached)
    for none_named in ([], ()):
        ok, message = _init(manager, "lancedb", reuse=False, files=none_named)
        assert not ok and message.startswith("No document is selected: select at least one")
        assert manager.initialized and manager.holds_connections()
        assert (manager.vector_store, manager.llm) == running
        assert manager.vector_store.manifest.documents == ("kidney.pdf",)
    assert manager.embeddings_used.calls == embedded


def test_an_empty_selection_starts_no_engine_where_none_runs(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reached(*args, **kwargs):
        raise AssertionError("an empty selection reached the library")

    monkeypatch.setattr(rm, "PDFDocumentLoader", reached)
    ok, message = _init(manager, "lancedb", reuse=False, files=[])
    assert not ok and message.startswith("No document is selected")
    assert not manager.initialized and not manager.holds_connections()
    assert manager.embeddings_used.calls == 0


def test_a_selection_without_text_is_told_from_a_library_without_one(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start that finds no text to index says which it was: the documents selected (none found, or none that
    holds text), or a library without a PDF. Each sentence names the page's own places, and no folder."""
    monkeypatch.setattr(rm.PDFDocumentLoader, "load_single_pdf", lambda self, path: [])
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf", "gone.pdf"])
    assert not ok and message.startswith("No text could be read from the selected documents")
    ok, other = _init(manager, "lancedb", reuse=False, files=None)
    assert not ok and other.startswith("Your document library holds no PDF with text")
    for said in (message, other):
        assert "Document library" in said and "DOCUMENTS" not in said
        assert str(manager.documents_dir) not in said


def test_a_providers_words_on_a_failed_start_are_for_its_user_alone(
    manager, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The start answers them, for the page to show. The error that carries them is the application's own and has no
    HTTP status to be written by: no log line writes it."""
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)

    def refused(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("the input is too long: participant PX007, of Ward 9B")

    monkeypatch.setattr(manager.embeddings_used, "embed_documents", refused)
    with caplog.at_level(logging.DEBUG):
        ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert not ok and "PX007" in message and "PX007" not in caplog.text


# ---------------------------------------------------------------- what a start reuses

PROTOCOL = [f"Confidential protocol amendment {i}: participant code PX{i:03d}" for i in range(20)]
ENGINES = pytest.mark.parametrize("engine", ["lancedb", "qdrant"])


def _steps(into: list[str]):
    """A progress callback that keeps the steps a start reports."""
    return lambda percent, message: into.append(message)


def _sources(manager, question: str) -> set[str]:
    """The documents whose passages the index gives for a question, among all it holds."""
    hits = manager.vector_store.similarity_search(question, k=50)
    return {os.path.basename(d.metadata["source"]) for d in hits}


def _stops_half_way(manager, engine: str, monkeypatch: pytest.MonkeyPatch, *, cut: bool) -> None:
    """A start with the protocol and the kidney paper that stores its first batch (16 passages of the protocol),
    then stops: the embedding provider fails at the second batch, or the run is cut short at the progress bar, as
    a click on the page does while the engine starts."""
    monkeypatch.setattr("manage.vectorstores.document_index.time.sleep", lambda seconds: None)
    files = ["protocol.pdf", "kidney.pdf"]
    if cut:

        def at_the_bar(percent: int, message: str) -> None:
            if message.startswith("Embedding chunks"):
                raise CutShort

        with pytest.raises(CutShort):
            _init(manager, engine, reuse=True, files=files, progress=at_the_bar)
    else:
        embed, done = manager.embeddings_used.embed_documents, manager.embeddings_used.calls

        def limited(texts: list[str]) -> list[list[float]]:
            # the second batch of this start, and each attempt at it
            if manager.embeddings_used.calls > done:
                raise RuntimeError("429 rate limited")
            return embed(texts)

        with monkeypatch.context() as provider:
            provider.setattr(manager.embeddings_used, "embed_documents", limited)
            ok, message = _init(manager, engine, reuse=True, files=files)
        assert not ok and "Embedding failed for chunks 17-22" in message
    assert not manager.initialized


@ENGINES
@pytest.mark.parametrize("cut", [False, True], ids=["provider fails", "run cut short"])
def test_a_start_that_stops_half_way_leaves_nothing_the_next_start_reuses(
    manager, engine: str, cut: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index held the kidney paper. A start with the protocol too stopped after its first batch: the index
    then held passages of the protocol, under the manifest of the index before it. The next start, with the
    protocol set aside and "Reuse the existing index" on, took that index for the kidney paper's, and answered a
    question on the kidney paper from the protocol. It is rebuilt: no passage of the protocol is left."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message

    _stops_half_way(manager, engine, monkeypatch, cut=cut)
    release_clients()  # as a new session finds the workspace
    folder = Path(dp.get_vectors_dir()) / engine
    left = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert (left["complete"], left["documents"], left["stamps"]) == (False, [], [])

    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"], progress=_steps(steps))
    assert ok, message
    assert f"An earlier start left the {engine} index unfinished: rebuilding it..." in steps
    assert manager.embeddings_used.calls > calls and manager.vector_store.count() == 2
    assert _sources(manager, "Confidential protocol amendment participant code") == {"kidney.pdf"}
    built = manager.vector_store.manifest
    assert built.complete and built.documents == ("kidney.pdf",)

    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])  # whole again: reused
    assert ok and manager.embeddings_used.calls == calls, message


@ENGINES
def test_a_document_replaced_under_its_name_is_indexed_again(
    manager, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index was reused whenever the names of the documents were those it was built from: a PDF replaced by
    another of the same name (a corrected version, without participant codes) was still answered from the text
    of the one before. The index keeps each document's size and date, and is rebuilt when one differs."""
    monkeypatch.setitem(
        TEXTS, "kidney.pdf", ["Kidney paper, first version: participant code PX007 had stage 3"]
    )
    path = _put(manager, "kidney.pdf", "%PDF first version")
    steps: list[str] = []
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    assert manager.vector_store.manifest.stamps == (DocumentStamp.of(path),)

    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"], progress=_steps(steps))
    # the same file: reused, nothing embedded
    assert ok and manager.embeddings_used.calls == calls, message
    assert f"Loading the existing {engine} index..." in steps

    # another file under the same name
    monkeypatch.setitem(TEXTS, "kidney.pdf", ["Kidney paper, corrected: staging uses eGFR"])
    _put(manager, "kidney.pdf", "%PDF corrected version, another size")
    steps.clear()
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"], progress=_steps(steps))
    assert ok, message
    assert f"The documents changed since the {engine} index was built: rebuilding it..." in steps
    assert manager.embeddings_used.calls > calls
    stored = manager.vector_store.similarity_search("participant code PX007 stage", k=10)
    assert [d.page_content for d in stored] == ["Kidney paper, corrected: staging uses eGFR"]

    # the same size, written at another time: read again too
    calls = manager.embeddings_used.calls
    stamp = DocumentStamp.of(path)
    os.utime(path, ns=(stamp.modified_ns + 3_000_000_000, stamp.modified_ns + 3_000_000_000))
    assert DocumentStamp.of(path).size == stamp.size
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])
    assert ok and manager.embeddings_used.calls > calls, message
    assert manager.vector_store.manifest.stamps == (DocumentStamp.of(path),)


@ENGINES
def test_an_index_built_by_an_earlier_version_is_rebuilt_once(manager, engine: str) -> None:
    """An earlier version's manifest names the documents and nothing more: it cannot say that they are still those,
    and its index may be one that a start left half-way. The first start rebuilds it, and says why; the next
    reuses the index that start built."""
    ok, message = _init(manager, engine, reuse=False)
    assert ok, message
    release_clients()
    path = Path(dp.get_vectors_dir()) / engine / "manifest.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    earlier = {k: v for k, v in stored.items() if k not in ("stamps", "complete")} | {"version": 1}
    path.write_text(json.dumps(earlier), encoding="utf-8")

    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, progress=_steps(steps))
    assert ok, message
    said = f"The {engine} index was built before each document's size and date were kept: rebuilding it once..."
    assert said in steps and manager.embeddings_used.calls > calls
    built = manager.vector_store.manifest
    assert built.version == 2 and built.complete and len(built.stamps) == 2

    steps.clear()
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, progress=_steps(steps))
    assert ok and manager.embeddings_used.calls == calls, message
    assert f"Loading the existing {engine} index..." in steps


def test_a_document_without_text_is_not_one_the_index_was_built_from(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected PDF that holds no text gives the index nothing: the manifest does not name it, and a start with
    the same selection reuses the index. Once it holds text, the index is rebuilt with it."""
    _put(manager, "scan.pdf")
    # one with text, one without, one the library does not hold
    files = ["kidney.pdf", "scan.pdf", "gone.pdf"]
    ok, message = _init(manager, "lancedb", reuse=False, files=files)
    assert ok, message
    assert manager.vector_store.manifest.documents == ("kidney.pdf",)
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, "lancedb", reuse=True, files=files)
    assert ok and manager.embeddings_used.calls == calls, message

    monkeypatch.setitem(TEXTS, "scan.pdf", ["The scan, read at last: haemoglobin below 13 g/dL"])
    ok, message = _init(manager, "lancedb", reuse=True, files=files)
    assert ok and manager.embeddings_used.calls > calls, message
    assert manager.vector_store.manifest.documents == ("kidney.pdf", "scan.pdf")


def test_a_file_replaced_while_it_is_read_is_read_again_at_the_next_start(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document's size and date are taken before its text is read. A file replaced in between is then indexed
    under the stamp of the file before it: the next start finds another file than the manifest names, and reads
    it. Taken after the read, the stamp would be the new file's, over the old text."""
    path = Path(manager.documents_dir, "kidney.pdf")
    before = DocumentStamp.of(path)
    read = FakeLoader.load_single_pdf

    def replaced_meanwhile(self, file) -> list[Document]:
        pages = read(self, file)
        if Path(file).name == "kidney.pdf" and DocumentStamp.of(path) == before:
            path.write_text(
                "%PDF another file, put there while the first was read", encoding="utf-8"
            )
        return pages

    monkeypatch.setattr(FakeLoader, "load_single_pdf", replaced_meanwhile)
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    assert manager.vector_store.manifest.stamps == (before,) != (DocumentStamp.of(path),)
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, "lancedb", reuse=True, files=["kidney.pdf"])
    assert ok and manager.embeddings_used.calls > calls, message
    assert manager.vector_store.manifest.stamps == (DocumentStamp.of(path),)


def test_a_file_that_cannot_be_reached_is_left_out(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file whose size and date cannot be read (removed or locked since the folder was listed) is not read: the
    index is built from the others, and its manifest does not name it."""
    of, load = DocumentStamp.of, FakeLoader.load_single_pdf
    read: list[str] = []

    def loaded(self, file) -> list[Document]:
        read.append(Path(file).name)
        return load(self, file)

    def unreachable(cls, path: Path) -> DocumentStamp | None:
        return None if path.name == "bmi.pdf" else of(path)

    monkeypatch.setattr(FakeLoader, "load_single_pdf", loaded)
    monkeypatch.setattr(DocumentStamp, "of", classmethod(unreachable))
    ok, message = _init(manager, "lancedb", reuse=False)
    assert ok, message
    assert read == ["kidney.pdf"]
    assert manager.vector_store.manifest.documents == ("kidney.pdf",)


@ENGINES
def test_an_index_whose_manifest_is_gone_is_rebuilt(manager, engine: str) -> None:
    """Passages under no manifest: nothing says which documents they come from, so no start reuses them."""
    ok, message = _init(manager, engine, reuse=False)
    assert ok, message
    release_clients()
    (Path(dp.get_vectors_dir()) / engine / "manifest.json").unlink()
    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, progress=_steps(steps))
    assert ok, message
    assert f"Nothing records what the {engine} index holds: rebuilding it..." in steps
    assert manager.embeddings_used.calls > calls and manager.vector_store.manifest.complete


def test_an_index_named_after_the_account_is_rebuilt_whatever_it_holds(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier version named a server's collection after the account, and stored the paths of the PDFs in it. A
    start never reuses such an index, even one whose manifest names the documents of that start as they are now:
    it is rebuilt under a new name, and the step says so. The backend says which index is one: stood for here."""
    ok, message = _init(manager, "qdrant", reuse=False)
    assert ok, message
    monkeypatch.setattr(QdrantIndex, "named_after_account", property(lambda self: True))
    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, "qdrant", reuse=True, progress=_steps(steps))
    assert ok, message
    said = "The index on the server was named after your account: rebuilding it under a new name..."
    assert said in steps and manager.embeddings_used.calls > calls


def test_a_start_says_why_it_builds_the_index() -> None:
    """One sentence per reason, in the order a start weighs them: nothing to reuse; an index on a server that was
    named after the account, rebuilt whatever it holds; then what its manifest says."""
    said = rm._rebuild_said
    assert said("lancedb", False, False, None) == "Building the lancedb index..."
    assert said("qdrant", False, True, Mismatch.CHANGED) == "Building the qdrant index..."
    renamed = (
        "The index on the server was named after your account: rebuilding it under a new name..."
    )
    assert (
        said("qdrant", True, True, None)
        == renamed
        == said("qdrant", True, True, Mismatch.UNFINISHED)
    )
    unfinished = "An earlier start left the qdrant index unfinished: rebuilding it..."
    assert said("qdrant", True, False, Mismatch.UNFINISHED) == unfinished
    earlier = "The lancedb index was built before each document's size and date were kept: rebuilding it once..."
    assert said("lancedb", True, False, Mismatch.EARLIER) == earlier
    missing = "Nothing records what the lancedb index holds: rebuilding it..."
    assert said("lancedb", True, False, Mismatch.MISSING) == missing
    changed = "The documents changed since the lancedb index was built: rebuilding it..."
    assert said("lancedb", True, False, Mismatch.CHANGED) == changed
    altered = (
        "The qdrant index no longer holds the number of chunks its build stored: rebuilding it..."
    )
    assert said("qdrant", True, False, Mismatch.ALTERED) == altered


@ENGINES
def test_an_index_that_no_longer_holds_what_its_build_stored_is_rebuilt(
    manager, engine: str
) -> None:
    """A manifest counts the chunks its build stored. An index that holds another number was added to, cut or
    emptied since (a start of an earlier version that stops half-way keeps the manifest it found): the manifest
    no longer describes it. A start rebuilds it, though each document is still the one the manifest names."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    text = "Confidential protocol amendment 1: participant code PX001"
    stray = ChunkRow(
        id="a passage no manifest names",
        text=text,
        vector=manager.embeddings_used.embed_query(text),
        source="protocol.pdf",
        page=1,
        metadata={"source": "protocol.pdf", "page": 1},
    )
    manager.vector_store.backend.add([stray])
    assert manager.vector_store.count() == 3 and manager.vector_store.manifest.chunks == 2
    assert "protocol.pdf" in _sources(manager, "Confidential protocol amendment participant code")

    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"], progress=_steps(steps))
    assert ok, message
    said = f"The {engine} index no longer holds the number of chunks its build stored: rebuilding it..."
    assert said in steps
    assert manager.embeddings_used.calls > calls and manager.vector_store.count() == 2
    assert _sources(manager, "Confidential protocol amendment participant code") == {"kidney.pdf"}

    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])  # whole again: reused
    assert ok and manager.embeddings_used.calls == calls, message


@ENGINES
def test_a_start_that_does_not_reuse_the_index_builds_it_again(manager, engine: str) -> None:
    """With "Reuse the existing index" off, a start builds the index again, even one built to its end from the
    same documents as they are now. It is the way to rebuild that the texts give: after a file was put back with
    its size and date, and for another embedding model."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    built = manager.vector_store.manifest

    steps: list[str] = []
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"], progress=_steps(steps))
    assert ok, message
    assert f"Building the {engine} index..." in steps
    assert f"Loading the existing {engine} index..." not in steps
    assert manager.embeddings_used.calls > calls and manager.vector_store.count() == 2
    assert manager.vector_store.manifest.stamps == built.stamps

    # another embedding model: refused over the index as it is, then built under the new name
    # by a start that does not reuse the index
    other = "mxbai-embed-large:latest"
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"], embedding=other)
    assert not ok and "built with ollama:nomic-embed-text:latest" in message
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"], embedding=other)
    assert ok, message
    assert manager.vector_store.manifest.embedding == f"ollama:{other}"


@ENGINES
@pytest.mark.parametrize("reuse", [True, False], ids=["reusing", "rebuilding"])
def test_a_start_of_an_index_another_start_is_building_is_refused_and_changes_nothing(
    manager, engine: str, reuse: bool
) -> None:
    """Two starts of one index at once, from two tabs, were not kept apart: the last to end wrote its manifest over
    an index that held both starts' passages. While another start holds the index, a start is refused before it
    touches anything: the engine that runs in its tab, the index and its manifest stay as they were."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    built, calls = manager.vector_store.manifest, manager.embeddings_used.calls
    place = Path(dp.get_vectors_dir()) / engine

    with build_lock(place):  # another tab's start, between its decision and the end of its build
        assert being_built(place)
        ok, message = _init(manager, engine, reuse=reuse, files=["kidney.pdf", "bmi.pdf"])
    assert (ok, message) == (False, INDEX_BUSY)
    assert (
        manager.initialized and manager.vector_store.manifest == built
    )  # the tab's engine still runs
    assert manager.embeddings_used.calls == calls and not being_built(place)

    ok, message = _init(
        manager, engine, reuse=True, files=["kidney.pdf"]
    )  # once it has ended: reused
    assert ok and manager.embeddings_used.calls == calls, message


@ENGINES
@pytest.mark.parametrize("reuse", [True, False], ids=["reusing", "rebuilding"])
def test_a_start_holds_its_place_from_its_first_look(
    manager, engine: str, reuse: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start took its place only at its decision, once it had stopped its tab's engine and read its documents. A
    start in another tab, reading its own documents at that moment, held nothing yet: this one went ahead, and its
    engine then answered from the index the other start rebuilt, or it was refused at its decision, its engine already
    stopped. A start holds its place from its first look: one clicked while another reads its documents is refused at
    once, and its tab's engine runs on."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    reading, go_on = threading.Event(), threading.Event()
    load = FakeLoader.load_single_pdf

    def read_in_the_other_tab(loader: FakeLoader, path: str | Path) -> list[Document]:
        if threading.current_thread() is not threading.main_thread():
            reading.set()
            assert go_on.wait(timeout=30), "the test did not let the other start go on"
        return load(loader, path)

    monkeypatch.setattr(FakeLoader, "load_single_pdf", read_in_the_other_tab)
    ended: list[tuple[bool, str]] = []
    both = ["kidney.pdf", "protocol.pdf"]

    def in_the_other_tab() -> None:
        ended.append(_init(other, engine, reuse=False, files=both))

    first = threading.Thread(target=in_the_other_tab)
    first.start()
    try:
        assert reading.wait(timeout=30), "the other start did not reach its documents"
        calls = manager.embeddings_used.calls
        files = ["kidney.pdf"] if reuse else ["kidney.pdf", "bmi.pdf"]
        assert _init(manager, engine, reuse=reuse, files=files) == (False, INDEX_BUSY)
        # its tab's engine runs on, unchanged, and nothing was sent
        assert manager.initialized and manager.embeddings_used.calls == calls
    finally:
        go_on.set()
        first.join(timeout=60)
    assert ended and ended[0][0], ended
    # the other start rebuilt the index: this tab's engine stops at its next look
    assert manager.stop_if_index_changed()


def test_an_index_is_decided_only_while_its_place_is_held(manager) -> None:
    """The decision to reuse the index and its build are one step of the start, given the start's hold: one that is
    not, or no longer, held is refused before the index is read, an index the start would reuse as it is included."""
    backend = rm.open_index("lancedb", base_dir=Path(dp.get_vectors_dir()))
    index = rm.DocumentIndex(backend, manager.embeddings_used)
    with rm.PlaceHold(backend.manifest_dir) as hold:
        pass
    # the decision's own refusal, not the build's
    decided = "held until the index is decided and built"
    with pytest.raises(ValueError, match=decided):
        rm._reuse_or_build(
            index,
            hold,
            [],
            [],
            engine="lancedb",
            label="ollama:nomic-embed-text:latest",
            reuse=True,
            cloud=False,
            progress_callback=None,
        )
    assert manager.embeddings_used.calls == 0 and not backend.exists()

    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    index = manager.vector_store
    built, sent = index.manifest, manager.embeddings_used.calls
    with rm.PlaceHold(index.backend.manifest_dir) as hold:
        pass
    # an index the start would reuse as it is: no build, whose own check would refuse it otherwise
    with pytest.raises(ValueError, match=decided):
        rm._reuse_or_build(
            index,
            hold,
            [],
            built.stamps,
            engine="lancedb",
            label=built.embedding,
            reuse=True,
            cloud=False,
            progress_callback=None,
        )
    assert manager.embeddings_used.calls == sent and index.manifest == built


@ENGINES
def test_a_start_decides_to_reuse_the_index_while_it_holds_it(
    manager, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decision to reuse the index is made while the start holds it. Another tab's start that runs right after
    this start has decided is refused, and this start reuses the index it decided on. Decided before the hold, a
    start reused the index that the other start had rebuilt in between from other documents, and its engine then
    answered from them."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    decide, fired = rm.index_mismatch, []

    def then_another_tab(manifest, documents, *, held=None):
        found = decide(manifest, documents, held=held)
        if not fired:  # marked first: the other start decides too
            fired.append(None)
            fired[0] = _init(other, engine, reuse=False, files=["kidney.pdf", "protocol.pdf"])
        return found

    monkeypatch.setattr(rm, "index_mismatch", then_another_tab)
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])
    assert ok, message
    assert fired == [(False, INDEX_BUSY)]
    assert manager.vector_store.manifest.documents == ("kidney.pdf",)
    assert _sources(manager, "Confidential protocol amendment participant code") == {"kidney.pdf"}


@ENGINES
@pytest.mark.parametrize(
    "ends", ["built", "no text read", "no documents folder", "provider fails", "run cut short"]
)
def test_a_start_lets_the_index_go_however_it_ends(
    manager, engine: str, ends: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A start holds the index from its first look to the end of its build, and lets it go when it ends: built,
    stopped before it builds (its documents hold no text, its library's folder is missing), failed half-way, or cut
    short by Streamlit (not an Exception). Held after one of them, no start of that place could run again before the
    server's restart."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    place = Path(dp.get_vectors_dir()) / engine
    if ends == "built":
        ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
        assert ok, message
    elif ends == "no text read":
        _put(manager, "scan.pdf")  # a scan of pages: no text
        ok, message = _init(manager, engine, reuse=False, files=["scan.pdf"])
        assert not ok and message.startswith("No text could be read"), message
    elif ends == "no documents folder":
        library = manager.documents_dir
        manager.documents_dir = str(Path(library, "not there yet"))
        ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
        assert not ok and "created. Please add PDF files." in message, message
        manager.documents_dir = library
    else:
        _stops_half_way(manager, engine, monkeypatch, cut=ends == "run cut short")
    assert not being_built(place)
    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])
    assert ok, message


def test_the_index_of_one_place_does_not_hold_another(manager) -> None:
    """Each place has its index and its lock: a start of LanceDB runs while another start builds the embedded Qdrant
    index of the same workspace."""
    with build_lock(Path(dp.get_vectors_dir()) / "qdrant"):
        ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message


# a Qdrant server of the private network, which needs no confirmation
SERVER = "http://10.0.0.7:6333"


@pytest.fixture
def on_server(manager, monkeypatch: pytest.MonkeyPatch):
    """A Qdrant server that CohortStudio's list offers, stood for by a client in memory; gives the place of its
    index in the workspace."""
    from qdrant_client import QdrantClient

    from manage.vectorstores import qdrant_index as qi

    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(qi, "_client", lambda *, path=None, url=None, api_key=None: client)
    monkeypatch.setattr(rm.RAGManager, "_qdrant_off_list", staticmethod(lambda url: False))
    yield server_folder(Path(dp.get_vectors_dir()) / "qdrant", SERVER)
    client.close()


def test_a_start_looks_at_the_place_it_would_build(manager, on_server: Path) -> None:
    """A start looks at the place it would build before it stops the engine that runs: on a Qdrant server, the
    server's place in the workspace, not the embedded index's. While another tab builds the server's index, a start
    with that server is refused and the engine of this tab runs on; while the embedded index is built, it goes
    ahead."""
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    with build_lock(on_server):  # another tab builds the server's index
        ok, message = _init(manager, "qdrant", reuse=False, files=["kidney.pdf"], url=SERVER)
    assert (ok, message) == (False, INDEX_BUSY)
    assert manager.initialized and manager.vector_engine == "lancedb"
    with build_lock(Path(dp.get_vectors_dir()) / "qdrant"):  # another tab builds the embedded index
        ok, message = _init(manager, "qdrant", reuse=False, files=["kidney.pdf"], url=SERVER)
    assert ok and manager.qdrant_url == SERVER, message


@ENGINES
def test_two_tabs_starting_one_index_at_once_leave_the_index_of_the_first(
    manager, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two tabs of one user, each its own engine, start the same index at once: the first, with both papers, is
    embedding its passages when the second, with the kidney paper alone, is clicked. The second is refused and its
    engine keeps running; the first ends, and its manifest names the index it built."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    embedding, go_on = threading.Event(), threading.Event()
    embed = manager.embeddings_used.embed_documents

    def held_in_the_other_tab(texts: list[str]) -> list[list[float]]:
        if threading.current_thread() is not threading.main_thread():
            embedding.set()
            assert go_on.wait(timeout=30), "the test did not let the first start go on"
        return embed(texts)

    monkeypatch.setattr(manager.embeddings_used, "embed_documents", held_in_the_other_tab)
    ended: list[tuple[bool, str]] = []
    first = threading.Thread(
        target=lambda: ended.append(
            _init(other, engine, reuse=False, files=["kidney.pdf", "bmi.pdf"])
        )
    )
    first.start()
    try:
        assert embedding.wait(timeout=30), "the first start did not reach its embedding"
        ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
        assert (ok, message) == (False, INDEX_BUSY)
        assert manager.initialized
    finally:
        go_on.set()
        first.join(timeout=60)
    assert ended and ended[0][0], ended
    built = other.vector_store.manifest
    assert built.complete and built.documents == ("bmi.pdf", "kidney.pdf")
    assert other.vector_store.count() == built.chunks == 4
    # this tab's engine, on the kidney paper alone, stops once the other start has built the index
    assert manager.stop_if_index_changed()


@ENGINES
@pytest.mark.parametrize("ends", ["built", "stopped half-way"])
def test_an_engine_whose_index_another_tab_changed_stops(
    manager, engine: str, ends: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine running in one tab answered from whatever a start in another tab built, or left half-way, in the
    one index of the place, and sent what it found to its own chat model. At its next run it stops, and says why.
    An index the other tab only reused, or a start there that was refused, leaves it running."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    other.embeddings_used = manager.embeddings_used

    # a start that reuses the index writes nothing, nor does one refused
    ok, message = _init(other, engine, reuse=True, files=["kidney.pdf"])
    assert ok, message
    both = ["kidney.pdf", "protocol.pdf"]
    with build_lock(Path(dp.get_vectors_dir()) / engine):
        assert _init(other, engine, reuse=False, files=both) == (False, INDEX_BUSY)
    assert not manager.stop_if_index_changed() and manager.initialized

    if ends == "built":
        ok, message = _init(other, engine, reuse=False, files=both)
        assert ok, message
    else:
        _stops_half_way(other, engine, monkeypatch, cut=False)
    assert manager.stop_if_index_changed()
    assert not manager.initialized and manager.stop_reason == INDEX_CHANGED
    assert not manager.holds_connections()  # nothing more is sent to its chat model
    assert not manager.stop_if_index_changed()  # stopped once
    if ends == "built":  # the tab whose start built the index runs on it
        assert not other.stop_if_index_changed() and other.initialized

    ok, message = _init(manager, engine, reuse=True, files=["kidney.pdf"])  # started again here
    assert ok and not manager.stop_if_index_changed(), message


@ENGINES
def test_an_engine_whose_index_another_tab_changed_sends_none_of_it_before_it_stops(
    manager, engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine looks at its index once per run of a page. Until then the Documents chat, the chat and the search
    for formulas sent what the index held to the chat model: the passages of whatever a start in another tab had built
    there. Each search refuses an index changed since its engine started: the Documents chat says so, the search for
    formulas goes on without passages, and no passage of the other tab's documents reaches the chat model."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    sent: list[str] = []

    class Recording(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            sent.append("\n".join(str(m.content) for m in messages))
            return super()._call(messages, stop, run_manager, **kwargs)

    monkeypatch.setattr(
        rm.ConnectorFactory,
        "create_connectors",
        classmethod(lambda cls, **kw: (Recording(responses=["{}"] * 20), manager.embeddings_used)),
    )
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    manager.chat_with_specific_doc(["kidney.pdf"], "How is kidney function estimated?")
    # while nothing has changed, the passages reach the chat model
    assert "[Source: kidney.pdf]" in sent[-1]

    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    ok, message = _init(other, engine, reuse=False, files=["kidney.pdf", "protocol.pdf"])
    assert ok, message
    asked = len(sent)
    said = manager.chat_with_specific_doc(["protocol.pdf"], "What does the protocol amendment say?")
    assert said == SEARCH_REFUSED and len(sent) == asked  # the chat model was asked nothing
    with pytest.raises(IndexChanged):
        manager.qa_chain.invoke({"input": "Confidential protocol amendment participant code"})
    hint = "protocol amendment participant code"
    manager.suggest_computed_variables(["creatinine", "age"], search_hint=hint)
    assert len(sent) > asked  # asked without passages
    assert not any("PX0" in prompt for prompt in sent)  # no passage of the protocol
    assert manager.initialized  # until its next look, which stops it
    assert manager.stop_if_index_changed() and manager.stop_reason == INDEX_CHANGED


@pytest.mark.parametrize("fails", ["the chat model", "the vector database"])
def test_the_documents_chat_tells_its_own_errors_from_a_changed_index(
    manager, fails: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an index changed since the engine started is answered with the sentence to start the engine again: a
    chat model whose call raises, or a vector database, is answered with a fixed sentence, since a new start would
    not help, and logged by its kind. The chat showed the error's own text ("System Error: ..."): with LanceDB, the
    server's paths of the index."""
    import logging

    from manage.rag_documents import CHAT_FAILED

    class Silent(FakeListChatModel):
        def _call(self, messages, stop=None, run_manager=None, **kwargs):
            raise TimeoutError("the provider did not answer")

    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    where = str(Path(dp.DATA_ROOT) / "users" / "index.lance")
    if fails == "the chat model":
        manager.llm = Silent(responses=["{}"])
        kind = "TimeoutError"
    else:

        def unreadable(vector, k, sources):
            raise OSError(f"LanceError(IO): cannot read {where}")

        monkeypatch.setattr(manager.vector_store.backend, "query", unreadable)
        kind = "OSError"
    with caplog.at_level(logging.ERROR, logger="manage.rag_documents"):
        said = manager.chat_with_specific_doc(["kidney.pdf"], "How is kidney function estimated?")
    assert said == CHAT_FAILED and said != SEARCH_REFUSED
    assert (
        kind in caplog.text and where not in caplog.text
    )  # the log: its kind and words, never a path


def test_the_documents_chat_shows_what_a_chat_connector_answers_for_its_own_failure(
    manager,
) -> None:
    """A chat connector answers its own failure as text (a spent quota, a refused key, a server that does not answer)
    and raises nothing: the chat shows that text, as the other AI pages do. The fixed sentence is for what the chain
    raises."""
    from manage.rag_documents import CHAT_FAILED

    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    failure = "Error: OpenAI API Error: Error code: 429 - You exceeded your current quota"
    manager.llm = FakeListChatModel(responses=[failure])
    said = manager.chat_with_specific_doc(["kidney.pdf"], "How is kidney function estimated?")
    assert said == failure and said != CHAT_FAILED


@ENGINES
@pytest.mark.parametrize("when", ["the place is let go", "the chat model reads the documents"])
def test_an_engine_keeps_the_manifest_its_own_start_left(
    manager, engine: str, when: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine keeps the manifest its own start left, read before another start can take the place. Read later
    (once the place is let go, or once the chat model has read the documents, which can take minutes), it would be
    the manifest of a start in another tab that rebuilt the index in between from other documents: this engine
    would answer from them, and its check would never stop it."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    fired: list[tuple[bool, str] | None] = []

    def another_tab() -> None:
        if not fired:  # marked first: the other start goes through here too
            fired.append(None)
            fired[0] = _init(other, engine, reuse=False, files=["kidney.pdf", "protocol.pdf"])

    if when == "the place is let go":

        class ThenAnotherTab(rm.PlaceHold):
            def release(self) -> None:
                super().release()
                another_tab()

        monkeypatch.setattr(rm, "PlaceHold", ThenAnotherTab)
    else:

        def read_by_the_chat_model(self, texts, dataset_columns=None):
            another_tab()
            return {"domain": "Nephrology", "roles": {}}

        monkeypatch.setattr(rm.RAGManager, "_analyze_global_context", read_by_the_chat_model)
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    assert fired and fired[0] and fired[0][0], fired
    started_on = manager.vector_store.answers_for
    assert started_on is not None and started_on.documents == ("kidney.pdf",)
    assert manager.stop_if_index_changed() and manager.stop_reason == INDEX_CHANGED


@ENGINES
def test_an_engine_stops_when_its_documents_are_embedded_again_with_another_model(
    manager, engine: str
) -> None:
    """The same documents embedded with another model are another index: the questions of this engine, embedded
    with its own model, no longer match what the index holds. The check compares the whole manifest, not the
    documents alone, and stops it."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    other_model = "mxbai-embed-large:latest"
    ok, message = _init(other, engine, reuse=False, files=["kidney.pdf"], embedding=other_model)
    assert ok, message
    assert manager.stop_if_index_changed() and manager.stop_reason == INDEX_CHANGED


@ENGINES
@pytest.mark.parametrize("left", ["gone", "unreadable"])
def test_an_engine_whose_index_is_no_longer_described_stops(
    manager, engine: str, left: str
) -> None:
    """An index whose description is gone, or no longer reads, is not known to be the one this engine was started
    on: the engine stops."""
    ok, message = _init(manager, engine, reuse=False, files=["kidney.pdf"])
    assert ok, message
    described = Path(dp.get_vectors_dir()) / engine / MANIFEST_NAME
    if left == "gone":
        described.unlink()
    else:
        described.write_text("{", encoding="utf-8")
    assert manager.stop_if_index_changed() and manager.stop_reason == INDEX_CHANGED


def test_an_engine_whose_index_cannot_be_looked_at_stops(
    manager,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    plain_log_records: None,
) -> None:
    """A look at the index that failed (never expected: a manifest that cannot be read is read as none) left the
    engine running on an index not known to be the one it started on. It stops, for a reason of its own, and the
    server's log names the error by its kind alone (its logging call, without the cleaning of every record)."""
    import logging

    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    backend = manager.vector_store.backend
    folder = str(backend.manifest_dir)

    def unreadable() -> IndexManifest | None:
        raise PermissionError(folder)  # the server's folders, which no line of the log names

    monkeypatch.setattr(backend, "manifest", unreadable)
    with caplog.at_level(logging.WARNING, logger="manage.rag_manager"):
        assert manager.stop_if_index_changed()
    assert manager.stop_reason == INDEX_UNREADABLE and not manager.holds_connections()
    assert "PermissionError" in caplog.text and folder not in caplog.text


def test_an_engine_keeps_the_manifest_its_build_wrote_when_it_cannot_be_read_back(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manifest that cannot be read back as the start ends (a passing failure to read the file) leaves the engine
    with the one its build wrote, the same as the file holds: kept as none, no check would ever stop the engine."""
    read, failing = rm.DocumentIndex.manifest.fget, []

    def manifest(index):
        if failing:  # once, the read right after the last chunk is stored
            failing.clear()
            return None
        return read(index)

    monkeypatch.setattr(rm.DocumentIndex, "manifest", property(manifest))

    def at_the_bar(percent: int, message: str) -> None:
        if message == "Embedding chunks 2/2...":
            failing.append(True)

    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"], progress=at_the_bar)
    assert ok, message
    started_on = manager.vector_store.answers_for
    assert started_on is not None
    assert started_on == IndexManifest.load(Path(dp.get_vectors_dir()) / "lancedb")
    assert not manager.stop_if_index_changed() and manager.initialized


def test_an_engine_on_a_qdrant_server_stops_when_another_tab_rebuilds_its_index(
    manager, on_server: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a Qdrant server too, the place of the index and its description are in the workspace: a start in another
    tab is refused while one builds the server's index, and one that rebuilds it stops this tab's engine on it."""
    monkeypatch.setitem(TEXTS, "protocol.pdf", PROTOCOL)
    _put(manager, "protocol.pdf")
    ok, message = _init(manager, "qdrant", reuse=False, files=["kidney.pdf"], url=SERVER)
    assert ok, message
    other = rm.RAGManager(documents_dir=manager.documents_dir, provider="ollama")
    both = ["kidney.pdf", "protocol.pdf"]
    with build_lock(on_server):
        assert _init(other, "qdrant", reuse=False, files=both, url=SERVER) == (False, INDEX_BUSY)
    assert not manager.stop_if_index_changed() and manager.initialized
    ok, message = _init(other, "qdrant", reuse=False, files=both, url=SERVER)
    assert ok, message
    assert manager.stop_if_index_changed() and manager.stop_reason == INDEX_CHANGED


def test_a_library_without_a_selection_is_read_from_its_own_folder(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No selection is every PDF of the library's folder itself, the list Settings shows, each read once and
    stamped as it was read. A PDF in a subfolder, which no page shows, is not read: it was, as part of "the whole
    library"."""
    monkeypatch.setitem(TEXTS, "anaemia.pdf", ["Haemoglobin below 13 g/dL defines anaemia in men"])
    deeper = Path(manager.documents_dir, "haematology")
    deeper.mkdir()
    (deeper / "anaemia.pdf").write_text("%PDF anaemia.pdf", encoding="utf-8")
    ok, message = _init(manager, "lancedb", reuse=False)
    assert ok, message
    built = manager.vector_store.manifest
    assert built.documents == ("bmi.pdf", "kidney.pdf") and built.chunks == 4
    listed = [Path(manager.documents_dir, name) for name in ("bmi.pdf", "kidney.pdf")]
    assert set(built.stamps) == {DocumentStamp.of(path) for path in listed}


@pytest.mark.parametrize("there", ["nothing", "a folder of that name"])
def test_a_selected_name_is_never_read_from_a_subfolder(manager, there: str) -> None:
    """A selected name is looked up in the library's folder itself, never in its subfolders. Gone from there
    between the page's list and the start, or a folder there that bears its name, it was found in a subfolder and
    that file was read, embedded and sent under its name. Now nothing is read: the start says so."""
    archive = Path(manager.documents_dir, "archive")
    archive.mkdir()
    (archive / "kidney.pdf").write_text("%PDF an archived copy", encoding="utf-8")
    listed = Path(manager.documents_dir, "kidney.pdf")
    listed.unlink()
    if there == "a folder of that name":
        listed.mkdir()
    calls = manager.embeddings_used.calls
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert not ok and message.startswith("No text could be read from the selected documents"), (
        message
    )
    assert manager.embeddings_used.calls == calls


def test_a_selection_is_read_only_by_the_names_the_library_lists(tmp_path: Path) -> None:
    """A selected name is read only where the library's own list holds it. A name that holds a separator, ``..`` or
    a drive is no name of that list, and is never read as a path: a PDF of a subfolder, one beside the library or
    one in another account's folder would be read, embedded and sent. A name given twice is read once."""
    library = tmp_path / "documents"
    (library / "sub").mkdir(parents=True)
    other_account = tmp_path / "another" / "documents"
    other_account.mkdir(parents=True)
    for pdf in (library / "kidney.pdf", library / "sub" / "kidney.pdf", tmp_path / "beside.pdf"):
        pdf.write_text("%PDF", encoding="utf-8")
    (other_account / "x.pdf").write_text("%PDF", encoding="utf-8")
    paths = [
        "sub/kidney.pdf",
        "sub\\kidney.pdf",
        "../beside.pdf",
        "../another/documents/x.pdf",
        str(other_account / "x.pdf"),
        str(library / "kidney.pdf"),
    ]
    assert rm._pdfs_to_read(library, paths) == []
    assert rm._pdfs_to_read(library, ["kidney.pdf", "kidney.pdf"]) == [library / "kidney.pdf"]


def test_a_selected_name_is_read_once_where_the_library_lists_it(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library lists the PDFs of its own folder, and Settings looks a selected name up there. A file of the
    same name in a subfolder is another file: the start reads the listed one, once, and the index is built from it
    alone, under its stamp."""
    deeper = Path(manager.documents_dir, "drafts")
    deeper.mkdir()
    (deeper / "kidney.pdf").write_text("%PDF an earlier draft, of another size", encoding="utf-8")
    read: list[Path] = []
    load = FakeLoader.load_single_pdf

    def loaded(self, file) -> list[Document]:
        read.append(Path(file))
        return load(self, file)

    monkeypatch.setattr(FakeLoader, "load_single_pdf", loaded)
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    listed = Path(manager.documents_dir, "kidney.pdf")
    assert read == [listed]
    assert manager.vector_store.manifest.stamps == (DocumentStamp.of(listed),)
    assert manager.vector_store.count() == 2


def test_the_loader_lists_the_files_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real loader's list is what a start stamps and reads: the PDFs of the folder, with those of its
    subfolders unless told otherwise, in a fixed order; the file itself for a path that is one; nothing for a
    path that does not exist. ``load`` reads exactly that list."""
    library = tmp_path / "library"
    (library / "sub").mkdir(parents=True)
    for name in ("b.pdf", "a.pdf", "sub/c.pdf", "notes.txt"):
        (library / name).write_text("%PDF", encoding="utf-8")
    loader = PDFDocumentLoader(str(library))
    assert loader.pdf_files() == [library / "a.pdf", library / "b.pdf", library / "sub" / "c.pdf"]
    assert loader.pdf_files(recursive=False) == [library / "a.pdf", library / "b.pdf"]
    assert PDFDocumentLoader(str(library / "a.pdf")).pdf_files() == [library / "a.pdf"]
    assert PDFDocumentLoader(str(tmp_path / "gone")).pdf_files() == []

    read: list[Path] = []
    monkeypatch.setattr(
        PDFDocumentLoader, "load_single_pdf", lambda self, path: read.append(Path(path)) or []
    )
    loader.load()
    assert read == loader.pdf_files()
    read.clear()
    loader.load(recursive=False)
    assert read == loader.pdf_files(recursive=False)


def test_the_page_takes_for_reused_the_index_a_start_built(
    manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line at the button reads the workspace as the engine wrote it: the embedding model under the same name,
    each document under the same stamp. After a start it says "reuses" for the documents of that start with that
    embedding model, and for no other."""
    import app_pages.rag_sidebar as sidebar

    monkeypatch.setattr(sidebar, "_documents_dir", lambda: manager.documents_dir)
    ok, message = _init(manager, "lancedb", reuse=False, files=["kidney.pdf"])
    assert ok, message
    built = manager.vector_store.manifest
    cfg = {"provider": "ollama", "embedding": "nomic-embed-text:latest"}
    assert sidebar._reuses(built, ["kidney.pdf"], cfg)
    assert not sidebar._reuses(built, ["kidney.pdf", "bmi.pdf"], cfg)
    assert not sidebar._reuses(built, ["kidney.pdf"], cfg | {"embedding": "another-model"})
    assert not sidebar._reuses(built, ["kidney.pdf"], cfg | {"embedding_provider": "gemini"})
    assert not sidebar._reuses(None, ["kidney.pdf"], cfg)
