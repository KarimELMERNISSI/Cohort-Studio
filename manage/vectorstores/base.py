"""
Contract shared by the vector-database engines (LanceDB, Qdrant).

The application never talks to an engine directly: it stores *chunks* (text, vector, source document,
page, metadata) and asks for the nearest chunks of a query vector, optionally restricted to some
source documents. Each engine translates that into its own storage and filter language. No
Streamlit here (service layer).
"""

from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

from core.registry import Availability
from core.workspace import path_lock, write_atomic

MANIFEST_NAME = "manifest.json"
# The manifest's keys are stored: never renamed, nor given another meaning or another type. A version reads the
# file of a later one and drops the keys it does not know (IndexManifest.from_dict, as versions 2.4.0 and 2.4.1
# do), so a reason not to reuse an index is also written in the keys every version reads: an unfinished manifest
# names no document. A file that names no version is of version 1.
# MANIFEST_VERSION is the version of the keys this code writes, in every file it writes, an emptied one included.
MANIFEST_VERSION = 2
# the first version whose stamps a start compares (DocumentStamp: each document's size and date), and whose
# manifest says whether its index was built to its end; a later version of other keys still compares them
STAMPS_SINCE = 2


def _now() -> str:
    """The moment a manifest is written, to the second, as it is stored."""
    return datetime.now().isoformat(timespec="seconds")


def _whole(value: object) -> int:
    """
    A whole number a stored manifest holds, read by its kind.

    A text of digits, a decimal, true or false is another kind of value. Converting one with ``int()`` would make
    a manifest of a file that is none, and fails on JSON's ``Infinity`` with an error that no reader of a manifest
    expects.
    """
    if type(value) is not int:
        raise TypeError("a whole number")
    return value


def embedding_label(provider: str, model: str | None) -> str:
    """
    The embedding model as a manifest names it (``IndexManifest.embedding``): "<provider>:<model>".

    The one place that writes it: the engine builds and checks an index under this label, and Settings reads it to
    say whether a start would reuse the index, so the two cannot name one model in two ways.
    """
    return f"{provider}:{model}"


class VectorEngine(StrEnum):
    LANCEDB = "lancedb"
    QDRANT = "qdrant"


class VectorStoreError(RuntimeError):
    """An engine is unavailable, unreachable or holds an incompatible index."""


class IndexBusy(VectorStoreError):
    """Another start is building the index of the same place: this start is refused, and changes nothing."""


class IndexChanged(VectorStoreError):
    """The index a search would answer from is no longer the one its engine was started on: a start in another tab
    or session rebuilt it, is rebuilding it or left it half-way. The search gives nothing of it."""


# what a start refused for that reason says, at its first look at the place: before it touches anything, the
# engine that runs included
INDEX_BUSY = (
    "Another start of yours, in another tab or session, is building this index: wait until it ends, then "
    "Initialise / reindex."
)
# why an engine running in one tab stopped: a start in another tab changed the index it answers from (Settings)
INDEX_CHANGED = "its index was changed by a start in another tab or session"
# why an engine stopped when its look at its index failed: the index is then not known to be the one it started on
INDEX_UNREADABLE = "its index could not be looked at"
# what a search of such an index says (IndexChanged), where its answer would have been shown: the engine itself
# stops at its next look, and Settings then says why
SEARCH_REFUSED = (
    "The document index changed after the AI engine started: a start in another tab or session rebuilt it, is "
    "rebuilding it, or left it half-way. This question was not answered. Start the engine again in Settings > AI "
    "engine (Initialise / reindex), then ask again."
)


@dataclass(frozen=True)
class ChunkRow:
    """One indexed piece of a document."""

    id: str
    text: str
    vector: list[float]
    source: str = ""
    page: int = -1
    metadata: dict[str, Any] = field(default_factory=dict)

    def metadata_json(self) -> str:
        return json.dumps(self.metadata, default=str, ensure_ascii=False)


@dataclass(frozen=True)
class Hit:
    """A chunk returned by a search; ``score`` is the cosine similarity (1 = identical direction)."""

    text: str
    metadata: dict[str, Any]
    score: float
    vector: list[float] | None = None


@dataclass(frozen=True, order=True)
class DocumentStamp:
    """
    A document as it was when a start read it: the name of its file, its size in bytes and the time it was last
    written (in nanoseconds, as the file system gives it).

    An index is reused only for documents whose stamps are those it was built from, so that a file replaced under
    the same name is read again. The stamp is not a digest of the content: a file put back with the same size and
    the same time is not told from the one before.
    """

    name: str
    size: int
    # ``os.stat``'s ``st_mtime_ns``, in nanoseconds since the epoch: a whole number above 2**53, which Python reads
    # from JSON exactly (a reader that holds numbers as doubles would round it; only this code reads the manifest)
    modified_ns: int

    @classmethod
    def of(cls, path: Path) -> DocumentStamp | None:
        """The stamp of the file at ``path`` as it is now; None when the file cannot be reached."""
        try:
            status = path.stat()
        except OSError:
            return None
        return cls(name=path.name, size=int(status.st_size), modified_ns=int(status.st_mtime_ns))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DocumentStamp:
        """The stamp a stored manifest holds: a name that is a text, a size and a time that are whole numbers."""
        name = data["name"]
        if not isinstance(name, str):
            raise TypeError("name: a text")
        return cls(name=name, size=_whole(data["size"]), modified_ns=_whole(data["modified_ns"]))


@dataclass(frozen=True)
class IndexManifest:
    """
    What an index holds and how it was built (stored next to it as ``manifest.json``).

    A start reuses an index on the word of its manifest (:func:`index_mismatch`). So, for one build of a place at
    a time, the manifest never says more than the index holds: it reads unfinished (``complete`` is False, no
    document named) from just before a build empties the index until that build has stored every chunk. Two builds
    of one place are kept apart within one server process (:func:`build_lock`), where every session of a
    Streamlit server runs; two servers over one data root are not, and there the last build to end writes it.
    """

    engine: str
    embedding: str  # "<provider>:<model>", the vectors are only comparable with the same model
    dim: int
    chunks: int
    documents: tuple[str, ...] = ()  # the names of the documents that gave text
    location: str = ""  # folder (embedded) or server URL
    built_at: str = field(default_factory=_now)
    version: int = MANIFEST_VERSION
    # each document that gave text, as it was when the build read it (since version 2)
    stamps: tuple[DocumentStamp, ...] = ()
    complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["documents"] = list(self.documents)
        data["stamps"] = [asdict(stamp) for stamp in self.stamps]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IndexManifest:
        """
        The manifest a stored file holds. A key this version does not know is dropped (a later version's file is
        read by the keys known here). Each value is read by its kind (a text, a whole number, true or false, a
        list): one of another kind raises ``TypeError``, and :meth:`load` then takes the file for no manifest,
        never for one that says something else (the text "false" under ``complete`` is not a build that reached
        its end, and the text "4" is not a number of chunks).
        """
        known = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in data.items() if k in known}
        for key in ("engine", "embedding", "location", "built_at"):
            if not isinstance(clean.get(key, ""), str):
                raise TypeError(f"{key}: a text")
        documents = clean.get("documents") or []
        if not isinstance(documents, list) or not all(isinstance(name, str) for name in documents):
            raise TypeError("documents: a list of names")
        clean["documents"] = tuple(documents)
        # anything but a list of stamps raises as each is read (DocumentStamp.from_dict)
        clean["stamps"] = tuple(
            sorted(DocumentStamp.from_dict(stamp) for stamp in clean.get("stamps") or [])
        )
        # a file that names no version is of the first
        clean["version"] = _whole(clean.get("version", 1))
        clean["dim"], clean["chunks"] = _whole(clean["dim"]), _whole(clean["chunks"])
        # before the key existed every manifest was written at the end of its build; since, one that lacks it
        # does not say that its build reached its end
        complete = clean.get("complete", clean["version"] < STAMPS_SINCE)
        if not isinstance(complete, bool):
            raise TypeError("complete: true or false")
        clean["complete"] = complete
        return cls(**clean)

    def emptied(self) -> IndexManifest:
        """
        This manifest as its index is about to be emptied: it names no document and reads unfinished, so that no
        start reuses the index on its word. Where the index is stays known (a Qdrant server and its collection).

        It reads as the manifest a build writes once its index is emptied: of the version written now, with no
        chunk counted, and dated by the start that empties the index, which is the start Settings then speaks of.
        """
        return replace(
            self,
            documents=(),
            stamps=(),
            complete=False,
            chunks=0,
            built_at=_now(),
            version=MANIFEST_VERSION,
        )

    def save(self, directory: Path) -> Path:
        """Write the manifest in one step: a crash never leaves a manifest half written beside its index."""
        path = directory / MANIFEST_NAME
        write_atomic(path, json.dumps(self.to_dict(), indent=2), prefix=".manifest.")
        return path

    @classmethod
    def load(cls, directory: Path) -> IndexManifest | None:
        """The manifest stored in ``directory``; None when there is none, or when it cannot be read as one."""
        path = directory / MANIFEST_NAME
        if not path.exists():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError:
            # RecursionError: a file nested too deep for the JSON reader, which is no manifest either
            return None


class Mismatch(StrEnum):
    """Why an index does not stand for the documents of a start: it is then rebuilt, never reused."""

    MISSING = "missing"  # no manifest: nothing says what the index holds
    UNFINISHED = "unfinished"  # a build emptied the index and did not reach its end
    EARLIER = "earlier"  # built before each document's size and date were kept: rebuilt once
    CHANGED = "changed"  # a document added, removed or replaced since, or another selection
    ALTERED = "altered"  # the index does not hold the number of chunks its build stored


def index_mismatch(
    manifest: IndexManifest | None, documents: Iterable[DocumentStamp], *, held: int | None = None
) -> Mismatch | None:
    """
    Why the index a manifest describes cannot be reused for ``documents`` (each as it is now); None when it can.

    An index is reused only when it was built, to its end, from exactly these documents as they are now: the same
    names, sizes and dates. A manifest written before the sizes and dates were kept cannot say so, and its index is
    rebuilt once.

    ``held`` is the number of chunks the index holds now, where the caller has counted them (a start has; Settings,
    which asks no server, has not). An index that holds another number than its build stored was emptied, cut or
    added to since (on its server, or by a build of an earlier version, which keeps this manifest): the manifest
    no longer describes it. The number is all that is compared: an index that holds as many chunks, but others,
    is not told from the one built.
    """
    if manifest is None:
        return Mismatch.MISSING
    if not manifest.complete:
        return Mismatch.UNFINISHED
    if manifest.version < STAMPS_SINCE:
        return Mismatch.EARLIER
    if sorted(manifest.stamps) != sorted(documents):
        return Mismatch.CHANGED
    if held is not None and held != manifest.chunks:
        return Mismatch.ALTERED
    return None


def index_matches(manifest: IndexManifest | None, documents: Iterable[DocumentStamp]) -> bool:
    """Whether an index was built, to its end, from exactly these documents as they are now: after a document is
    added to the library, removed from it or replaced in it, the index must be rebuilt rather than reused."""
    return index_mismatch(manifest, documents) is None


def build_lock(place: Path) -> threading.Lock:
    """
    The lock of one place's index: its folder, an engine's in the workspace or a Qdrant server's. A start holds it
    from its first look at the place to the end of its build (:class:`PlaceHold`).

    The lock is shared by the sessions of this process, and Streamlit runs every tab of every user in one process:
    two starts of one place at once, from two tabs, are kept apart. Two server processes over one data root are
    not; that would need a lock of the file system.
    """
    # one key per folder, however it was written: a relative path and its absolute form are one place, and so are
    # two spellings of a Windows folder that differ in the case of their letters (normcase: unchanged elsewhere).
    # The key is the folder itself, never a file of it: path_lock's other users lock a file to read it and write it
    # again, and a build that held the lock of its own manifest would wait on itself, were the manifest ever written
    # under that lock
    return path_lock(Path(os.path.normcase(os.path.abspath(place))))


def being_built(place: Path) -> bool:
    """Whether a start holds the lock of this place's index now; the lock is read, never taken (Settings)."""
    return build_lock(place).locked()


class PlaceHold:
    """
    One start's hold of a place's index (:func:`build_lock`), from its first look at the place to the end of its
    build: taken without waiting, and let go once, however the start ends.

    What the start decides and builds under it, the index and its manifest, no other start of the place changes
    meanwhile, in this process; and a start stops the engine that runs in its own tab only once it holds the place,
    so that a refused start leaves that engine as it was. A build is given the hold of its start, and refuses one
    that is not of its place or no longer held (``DocumentIndex.build``). A caller that holds the place passes its
    hold: a build given none holds its place itself, and is refused while any hold, its caller's own included, holds
    it.
    """

    def __init__(self, place: Path) -> None:
        """The place held for one start; :class:`IndexBusy`, and nothing held, while another start holds it."""
        self._lock = build_lock(place)
        if not self._lock.acquire(blocking=False):
            raise IndexBusy(INDEX_BUSY)
        self._held = True

    def holds(self, place: Path) -> bool:
        """Whether this hold is held now, and of ``place`` (one place however its folder is written)."""
        return self._held and build_lock(place) is self._lock

    def release(self) -> None:
        """Let the place go; once, a second call does nothing."""
        if self._held:
            self._held = False
            self._lock.release()

    def __enter__(self) -> PlaceHold:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class BaseVectorIndex(ABC):
    """Storage of chunks in one engine, a connector of :data:`manage.vectorstores.VECTOR_STORES`. Implementations:
    :mod:`.lancedb_index`, :mod:`.qdrant_index`."""

    engine: ClassVar[VectorEngine]
    # the registered name, stored in the preferences and the index manifests: never renamed
    name: ClassVar[str]
    display_name: ClassVar[str]
    summary: ClassVar[str]  # one sentence for Settings

    def __init__(self, manifest_dir: Path) -> None:
        self.manifest_dir = manifest_dir

    @classmethod
    @abstractmethod
    def availability(cls) -> Availability:
        """Whether the engine's client library is installed, found without importing it; never raises."""

    @classmethod
    @abstractmethod
    def open(
        cls,
        directory: Path,
        *,
        username: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> BaseVectorIndex:
        """The engine's index in ``directory``, or on its server when it has one and ``url`` is given (the user's own
        collection there)."""

    @property
    @abstractmethod
    def location(self) -> str:
        """Where the vectors live (folder or server), for display and the manifest."""

    @property
    def remote(self) -> bool:
        """Whether the index lives on a server: what it is sent leaves this process (a search's filter included)."""
        return False

    @abstractmethod
    def exists(self) -> bool:
        """An index (possibly empty) is present."""

    @abstractmethod
    def reset(self, dim: int) -> None:
        """Drop any previous index and create an empty one for vectors of ``dim`` dimensions."""

    @abstractmethod
    def add(self, rows: list[ChunkRow]) -> None:
        """Store ``rows`` (their vectors, text and metadata) in the index."""

    @abstractmethod
    def query(self, vector: list[float], k: int, sources: list[str] | None = None) -> list[Hit]:
        """The ``k`` nearest chunks (cosine), with their vectors, optionally only from ``sources``."""

    @abstractmethod
    def count(self) -> int:
        """The number of chunks the index holds."""

    def optimize(self) -> None:
        """Build an approximate-search index when the engine benefits from it (large collections)."""

    def close(self) -> None:
        """Release files or connections."""

    def manifest(self) -> IndexManifest | None:
        return IndexManifest.load(self.manifest_dir)

    def write_manifest(self, manifest: IndexManifest) -> None:
        manifest.save(self.manifest_dir)


__all__ = [
    "INDEX_BUSY",
    "INDEX_CHANGED",
    "INDEX_UNREADABLE",
    "MANIFEST_NAME",
    "SEARCH_REFUSED",
    "BaseVectorIndex",
    "ChunkRow",
    "DocumentStamp",
    "Hit",
    "IndexBusy",
    "IndexChanged",
    "IndexManifest",
    "Mismatch",
    "PlaceHold",
    "VectorEngine",
    "VectorStoreError",
    "being_built",
    "build_lock",
    "embedding_label",
    "index_matches",
    "index_mismatch",
]
