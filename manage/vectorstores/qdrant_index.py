"""
Qdrant engine, in two modes.

- **Server** (``CMP_QDRANT_URL``, optional ``CMP_QDRANT_API_KEY``): a Qdrant service shared by every
  session, with HNSW approximate search, payload indexes and concurrent access. One collection
  per user, named at random (``cmp_<32 hexadecimal digits>``), never after the account: the server
  may belong to someone else (Qdrant Cloud). Best for several users or very large libraries.
- **Embedded** (no URL): Qdrant's local mode in the user's workspace. Every vector is held in
  memory and a folder can be opened by one client only, so the client is shared per folder in this
  process. Suited to small and medium libraries (tens of thousands of chunks).

Every rebuild deletes the earlier collection and then makes a new one; the active name is kept in
the user's workspace, in ``collection.txt`` next to the index's manifest. The order is what keeps a
server free of collections that nothing names: the earlier one goes while the workspace still names
it, so a delete that fails is tried again by the next start, and the new name is written before its
collection is made. Each place has its own folder for both files: the embedded index the engine's
folder, each server ``servers/<key>`` (the key is a hash of its address as the client reads it), so
that building in one place never loses, nor is taken for, the index of another.

A rebuild of the embedded index closes its client, removes the files of every collection, and opens the
folder again. On Windows the client leaves a deleted collection's files, which it has open: the passages
of documents taken away since would stay on the disk (and the files are read again when the same name is
made again, so names are never reused). Files that another program has open then go with a later start.
Those that cannot be read any more, as a power cut can leave them, hold no index, and are removed too.

Earlier versions kept one manifest and one pointer for every place, and named a server collection
after the account (``cmp_<user>_chunks_<id>``). Opening the engine moves such an index's manifest to
its server's folder (the manifest names the server and the collection); it is never reused there,
and the next rebuild on its server deletes it. A collection that the old pointer alone named, so
without its server, is kept by name (:func:`unplaced_collections`), and the next rebuild on the
server that holds it deletes it too.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import ssl
import threading
import time
import uuid
from collections.abc import Collection
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.registry import Availability
from core.workspace import earlier_dirname, path_lock, write_atomic
from manage.server_addresses import straight_to

from .base import (
    MANIFEST_NAME,
    BaseVectorIndex,
    ChunkRow,
    Hit,
    IndexManifest,
    VectorEngine,
    VectorStoreError,
)

LOCAL_COLLECTION = "chunks"
COLLECTIONS = "collection"  # the embedded client's own folder, with one for each collection's files
POINTER_NAME = "collection.txt"  # in each place's folder: the collection in use
SERVERS = "servers"  # the folder of the servers' folders, in the engine's
UNPLACED = "unplaced"  # the folder of the unplaced collections' folders, in the engine's
SERVER_PREFIX = "cmp_"  # every collection on a server, of every version
DEFAULT_PORT = 6333  # the client's, for an address that gives none
# a name no collection has (a new one's is a random UUID's): this workspace has built nothing on the server
NO_INDEX = SERVER_PREFIX + "0" * 32
# the names this version gives on a server, NO_INDEX's form too: an earlier version's hold "_chunks_"
_AT_RANDOM = re.compile(rf"{SERVER_PREFIX}[0-9a-f]{{32}}")
_NAME = re.compile(r"[a-z0-9_]+")  # what a collection's name is made of, in every version
# Windows neither removes nor replaces a file that another program has open, such as an antivirus that reads what was just
# written: such a step is tried again after each of these pauses, in seconds (a quarter of a second in all was too short
# on a busy machine)
_PAUSES = (0.05, 0.1, 0.2, 0.4, 0.8)
_CLIENTS: dict[tuple[str, str, str], Any] = {}
logger = logging.getLogger(__name__)
_LOCK = threading.Lock()


def _client(*, path: Path | None = None, url: str | None = None, api_key: str | None = None):
    """One client per folder (local mode allows a single client) or per server and key."""
    from qdrant_client import QdrantClient

    key = ("path", str(path), "") if path is not None else ("url", str(url), api_key or "")
    with _LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            if path is not None:
                path.mkdir(parents=True, exist_ok=True)
                client = QdrantClient(path=str(path))
            else:
                # no version check: it is one more request with the key, whose reply's text goes to stderr
                client = QdrantClient(
                    url=url,
                    api_key=api_key or None,
                    timeout=10,
                    check_compatibility=False,
                    mounts=straight_to(url),
                )
            _CLIENTS[key] = client
        return client


def _empty(folder: Path) -> None:
    """Remove the files of an embedded index, whose client is closed first: Windows does not remove an open file. One
    that another program has open for more than a moment stays until a start finds it closed
    (:meth:`QdrantIndex.exists`). The folder and the client's lock file stay: the folder can be a link to another
    disk, and without the lock file a second program could open it beside this one."""
    listed, passages = folder / "meta.json", folder / COLLECTIONS
    with _LOCK:
        client = _CLIENTS.pop(("path", str(folder), ""), None)
        with suppress(Exception):  # best effort: the client is dropped either way
            if client is not None:
                client.close()
        for pause in (*_PAUSES, 0.0):
            shutil.rmtree(passages, ignore_errors=True)
            with suppress(OSError):
                listed.unlink(missing_ok=True)
            if not passages.exists() and not listed.exists():
                return
            gc.collect()  # a client that could not open the folder holds its files until then
            time.sleep(pause)
    logger.warning(
        "Files of the earlier embedded Qdrant index could not be removed: another program has them open"
    )


def _read(pointer: Path) -> str:
    """The collection a pointer file names ("" for none: no file, or one that is empty, damaged or unreadable)."""
    try:
        name = pointer.read_text(encoding="utf-8").strip()
    except OSError, UnicodeDecodeError:
        return ""
    return name if _NAME.fullmatch(name) else ""


_NOT_QDRANT = {"JSONDecodeError", "ValidationError"}  # a reply that is not Qdrant's
_NO_ANSWER = {
    "ResponseHandlingException",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "TimeoutException",
}


def _said(exc: BaseException) -> str:
    """
    What went wrong, in words, never what the server answered (qdrant-client quotes the first bytes of a reply in its
    error, whatever service answered at the address): a refused key, a refusal, an error status, a reply that is not
    Qdrant's, no answer, a failed https connection. The exception's class goes to the log only.
    """
    chain: list[BaseException] = []
    seen: BaseException | None = exc
    while seen is not None and len(chain) < 8:
        chain.append(seen)
        seen = seen.__cause__ or seen.__context__
    logger.info("A Qdrant request failed (%s)", " <- ".join(type(e).__name__ for e in chain))
    names = {type(e).__name__ for e in chain}
    status = next(
        (code for e in chain if isinstance(code := getattr(e, "status_code", None), int)), None
    )
    if status == 401:
        return "the server refused the API key (HTTP status 401): check the key"
    if status == 403:
        return "this key does not allow what was asked (HTTP status 403)"
    if status is not None:
        return f"the server answered with an error (HTTP status {status})"
    if any(isinstance(e, ssl.SSLError) for e in chain):
        return "the https connection failed: the server may take http only"
    if names & _NOT_QDRANT:
        return "something answers at this address, but not as a Qdrant server: check the address and port"
    if names & _NO_ANSWER or any(isinstance(e, ConnectionError | TimeoutError) for e in chain):
        return "no answer: the server is down, or the address or port is wrong"
    return "the request failed (the server log names the error)"


def explicit_address(url: str | None, api_key: str | None = None) -> str | None:
    """
    An address with the scheme the client gives one written without (https with an API key, http without), so that
    the address badge, the server's folder and the recipient read the server the client connects to.
    """
    text = (url or "").strip()
    if not text or "//" in text:
        return text or url
    return f"{'https' if api_key else 'http'}://{text}"


def _server_key(url: str) -> str:
    """An address as the client reads it (http when no scheme is given, the host in lower case, port 6333 when none
    is given, the path without a final slash): two spellings of one server share one folder."""
    text = url.strip().replace("\\", "/")
    parts = urlparse(text if "//" in text else f"http://{text}")
    host, port, path = (
        (parts.hostname or "").lower(),
        parts.port or DEFAULT_PORT,
        parts.path.rstrip("/"),
    )
    return f"{(parts.scheme or 'http').lower()}://{host}:{port}{path}"


def server_folder(directory: Path, url: str) -> Path:
    """The folder that keeps the manifest and the collection's name of one server's index, in the engine's folder."""
    return directory / SERVERS / hashlib.sha256(_server_key(url).encode("utf-8")).hexdigest()[:16]


def _built_on_server(manifest: IndexManifest | None) -> tuple[str, str] | None:
    """The server and the collection a manifest's index was built on, read from its location ("<url> (<name>)"); None
    for an embedded index."""
    location = manifest.location if manifest is not None else ""
    url, separator, rest = location.rpartition(" (")
    collection = rest[:-1] if rest.endswith(")") else ""
    if not separator or not url or not collection.startswith(SERVER_PREFIX):
        return None
    return (url, collection) if _NAME.fullmatch(collection) else None


def unplaced_collections(directory: Path) -> dict[str, str]:
    """
    The server collections an earlier version left that no server's folder can hold, each with the address that version
    built it at ("" where it kept none): one that its pointer alone named (a build that stopped half-way, on the
    server of its manifest's index or on another); one at an address without ``https://`` or ``http://``, which can
    be either; its index on a server where this version has one. A rebuild on the server that holds one deletes it.
    """
    found = {}
    for folder in (directory / UNPLACED).glob("*"):
        name, built = _read(folder / POINTER_NAME), _built_on_server(IndexManifest.load(folder))
        if name.startswith(SERVER_PREFIX):
            found[name] = built[0] if built is not None else ""
    return dict(sorted(found.items()))


def unplaced_folder(directory: Path, name: str) -> Path:
    """
    The folder of one of :func:`unplaced_collections`, like a server's: the pointer and, where the build reached its
    end, the manifest, the only record of the documents it holds and of its day. A folder each, so that none is read
    to keep one more. Its own name is short: the collection's holds the account's, which can be long, and a path has a
    limit on Windows.
    """
    return directory / UNPLACED / hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def adopt_earlier_index(directory: Path) -> None:
    """
    An earlier version kept one manifest and one pointer for every place, in ``directory``: the manifest of the last
    build that reached its end, the pointer of the last one begun. The manifest of an index on a server moves to that
    server's folder, so that a build elsewhere neither loses it nor is taken for it. A server collection that no
    server's folder can hold has one of its own (:func:`unplaced_collections`). Reads and writes the workspace only,
    and each name and manifest is in its new place before it leaves the old one.

    One session at a time: at the first start after an upgrade, a second tab that had read the old files removed those
    that the first one's build had just written in their place, and the index had to be built again.
    """
    with path_lock(directory / POINTER_NAME):
        manifest = IndexManifest.load(directory)
        built = _built_on_server(manifest)
        pointed = _read(directory / POINTER_NAME)
        unplaced = {pointed} if pointed.startswith(SERVER_PREFIX) else set()
        if manifest is not None and built is not None:
            url, collection = built
            target = server_folder(directory, url)
            there = _built_on_server(IndexManifest.load(target))
            if "//" not in url or (there is not None and there[1] != collection):
                unplaced.add(collection)
                manifest.save(unplaced_folder(directory, collection))
            else:
                unplaced.discard(collection)
                if there is None:
                    # it names the collection too: no pointer is needed beside it
                    manifest.save(target)
        for name in unplaced:
            pointer = unplaced_folder(directory, name) / POINTER_NAME
            write_atomic(pointer, name, prefix=".collection.")
        # the pointer first: left alone, it would name as without its server an index that its server's folder holds
        if pointed.startswith(SERVER_PREFIX):
            (directory / POINTER_NAME).unlink(missing_ok=True)
        if built is not None:
            (directory / MANIFEST_NAME).unlink(missing_ok=True)


def server_indexes(directory: Path) -> list[tuple[str, str, IndexManifest]]:
    """The indexes this workspace built on Qdrant servers, as (the server, the collection, the manifest), read from the
    servers' folders in the workspace only: no request is made."""
    found = []
    for folder in sorted((directory / SERVERS).glob("*")):
        manifest = IndexManifest.load(folder)
        built = _built_on_server(manifest)
        if manifest is not None and built is not None:
            found.append((built[0], built[1], manifest))
    return found


def _listed(client) -> set[str]:
    """The names of the collections a client lists."""
    return {collection.name for collection in client.get_collections().collections}


def _held(client, names: Collection[str]) -> list[str]:
    """
    Those of ``names`` that a server holds, looked up in its own list of collections: each names the account, and a
    server that does not hold it is not told it. A key that may not list the collections finds none.
    """
    if not names:
        return []
    try:
        listed = _listed(client)
    except Exception as exc:
        _said(exc)  # the kind of the error goes to the log
        return []
    return [name for name in names if name in listed]


def release_clients() -> None:
    """Close every shared client (tests, shutdown)."""
    with _LOCK:
        for client in _CLIENTS.values():
            try:
                client.close()
            except Exception:
                pass  # best-effort clean-up: the client is dropped either way
        _CLIENTS.clear()


def user_collection(account: str | None) -> str:
    """
    How 2.4.0 and 2.4.1 named the collections of an account on a server, before ``_`` and eight characters: after the
    folder they gave the name it signs in with (``shared`` where they gave none), which for an e-mail address is not
    its folder now. Kept so that Settings can say which names to look for: this version makes none from an account.
    """
    safe = re.sub(r"[^a-z0-9_]+", "_", earlier_dirname(account).lower()).strip("_") or "shared"
    return f"{SERVER_PREFIX}{safe}_chunks"


class QdrantIndex(BaseVectorIndex):
    engine = VectorEngine.QDRANT
    name = "qdrant"
    display_name = "Qdrant"
    summary = "Embedded in-memory for small libraries, or a Qdrant server for several users and large libraries."

    def __init__(
        self,
        manifest_dir: Path,
        *,
        path: Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
        engine_dir: Path | None = None,
    ) -> None:
        super().__init__(manifest_dir)
        if path is None and not url:
            raise VectorStoreError("Qdrant needs a local folder (embedded mode) or a server URL.")
        self.path = path
        self.url = url
        self.api_key = api_key
        # on a server, the folder of every place: it names the unplaced collections, which a rebuild looks for
        self.engine_dir = engine_dir

    @classmethod
    def availability(cls) -> Availability:
        return Availability.of_module("qdrant_client", extra="ai")

    @classmethod
    def open(
        cls,
        directory: Path,
        *,
        username: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> QdrantIndex:
        adopt_earlier_index(directory)  # the workspace only: no request is made
        # a server shared by every session: one collection per user, its manifest in the server's folder. The user's
        # name is not used: no server is told it
        if url:
            return cls(
                server_folder(directory, url), url=url, api_key=api_key, engine_dir=directory
            )
        return cls(directory, path=directory / "storage")

    @property
    def mode(self) -> str:
        return "server" if self.url else "embedded"

    def _generation_name(self) -> str:
        """The name of a new collection: at random on a server (never the account), ``chunks_<id>`` embedded."""
        if self.url:
            return f"cmp_{uuid.uuid4().hex}"
        return f"{LOCAL_COLLECTION}_{uuid.uuid4().hex[:8]}"

    @property
    def remote(self) -> bool:
        return self.mode == "server"

    @property
    def _pointer(self) -> Path:
        """The file naming the collection in use, in this place's folder."""
        return self.manifest_dir / POINTER_NAME

    def _pointed(self) -> str:
        """The collection the pointer names ("" when none). A name of the other kind of place is none: embedded, a
        server's, as an earlier version wrote; on a server, one that no version gives a collection there."""
        name = _read(self._pointer)
        return name if name.startswith(SERVER_PREFIX) == bool(self.url) else ""

    def _recorded(self) -> str:
        """The collection on this server that the manifest names ("" when none, and for an embedded index)."""
        built = _built_on_server(self.manifest()) if self.url else None
        return built[1] if built is not None else ""

    @property
    def named_after_account(self) -> bool:
        """Whether the index in use on a server was built by an earlier version, under the account's name: any name
        that is not of this version's form (read from the workspace: no request is made). It is never reused: its
        rebuild deletes it."""
        return bool(self.url) and not _AT_RANDOM.fullmatch(self.active_collection)

    @contextmanager
    def _asking(self):
        """A request to the store: a failure is said in words (:func:`_said`), never by the reply."""
        try:
            yield
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant error at {self._place}: {_said(exc)}") from exc

    @property
    def _place(self) -> str:
        return self.url or "the embedded Qdrant, in your workspace"

    @property
    def location(self) -> str:
        return f"{self.url} ({self.active_collection})" if self.url else str(self.path)

    def _client(self):
        try:
            if self.url:
                return _client(url=self.url, api_key=self.api_key)
            return _client(path=self.path)
        except Exception as exc:
            raise VectorStoreError(
                f"Qdrant could not be opened at {self._place}: {_said(exc)}"
            ) from exc

    def _readable(self) -> bool:
        """Whether the embedded index's files can be read: not once a power cut damaged them, and they are then no
        index. A folder that cannot be read for now (another program has it open, the memory is short) raises: it
        is not damaged, and a build would remove a good index."""
        try:
            self._client()
        except VectorStoreError as exc:
            for_now = RuntimeError | OSError | MemoryError | ImportError | sqlite3.OperationalError
            if isinstance(exc.__cause__, for_now):
                raise
            return False
        return True

    def ping(self) -> tuple[bool, str]:
        """Whether the server answers as Qdrant with this key, and otherwise what failed, in words (the caller names
        the address): it is asked for its list of collections, not counted (with the server's key, every user's)."""
        try:
            client = (
                _client(url=self.url, api_key=self.api_key) if self.url else _client(path=self.path)
            )
            client.get_collections()
            return True, "Qdrant answered with this key"
        except Exception as exc:
            return False, _said(exc)

    @property
    def active_collection(self) -> str:
        """
        Collection holding the current index: the one the pointer names. Without a pointer that can be read, on a
        server the one the manifest names (an earlier version's index is moved to its server's folder without its
        pointer), else ``NO_INDEX``: a name is never worked out from the account, since two installations can share a
        server and a user name. Embedded, a name no build gives: there is no index.
        """
        if self.url:
            return self._pointed() or self._recorded() or NO_INDEX
        return self._pointed() or LOCAL_COLLECTION

    def exists(self) -> bool:
        if self.path is not None:
            if not self._readable():
                return False
            self._remove_unlisted(self.path)
        with self._asking():
            return bool(self._client().collection_exists(self.active_collection))

    def _remove_unlisted(self, folder: Path) -> None:
        """Remove the files of the collections that the client does not list: a rebuild that found them open in
        another program had to leave them. A start alone looks at an index, while it holds its place: no collection
        is being made then."""
        with self._asking():
            listed = _listed(self._client())
        for left in (folder / COLLECTIONS).glob("*"):
            if left.name not in listed:
                shutil.rmtree(left, ignore_errors=True)

    def reset(self, dim: int) -> None:
        with self._asking():
            for pause in _PAUSES:
                try:
                    self._reset(dim)
                    return
                except PermissionError:  # Windows: a file open elsewhere for a moment
                    time.sleep(pause)
            self._reset(dim)  # the last try: its error is the start's

    def _reset(self, dim: int) -> None:
        from qdrant_client import models

        if self.path is None:
            client = self._client()
            self._delete_earlier(client)
        else:
            self._readable()  # raises while another program has the folder open: nothing is removed then
            _empty(self.path)
            client = _client(path=self.path)
        name = self._generation_name()
        write_atomic(self._pointer, name, prefix=".collection.")
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=int(dim), distance=models.Distance.COSINE),
        )
        if self.mode == "server":  # payload indexes have no effect in local mode
            client.create_payload_index(
                name, field_name="source", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def _delete_earlier(self, client) -> None:
        """
        Delete what the earlier builds left on this server: the collection in use (one named after the account
        included), the manifest's where the two differ (an earlier version wrote the new pointer before it deleted the
        earlier collection, and could stop between the two), and the unplaced ones that the server holds. A delete
        that fails ends the start, while the workspace still names what the server holds: the next start tries again.
        """
        for name in sorted({self.active_collection, self._recorded()} - {"", NO_INDEX}):
            if client.collection_exists(name):
                client.delete_collection(name)
        if self.engine_dir is not None:
            for name in _held(client, unplaced_collections(self.engine_dir)):
                client.delete_collection(name)
                shutil.rmtree(unplaced_folder(self.engine_dir, name), ignore_errors=True)

    def add(self, rows: list[ChunkRow]) -> None:
        if not rows:
            return
        with self._asking():
            self._upsert(rows)

    def _upsert(self, rows: list[ChunkRow]) -> None:
        from qdrant_client import models

        self._client().upsert(
            self.active_collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, r.id)),
                    vector=[float(v) for v in r.vector],
                    payload={
                        "text": r.text,
                        "source": r.source,
                        "page": int(r.page),
                        "metadata": r.metadata_json(),
                    },
                )
                for r in rows
            ],
            wait=True,
        )

    def query(self, vector: list[float], k: int, sources: list[str] | None = None) -> list[Hit]:
        with self._asking():
            return self._query(vector, k, sources)

    def _query(self, vector: list[float], k: int, sources: list[str] | None = None) -> list[Hit]:
        from qdrant_client import models

        query_filter = None
        if sources:
            query_filter = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchAny(any=list(sources)))]
            )
        points = (
            self._client()
            .query_points(
                self.active_collection,
                query=[float(v) for v in vector],
                limit=int(k),
                query_filter=query_filter,
                with_payload=True,
                with_vectors=True,
            )
            .points
        )
        hits = []
        for point in points:
            payload = point.payload or {}
            try:
                metadata = json.loads(payload.get("metadata") or "{}")
            except ValueError:
                metadata = {}
            metadata.setdefault("source", payload.get("source", ""))
            metadata.setdefault("page", payload.get("page", -1))
            vec = point.vector if isinstance(point.vector, list) else None
            hits.append(
                Hit(
                    text=payload.get("text", ""),
                    metadata=metadata,
                    score=float(point.score),
                    vector=vec,
                )
            )
        return hits

    def count(self) -> int:
        if not self.exists():
            return 0
        with self._asking():
            return int(self._client().count(self.active_collection, exact=True).count)


__all__ = [
    "LOCAL_COLLECTION",
    "NO_INDEX",
    "QdrantIndex",
    "adopt_earlier_index",
    "explicit_address",
    "release_clients",
    "server_folder",
    "server_indexes",
    "unplaced_collections",
    "unplaced_folder",
    "user_collection",
]
