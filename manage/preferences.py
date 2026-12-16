"""
The user's preferences: the choices made in Settings, kept for the next session (M5b, step 3).

A preference is not a setting. A setting is the server's (utils.settings, read from the environment); a preference is
the user's choice among what the server allows: the day-first reading of dates on import, the AI engine and its
models, the graph renderer, the vector database, the Ollama address and the Qdrant server chosen among those the
server offers (manage.server_addresses: never one a user typed), and the documents of the user's library set aside
under "Documents to index" (their file names, nothing of their content). No key, password or confirmation is ever
stored: a cloud provider saved here starts nothing until the user confirms again in the session (audit E6), and a kept
address that the server no longer offers is named and not used.

The file is ``<workspace>/preferences.json``, read whole and written whole, atomically, under a lock. A missing or
unreadable file gives no preference; a field that is not valid is left out, and the others are kept. A file too large
to be read back is not written: the file kept before stays.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
)

from core.workspace import UserScope, path_lock, write_atomic
from utils.settings import server_address

logger = logging.getLogger(__name__)

FILE_NAME = "preferences.json"
VERSION = 1
# A preferences file holds a few hundred bytes: a larger one, or a longer name, is not read (a hostile file must not
# hold up the page or be carried in the session)
MAX_BYTES = 64 * 1024
Name = Annotated[str, StringConstraints(max_length=200)]
# a PDF's file name in the user's document library (255: the longest name a file system gives a file)
DocumentName = Annotated[str, StringConstraints(min_length=1, max_length=255)]


def _listed_form(value: str) -> str:
    """An address as Settings offers it ("" for the embedded Qdrant): a hand-edited one with credentials, a query or
    another spelling is not read (the field's name is logged, never its value)."""
    if value and server_address(value) != value:
        raise ValueError("not an address as Settings offers it")
    return value


Address = Annotated[str, StringConstraints(max_length=200), AfterValidator(_listed_form)]


class Preferences(BaseModel):
    """The choices kept for the next session. Every field is optional: unset, the setting or the default applies."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    version: int = VERSION
    import_dayfirst: bool | None = None
    ai_provider: Name | None = None
    ai_chat_model: dict[Name, Name] = Field(default_factory=dict, max_length=50)  # by provider
    ai_embedding_model: dict[Name, Name] = Field(default_factory=dict, max_length=50)  # by provider
    # Claude answers; another provider embeds the documents
    ai_claude_embedding_provider: Name | None = None
    graph_renderer: Name | None = None
    vector_store: Name | None = None
    # an address chosen among those the server offers (manage.server_addresses); "" for the Qdrant server: the embedded
    # Qdrant, chosen. A kept address the server no longer offers is named in Settings and not used
    ollama_address: Address | None = None
    ollama_embedding_address: Address | None = None  # the Ollama that embeds Claude's documents
    qdrant_server: Address | None = None
    # Settings > Document library: the documents deselected under "Documents to index", by their file names. A
    # session's first showing of the list selects every other document, so that a PDF added since is selected; a
    # document that left the library leaves this list the next time the page shows the library. A session writes
    # the names it set aside or took back, not its whole list (the page gives update_preferences a function)
    documents_set_aside: tuple[DocumentName, ...] = Field(default=(), max_length=500)


# the fields kept by provider: a change to one provider's model keeps the others'
_BY_PROVIDER = ("ai_chat_model", "ai_embedding_model")


def preferences_path(scope: UserScope) -> Path:
    return scope.root / FILE_NAME


def _valid_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """The fields of ``raw`` that are valid on their own: one wrong field does not lose the others."""
    clean: dict[str, Any] = {}
    for name in Preferences.model_fields:
        if name not in raw:
            continue
        try:
            Preferences.model_validate({name: raw[name]})
        except ValidationError:
            logger.warning("A saved preference is not valid and is ignored: %s", name)
            continue
        clean[name] = raw[name]
    return clean


def read_preferences(scope: UserScope) -> tuple[Preferences, frozenset[str]]:
    """The user's preferences, and the names of the fields that the file may hold and that were not read: every
    field when the file is there and cannot be read (too large, not JSON, no map of preferences), a field that is
    not valid otherwise, none for a missing file. A page whose default would undo a choice the file may hold
    (a document set aside, selected again) can then say so. Logged without the file's content."""
    path = preferences_path(scope)
    everything = frozenset(Preferences.model_fields)
    try:
        if path.stat().st_size > MAX_BYTES:
            logger.warning(
                "The preferences file is too large to be preferences: no preference is used"
            )
            return Preferences(), everything
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Preferences(), frozenset()
    except (OSError, ValueError, RecursionError) as exc:  # RecursionError: nested too deeply
        logger.warning(
            "The preferences file cannot be read (%s): no preference is used", type(exc).__name__
        )
        return Preferences(), everything
    if not isinstance(raw, dict):
        logger.warning("The preferences file holds no preferences: no preference is used")
        return Preferences(), everything
    clean = _valid_fields(raw)
    return Preferences.model_validate(clean), (frozenset(raw) & everything) - frozenset(clean)


def load_preferences(scope: UserScope) -> Preferences:
    """The user's preferences; none when the file is missing or unreadable (logged without its content)."""
    return read_preferences(scope)[0]


def update_preferences(scope: UserScope, **changes: Any) -> Preferences | None:
    """
    Keep these choices for the next session. ``None`` forgets a choice; for the models, a mapping changes the
    providers it names (``None`` for a provider forgets its model). A function is a change to what the file holds:
    it is given the value the file holds now, under the file's lock, and answers the value to keep, so that two
    sessions of one user each change a list and neither replaces the other's. Never raises for the file: a
    preference that cannot be saved is logged, the session goes on, and None is returned (the file kept before
    stays: also when the new one would be too large to be read back). An unknown name is a programming error.
    """
    unknown = sorted(set(changes) - set(Preferences.model_fields) - {"version"})
    if unknown:
        raise TypeError(f"not a preference: {', '.join(unknown)}")
    path = preferences_path(scope)
    with path_lock(path):
        current = load_preferences(scope).model_dump()
        for name, change in changes.items():
            # a function is a change to what the file holds now: another session of the user may have written since
            value: Any = change(current[name]) if callable(change) else change
            if name in _BY_PROVIDER and value is not None:
                merged = {**current.get(name, {}), **value}
                current[name] = {
                    provider: model for provider, model in merged.items() if model is not None
                }
            elif value is None:  # forgotten: as a file that never held it
                current[name] = Preferences.model_fields[name].get_default(
                    call_default_factory=True
                )
            else:
                current[name] = value
        try:
            preferences = Preferences.model_validate(current)
        except ValidationError as exc:
            logger.warning(
                "Preferences not saved: %s", ", ".join(str(e["loc"][0]) for e in exc.errors())
            )
            return None
        data = {
            name: value
            for name, value in preferences.model_dump().items()
            if value is not None and value not in ({}, ())
        }
        text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        if len(text.encode("utf-8")) > MAX_BYTES:
            # written, it would not be read back, and every preference would be lost with it
            logger.warning("Preferences not saved: the file would be too large to be read back")
            return None
        try:
            write_atomic(path, text, prefix=".preferences.")
        except OSError as exc:
            logger.warning("Preferences not saved (%s)", type(exc).__name__)
            return None
        return preferences


__all__ = [
    "FILE_NAME",
    "Preferences",
    "load_preferences",
    "preferences_path",
    "read_preferences",
    "update_preferences",
]
