"""
The user's preferences in the session (M5b, step 3): the choices of Settings, kept for the next session.

``seed_session()`` runs after sign-in, once per user: it fills the keys the session has not set yet with the choices
kept in the user's file (manage.preferences); a connector's control seeds itself from them
(``ui.components.connector_selector``). The Settings page saves a choice from the control's ``on_change`` callback,
which seeding never fires; the documents set aside in the document library are saved as the page runs: the names
this session set aside or took back since its last save, as a change to the list the file holds then
(``app_pages.rag_sidebar``). A choice that is no longer offered (a model the provider no longer lists, an engine
this server cannot run) is not used: the page says which, and the file keeps it until the user chooses again.

The order of a choice is the session's (the control, or the running engine), then the preference, then the server's
setting, then the default. No key, password or confirmation is ever saved (audit E6).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from core.registry import as_code
from manage.preferences import (
    Preferences,
    load_preferences,
    read_preferences,
    update_preferences,
)
from ui.session_scope import get_current_scope

PREFERENCES_KEY = "_preferences"  # the user's preferences, read once per session
IMPORT_DAYFIRST = (
    "import_default_dayfirst"  # Settings > Import: whether a new import reads dates day first
)
# until the user chooses: dates in the region the application serves are written 31/12/2024; read month first by
# mistake, a date written on one of the first 12 days of a month swaps its day and month without a word
DAYFIRST_DEFAULT = True
SEEDED_KEY = "_preferences_seeded"  # the user whose preferences seeded this session


def current() -> Preferences:
    """The signed-in user's preferences (none outside a signed-in session)."""
    prefs = st.session_state.get(PREFERENCES_KEY)
    if isinstance(prefs, Preferences):
        return prefs
    scope = get_current_scope()
    prefs = load_preferences(scope) if scope is not None else Preferences()
    st.session_state[PREFERENCES_KEY] = prefs
    return prefs


def seed_session() -> None:
    """After sign-in, once per user: the choices kept from the last session, for the keys not set yet."""
    scope = get_current_scope()
    ss = st.session_state
    if scope is None or ss.get(SEEDED_KEY) == scope.username:
        return
    ss.pop(PREFERENCES_KEY, None)  # another user signed in: their own file
    ss[SEEDED_KEY] = scope.username
    prefs = current()
    if prefs.import_dayfirst is not None and "import_default_dayfirst" not in ss:
        ss["import_default_dayfirst"] = prefs.import_dayfirst


def import_dayfirst() -> bool:
    """Whether a new import reads dates day first: the user's choice (Settings > Import), else the default."""
    return bool(st.session_state.get(IMPORT_DAYFIRST, DAYFIRST_DEFAULT))


def stored() -> tuple[Preferences, frozenset[str]]:
    """The signed-in user's preferences as their file holds them now, and the names of the fields that the file
    may hold and that could not be read (``manage.preferences.read_preferences``); no preference and no name
    outside a signed-in session. The session's own copy is read once (``current``): another session of the
    user, a second tab, may have written since. The session's copy is left as it is."""
    scope = get_current_scope()
    return read_preferences(scope) if scope is not None else (Preferences(), frozenset())


def save(**changes: Any) -> bool:
    """Keep these choices for the next session (an ``on_change`` callback); whether the file now holds them.
    Never raises: see update_preferences."""
    scope = get_current_scope()
    if scope is None:
        return False
    saved = update_preferences(scope, **changes)
    if saved is not None:
        st.session_state[PREFERENCES_KEY] = saved
    return saved is not None


def shown(name: str) -> str:
    """A saved name, as code in a notice: the file is the user's, and its text must not become a link or a format."""
    return as_code(name)


def save_from(key: str, name: str, *, provider: str | None = None, auto: str | None = None) -> None:
    """
    An ``on_change`` callback: keep the value of the control ``key`` as the preference ``name`` (for ``provider``,
    for the models). The value ``auto`` (the server's default) forgets the preference.
    """
    value = st.session_state.get(key)
    if value is not None and value == auto:
        value = None
    save(**{name: {provider: value} if provider is not None else value})


__all__ = [
    "PREFERENCES_KEY",
    "SEEDED_KEY",
    "current",
    "save",
    "shown",
    "save_from",
    "seed_session",
    "stored",
]
