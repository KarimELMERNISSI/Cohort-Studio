"""The session keys shared between tabs and pages are declared, with the lifetime AppState gives them (ui/keys.py)."""

from __future__ import annotations

import re
from pathlib import Path

from ui.keys import BY_NAME, KEYS
from ui.state import DERIVED_KEYS, KEPT_ON_DATA_CHANGE

ROOT = Path(__file__).resolve().parents[2]


def _source(module: str) -> str:
    return (ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")


def test_each_key_is_declared_once_with_the_lifetime_appstate_gives_it() -> None:
    names = [key.name for key in KEYS]
    assert len(names) == len(set(names))
    for key in KEYS:
        derived, kept = key.name in DERIVED_KEYS, key.name in KEPT_ON_DATA_CHANGE
        if key.lifetime == "page":  # a widget's own state: AppState clears it only on request
            assert derived == key.reset_on_dataset, key.name
            assert kept or not derived, (
                key.name
            )  # kept when the data change, cleared with another dataset
            continue
        lifetime = "session" if not derived else ("dataset" if kept else "data_change")
        assert key.lifetime == lifetime, key.name


def test_a_note_on_suggestions_lives_as_long_as_they_do() -> None:
    """The note that suggestions were drawn without the document library is kept beside them: cleared before them,
    it would leave them shown with no word of it."""
    for note, suggestions in (
        ("ai_suggestions_unsearched", "ai_variable_suggestions"),
        ("refine_suggestions_unsearched", "refine_suggestions_text"),
        ("ai_renaming_suggestions_unsearched", "ai_renaming_suggestions"),
        ("enrichment_unsearched", "enrichment_candidates"),
        ("enrichment_unsearched", "enrichment_formulas"),
    ):
        assert BY_NAME[note].lifetime == BY_NAME[suggestions].lifetime, note
        assert BY_NAME[note].owner == BY_NAME[suggestions].owner, note


def test_the_note_on_a_taxonomy_lives_as_long_as_the_taxonomy() -> None:
    """The open taxonomy outlives a change of the data and another dataset (``offline_taxonomy`` and the engine's own
    are no key AppState clears): its note cleared before it would leave it shown as drawn from the library."""
    assert "offline_taxonomy" not in DERIVED_KEYS
    assert BY_NAME["taxonomy_unsearched"].lifetime == "session"


def test_the_owner_and_the_readers_use_the_key() -> None:
    """A declaration that no longer matches the code fails here, rather than misleading the next change."""
    for key in KEYS:
        name = re.escape(key.name)
        used = re.compile(rf"""(["']){name}\1|session_state\.{name}\b""")
        for module in (key.owner, *key.readers):
            assert used.search(_source(module)), f"{module} does not use {key.name!r}"
