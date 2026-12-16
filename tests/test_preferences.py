"""The user's preferences, kept for the next session, never a secret (manage/preferences.py, M5b step 3)."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import pytest

import utils.data_paths as dp
from core.workspace import UserScope
from manage.preferences import (
    Preferences,
    load_preferences,
    preferences_path,
    read_preferences,
    update_preferences,
)


@pytest.fixture
def scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UserScope:
    monkeypatch.setattr(dp, "DATA_ROOT", str(tmp_path))
    return UserScope.for_user("alice")


def test_no_file_gives_no_preference(scope: UserScope) -> None:
    assert load_preferences(scope) == Preferences()


def test_choices_are_kept_and_merged_by_provider(scope: UserScope) -> None:
    update_preferences(scope, import_dayfirst=True, ai_provider="gemini")
    update_preferences(scope, ai_chat_model={"gemini": "gemini-2.5-flash"})
    update_preferences(
        scope, ai_chat_model={"ollama": "llama3.2"}
    )  # keeps the other provider's model
    prefs = load_preferences(scope)
    assert prefs.import_dayfirst is True and prefs.ai_provider == "gemini"
    assert prefs.ai_chat_model == {"gemini": "gemini-2.5-flash", "ollama": "llama3.2"}
    update_preferences(scope, ai_provider=None, ai_chat_model={"gemini": None})  # None forgets
    prefs = load_preferences(scope)
    assert prefs.ai_provider is None and prefs.ai_chat_model == {"ollama": "llama3.2"}
    text = preferences_path(scope).read_text(encoding="utf-8")
    assert list(json.loads(text)) == sorted(json.loads(text))  # sorted keys, unset fields left out
    assert "ai_provider" not in json.loads(text)
    assert [p.name for p in preferences_path(scope).parent.iterdir() if p.suffix == ".tmp"] == []


def test_an_unreadable_file_gives_no_preference_and_is_not_logged(
    scope: UserScope, caplog: pytest.LogCaptureFixture
) -> None:
    preferences_path(scope).parent.mkdir(parents=True, exist_ok=True)
    preferences_path(scope).write_text("{not json PLANTED-CONTENT", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert load_preferences(scope) == Preferences()
    assert "PLANTED-CONTENT" not in caplog.text


def test_a_wrong_field_does_not_lose_the_others(scope: UserScope) -> None:
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"import_dayfirst": "maybe", "graph_renderer": "plotly"}), encoding="utf-8"
    )
    prefs = load_preferences(scope)
    assert prefs.import_dayfirst is None and prefs.graph_renderer == "plotly"


def test_no_secret_is_ever_a_preference(scope: UserScope) -> None:
    """Keys, passwords and consent stay in the session (audit E6): a preference holds none."""
    words = ("key", "password", "secret", "token", "consent")
    assert not [name for name in Preferences.model_fields if any(w in name for w in words)]
    assert not [f for f in Preferences.model_fields.values() if "Secret" in str(f.annotation)]
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"api_key": "AIza-PLANTED", "rag_consent": True}), encoding="utf-8")
    assert "PLANTED" not in repr(load_preferences(scope))
    update_preferences(scope, vector_store="lancedb")
    text = path.read_text(encoding="utf-8")
    assert "PLANTED" not in text and "consent" not in text  # dropped, never written back


def test_an_unknown_name_is_refused(scope: UserScope) -> None:
    with pytest.raises(TypeError, match="api_key"):
        update_preferences(scope, api_key="x")


def test_concurrent_changes_are_all_kept(scope: UserScope) -> None:
    """Two tabs of one user saving at once: the file is read, changed and written under a lock."""
    providers = [f"provider{i}" for i in range(8)]
    threads = [
        threading.Thread(
            target=update_preferences, args=(scope,), kwargs={"ai_chat_model": {p: f"model-{p}"}}
        )
        for p in providers
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert load_preferences(scope).ai_chat_model == {p: f"model-{p}" for p in providers}


@pytest.mark.parametrize(
    "content",
    [
        "[" * 100_000 + "]" * 100_000,  # nested too deeply: json raises RecursionError
        '{"ai_provider": "' + "x" * 70_000 + '"}',  # larger than any preferences file
    ],
    ids=["nested-too-deeply", "too-large"],  # an id holding the content is too long for Windows
)
def test_a_hostile_file_gives_no_preference(scope: UserScope, content: str) -> None:
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    assert load_preferences(scope) == Preferences()
    assert update_preferences(scope, vector_store="lancedb") is not None  # and saving starts afresh


def test_names_and_maps_are_bounded(scope: UserScope) -> None:
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    many = {f"p{i}": "m" for i in range(60)}
    path.write_text(
        json.dumps({"ai_provider": "y" * 300, "ai_chat_model": many, "graph_renderer": "plotly"}),
        encoding="utf-8",
    )
    prefs = load_preferences(scope)
    assert (
        prefs.ai_provider is None and prefs.ai_chat_model == {} and prefs.graph_renderer == "plotly"
    )


def test_the_documents_set_aside_are_kept_by_name_and_forgotten(scope: UserScope) -> None:
    """Settings > Document library keeps the documents deselected under "Documents to index", by their names.
    An empty list, or None, leaves a file that holds no such field, and the other choices stay."""
    update_preferences(
        scope, graph_renderer="plotly", documents_set_aside=("kidney.pdf", "bmi.pdf")
    )
    assert load_preferences(scope).documents_set_aside == ("kidney.pdf", "bmi.pdf")
    text = preferences_path(scope).read_text(encoding="utf-8")
    assert json.loads(text)["documents_set_aside"] == ["kidney.pdf", "bmi.pdf"]
    update_preferences(scope, documents_set_aside=["bmi.pdf"])  # a list is read as well
    assert load_preferences(scope).documents_set_aside == ("bmi.pdf",)
    for nothing in ((), None):
        update_preferences(scope, documents_set_aside=("bmi.pdf",))
        saved = update_preferences(scope, documents_set_aside=nothing)
        assert saved is not None and saved.documents_set_aside == ()
        text = preferences_path(scope).read_text(encoding="utf-8")
        assert "documents_set_aside" not in text and json.loads(text)["graph_renderer"] == "plotly"


def test_a_function_changes_what_the_file_holds_now(scope: UserScope) -> None:
    """Two sessions of one user each set a document aside. A list written whole by the second would lose the
    first's name. A function is given the list the file holds at that moment and answers the one to keep; what
    it answers is bounded as any other value, and the other choices stay."""
    update_preferences(scope, graph_renderer="plotly", documents_set_aside=("bmi.pdf",))
    given: list[object] = []

    def with_kidney(held: tuple[str, ...]) -> tuple[str, ...]:
        given.append(held)
        return (*held, "kidney.pdf")

    saved = update_preferences(scope, documents_set_aside=with_kidney)
    assert given == [("bmi.pdf",)]
    assert saved is not None and saved.documents_set_aside == ("bmi.pdf", "kidney.pdf")
    saved = update_preferences(
        scope, documents_set_aside=lambda held: tuple(n for n in held if n != "bmi.pdf")
    )
    assert saved is not None and load_preferences(scope).documents_set_aside == ("kidney.pdf",)
    assert load_preferences(scope).graph_renderer == "plotly"
    # a file that holds no list yet gives the function an empty one
    update_preferences(scope, documents_set_aside=None)
    update_preferences(scope, documents_set_aside=with_kidney)
    assert given[-1] == () and load_preferences(scope).documents_set_aside == ("kidney.pdf",)
    # what the function answers is not saved when it is no list of names
    before = preferences_path(scope).read_text(encoding="utf-8")
    assert update_preferences(scope, documents_set_aside=lambda held: (*held, "")) is None
    assert preferences_path(scope).read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "content",
    ['{"documents_set_aside": ["bmi.pdf"]', '["bmi.pdf"]', '{"ai_provider": "' + "x" * 70_000],
    ids=["not-json", "no-map", "too-large"],
)
def test_a_file_that_cannot_be_read_names_every_field_as_not_read(
    scope: UserScope, content: str
) -> None:
    """A missing file holds no choice. A file that is there and cannot be read may hold any: the reading says
    so, where it gave the same empty preferences for both, and a page can then tell its user that a choice
    kept before may not have been followed."""
    assert read_preferences(scope) == (Preferences(), frozenset())
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    assert read_preferences(scope) == (Preferences(), frozenset(Preferences.model_fields))
    assert load_preferences(scope) == Preferences()


def test_a_field_that_is_not_valid_is_named_as_not_read(scope: UserScope) -> None:
    """One name that is no file's name loses the whole list of the documents set aside: the reading names that
    field, and only it; the other choices are read, and a name the file holds that is no preference is not one."""
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    held = {"documents_set_aside": ["bmi.pdf", ""], "graph_renderer": "plotly", "other": 1}
    path.write_text(json.dumps(held), encoding="utf-8")
    assert read_preferences(scope) == (
        Preferences(graph_renderer="plotly"),
        frozenset({"documents_set_aside"}),
    )
    held["documents_set_aside"] = ["bmi.pdf"]
    path.write_text(json.dumps(held), encoding="utf-8")
    preferences, not_read = read_preferences(scope)
    assert preferences.documents_set_aside == ("bmi.pdf",) and not_read == frozenset()


@pytest.mark.parametrize(
    "wrong",
    [[f"d{i}.pdf" for i in range(501)], ["x" * 256], ["bmi.pdf", ""], "bmi.pdf", [1]],
    ids=["too-many", "a-name-too-long", "an-empty-name", "not-a-list", "not-a-name"],
)
def test_the_documents_set_aside_are_bounded(scope: UserScope, wrong: object) -> None:
    """More than 500 names, a name longer than a file's, an empty one, or what is no list of names: not read
    (the other choices are), and not saved."""
    path = preferences_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    held = json.dumps({"documents_set_aside": wrong, "graph_renderer": "plotly"})
    path.write_text(held, encoding="utf-8")
    prefs = load_preferences(scope)
    assert prefs.documents_set_aside == () and prefs.graph_renderer == "plotly"
    assert update_preferences(scope, documents_set_aside=wrong) is None
    assert path.read_text(encoding="utf-8") == held


@pytest.mark.parametrize(
    "names",
    [
        tuple(f"{i:03d}-PLANTED-" + "n" * 239 + ".pdf" for i in range(500)),
        # the file is measured in bytes when it is read: in characters, these names are within its size
        tuple(
            f"{i:03d}-PLANTED-" + "\N{LATIN SMALL LETTER E WITH ACUTE}" * 239 + ".pdf"
            for i in range(150)
        ),
    ],
    ids=["many-long-names", "two-byte-letters"],
)
def test_a_file_too_large_to_be_read_back_is_not_written(
    scope: UserScope, caplog: pytest.LogCaptureFixture, names: tuple[str, ...]
) -> None:
    """Names of 255 characters are each within their bound, and together make a file larger than the one that is
    read: written, it would give no preference at the next session, and the next save would start afresh from
    none. It is not written: the file kept before stays, and the log line holds no name."""
    update_preferences(scope, graph_renderer="plotly", documents_set_aside=("bmi.pdf",))
    path = preferences_path(scope)
    before = path.read_text(encoding="utf-8")
    assert {len(name) for name in names} == {255}
    with caplog.at_level(logging.WARNING):
        assert update_preferences(scope, documents_set_aside=names) is None
    assert "too large to be read back" in caplog.text and "PLANTED" not in caplog.text
    assert path.read_text(encoding="utf-8") == before
    assert [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"] == []
    prefs = load_preferences(scope)
    assert prefs.documents_set_aside == ("bmi.pdf",) and prefs.graph_renderer == "plotly"
    # a list that fits is kept whole
    assert update_preferences(scope, documents_set_aside=names[:100]) is not None
    assert load_preferences(scope).documents_set_aside == names[:100]
