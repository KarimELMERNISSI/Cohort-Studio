"""
An upload's copy in the server's memory is dropped once a page has stored it (ui/uploads.py).

Streamlit offers a script no public way to free an upload: ``release`` asks the store of uploads that the run's
context names. These tests hold that request to Streamlit's own classes, so that a Streamlit that changes them
is seen at its update, and not by copies that stay in memory.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace

import pytest
from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
from streamlit.runtime.scriptrunner import ScriptRunContext
from streamlit.runtime.uploaded_file_manager import UploadedFileRec

from ui import uploads


def _held(manager: MemoryUploadedFileManager, session: str, *file_ids: str) -> list[str]:
    return [rec.file_id for rec in manager.get_files(session, list(file_ids))]


def _upload(file_id: str) -> SimpleNamespace:
    """What a page holds of an upload: Streamlit's UploadedFile carries the id of its copy."""
    return SimpleNamespace(file_id=file_id, name=f"{file_id}.pdf")


def test_the_copies_of_stored_uploads_leave_streamlits_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The uploads named leave the session's store, by their ids; the session's other uploads and another
    session's stay. The context a script run gets holds the two names the request reads."""
    assert {"session_id", "uploaded_file_mgr"} <= {
        field.name for field in dataclasses.fields(ScriptRunContext)
    }
    manager = MemoryUploadedFileManager("/upload")
    for session, file_id in (("mine", "a"), ("mine", "b"), ("mine", "c"), ("theirs", "a")):
        manager.add_file(
            session, UploadedFileRec(file_id, f"{file_id}.pdf", "application/pdf", b"%PDF")
        )
    ctx = SimpleNamespace(session_id="mine", uploaded_file_mgr=manager)
    monkeypatch.setattr(uploads, "get_script_run_ctx", lambda suppress_warning=False: ctx)

    assert uploads.release([_upload("a"), _upload("b")]) is True
    assert _held(manager, "mine", "a", "b", "c") == ["c"]
    assert _held(manager, "theirs", "a") == ["a"]
    # an upload already gone, and no upload at all: nothing to drop, and no error
    assert uploads.release([_upload("a")]) is True and uploads.release([]) is True
    assert _held(manager, "mine", "c") == ["c"]


def _refuses(session_id: str) -> None:  # a Streamlit whose store takes other arguments
    raise TypeError("remove_file() takes 2 positional arguments")


def _fails(session_id: str, file_id: str) -> None:  # a store that fails in a way of its own
    raise RuntimeError(f"no file {file_id}")


@pytest.mark.parametrize(
    "ctx",
    [
        None,
        SimpleNamespace(session_id="mine"),
        SimpleNamespace(session_id="mine", uploaded_file_mgr=SimpleNamespace()),
        SimpleNamespace(session_id="", uploaded_file_mgr=MemoryUploadedFileManager("/upload")),
        SimpleNamespace(session_id="mine", uploaded_file_mgr=SimpleNamespace(remove_file=_refuses)),
        SimpleNamespace(session_id="mine", uploaded_file_mgr=SimpleNamespace(remove_file=_fails)),
    ],
    ids=[
        "no-run",
        "no-store",
        "a-store-without-the-request",
        "no-session",
        "another-signature",
        "an-error-of-its-own",
    ],
)
def test_a_streamlit_that_offers_no_way_is_logged_and_nothing_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, ctx: object
) -> None:
    """Outside a script run, or with a Streamlit whose store of uploads cannot be asked this way, nothing is
    dropped: the page goes on, and one log line says so without naming a file."""
    monkeypatch.setattr(uploads, "get_script_run_ctx", lambda suppress_warning=False: ctx)
    with caplog.at_level(logging.WARNING, logger="ui.uploads"):
        assert uploads.release([_upload("PLANTED-name")]) is False
    lines = [record.getMessage() for record in caplog.records if record.name == "ui.uploads"]
    assert len(lines) == 1 and lines[0].startswith("Uploads not dropped from the server's memory")
    assert "PLANTED" not in caplog.text
