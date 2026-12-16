"""
An upload box's files, once a page has stored them.

Streamlit holds each upload in the server's memory, under the session that made it, until the user takes the file
out of the box with its cross or the session ends. A page that stores its uploads and then draws its box empty
leaves no cross to click: ``release`` drops those copies at once.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from streamlit.runtime.scriptrunner import get_script_run_ctx

logger = logging.getLogger(__name__)


def release(uploaded_files: Iterable[Any]) -> bool:
    """
    Drop the copies that Streamlit holds of these uploads in the server's memory; whether it could be asked.

    Streamlit gives a script no public way to do it. The run's context names the session and Streamlit's store of
    uploads, and the store that keeps them in memory removes one file of one session: what the box's cross asks
    for. Where a later Streamlit no longer offers this, nothing is dropped and one log line says so: the copies
    then leave the memory when the session ends, as every upload does. Never raises for Streamlit's side.
    """
    ctx = get_script_run_ctx(suppress_warning=True)
    remove = getattr(getattr(ctx, "uploaded_file_mgr", None), "remove_file", None)
    session_id = getattr(ctx, "session_id", None)
    if not callable(remove) or not session_id:
        logger.warning(
            "Uploads not dropped from the server's memory: Streamlit's store of uploads cannot be asked"
        )
        return False
    try:
        for uploaded_file in uploaded_files:
            remove(session_id, uploaded_file.file_id)
    except Exception as exc:
        # another Streamlit, whose store answers the call otherwise: never in the way of the page that stored
        logger.warning("Uploads not dropped from the server's memory (%s)", type(exc).__name__)
        return False
    return True


__all__ = ["release"]
