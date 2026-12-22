"""Central logging configuration. Call ``configure_logging()`` once from the application entry point.

Every record is written without API keys (:func:`redact_secrets`): a provider's error can quote the key it refused,
as Google does for a suspended key ("Consumer 'api_key:...' has been suspended").

No record holds an exception's text as Python writes it: an error raised while computing on the data can quote a
cell ("could not convert string to float: 'Jean Dupont'"), and a file's error its path, which names the account.
- A logging call names a caught exception by its kind (``type(exc).__name__`` or :func:`exception_kind`) where the
  failure comes from the data, or whenever it is unsure, and through :func:`exception_said` for a service's error;
  never by the exception itself, its ``str``, or a message built from it beforehand. A quality gate reads the
  logging calls for it (``tests/test_quality_gates.py``).
- Under those calls, :func:`records_without_values` writes every exception that reaches a record as itself by its
  kind alone, whichever logger makes the record. Each entry point installs it through :func:`configure_logging`:
  ``main.py``, every command of ``manage_users.py``, and the test suite.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import traceback
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from utils.settings import get_settings, secret_values

_configured = threading.Event()  # set once the root logger is configured
# at WARNING whatever CMP_LOG_LEVEL says: an HTTP library writes a line for each request, and at DEBUG Anthropic's
# own library writes the request whole, its prompt included
_NOISY_LIBRARIES = ("httpx", "httpcore", "httpx2", "httpcore2", "urllib3", "lancedb", "qdrant_client", "portalocker", "watchdog", "PIL", "matplotlib", "numba", "anthropic", "openai", "google_genai")

REDACTED = "[redacted]"
_KEYS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),  # Google
    re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}"),  # OpenAI, Anthropic
)
_KEY_FIELD = re.compile(
    r"(?i)\b(api[_-]?key|x-api-key|authorization)(['\"]?\s*[:=]\s*['\"]?(?:bearer\s+)?)([^\s'\",;&}]{8,})"
)


_URL_CREDENTIALS = re.compile(r"(?<=://)[^/\s@]+@")  # http://user:password@host


def redact_secrets(text: str) -> str:
    """The text without API keys: the values of the configured secrets (variables named ``*API_KEY``,
    ``*_SECRET`` or ``*_PASSWORD``, as set and without their surrounding spaces), Google, OpenAI and Anthropic keys,
    the credentials of an address (``http://user:password@host``), and the value of an ``api_key: ...``,
    ``x-api-key: ...`` or ``Authorization: ...`` field."""
    for value in secret_values():  # read as they are, never validated: a wrong setting cannot stop the redaction
        if value in text:
            text = text.replace(value, REDACTED)
    for pattern in _KEYS:
        text = pattern.sub(REDACTED, text)
    text = _URL_CREDENTIALS.sub(f"{REDACTED}@", text)
    return _KEY_FIELD.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def single_line(value: object) -> str:
    """
    ``value`` on one line, for a log entry: a typed name, path or formula cannot forge another entry. Each
    character that is not printable is written as its escape (``\\n``, ``\\x1b``, ``\\u2028``): a line break
    of another kind (U+2028, U+0085) breaks a line in many log viewers, and a terminal's escape rewrites the
    screen of whoever reads the log.
    """
    text = str(value)
    if not text.isprintable():
        text = "".join(
            one if one.isprintable() else one.encode("unicode_escape").decode("ascii") for one in text
        )
    # no line break is left (each was written as its escape): the replace changes nothing, and says so to the code
    # scan, which cannot tell a printable text from one that holds a line break
    return text.replace("\n", "\\n")


AUDIT_LOGGER = "cohortstudio.audit"


def audit_logger() -> logging.Logger:
    """
    The logger of the record an organisation answers from: who confirmed that study data may go to an AI
    recipient, who withdrew it, the confirmations a sign-out ended, and the engines started under one. At INFO
    whatever ``CMP_LOG_LEVEL`` says: that setting quiets the rest of the log, and must not silence this record.
    The record is the server's log, kept as long as the log is (``.env.example`` says how).
    """
    found = logging.getLogger(AUDIT_LOGGER)
    found.setLevel(logging.INFO)
    return found


# a quoted string (not an apostrophe inside a word, as in "the file's"), and a path of two parts or more (not a URL's).
# A folder's name can hold spaces (C:\Users\Jean Dupont\...): a part with spaces counts while a separator follows it,
# so the last part, the file's name, ends at the first space
_QUOTED_TEXT = re.compile(r"(?<![A-Za-z0-9])'[^'\n]*'(?![A-Za-z0-9])|\"[^\"\n]*\"")
# the same, read as Python writes a string that holds both kinds of quote ('isn\'t "x"'): a quote after a backslash
# is inside the string, which is then taken whole, and opens none. Neither reading is enough alone: the first stops
# at the quote inside, this one does not close a string that ends with a backslash, as a folder's path does
# ("C:\data\"). _quoted_hidden hides what either takes. A quote after a backslash opens no string (the look-behind):
# a line of thousands of such quotes, cut before its end, opens one string, where each quote would open a reading
# to the line's end and the text would hold the whole server for seconds (the pattern engine runs under the
# interpreter's lock). The string's body gives nothing back once read (*+)
_QUOTED_WHOLE = re.compile(r"(?<![A-Za-z0-9\\])'(?:[^'\\\n]|\\.)*+'(?![A-Za-z0-9])|(?<!\\)\"(?:[^\"\\\n]|\\.)*+\"")
# a quote that opens a string (not an apostrophe after a letter a to z or a digit, as the readings above take it):
# where neither reading closes it, the string was cut before its end, and the rest of its line is the value
# (_quoted_hidden)
_QUOTE_OPENS = re.compile(r"(?<![A-Za-z0-9])['\"]")
# bytes, as Python writes them (b'...', or b"..." when they hold an apostrophe): a quote after a letter opens no string
# for the readings above, and an HTTP library quotes so what breaks the protocol in a reply ("illegal chunk header:
# bytearray(b'...')"). Read last, on what they left, to the closing quote or to the end of the line: it only ever hides
# more
_BYTES_TEXT = re.compile(
    r"(?<![A-Za-z0-9])b(?:'(?:[^'\\\n]|\\.)*+'?|\"(?:[^\"\\\n]|\\.)*+\"?)"
)
_PATH_PART = r"[^\\/\s'\"():;,]+"
_PATH_TEXT = re.compile(
    rf"(?<![\w:/.])(?:[A-Za-z]:)?(?:[\\/]{_PATH_PART}(?: {_PATH_PART})*(?=[\\/]))+[\\/]{_PATH_PART}"
)


def _line_end(text: str, at: int) -> int:
    """Where the line that holds ``at`` ends: its line end, or the text's end."""
    found = text.find("\n", at)
    return len(text) if found < 0 else found


def _quoted_hidden(text: str) -> str:
    """
    Every quoted string as "…", by both readings of the text itself: what either takes is hidden, and two takes that
    overlap are hidden as one. One reading is never applied to what the other left: the closing quote of a string the
    first hid would open a string for the second, and the text between two strings would be the one shown.

    A string cut before its closing quote hides the rest of its line: Python cuts a long value there (``int()``
    writes the first 200 characters of what it could not read, a cell of free text for a recorded change of type),
    and what follows the opening quote is the value. Two forms are read as cut:

    - a quote that opens a string and that neither reading closes;
    - a string of the first reading whose closing quote follows a backslash, when the reading with the backslash
      takes no string over its opening quote: read as Python writes it, that quote is inside the string, and nothing
      closes it (``'the participants\\' diary says "pain" ...``, cut). A folder's path written with its last
      backslash by a writer that adds none has the same form, and the words after it on its line go with it.

    A line whose strings are all closed keeps the words around them.
    """
    whole = [found.span() for found in _QUOTED_WHOLE.finditer(text)]
    taken = list(whole)
    over = cut_to = 0  # the string of the backslash reading that ends after the one read; where the last cut ends
    for start, end in (found.span() for found in _QUOTED_TEXT.finditer(text)):
        while over < len(whole) and whole[over][1] <= start:
            over += 1
        closed = text[end - 2] != "\\" or (over < len(whole) and whole[over][0] <= start)
        if not closed and start >= cut_to:  # inside a cut already made, the line's end is not looked for again
            end = cut_to = _line_end(text, start)
        taken.append((start, end))
    taken.sort()
    cut: list[tuple[int, int]] = []  # from a quote that nothing closes to the end of its line
    read_to = 0  # each character is read once: the search goes on after a string taken, or after a line hidden
    for start, end in [*taken, (len(text), len(text))]:
        while read_to < start and (opened := _QUOTE_OPENS.search(text, read_to, start)):
            read_to = _line_end(text, opened.start())
            cut.append((opened.start(), read_to))
        read_to = max(read_to, end)
    said: list[str] = []
    shown_to = hidden_to = 0  # the text is written up to shown_to; hidden_to is the end of the last span hidden
    for start, end in sorted([*taken, *cut]):
        if start >= hidden_to:  # a new string (one that overlaps the last is part of what is hidden already)
            said += [text[shown_to:start], '"…"']
        shown_to = hidden_to = max(hidden_to, end)
    return "".join([*said, text[shown_to:]])


def without_values(text: object) -> str:
    """
    An error's text for a record that travels (a replay's error, the log): every quoted string, which may be a cell of
    the data ("could not convert string to float: 'Jean Dupont'"), becomes "…", one cut before its closing quote with
    the rest of its line, and a path its file name (an absolute path names the account); on one line.
    """
    said = _BYTES_TEXT.sub('"…"', _quoted_hidden(str(text)))
    said = _PATH_TEXT.sub(lambda m: m.group(0).replace("\\", "/").rsplit("/", 1)[-1], said)
    return single_line(said)


def exception_kind(exc: BaseException) -> str:
    """
    An exception for the log by its kind alone: its class's name, and for one of Python's own system errors that
    holds an error number the system's words for that number ("OSError: No space left on device"), looked up here
    and never read from the exception, whose own words can name the file. Not for a library's subclass, whose
    number is not the system's (an ``ssl.SSLError`` holds 1, which would read "Operation not permitted"; a
    ``socket.gaierror`` its own codes), nor when the system does not know the number. What the cleaning of records
    writes for every exception it meets (:func:`records_without_values`), and what a call site writes for a failure
    on the data, or whenever it is unsure whose error it is (``type(exc).__name__`` says the same without the
    system's words).
    """
    kind = type(exc).__name__
    if not (isinstance(exc, OSError) and type(exc).__module__ == "builtins"):
        return kind
    number = exc.errno
    if not isinstance(number, int) or isinstance(number, bool):
        return kind
    try:
        words = os.strerror(number)
    except (ValueError, OverflowError):  # a number the system does not know
        return kind
    return kind if not words or words.lower().startswith("unknown error") else f"{kind}: {words}"


def status_said(status: int) -> str:
    """An HTTP status with its standard phrase ("404 Not Found"), for a log line: never the words a server wrote
    beside it, nor its reply."""
    try:
        return f"{status} {HTTPStatus(status).phrase}"
    except ValueError:  # a code outside the standard ones
        return str(status)


def _answered_status(exc: BaseException) -> int | None:
    """
    The HTTP status of the reply an exception was raised for, wherever its library keeps it: ``status_code``
    (Anthropic's, OpenAI's and Qdrant's errors), ``code`` (Google's), or the ``status_code`` of its ``response``
    (httpx's and requests'). None when no reply came, or none that could be read as HTTP. HTTP libraries let any three
    digits through as a status (a gateway's 999); ``code`` is also where other libraries put their own numbers, and is
    a status from 100 to 599 alone.
    """
    for holder, name, last in (
        (exc, "status_code", 999),
        (exc, "code", 599),
        (getattr(exc, "response", None), "status_code", 999),
    ):
        status = getattr(holder, name, None)
        if isinstance(status, int) and 100 <= status <= last:
            return status
    return None


# The short codes written beside a reply's status: a spent credit and too many requests are both a 429, and a search
# that fails sends its user to the log. A code is text from the reply, and a library passes on whatever stands there: it
# is written from this list alone, when it is one of these names, whole. From the providers' public pages, read on
# 22 December 2026: OpenAI's guide to its error codes ("insufficient_quota" is there an error's type, kept for a server
# that gives it as the code), and Google's google.rpc.Code, without DATA_LOSS, which would read as a loss of the study's
# data. Never a name that classes what was sent (a content filter's): it would say something of the data
_REPLY_CODES = (
    "credit_balance_exhausted",
    "insufficient_quota",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "rate_limit_exceeded",
    "slow_down",
    "model_not_found",
    "server_is_overloaded",
    "INVALID_ARGUMENT",
    "FAILED_PRECONDITION",
    "OUT_OF_RANGE",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "ABORTED",
    "ALREADY_EXISTS",
    "RESOURCE_EXHAUSTED",
    "CANCELLED",
    "UNKNOWN",
    "INTERNAL",
    "UNIMPLEMENTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
)


def _reply_code(exc: BaseException) -> str:
    """The short code of the reply an exception was raised for, where the library keeps it (OpenAI's ``code``, Google's
    ``status``), when it is one of ``_REPLY_CODES``; "" for any other text."""
    given = [value for name in ("code", "status") if isinstance(value := getattr(exc, name, None), str)]
    return next((known for known in _REPLY_CODES if known in given), "")


def exception_said(exc: BaseException) -> str:
    """
    An exception for the log, where a call site chooses it for a service's error (an identity or AI provider's
    reply, a store's refusal): its kind, then its text without quoted strings and paths (:func:`without_values`).
    An error raised for a reply is written by its kind, the HTTP status and, when it is a known one, the provider's
    short code ("RateLimitError (HTTP 429 Too Many Requests, credit_balance_exhausted)"): its text is the reply's
    words, which can repeat what the service was sent, and a library that quotes them in one version writes them
    bare in the next.
    Where the failure comes from a computation on the data, log the kind alone (:func:`exception_kind`): a text can
    hold a value that no quote surrounds ("KeyError: 990017", "year must be in 1..9999, not 12021").
    """
    kind = type(exc).__name__
    try:
        if (status := _answered_status(exc)) is not None:
            code = _reply_code(exc)
            return f"{kind} (HTTP {status_said(status)}{f', {code}' if code else ''})"
        text = without_values(exc)
    except Exception:  # an exception whose own text cannot be written
        return kind
    return f"{kind}: {text}" if text else kind


_CAUSE = "\nThe above exception was the direct cause of the following exception:\n\n"
_CONTEXT = "\nDuring handling of the above exception, another exception occurred:\n\n"


def _traceback_lines(exc: BaseException, lines: list[str], seen: set[int]) -> None:
    seen.add(id(exc))
    cause, context = exc.__cause__, exc.__context__
    if cause is not None and id(cause) not in seen:
        _traceback_lines(cause, lines, seen)
        lines.append(_CAUSE)
    elif context is not None and not exc.__suppress_context__ and id(context) not in seen:
        _traceback_lines(context, lines, seen)
        lines.append(_CONTEXT)
    if exc.__traceback__ is not None:
        lines.append("Traceback (most recent call last):\n")
        lines.extend(traceback.format_tb(exc.__traceback__))
    lines.append(exception_kind(exc) + "\n")
    if isinstance(exc, BaseExceptionGroup):
        for position, member in enumerate(exc.exceptions, 1):
            if id(member) in seen:
                continue
            lines.append(f"  Exception {position} of {len(exc.exceptions)} of the group:\n")
            inner: list[str] = []
            _traceback_lines(member, inner, seen)
            lines.extend("  " + line for line in "".join(inner).splitlines(keepends=True))


def traceback_without_values(exc: BaseException) -> str:
    """
    The traceback of ``exc`` for the log: the frames of every exception of its chain as Python writes them (the
    files, the lines and the code's own text), and each exception by its kind alone, the members of a group
    included. Neither its text nor its notes: Python's own last line holds the text whole, and the error is most
    often one on the data, whose text can hold a value no quote surrounds.
    """
    lines: list[str] = []
    _traceback_lines(exc, lines, set())
    return "".join(lines).rstrip("\n")


NOT_WRITTEN = "A log record could not be written without the values it may hold; it is not shown"


def _kind(value: Any) -> Any:
    return exception_kind(value) if isinstance(value, BaseException) else value


def _without_exception_text(record: logging.LogRecord) -> None:
    record.msg = _kind(record.msg)
    args: Any = record.args
    if isinstance(args, tuple):
        if any(isinstance(arg, BaseException) for arg in args):
            record.args = tuple(_kind(arg) for arg in args)
    elif isinstance(args, Mapping) and any(isinstance(arg, BaseException) for arg in args.values()):
        record.args = {key: _kind(arg) for key, arg in args.items()}
    info = record.exc_info
    if info and info[1] is not None:
        if not record.exc_text:
            record.exc_text = redact_secrets(traceback_without_values(info[1]))
        # the exception leaves the record: a handler that formats it itself (a JSON formatter, a log service's
        # handler) would write its text whole; the standard formatter writes exc_text
        record.exc_info = None


def records_without_values() -> None:
    """
    Every log record of this process, whichever logger writes it, without the text of an exception: an exception
    given as the message or as an argument is written by its kind alone, and so is each exception of a traceback
    (:func:`traceback_without_values`), which then leaves the record. This is the net for what the application did
    not word itself, above all a page's uncaught error, most often one on the data. Done when the record is made,
    not on a handler: Streamlit's loggers have their own handlers and do not propagate, so the traceback of a page's
    uncaught error ("Uncaught app execution") never passes the root handlers' filters; a library's logger is covered
    the same way. A text already formatted into the message (an f-string, ``str(exc)``) cannot be undone here: the
    application's own calls never do it (see the module's docstring), a library's may. Installed once per process
    (:func:`configure_logging`); a second call changes nothing.
    """
    made = logging.getLogRecordFactory()
    if getattr(made, "wraps", None) is not None:
        return

    def record_without_values(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = made(*args, **kwargs)
        try:
            _without_exception_text(record)
        except Exception:  # never a record with its values, and never an error raised into the code that logs
            record.msg, record.args, record.exc_info, record.exc_text = NOT_WRITTEN, None, None, None
        return record

    record_without_values.wraps = made  # type: ignore[attr-defined]  # the factory this one cleans the records of
    logging.setLogRecordFactory(record_without_values)


class RedactSecrets(logging.Filter):
    """Rewrites each record without API keys, its traceback included."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg, record.args = redact_secrets(record.getMessage()), None
        except Exception:  # a malformed call is reported by the handler as usual
            return True
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:  # also the one that another handler's formatter left on the record
            record.exc_text = redact_secrets(record.exc_text)
        return True


def configure_logging(level: str | None = None) -> None:
    """Configure the root logger from ``CMP_LOG_LEVEL`` (default INFO), and every record of the process without an
    exception's values (:func:`records_without_values`). Safe to call repeatedly."""
    records_without_values()
    if _configured.is_set():
        return
    level_name = (level or get_settings().logging.level).upper()
    root = logging.getLogger()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    for handler in root.handlers:
        if not any(isinstance(f, RedactSecrets) for f in handler.filters):
            handler.addFilter(RedactSecrets())
    for name in _NOISY_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)
    _configured.set()
