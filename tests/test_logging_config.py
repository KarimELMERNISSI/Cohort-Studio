"""API keys never reach the log: a provider's error can quote the key it refused. Nor does an exception's text as
Python writes it: an error raised while computing on the data can quote a cell, a file's error its path."""

import errno
import io
import logging
import os
import threading
import tomllib
from pathlib import Path

import pytest

from utils.logging_config import (
    NOT_WRITTEN,
    REDACTED,
    RedactSecrets,
    configure_logging,
    exception_kind,
    exception_said,
    records_without_values,
    redact_secrets,
    traceback_without_values,
    without_values,
)

# the shapes of a Google and an OpenAI key, built here so that no secret scanner sees one
GOOGLE = "AIza" + "Sy0abcDEF_ghi-JKL" * 2 + "m"
OPENAI = "sk-proj-" + "a1B2c3" * 5
# a cell of the data, and the account a path names
MARK = "zq-marker-7731"
ACCOUNT = "zq-account-55"


def test_api_keys_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    suspended = "403 PERMISSION_DENIED. Consumer 'api_key:{}' has been suspended."
    assert redact_secrets(suspended.format(GOOGLE)) == suspended.format(REDACTED)
    assert OPENAI not in redact_secrets(f"Incorrect API key provided: {OPENAI}")
    value = "f" * 16
    for field in ("x-api-key: {}", "Authorization: Bearer {}", "api_key={}"):
        assert redact_secrets(field.format(value)) == field.format(REDACTED)

    # no recognisable shape: redacted because it is the configured key
    mistral = "m" * 31 + "7"
    monkeypatch.setenv("MISTRAL_API_KEY", mistral)
    refused = "401 Unauthorized for key {}"
    assert redact_secrets(refused.format(mistral)) == refused.format(REDACTED)


def test_ordinary_messages_and_the_setup_token_are_kept() -> None:
    setup = "Create the first administrator with this one-time setup token: {} (or set CMP_ADMIN_PASSWORD)."
    for message in (
        "Embedding attempt with models/gemini-embedding-2 failed: 429 RESOURCE_EXHAUSTED.",
        setup.format("Zx9_" * 8),
        "Loading the existing lancedb index...",
    ):
        assert redact_secrets(message) == message


@pytest.mark.parametrize("formatted_before", [False, True])
def test_the_log_shows_neither_the_key_nor_its_traceback(
    monkeypatch: pytest.MonkeyPatch, plain_log_records: None, formatted_before: bool
) -> None:
    """The handler's filter alone, on records as Python makes them; also on a record that a handler without the filter
    wrote first: a formatter leaves the traceback it made on the record, for the next one."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(RedactSecrets())
    logger = logging.getLogger("tests.redaction")
    before = [logging.StreamHandler(io.StringIO())] if formatted_before else []
    monkeypatch.setattr(logger, "handlers", [*before, handler])
    monkeypatch.setattr(logger, "propagate", False)
    refusal = f"Consumer 'api_key:{GOOGLE}' has been suspended."
    logger.warning("Embedding attempt failed: %s", refusal)
    try:
        raise RuntimeError(refusal)
    except RuntimeError:
        logger.exception("All Gemini embedding attempts failed")
    written = stream.getvalue()
    assert GOOGLE not in written
    assert written.count(REDACTED) == 2 and "RuntimeError" in written


def test_configure_logging_filters_every_root_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    root = logging.getLogger()
    handler = logging.StreamHandler(io.StringIO())
    monkeypatch.setattr("utils.logging_config._configured", threading.Event())
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(root, "level", root.level)
    configure_logging()
    configure_logging()
    assert sum(isinstance(f, RedactSecrets) for f in handler.filters) == 1


def test_the_http_library_of_each_ai_sdk_is_quieted(monkeypatch: pytest.MonkeyPatch) -> None:
    """An HTTP library writes a line at INFO for each request, with the provider's address and the answer's status:
    the server's log would keep one each time a key is sent to a provider. The Claude SDK is built on a library of
    its own, found here from its client; Google's is httpx."""
    anthropic = pytest.importorskip(
        "anthropic", reason="the Claude SDK is in the optional 'ai' extra"
    )
    wrapped = type(anthropic.Anthropic(api_key="made-up")._client).__mro__
    library = next(c.__module__.split(".")[0] for c in wrapped if "anthropic" not in c.__module__)
    root = logging.getLogger()
    monkeypatch.setattr("utils.logging_config._configured", threading.Event())
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler(io.StringIO())])
    monkeypatch.setattr(root, "level", root.level)
    for name in (library, "httpx"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.NOTSET)
    configure_logging("INFO")
    assert logging.getLogger(library).level == logging.WARNING, library
    assert logging.getLogger("httpx").level == logging.WARNING


@pytest.mark.parametrize("library", ["anthropic", "openai", "google_genai"])
def test_the_library_of_each_ai_provider_is_quieted_at_debug(
    monkeypatch: pytest.MonkeyPatch, library: str
) -> None:
    """At DEBUG they write about each request, and Anthropic's the request itself (tests/test_claude_connector.py)."""
    root = logging.getLogger()
    monkeypatch.setattr("utils.logging_config._configured", threading.Event())
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler(io.StringIO())])
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(logging.getLogger(library), "level", logging.NOTSET)
    configure_logging("DEBUG")
    assert root.level == logging.DEBUG
    assert logging.getLogger(library).level == logging.WARNING


# --------------------------------------------------------------------------- an exception's text


def _path() -> str:
    return "C:\\data\\users\\" + ACCOUNT + "\\datasets\\labs_v1.parquet"


def _fail() -> None:
    """A conversion that quotes a cell, then a lookup raised from it (its cause), then an error raised while that
    one is handled (its context), with a note and a path."""
    try:
        try:
            float(MARK)
        except ValueError as first:
            raise KeyError(MARK) from first
    except KeyError:
        error = RuntimeError(f"the row of '{MARK}' was not written to {_path()}")
        error.add_note(f'seen beside "{MARK}"')
        raise error


def test_an_exceptions_kind_is_its_class_and_for_a_system_error_the_systems_own_words() -> None:
    try:
        float(MARK)
    except ValueError as exc:
        assert exception_kind(exc) == "ValueError"
    # the words are looked up from the number, never read from the exception: its own can name the file
    full = OSError(errno.ENOSPC, f"no room for '{MARK}' in {_path()}", _path())
    assert exception_kind(full) == f"OSError: {os.strerror(errno.ENOSPC)}"
    assert exception_kind(OSError(errno.EACCES, "refused", _path())).startswith("PermissionError: ")
    for exc in (
        full,
        OSError(f"cannot read {_path()}"),
        OSError(10**12, MARK),
        OSError(True, MARK),
    ):
        assert MARK not in exception_kind(exc) and ACCOUNT not in exception_kind(exc)
    assert exception_kind(OSError(f"cannot read {_path()}")) == "OSError"


def test_a_librarys_error_number_is_not_read_as_the_systems() -> None:
    """A library's subclass of OSError holds its own number: an SSL error's 1 is not "Operation not permitted", and
    would send an operator after a permission. Nor are words written for a number the system does not know."""
    import socket
    import ssl

    assert exception_kind(
        ssl.SSLError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    ) == ("SSLError")
    assert exception_kind(ssl.SSLCertVerificationError(1, "certificate verify failed")) == (
        "SSLCertVerificationError"
    )
    assert exception_kind(socket.gaierror(11001, "getaddrinfo failed")) == "gaierror"
    # one of Python's own errors with a number the system has no words for (a Windows socket error's)
    unknown = next(
        n for n in range(10061, 10200) if os.strerror(n).lower().startswith("unknown error")
    )
    refused = OSError(unknown, "refused")  # on Windows, 10061 makes a ConnectionRefusedError
    assert exception_kind(refused) == type(refused).__name__


def test_an_exception_is_said_by_its_kind_and_its_text_without_values() -> None:
    try:
        float(MARK)
    except ValueError as exc:
        assert exception_said(exc) == 'ValueError: could not convert string to float: "…"'
    assert exception_said(OSError(2, "No such file or directory", _path())) == (
        'FileNotFoundError: [Errno 2] No such file or directory: "…"'
    )
    # a path no quote surrounds: its file's name
    assert (
        exception_said(RuntimeError(f"cannot open {_path()}"))
        == "RuntimeError: cannot open labs_v1.parquet"
    )
    # a folder whose name holds spaces: nothing of the path but the file's name
    spaced = "C:\\Users\\Jean Dupont\\data\\users\\" + ACCOUNT + "\\v1.parquet"
    assert exception_said(RuntimeError(f"not found: {spaced} (twice)")) == (
        "RuntimeError: not found: v1.parquet (twice)"
    )
    # punctuation ends the path, and the words after it are kept
    assert exception_said(RuntimeError("see /srv/my data/users/a b/labs.csv, and/or km/h")) == (
        "RuntimeError: see labs.csv, and/or km/h"
    )
    # words followed by another separator read as a folder's name: more is removed, never less
    assert exception_said(RuntimeError("open /srv/users/a b/labs.csv for reading/writing")) == (
        "RuntimeError: open writing"
    )
    assert exception_said(ZeroDivisionError()) == "ZeroDivisionError"
    assert exception_said(TimeoutError("line one\nline two")) == "TimeoutError: line one\\nline two"

    class Unwritable(Exception):
        def __str__(self) -> str:
            raise RuntimeError(MARK)

    assert exception_said(Unwritable()) == "Unwritable"


def test_an_error_raised_for_a_reply_is_said_by_its_status() -> None:
    """Its text is the reply's words, which can repeat what the service was sent: the log gets the kind and the HTTP
    status, wherever the library keeps it. An error that no reply raised keeps its text."""

    class Refused(Exception):
        def __init__(self, **kept: object) -> None:
            super().__init__(f"the prompt is too long: {MARK}")
            vars(self).update(kept)

    class Reply:
        status_code = 429

    for kept, said in (
        ({"status_code": 400, "code": "too_long"}, "Refused (HTTP 400 Bad Request)"),
        ({"code": 404, "status": "not here"}, "Refused (HTTP 404 Not Found)"),
        ({"response": Reply()}, "Refused (HTTP 429 Too Many Requests)"),
        ({"status_code": 529}, "Refused (HTTP 529)"),  # a status with no standard phrase
        ({"status_code": 999}, "Refused (HTTP 999)"),  # a gateway's own: three digits are a status
        ({"status_code": 400, "code": 404}, "Refused (HTTP 400 Bad Request)"),  # its own number
    ):
        assert exception_said(Refused(**kept)) == said
    # a request that got no answer, and another library's own code (a text, a number)
    for kept in (
        {"response": None},
        {"status_code": None},
        {"code": "too_long"},
        {"code": 7},
        {"code": 999},
    ):
        assert exception_said(Refused(**kept)) == f"Refused: the prompt is too long: {MARK}"


def test_a_providers_known_code_is_said_beside_the_status() -> None:
    """A spent credit and too many requests are both a 429: the code tells them apart. It is text of the reply, so only
    a name of the closed list is written, and only when the code is that name, whole."""

    class Refused(Exception):
        def __init__(self, **kept: object) -> None:
            super().__init__(MARK)
            vars(self).update(kept)

    spent, busy = "credit_balance_exhausted", "rate_limit_exceeded"
    for kept, said in (
        ({"code": spent}, f", {spent}"),
        ({"code": busy}, f", {busy}"),
        # the reply's own text, a known name inside it, its other fields, another kind of value
        ({"code": MARK}, ""),
        ({"code": f"{busy} for {MARK}"}, ""),
        ({"type": spent, "param": busy, "message": busy}, ""),
        ({"code": [busy]}, ""),
    ):
        refused = Refused(status_code=429, **kept)
        assert exception_said(refused) == f"Refused (HTTP 429 Too Many Requests{said})"
    assert exception_said(Refused(code=busy)) == f"Refused: {MARK}"  # no reply, no status


def test_the_code_is_found_where_the_providers_libraries_keep_it() -> None:
    """The two libraries' own errors, made from a reply as they make them: no request is sent."""
    openai = pytest.importorskip("openai", reason="the OpenAI SDK is in the optional 'ai' extra")
    google = pytest.importorskip(
        "google.genai.errors", reason="google-genai is in the optional 'ai' extra"
    )
    http = pytest.importorskip("httpx2", reason="the HTTP library of the OpenAI SDK")
    reply = http.Response(429, request=http.Request("POST", "http://127.0.0.1:9/v1/embeddings"))
    body = {
        "message": MARK,
        "type": "insufficient_quota",
        "param": None,
        "code": "credit_balance_exhausted",
    }
    spent = openai.RateLimitError(MARK, response=reply, body=body)
    assert (
        exception_said(spent)
        == "RateLimitError (HTTP 429 Too Many Requests, credit_balance_exhausted)"
    )
    refused = google.ClientError(
        400, {"error": {"code": 400, "message": MARK, "status": "FAILED_PRECONDITION"}}
    )
    assert exception_said(refused) == "ClientError (HTTP 400 Bad Request, FAILED_PRECONDITION)"


def test_the_bytes_of_a_reply_are_hidden() -> None:
    """An HTTP library quotes as bytes what breaks the protocol in a reply: "illegal chunk header: bytearray(b'...')".
    The quote follows a letter, so neither reading took it for the start of a string, and the log got what a model's
    answer held between two of its own quotes."""
    answer = b'{"content": "participant ' + MARK.encode() + b' takes warfarin"}\r\n'
    apostrophe = b"the ward's participant " + MARK.encode()
    after = ") (attempt 2)"
    for broken, kept in (
        (answer, after),
        (apostrophe, after),
        (b"a \\' of " + MARK.encode(), after),
        # both kinds of quote: a reading took the closing one for a string inside, and the rest of the line goes too
        (answer + apostrophe, ""),
    ):
        said = without_values(f"illegal chunk header: {bytearray(broken)!r}{after[1:]}")
        assert said == f'illegal chunk header: bytearray("…"{kept}', broken
        # cut before its closing quote, it hides the rest of its line, and not the next one
        cut = without_values(f"illegal status line: {broken!r}"[:-1] + "\nread again")
        assert cut.startswith('illegal status line: "…"') and cut.endswith("\\nread again")
        assert MARK not in cut and "participant" not in cut
    # an apostrophe after a word that ends with the letter opens nothing
    assert without_values("the web's answer of Bob's server") == "the web's answer of Bob's server"


def test_a_quoted_string_that_holds_a_quote_is_hidden_whole() -> None:
    """Python writes a string that holds both kinds of quote with a backslash before its own ('isn\\'t "x"'). Read
    up to that quote, the string was only partly hidden, and a value before the quote stayed in the record."""
    typed = "a-value-CANARY-typed-by-mistake"
    both = f'Key {typed} isn\'t valid for "this project"'
    assert "\\'" in repr(both)  # the case: Python's own writing of such a string
    said = without_values(f"refused: {both!r} (status 400)")
    assert said == 'refused: "…" (status 400)' and "CANARY" not in said
    assert (
        exception_said(KeyError(both)) == 'KeyError: "…"'
    )  # a KeyError's text is its key, so written
    # double quotes, with the quote inside written the same way
    assert without_values('said "he wrote \\"' + typed + '\\" there" twice') == 'said "…" twice'
    # a string that ends with a backslash, as Python writes it, is still taken, and so is each of two strings
    folder = "C:\\data\\"
    assert without_values(f"no folder {folder!r} here") == 'no folder "…" here'
    assert without_values(f"'{typed}' is not 'one'") == '"…" is not "…"'
    # an apostrophe inside a word opens nothing
    assert without_values("the file's name isn't read") == "the file's name isn't read"


def test_what_either_reading_of_a_quoted_string_takes_is_hidden() -> None:
    """A string in double quotes that ends with a backslash (a Windows folder with its last separator) and another
    string after it on the line: read with the backslash, the first string ends at the second one's opening quote.
    One reading applied to what the other left showed the second string's text; both are read on the text itself,
    and what either takes is hidden."""
    said = without_values('no file "C:\\Users\\x\\" in "a-value-CANARY" (row 4)')
    assert "CANARY" not in said and said.startswith('no file "…"') and said.endswith(" (row 4)")
    for text in (  # as libraries that add no backslash write them: a folder, a cell, a separator, then a value
        "no folder 'C:\\data\\' for 'Émile Dupont-CANARY' here",
        'Cannot open "C:\\data\\" for "Jean CANARY" here',
        'Could not convert "abc\\" in row "Jean CANARY"',
        "bad separator '\\' near 'Émile CANARY'",
        "path 'C:\\data\\' and 'a-value-CANARY'",
    ):
        assert "CANARY" not in without_values(text), text
    # two strings side by side stay two
    assert without_values("\"one\"'two'") == '"…""…"'
    # the property, on made-up texts of quotes, backslashes, spaces and letters that each stand once in their text:
    # no letter inside a string that either reading takes is left in what is written
    import random
    import string

    from utils.logging_config import _QUOTED_TEXT, _QUOTED_WHOLE

    drawn = random.Random(7)
    letters = string.ascii_letters + string.digits
    for _ in range(40_000):
        once = iter(drawn.sample(letters, 30))
        pieces = (drawn.choice("'\"\\ aaa") for _ in range(drawn.randint(2, 30)))
        text = "".join(next(once) if piece == "a" else piece for piece in pieces)
        said = set(without_values(text))
        for reading in (_QUOTED_TEXT, _QUOTED_WHOLE):
            for taken in reading.finditer(text):
                assert not said & set(letters) & set(taken.group(0)), text


def test_a_long_line_of_quotes_written_with_a_backslash_is_read_in_little_time() -> None:
    """A text cut before its closing quote, after thousands of quotes written with a backslash (a long message of a
    library): a quote after a backslash opens no string, so the line is read once. Each of them opened a reading
    to the end of the line, and such a text held the server for seconds."""
    import time

    texts = [f"said {quote}" + f"\\{quote}" * 16_000 for quote in ('"', "'")]
    texts.append("said '" + "\\'" * 16_000 + "'a")  # closed, with a letter after the closing quote
    texts.append("said " + "'a " * 16_000)  # quotes that open and that a letter keeps from closing
    texts.append("a 'b\n" * 16_000)  # a string cut on each of thousands of lines
    for text in texts:
        began = time.perf_counter()
        without_values(text)
        # about 0.02 s; 10 to 20 s with a reading opened at each quote
        assert time.perf_counter() - began < 2.0


def test_a_string_cut_before_its_closing_quote_is_hidden_to_the_end_of_its_line() -> None:
    """Python writes the first 200 characters of what ``int()`` could not read, and no closing quote. A cell of free
    text, replayed through a recorded change of type, was then written from its opening quote on: neither reading
    takes a string that nothing closes. A quote that opens a string and that nothing closes hides the rest of its
    line."""
    cell = "Jean CANARY Dupont, seen on the ward " + "and again " * 30
    with pytest.raises(ValueError) as raised:
        int(cell)
    written = str(raised.value)
    # the case: Python's own cut of a long value
    assert "CANARY" in written and not written.endswith("'")
    assert exception_said(raised.value) == 'ValueError: invalid literal for int() with base 10: "…"'
    # a closed string before the cut one is hidden as a string, and the words between them are kept
    assert without_values("column 'age' holds 'Jean CANARY Dupont") == 'column "…" holds "…"'
    # a closed string after the cut one is part of what the cut hides
    assert without_values('read \'Jean CANARY and "one" more') == 'read "…"'
    # the cut ends with its line: the next line keeps its words, and its own strings are hidden as strings
    assert without_values("bad value 'Jean CANARY\nin column 'age' (row 4)") == (
        'bad value "…"\\nin column "…" (row 4)'
    )
    # a string cut on each of several lines that hold no closed string
    several = "a 'CANARY one\nb \"CANARY two\nc 'CANARY three\nd kept"
    assert without_values(several) == 'a "…"\\nb "…"\\nc "…"\\nd kept'
    # a quote inside a string that one reading takes whole is no cut, though the other reading ends before it
    assert without_values("'\\'a\\' ' kept") == '"…" kept'
    # a cut value that holds both kinds of quote: Python's backslash before the apostrophe reads as a closing quote
    # to the first reading, and nothing closes the string for the reading with the backslash
    both = 'the participants\' diary says "pain" Jean CANARY Dupont, ' + "and again " * 30
    with pytest.raises(ValueError) as raised:
        int(both)
    assert "participants\\' diary" in str(raised.value) and "CANARY" in str(raised.value)
    assert exception_said(raised.value) == 'ValueError: invalid literal for int() with base 10: "…"'
    # the same form between double quotes, as an answer's body cut before its end
    body = 'answer {"message": "no value \\"Jean CANARY\\" in the'
    assert without_values(body) == 'answer {"…": "…"'
    # a folder's path written with its last backslash, by a writer that adds none, has that form: the words after
    # it on its line go with it (more is hidden, never less), and the next line keeps its own
    raw = "no folder 'C:\\data\\' here\nnext line kept"
    assert without_values(raw) == 'no folder "…"\\nnext line kept'
    # nothing more is hidden where every string is closed, and an apostrophe after a letter opens nothing
    assert without_values("refused: 'a-value' (status 400)") == 'refused: "…" (status 400)'
    plain = "the participants' ages aren't read"
    assert without_values(plain) == plain


def test_a_cut_string_hides_its_line_and_no_more() -> None:
    """The property, on made-up texts of quotes, backslashes, spaces, line ends and letters that each stand once in
    their text, read here one character at a time: no letter is written that stands inside a string either reading
    takes, or on its line after the opening quote of a string read as cut (a quote that opens a string outside
    them; a string of the first reading that ends on a backslash and its quote, and opens outside every string of
    the reading with the backslash); every other letter is written."""
    import random
    import string

    from utils.logging_config import _QUOTED_TEXT, _QUOTED_WHOLE, _quoted_hidden

    drawn = random.Random(11)
    letters = string.ascii_letters + string.digits
    cuts = 0
    for _ in range(40_000):
        once = iter(drawn.sample(letters, 30))
        pieces = (drawn.choice("'\"\\ \naaa") for _ in range(drawn.randint(2, 30)))
        text = "".join(next(once) if piece == "a" else piece for piece in pieces)
        first = [found.span() for found in _QUOTED_TEXT.finditer(text)]
        whole = {at for found in _QUOTED_WHOLE.finditer(text) for at in range(*found.span())}
        taken = whole | {at for span in first for at in range(*span)}
        ends_cut = {start for start, end in first if text[end - 2] == "\\" and start not in whole}
        hidden: set[str] = set()
        kept: set[str] = set()
        cut = False
        for at, char in enumerate(text):
            opens = char in "'\"" and at not in taken and not (at and text[at - 1] in letters)
            if char == "\n":
                cut = False
            elif opens or at in ends_cut:
                cuts += not cut
                cut = True
            if char in letters:
                (hidden if cut or at in taken else kept).add(char)
        said = set(_quoted_hidden(text))
        assert not said & hidden and kept <= said, text
    assert cuts > 10_000  # the texts hold the case


def test_a_traceback_keeps_its_frames_and_names_each_exception_by_its_kind() -> None:
    with pytest.raises(RuntimeError) as raised:
        _fail()
    written = traceback_without_values(raised.value)
    assert MARK not in written and ACCOUNT not in written and "labs_v1" not in written
    # the three exceptions of the chain, each with its frames, in Python's order and with its words between them
    assert written.count("Traceback (most recent call last):") == 3
    lines = written.splitlines()
    kinds = [lines.index(kind) for kind in ("ValueError", "KeyError", "RuntimeError")]
    assert kinds == sorted(kinds) and lines[-1] == "RuntimeError"  # neither a text nor the note
    assert "direct cause of the following exception" in written
    assert "During handling of the above exception" in written
    assert "test_logging_config.py" in written and "in _fail" in written


def _raised(make):
    try:
        make()
    except Exception as exc:
        return exc
    raise AssertionError("nothing was raised")


def test_a_traceback_holds_no_value_that_no_quote_surrounds() -> None:
    """Texts that :func:`exception_said` would keep: a numeric identifier, a date as it was typed, a year."""
    import datetime

    import pandas as pd
    from dateutil import parser

    frame = pd.DataFrame({"x": [1.0]}, index=[5])
    # each value is put together here, so that no line of code a traceback shows holds it
    identifier, typed, year = int("9900" + "17"), MARK + " 1961", int("120" + "21")
    for exc, value in (
        (_raised(lambda: frame.loc[identifier]), str(identifier)),
        (_raised(lambda: parser.parse(typed)), MARK),
        (_raised(lambda: datetime.date(year, 3, 4)), str(year)),
    ):
        assert value in str(exc)  # Python's own text holds it
        written = traceback_without_values(exc)
        assert value not in written and written.splitlines()[-1] == type(exc).__name__


def test_a_groups_members_are_named_by_their_kind() -> None:
    group = ExceptionGroup(
        f"two failures for '{MARK}'",
        [ValueError(f"bad value '{MARK}'"), OSError(13, "Permission denied", _path())],
    )
    written = traceback_without_values(group)
    assert MARK not in written and ACCOUNT not in written
    assert written.splitlines() == [
        "ExceptionGroup",
        "  Exception 1 of 2 of the group:",
        "  ValueError",
        "  Exception 2 of 2 of the group:",
        f"  PermissionError: {os.strerror(13)}",
    ]


def test_an_exception_that_is_its_own_context_ends() -> None:
    first, second = ValueError("first"), KeyError("second")
    first.__context__, second.__context__ = second, first
    assert traceback_without_values(first).splitlines().count("ValueError") == 1


@pytest.fixture
def own_handler():
    """A logger with its own handler, which does not propagate: as Streamlit's loggers are, past the root handlers'
    filters."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger("tests.own_handler")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    yield logger, stream
    logger.removeHandler(handler)


def test_no_record_holds_an_exceptions_text_whichever_logger_writes_it(own_handler) -> None:
    logger, stream = own_handler
    try:
        float(MARK)
    except ValueError as exc:
        logger.error("Uncaught app execution", exc_info=exc)
        logger.warning("could not read (%s)", exc)
        logger.warning("could not read (%(why)s)", {"why": exc})
        logger.warning(exc)
        logger.exception("as logger.exception writes it")
    written = stream.getvalue()
    assert MARK not in written and "could not convert" not in written
    lines = written.splitlines()
    assert (
        lines.count("ValueError") == 3
    )  # the two tracebacks' last lines, and the exception given as the message
    assert lines.count("could not read (ValueError)") == 2
    assert written.count("Traceback (most recent call last):") == 2
    assert "Uncaught app execution" in written and "test_logging_config.py" in written


def test_the_exception_leaves_the_record(own_handler) -> None:
    """A handler that formats the exception itself (a JSON formatter, a log service's) would write its text whole:
    the record keeps the traceback as text, and no exception."""
    logger, _ = own_handler
    seen: list[logging.LogRecord] = []

    class Keeps(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record)

    keeps = Keeps()
    logger.addHandler(keeps)
    try:
        try:
            raise RuntimeError(f"401 Unauthorized for key {OPENAI} and '{MARK}'")
        except RuntimeError as exc:
            logger.exception("The provider refused: %s", exc)
    finally:
        logger.removeHandler(keeps)
    (record,) = seen
    # the message as any handler writes it (another handler's filter may have formatted it already)
    assert record.exc_info is None and record.getMessage() == "The provider refused: RuntimeError"
    assert record.exc_text.startswith("Traceback (most recent call last):")
    assert record.exc_text.endswith("\nRuntimeError")
    assert OPENAI not in record.exc_text and MARK not in record.exc_text


def test_records_are_made_without_values_once(own_handler, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = logging.getLogRecordFactory()
    records_without_values()
    assert (
        logging.getLogRecordFactory() is installed
    )  # the suite installs it (conftest), as the application does

    # a record that cannot be cleaned is not written with its values, and the code that logs goes on
    def refuses(record: logging.LogRecord) -> None:
        raise RuntimeError("no")

    monkeypatch.setattr("utils.logging_config._without_exception_text", refuses)
    logger, stream = own_handler
    try:
        float(MARK)
    except ValueError as exc:
        logger.warning("could not read (%s)", exc, exc_info=exc)
    assert stream.getvalue().strip() == NOT_WRITTEN


def test_a_pages_uncaught_error_reaches_streamlits_log_without_its_values() -> None:
    """Streamlit logs a page's uncaught error with its traceback on its own logger, which does not propagate."""
    from streamlit.testing.v1 import AppTest

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    streamlit_log = logging.getLogger("streamlit.error_util")
    streamlit_log.addHandler(handler)
    # the cell is put together in the page, so that no line of its code holds it
    page = f"parts = {MARK.split('-')!r}\ncell = '-'.join(parts)\nfloat(cell)\n"
    try:
        at = AppTest.from_string(page, default_timeout=60).run()
    finally:
        streamlit_log.removeHandler(handler)
    assert len(at.exception) == 1 and MARK in at.exception[0].value  # the page shows it to its user
    written = stream.getvalue()
    assert "Uncaught app execution" in written and "Traceback (most recent call last):" in written
    assert written.splitlines()[-1] == "ValueError" and "float(cell)" in written
    assert MARK not in written and "could not convert" not in written


def test_streamlit_never_prints_a_pages_error_through_rich() -> None:
    """With ``logger.enableRich`` on, Streamlit's default whenever the package rich is installed, a page's uncaught
    error is printed to the console by rich, its text whole, and never reaches the log: the committed configuration
    turns it off, and the server reads it so."""
    from streamlit import config

    root = Path(__file__).resolve().parents[1]
    committed = tomllib.loads((root / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert committed["logger"]["enableRich"] is False
    if Path.cwd() == root:  # the configuration Streamlit read for this run is the committed one
        assert config.get_option("logger.enableRich") is False
