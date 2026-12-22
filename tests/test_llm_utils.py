"""
What is written to the server's log when a chat model's reply cannot be read as JSON (utils/llm_utils.py): the
reply's length, never its words. A reply can repeat what the request held: passages of documents, summaries of
columns, the values of one.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from manage.rag_computed_vars import ComputedVarsMixin
from utils.llm_utils import (
    StructuredOutputHelper,
    clean_json_response,
    parse_json_safe,
    validate_and_parse,
)

# a made-up participant's record, which quotes nothing: a sentence where JSON was asked for
SENTENCE = "participant PX007, a woman from Ward 9B, had a systolic pressure of 212"
# what a chat connector answers for its server's error: the reply, in plain text
SERVER_ERROR = f"Error from Ollama: Ollama HTTP 500: the prompt is too long: {SENTENCE}"
COLUMNS = ["patient_id", "height_cm", "weight_kg"]


class _Found(BaseModel):
    found: bool = False


def _model(reply: str) -> SimpleNamespace:
    """A chat model that answers every request with ``reply``."""
    return SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content=reply))


class _Engine(ComputedVarsMixin):
    """The AI engine's requests that read JSON, on a scripted chat model."""

    initialized = True

    def __init__(self, reply: str) -> None:
        self.llm = _model(reply)

    @staticmethod
    def _clean_json_response(text: str) -> str:
        return clean_json_response(text)


ASK: dict[str, Callable[[str], object]] = {
    "parse_json_safe": parse_json_safe,
    "validate_and_parse": lambda reply: validate_and_parse(reply, _Found),
    "invoke_json": lambda reply: StructuredOutputHelper(_model(reply)).invoke_json("a question"),
    "invoke_with_schema": lambda reply: StructuredOutputHelper(_model(reply)).invoke_with_schema(
        "a question", _Found
    ),
    "a proxy variable": lambda reply: _Engine(reply).suggest_proxy_variable("bmi", COLUMNS),
    "another formula": lambda reply: _Engine(reply).suggest_alternative_formula(
        "bmi", "height_cm", COLUMNS
    ),
    "imputation formulas": lambda reply: _Engine(reply).suggest_imputation_formulas("bmi", COLUMNS),
    "derived variables": lambda reply: _Engine(reply).suggest_derived_variables(COLUMNS),
    "groups of values": lambda reply: _Engine(reply).suggest_category_groups("ward", ["9A", "9B"]),
}


@pytest.mark.parametrize(
    ("ask", "reply"),
    [
        *(pytest.param(ask, SENTENCE, id=f"{name}, a sentence") for name, ask in ASK.items()),
        # these read a connector's error as they read a completion
        *(
            pytest.param(ASK[name], SERVER_ERROR, id=f"{name}, a server's error")
            for name in ("a proxy variable", "another formula", "imputation formulas")
        ),
    ],
)
def test_a_reply_that_is_not_json_is_logged_by_its_length_alone(
    caplog: pytest.LogCaptureFixture, ask: Callable[[str], object], reply: str
) -> None:
    """The log held the first 200 characters of such a reply, whichever request it answered."""
    with caplog.at_level(logging.DEBUG):
        ask(reply)
    said = [record.getMessage() for record in caplog.records]
    assert f"A chat model's reply could not be read as JSON ({len(reply)} characters)" in said
    assert not [line for line in said if "PX007" in line or "Ward" in line or "212" in line]


@pytest.mark.parametrize(
    ("ask", "field"), [("a proxy variable", "proxy_name"), ("another formula", "alternative_name")]
)
def test_a_field_of_another_type_than_asked_is_named_without_its_words(
    caplog: pytest.LogCaptureFixture, ask: str, field: str
) -> None:
    """Pydantic warned of it when the answer was given to the page: Python prints a warning on the server's output,
    beside the log, and this one held the field's words."""
    names = ["PX007", "ward_9b_stay"]
    with warnings.catch_warnings(record=True) as warned, caplog.at_level(logging.DEBUG):
        warnings.simplefilter("always")
        answer = ASK[ask](json.dumps({field: names}))
    assert [str(warning.message) for warning in warned] == []
    said = [record.getMessage() for record in caplog.records]
    assert said == [f"Schema validation failed: 1 errors: {field}"]
    # the page gets the answer as it came
    assert isinstance(answer, dict) and answer[field] == names


def test_a_reply_that_is_json_writes_no_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        assert parse_json_safe('```json\n{"found": true}\n```') == {"found": True}
        assert parse_json_safe("", default=[]) == []  # an empty reply gives the default
    assert caplog.records == []
