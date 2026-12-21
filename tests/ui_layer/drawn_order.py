"""The texts of a page run in an AppTest, in the order they are drawn.

``at.caption`` or ``at.info`` list one kind of element each: they say that a line is drawn, not where it stands
among the headings, the messages and the cards of the page.
"""

from __future__ import annotations

from typing import Any


def texts(node: Any) -> list[str]:
    """The text of each element under ``node`` (a page's ``main``, an expander), depth first, in the order drawn.

    An element counts when its value is a text: a heading, a caption, a message, a metric. A table, a button or a
    widget with no value in this run is passed over.
    """
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        return [text for key in sorted(children) for text in texts(children[key])]
    try:
        value = node.value
    except Exception:  # a widget with no value in this run
        return []
    return [value] if isinstance(value, str) else []


def after(node: Any, text: str) -> str:
    """The text drawn right after the first one that holds ``text``; "" when nothing follows it."""
    drawn = texts(node)
    place = next(index for index, shown in enumerate(drawn) if text in shown)
    return drawn[place + 1] if place + 1 < len(drawn) else ""


def before(node: Any, text: str) -> str:
    """The text drawn right before the first one that holds ``text``; "" when it is the first."""
    drawn = texts(node)
    place = next(index for index, shown in enumerate(drawn) if text in shown)
    return drawn[place - 1] if place else ""
