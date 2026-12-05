"""Small, deterministic text utilities shared by the lexical metrics."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# Function words carry no evidence that a claim is supported, so they're left out of overlap.
STOPWORDS = frozenset(
    (  # noqa: SIM905 - a word list reads better as one string
        "a an and are as at be been but by can could do does for from had has have how i if in into is it its "
        "may might more most must no not of on or our should so than that the their them then there these they "
        "this to was we were what when which while who will with would you your"
    ).split()
)


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def normalize(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))
