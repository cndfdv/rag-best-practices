"""Deterministic Russian-aware sentence spans with exact source offsets."""

import re
from collections.abc import Iterable, Iterator
from typing import Protocol


class ProseSplitter(Protocol):
    def __call__(self, text: str, *, max_chars: int) -> Iterable[tuple[int, int]]:
        """Yield ordered, bounded, nonempty spans in the original text."""
        ...


_BOUNDARY = re.compile(r"(?:\r?\n[^\S\r\n]*){2,}|[.!?…]+[»”\"')\]]*(?=\s|$)")
_ABBREVIATION = re.compile(
    r"(?<!\w)(?:гг?|им|ул|д|стр|рис|табл|см|напр|руб|коп|тыс|млн|млрд|"
    r"проф|акад|канд|ср|т\.\s*[деикопч]|н\.\s*э)\.$",
    re.IGNORECASE,
)
_INITIAL = re.compile(r"(?<!\w)[А-ЯЁA-Z]\.$")
_ABBREVIATION_START = re.compile(r"(?<!\w)(?:т|н)\.$", re.IGNORECASE)
_ABBREVIATION_END = re.compile(r"[^\S\r\n]*[деикопчэ]\.", re.IGNORECASE)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while start < end and text[end - 1].isspace():
        end -= 1
    return start, end


def _sentence_spans(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for boundary in _BOUNDARY.finditer(text):
        end = boundary.end()
        if boundary.group().startswith(("\r", "\n")):
            end = boundary.start()
        else:
            tail = text[max(start, end - 24) : end]
            if (
                _ABBREVIATION.search(tail)
                or _INITIAL.search(tail)
                or (_ABBREVIATION_START.search(tail) and _ABBREVIATION_END.match(text, end))
            ):
                continue
        yield _trim(text, start, end)
        start = boundary.end()
    yield _trim(text, start, len(text))


def _unit_spans(text: str, max_chars: int) -> Iterator[tuple[int, int]]:
    for start, end in _sentence_spans(text):
        while start < end:
            stop = min(start + max_chars, end)
            if stop < end:
                boundary = stop
                minimum = max(start + 1, start + max_chars // 2)
                while boundary >= minimum and not text[boundary].isspace():
                    boundary -= 1
                if boundary >= minimum:
                    stop = boundary
            unit_start, unit_end = _trim(text, start, stop)
            if unit_start < unit_end:
                yield unit_start, unit_end
            start = stop


def pack_sentences(text: str, max_chars: int = 1200) -> list[tuple[int, int]]:
    """Return half-open original offsets of chunks bounded by max_chars.

    Pack consecutive sentence units greedily. For a sentence over the limit,
    split on a nearby whitespace boundary or at the cap in a long token.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    spans = []
    for left, right in _unit_spans(text, max_chars):
        if spans and right - spans[-1][0] <= max_chars:
            spans[-1] = (spans[-1][0], right)
        else:
            spans.append((left, right))
    return spans
