"""Semantic prose chunks with exact source character spans."""

from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from math import fsum, hypot, isfinite
from numbers import Real
import re

from .core import Chunk


_BOUNDARY = re.compile(r"(?:\r?\n[^\S\r\n]*){2,}|[.!?…]+[»”\"')\]]*(?=\s|$)")
_ABBREVIATION = re.compile(
    r"(?<!\w)(?:гг?|им|ул|д|стр|рис|табл|см|напр|руб|коп|тыс|млн|млрд|"
    r"проф|акад|канд|ср|т\.\s*[деикопч]|н\.\s*э)\.$",
    re.IGNORECASE,
)
_INITIAL = re.compile(r"(?<!\w)[А-ЯЁA-Z]\.$")
_ABBREVIATION_START = re.compile(r"(?<!\w)(?:т|н)\.$", re.IGNORECASE)
_ABBREVIATION_END = re.compile(r"[^\S\r\n]*[деикопчэ]\.", re.IGNORECASE)
_BATCH_SIZE = 32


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
            tail = text[max(start, end - 24):end]
            if (
                _ABBREVIATION.search(tail)
                or _INITIAL.search(tail)
                or (
                    _ABBREVIATION_START.search(tail)
                    and _ABBREVIATION_END.match(text, end)
                )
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


def _unit_vector(vector: Iterable[float]) -> tuple[float, ...]:
    try:
        values = tuple(vector)
    except TypeError as error:
        raise ValueError("embed must return a numeric vector for every unit") from error
    if not values or any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError("embedding vectors must be nonempty and numeric")
    try:
        coordinates = tuple(map(float, values))
    except OverflowError as error:
        raise ValueError("embedding vectors must contain finite values") from error
    if not all(map(isfinite, coordinates)):
        raise ValueError("embedding vectors must contain finite values")
    scale = max(map(abs, coordinates))
    if scale == 0:
        raise ValueError("embedding vectors must have nonzero norm")
    scaled = tuple(value / scale for value in coordinates)
    norm = hypot(*scaled)
    return tuple(value / norm for value in scaled)


def _embedded_units(
    text: str,
    max_chars: int,
    embed: Callable[[list[str]], Iterable[Iterable[float]]],
) -> Iterator[tuple[int, int, tuple[float, ...]]]:
    spans = _unit_spans(text, max_chars)
    dimension = None
    while batch := list(islice(spans, _BATCH_SIZE)):
        output = embed([text[start:end] for start, end in batch])
        try:
            iterator = iter(output)
        except TypeError as error:
            raise ValueError("embed must return one vector per unit") from error
        vectors = list(islice(iterator, len(batch) + 1))
        if len(vectors) != len(batch):
            raise ValueError("embed must return one vector per unit")
        for (start, end), vector in zip(batch, vectors):
            normalized = _unit_vector(vector)
            if dimension is None:
                dimension = len(normalized)
            elif len(normalized) != dimension:
                raise ValueError("embedding vectors must have consistent dimensions")
            yield start, end, normalized


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if left == right:
        return 1.0
    return max(-1.0, min(1.0, fsum(a * b for a, b in zip(left, right))))


def semantic_spans(
    text: str,
    *,
    embed: Callable[[list[str]], Iterable[Iterable[float]]],
    max_chars: int = 1200,
    min_chars: int = 160,
    threshold: float = 0.78,
) -> Iterator[tuple[int, int]]:
    """Yield nonempty source spans based on adjacent prose unit cosine similarity.

    Pass an encoder such as `E5Embeddings.embed_documents`. Units are
    generally sentences, with paragraph breaks always delimiting units.
    The splitter recognizes common Russian abbreviations heuristically.
    Chunks split before a unit when the combined span would exceed
    max_chars, or when similarity falls below threshold and the existing
    chunk has reached min_chars. The soft minimum is capped by max_chars.

    Spans are zero-based and half-open, in Python characters. Leading and
    trailing whitespace between chunks may be omitted. The encoder receives
    at most 32 units per call, each at most max_chars characters.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if min_chars < 0:
        raise ValueError("min_chars must be nonnegative")
    if not -1 <= threshold <= 1:
        raise ValueError("threshold must be between -1 and 1")

    minimum = min(min_chars, max_chars)
    start = end = 0
    previous = None
    for unit_start, unit_end, vector in _embedded_units(text, max_chars, embed):
        if previous is None:
            start = unit_start
        elif unit_end - start > max_chars or (
            end - start >= minimum
            and _cosine(previous, vector) < threshold
        ):
            yield start, end
            start = unit_start
        end = unit_end
        previous = vector
    if previous is not None:
        yield start, end


def chunk_semantic(
    text: str,
    *,
    source: str,
    embed: Callable[[list[str]], Iterable[Iterable[float]]],
    max_chars: int = 1200,
    min_chars: int = 160,
    threshold: float = 0.78,
) -> Iterator[Chunk]:
    """Chunk prose using semantic_spans and cite each exact source slice."""
    for start, end in semantic_spans(
        text, embed=embed, max_chars=max_chars, min_chars=min_chars, threshold=threshold
    ):
        yield Chunk(text[start:end], source, f"chars:{start}-{end}")
