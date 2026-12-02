"""Chunk existing PDF text layers page by page."""

import warnings
from collections.abc import Iterator
from os import PathLike
from pathlib import Path

from .core import Chunk
from .plain import chunk_text
from .sentences import ProseSplitter
from .strategies import SemanticPolicy


def chunk_pdf(
    path: str | PathLike[str], *, source: str, max_chars: int = 1200,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | None = None,
) -> Iterator[Chunk]:
    """Extract the PDF text layer and cite one-based PDF pages.

    By default, pack lines on a single page and cite their positions. An explicit
    splitter uses character offsets within the extracted page text instead. Layout,
    reading order, and table structure depend on the PDF's text encoding.
    Pages without extractable text are skipped with a warning in mixed
    documents. A document without extractable text raises ValueError.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as error:
        if error.name != "pypdf":
            raise
        raise ModuleNotFoundError("PDF extraction requires pypdf (listed in requirements.txt).") from error

    if semantic is not None:
        split_prose = semantic.spans

    skipped: list[int] = []
    found_text = False
    with Path(path).open("rb") as stream:
        reader = PdfReader(stream)
        for number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()
            if not page_text.strip():
                skipped.append(number)
                continue

            found_text = True
            if split_prose is None:
                for chunk in chunk_text(page_text, source=source, max_chars=max_chars):
                    yield Chunk(chunk.text, chunk.source, f"page:{number}/{chunk.locator}")
            else:
                for start, end in split_prose(page_text, max_chars=max_chars):
                    yield Chunk(page_text[start:end], source, f"page:{number}/chars:{start}-{end}")

    if not found_text:
        raise ValueError(f"{source!r} has no extractable PDF text. Scanned PDFs require OCR.")
    if skipped:
        pages = ", ".join(f"page:{number}" for number in skipped)
        warnings.warn(f"{source!r} has no extractable text on {pages}.", stacklevel=2)
