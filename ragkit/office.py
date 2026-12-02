"""Chunk workbook rows and Word body content with structural citation locators."""

from bisect import bisect_right
from collections.abc import Iterator
from contextlib import ExitStack
from os import PathLike
from typing import BinaryIO, Literal

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, quote_sheetname
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula

from .core import Chunk
from .sentences import ProseSplitter, pack_sentences
from .strategies import SemanticPolicy


def _fragments(body: str, budget: int) -> Iterator[str]:
    offset = 0
    while offset < len(body):
        end = min(offset + budget, len(body))
        if end < len(body):
            minimum = offset + budget // 2
            boundary = max(body.rfind(" ", minimum, end), body.rfind("\n", minimum, end))
            if boundary > offset:
                end = boundary
        fragment = body[offset:end].strip()
        if fragment:
            yield fragment
        offset = end


def _cite(parts: Iterator[str], *, source: str, locator: str) -> Iterator[Chunk]:
    for part, text in enumerate(parts, start=1):
        position = locator if part == 1 else f"{locator}/part:{part}"
        yield Chunk(text=text, source=source, locator=position)


def _bounded_parts(body: str, context: str, max_chars: int) -> Iterator[str]:
    prefix = f"{context}\n" if context else ""
    if len(prefix) + len(body) > max_chars and len(prefix) > max_chars // 2:
        prefix = ""
    for fragment in _fragments(body, max_chars - len(prefix)):
        yield prefix + fragment


def _row_parts(
    cells: list[tuple[str, str]], context: str, max_chars: int, *, preserve_context: bool = False
) -> Iterator[str]:
    """Pack labeled cells and repeat their labels if a value spans parts."""
    fields = [(f"{label}: " if label else "", value) for label, value in cells]
    row = " | ".join(label + value for label, value in fields)
    if not row:
        return

    prefix = f"{context}\n" if context else ""
    if len(row) + len(prefix) <= max_chars:
        yield prefix + row
        return

    if not preserve_context and len(prefix) > max_chars // 2:
        prefix = ""
    budget = max_chars - len(prefix)
    if preserve_context and any(len(label) >= budget for label, _ in fields):
        raise ValueError(
            "max_chars is too small for context_rows and the column label "
            f"at {context.splitlines()[0]}; increase max_chars or select fewer context rows"
        )
    pending = ""
    for label, value in fields:
        field = label + value
        if len(field) <= budget:
            combined = f"{pending} | {field}" if pending else field
            if len(combined) > budget:
                yield prefix + pending
                pending = field
            else:
                pending = combined
            continue

        if pending:
            yield prefix + pending
            pending = ""
        field_prefix = prefix
        if len(label) >= budget:
            field_prefix = ""
        if len(label) >= max_chars:
            label = ""
        available = max_chars - len(field_prefix) - len(label)
        for fragment in _fragments(value, available):
            yield field_prefix + label + fragment
    if pending:
        yield prefix + pending


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, ArrayFormula):
        return value.text or f"Array formula ({value.ref})"
    if isinstance(value, DataTableFormula):
        return f"Data table formula ({value.ref})"
    return str(value).strip()


def chunk_xlsx(
    path: str | PathLike[str] | BinaryIO,
    *,
    source: str,
    max_chars: int = 1200,
    header_row: int = 1,
    context_rows: tuple[int, ...] = (),
    formula_values: Literal["expression", "cached"] = "expression",
) -> Iterator[Chunk]:
    """Read worksheets in workbook order using a shared 1-based header row.

    Rows above the header are indexed as unlabeled content. Blank cells are
    omitted, and the column letter labels cells without a header. By default,
    formulas appear as expressions. Use formula_values="cached" for saved
    results, with the original expression retained when no result is cached.
    Cached results may be stale because formulas are never recalculated here.
    Use context_rows to repeat sheet-specific preamble rows (e.g. report unit
    and period) in every data chunk. If these rows and a column label leave
    no space for a value, increase max_chars or select fewer context rows.
    Wide rows split at cell boundaries where possible, and long values repeat
    their labels when they fit.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if header_row < 1:
        raise ValueError("header_row must be positive")

    if any(n < 1 or n >= header_row for n in context_rows):
        raise ValueError("context_rows must be positive rows above header_row")

    if formula_values not in ("expression", "cached"):
        raise ValueError("formula_values must be 'expression' or 'cached'")

    with ExitStack() as stack:
        workbook = load_workbook(path, read_only=True)
        stack.callback(workbook.close)
        cached_workbook = None
        if formula_values == "cached":
            cached_workbook = load_workbook(path, read_only=True, data_only=True)
            stack.callback(cached_workbook.close)

        for sheet in workbook.worksheets:
            preamble: list[str] = []
            headers: dict[int, str] = {}
            sheet_position = quote_sheetname(sheet.title)
            rows = sheet.iter_rows(values_only=True)
            if cached_workbook is not None:
                cached_rows = cached_workbook[sheet.title].iter_rows(values_only=True)
                rows = _with_cached_values(rows, cached_rows)
            for row_number, row in enumerate(rows, start=1):
                cells = [
                    (column, text)
                    for column, value in enumerate(row, start=1)
                    if (text := _cell_text(value))
                ]
                if not cells:
                    continue
                if row_number in context_rows:
                    preamble.append(" | ".join(value for _, value in cells))
                if row_number == header_row:
                    headers = dict(cells)
                fields = [
                    (
                        headers.get(column, get_column_letter(column))
                        if row_number > header_row
                        else "",
                        value,
                    )
                    for column, value in cells
                ]
                context = f"{sheet.title} · Row {row_number}"
                has_context = bool(preamble) and row_number > header_row
                if has_context:
                    context = "\n".join([context, *preamble])
                parts = _row_parts(fields, context, max_chars, preserve_context=has_context)
                yield from _cite(
                    parts, source=source, locator=f"sheet:{sheet_position}!row:{row_number}"
                )


def _with_cached_values(
    expressions: Iterator[tuple], cached_values: Iterator[tuple]
) -> Iterator[tuple]:
    for row, cached_row in zip(expressions, cached_values, strict=True):
        yield tuple(
            cached if cached is not None else expression
            for expression, cached in zip(row, cached_row, strict=True)
        )


def _outline_level(element) -> int | None:
    properties = element.find(qn("w:pPr"))
    outline = properties.find(qn("w:outlineLvl")) if properties is not None else None
    if outline is None:
        return None
    value = outline.get(qn("w:val"), "")
    return int(value) if value in "0123456789" and len(value) == 1 else None


def _heading_level(paragraph: Paragraph) -> int | None:
    level = _outline_level(paragraph._p)
    if level is not None:
        return level if level < 9 else None
    style = paragraph.style
    seen = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        level = _outline_level(style.element)
        if level is not None:
            return level if level < 9 else None
        style = style.base_style
    return None


def _is_header(row) -> bool:
    properties = row._tr.trPr
    flag = properties.find(qn("w:tblHeader")) if properties is not None else None
    return flag is not None and flag.get(qn("w:val"), "true") in {"true", "1", "on"}


def _table_fields(table, header_rows: int | None) -> Iterator[list[tuple[str, str]]]:
    headers: dict[int, list[str]] = {}
    in_header = True
    for row_number, row in enumerate(table.rows, start=1):
        if header_rows is None:
            in_header = in_header and _is_header(row)
        else:
            in_header = row_number <= header_rows
        positions = {}
        for column, cell in enumerate(row.cells, start=row.grid_cols_before):
            if cell._tc not in positions:
                positions[cell._tc] = (cell, [])
            positions[cell._tc][1].append(column)

        fields = []
        for cell, columns in positions.values():
            value = cell.text.strip()
            if not value:
                continue
            if in_header:
                for column in columns:
                    headers.setdefault(column, []).append(value)
                fields.append(("", value))
                continue

            labels = dict.fromkeys(label for column in columns for label in headers.get(column, ()))
            fields.append((" > ".join(labels), value))
        yield fields


def _prose_paragraphs(
    paragraphs: list[tuple[int, str]],
    *,
    context: str,
    source: str,
    max_chars: int,
    split_prose: ProseSplitter,
) -> Iterator[Chunk]:
    separator = "\n\n"
    offsets = []
    offset = 0
    for _, paragraph in paragraphs:
        offsets.append(offset)
        offset += len(paragraph) + len(separator)
    body = separator.join(paragraph for _, paragraph in paragraphs)

    prefix = f"{context}\n" if context else ""
    if len(prefix) + len(body.strip()) > max_chars and len(prefix) > max_chars // 2:
        prefix = ""
    for start, end in split_prose(body, max_chars=max_chars - len(prefix)):
        first = bisect_right(offsets, start) - 1
        last = bisect_right(offsets, end - 1) - 1
        first_position, last_position = paragraphs[first][0], paragraphs[last][0]
        locator = (
            f"body:{first_position}/paragraph@{start - offsets[first]}"
            f"-body:{last_position}/paragraph@{end - offsets[last]}"
        )
        yield Chunk(prefix + body[start:end], source, locator)


def chunk_docx(
    path: str | PathLike[str] | BinaryIO,
    *,
    source: str,
    max_chars: int = 1200,
    table_header_rows: int | None = None,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | None = pack_sentences,
) -> Iterator[Chunk]:
    """Read top-level body paragraphs and table rows in document order.

    Outline levels from paragraphs and their styles form the section path.
    Table content comes from direct cell paragraphs. By default, leading
    rows marked as repeating Word headers label the data cells. Specify
    table_header_rows to use the first N rows of each table, or 0 to disable
    table labels. Horizontal merges emit one field per row, and vertical
    merges carry the value into each row.

    Consecutive prose paragraphs within a section are packed by sentence.
    A semantic policy overrides that splitter. Use split_prose=None to keep
    legacy paragraph chunks. Headings and tables keep structural locators. A prose
    locator records first and last top-level body block positions and
    zero-based half-open offsets into the original paragraph texts. The
    indexed text joins paragraphs with two newlines and carries section
    context when the character budget permits.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    if table_header_rows is not None and table_header_rows < 0:
        raise ValueError("table_header_rows must be nonnegative or None")

    if semantic is not None:
        split_prose = semantic.spans
    document = Document(path)
    headings: list[tuple[int, str]] = []
    paragraphs: list[tuple[int, str]] = []
    for position, block in enumerate(document.iter_inner_content(), start=1):
        locator = f"body:{position}"
        context = " > ".join(title for _, title in headings)
        is_paragraph = isinstance(block, Paragraph)
        raw_text = block.text if is_paragraph else ""
        body = raw_text.strip()
        level = (
            _heading_level(block) if is_paragraph and (body or split_prose is not None) else None
        )
        if split_prose is not None:
            if is_paragraph and level is None:
                if body or paragraphs:
                    paragraphs.append((position, raw_text))
                continue
            if paragraphs:
                yield from _prose_paragraphs(
                    paragraphs,
                    context=context,
                    source=source,
                    max_chars=max_chars,
                    split_prose=split_prose,
                )
                paragraphs.clear()
        if is_paragraph:
            if level is not None and body:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                context = " > ".join(title for _, title in headings)
                headings.append((level, body))
            parts = _bounded_parts(body, context, max_chars) if body else iter(())
            yield from _cite(parts, source=source, locator=f"{locator}/paragraph")
        else:
            for row_number, fields in enumerate(_table_fields(block, table_header_rows), start=1):
                yield from _cite(
                    _row_parts(fields, context, max_chars),
                    source=source,
                    locator=f"{locator}/table/row:{row_number}",
                )

    if split_prose is not None and paragraphs:
        context = " > ".join(title for _, title in headings)
        yield from _prose_paragraphs(
            paragraphs,
            context=context,
            source=source,
            max_chars=max_chars,
            split_prose=split_prose,
        )
