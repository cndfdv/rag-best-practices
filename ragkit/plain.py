"""Pack nearby lines within a section and keep citations to the original lines."""
import re
from collections.abc import Iterator
from pathlib import Path

from .core import Chunk
from .sentences import ProseSplitter, pack_sentences
from .strategies import SemanticPolicy


def _markdown_line(line: str, fence: str):
    """Return open fence, ATX heading match and whether the line belongs to a fence."""
    in_code = bool(fence)
    heading = None
    marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
    if marker:
        run, tail = marker.groups()
        if not fence:
            fence = run
        elif run.startswith(fence) and not tail.strip():
            fence = ""
    elif not fence:
        heading = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+)$", line)
    return fence, heading, in_code or bool(fence)


def chunk_text(
    text: str, *, source: str, max_chars: int = 1200, markdown: bool = False
) -> Iterator[Chunk]:
    """Pack paragraphs; Markdown ATX headings start a new section.

    Line numbers are one-based. Fenced code blocks do not introduce headings.
    If the entire heading path is too long to repeat, it remains in its own
    heading chunk; all chunks retain their original line location.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    headings: list[tuple[int, str]] = []
    pending = ""
    start = end = 0
    prefix = ""
    fence = ""
    for number, line in enumerate(text.splitlines(), start=1):
        content = line.strip()
        if not content:
            continue
        heading = None
        if markdown:
            fence, heading, _ = _markdown_line(line, fence)

        if heading:
            if pending:
                yield Chunk(prefix + pending, source, f"lines:{start}-{end}")
                pending = ""
            level = len(heading[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading[2].strip()))
            # Keep even a heading-only section searchable.
            for offset in range(0, len(content), max_chars):
                yield Chunk(content[offset:offset + max_chars], source, f"heading:{number}@{offset}")
            path = " > ".join(title for _, title in headings) + "\n"
            prefix = path if len(path) <= max_chars // 2 else ""
            continue

        budget = max_chars - len(prefix)
        separator = "\n\n" if number > end + 1 else "\n"
        if pending and len(pending) + len(separator) + len(content) <= budget:
            pending += separator + content
            end = number
            continue
        if pending:
            yield Chunk(prefix + pending, source, f"lines:{start}-{end}")
            pending = ""
        if len(content) > budget:
            offset = 0
            while offset < len(content):
                stop = min(offset + budget, len(content))
                if stop < len(content):
                    space = content.rfind(" ", offset, stop + 1)
                    if space > offset:
                        stop = space
                part = content[offset:stop].strip()
                if part:
                    yield Chunk(prefix + part, source, f"line:{number}@{offset}")
                offset = stop
                while offset < len(content) and content[offset] == " ":
                    offset += 1
        else:
            pending, start, end = content, number, number
    if pending:
        yield Chunk(prefix + pending, source, f"lines:{start}-{end}")


def _markdown_blocks(text: str):
    """Group prose by ATX section and keep fenced code as a separate block."""
    titles = []
    fence = ""
    start = end = 0
    kind = None
    context = ""
    for line in text.splitlines(keepends=True):
        fence, heading, code = _markdown_line(line.rstrip("\r\n"), fence)
        next_kind = "heading" if heading else "code" if code else "prose"
        if kind != next_kind or heading:
            if start < end:
                yield start, end, kind, context
            start = end
        if heading:
            level = len(heading[1])
            titles = [(n, title) for n, title in titles if n < level]
            titles.append((level, heading[2].strip()))
        kind = next_kind
        context = " > ".join(title for _, title in titles)
        end += len(line)
    if start < end:
        yield start, end, kind, context


def chunk_plain(
    path: Path, *, source: str, max_chars: int = 1200,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | None = pack_sentences,
) -> Iterator[Chunk]:
    """Pack prose within each section and cite decoded UTF-8 offsets (excluding BOM).

    A semantic policy takes precedence over split_prose. Use split_prose=None
    for the older line-based boundaries and locators.
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        text = stream.read()
    markdown = path.suffix.lower() == ".md"
    if semantic is not None:
        split_prose = semantic.spans
    if split_prose is None:
        yield from chunk_text(text, source=source, max_chars=max_chars, markdown=markdown)
        return
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    blocks = _markdown_blocks(text) if markdown else [(0, len(text), "prose", "")]
    for start, end, kind, context in blocks:
        body = text[start:end]
        prefix = context + "\n" if kind != "heading" and context else ""
        if len(prefix) > max_chars // 2:
            prefix = ""
        budget = max_chars - len(prefix)
        if kind == "prose":
            spans = split_prose(body, max_chars=budget)
        else:
            spans = ((i, min(i + budget, len(body))) for i in range(0, len(body), budget))
        for left, right in spans:
            if body[left:right].strip():
                yield Chunk(prefix + body[left:right], source, f"chars:{start+left}-{start+right}")
