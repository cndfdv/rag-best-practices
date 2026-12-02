"""Pack nearby lines within a section and keep citations to the original lines."""
from collections.abc import Iterator
from pathlib import Path
import re

from .core import Chunk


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
            marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if marker:
                run, tail = marker.groups()
                if not fence:
                    fence = run
                elif run.startswith(fence) and not tail.strip():
                    fence = ""
            elif not fence:
                heading = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+)$", line)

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


def chunk_plain(path: Path, *, source: str, max_chars: int = 1200) -> Iterator[Chunk]:
    return chunk_text(
        path.read_text(encoding="utf-8-sig"), source=source,
        max_chars=max_chars, markdown=path.suffix.lower() == ".md",
    )
