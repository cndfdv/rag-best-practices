"""Prepare traceable evidence for a chat model within a text budget."""
from collections.abc import Iterable
from dataclasses import dataclass

from .core import Chunk


@dataclass(frozen=True)
class Evidence:
    text: str
    sources: dict[str, Chunk]


def build_context(chunks: Iterable[Chunk], *, max_chars: int = 6000) -> Evidence:
    """Select whole chunks in rank order, skipping duplicates and pieces that cannot fit."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    parts = []
    used = 0
    sources = {}
    seen = set()
    for chunk in chunks:
        if chunk.id in seen:
            continue
        seen.add(chunk.id)
        label = f"S{len(parts) + 1}"
        part = f"[{label}] {chunk.source} · {chunk.locator}\n{chunk.text}"
        cost = len(part) + (2 if parts else 0)
        if used + cost <= max_chars:
            parts.append(part)
            sources[label] = chunk
            used += cost
    return Evidence("\n\n".join(parts), sources)
