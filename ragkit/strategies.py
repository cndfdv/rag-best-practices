"""Configuration shared by format-aware semantic chunkers."""
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from .semantic import semantic_spans


@dataclass(frozen=True)
class SemanticPolicy:
    embed: Callable[[list[str]], Iterable[Iterable[float]]]
    min_chars: int = 160
    threshold: float = 0.78

    def spans(self, text: str, *, max_chars: int) -> Iterator[tuple[int, int]]:
        return semantic_spans(text, embed=self.embed, max_chars=max_chars,
                              min_chars=self.min_chars, threshold=self.threshold)
