"""Frozen boundary comparisons used by both Russian retrieval experiments."""
from collections.abc import Iterable

import numpy as np

from ragkit.langchain import E5Embeddings
from ragkit.semantic import _cosine, _unit_spans, _unit_vector, semantic_spans

MODES = ("fixed", "sentences", "passage-078", "query-078", "query-p80")
BUDGETS = (380, 600)
MIN_CHARS = 120


def pack_sentences(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Pack consecutive complete sentences up to a size cap; cite original offsets."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    spans = []
    for left, right in _unit_spans(text, max_chars):
        if spans and right - spans[-1][0] <= max_chars:
            spans[-1] = (spans[-1][0], right)
        else:
            spans.append((left, right))
    return spans


class StudySplitters:
    """Cache sentence vectors independently from embeddings used for retrieval."""

    def __init__(self, model: E5Embeddings):
        self.model = model
        self.vectors = {"query": {}, "passage": {}}

    def prepare(self, texts: Iterable[str]) -> None:
        units = sorted({
            text[a:b] for text in texts for budget in BUDGETS
            for a, b in _unit_spans(text, budget)
        })
        for prefix, cache in self.vectors.items():
            missing = [unit for unit in units if unit not in cache]
            if missing:
                vectors = self.model.model.encode(
                    [f"{prefix}: {unit}" for unit in missing],
                    batch_size=32, normalize_embeddings=True, show_progress_bar=False,
                )
                cache.update(zip(missing, vectors.tolist(), strict=True))

    def spans(self, text: str, mode: str, max_chars: int) -> list[tuple[int, int]]:
        if mode not in MODES or max_chars not in BUDGETS:
            raise ValueError(f"Unknown experiment configuration: {mode}, {max_chars}")
        if mode == "fixed":
            return [(a, min(a + max_chars, len(text))) for a in range(0, len(text), max_chars)
                    if text[a:a + max_chars].strip()]
        if mode == "sentences":
            return pack_sentences(text, max_chars)

        prefix = mode.split("-")[0]
        cache = self.vectors[prefix]
        threshold = 0.78
        if mode == "query-p80":
            vectors = [_unit_vector(cache[text[a:b]]) for a, b in _unit_spans(text, max_chars)]
            similarities = [_cosine(a, b) for a, b in zip(vectors, vectors[1:])]
            # Strictly below the 20th percentile of similarities, equivalent to
            # strictly above the 80th percentile of distances (linear interpolation).
            threshold = float(np.quantile(similarities, 0.2)) if similarities else -1
        return list(semantic_spans(
            text, embed=lambda units: [cache[unit] for unit in units], max_chars=max_chars,
            min_chars=MIN_CHARS, threshold=threshold,
        ))
