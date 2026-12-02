"""Portable retrieval, rank fusion, and an optional local cross-encoder."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from math import isfinite, log1p
from pathlib import Path
import re

from .core import Chunk


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


class BM25:
    """BM25 with Unicode word tokenization and positive IDF."""

    def __init__(self, chunks: Iterable[Chunk], *, k1: float = 1.2, b: float = 0.75):
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")

        self._chunks = {}
        self._postings = defaultdict(list)
        lengths = {}
        for chunk in chunks:
            chunk_id = chunk.id
            if chunk_id in self._chunks:
                raise ValueError(f"duplicate chunk location: {chunk.source}, {chunk.locator}")
            self._chunks[chunk_id] = chunk
            tokens = _tokens(chunk.text)
            lengths[chunk_id] = len(tokens)
            for term, frequency in Counter(tokens).items():
                self._postings[term].append((chunk_id, frequency))

        size = len(self._chunks)
        average_length = (sum(lengths.values()) / size if size else 0) or 1
        self._normalization = {
            chunk_id: k1 * (1 - b + b * length / average_length)
            for chunk_id, length in lengths.items()
        }
        self._idf = {
            term: log1p((size - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }
        self._k1 = k1

    def search(self, query: str, limit: int = 10) -> list[Chunk]:
        """Return matching chunks in score order, breaking ties by chunk ID."""
        if limit < 1:
            raise ValueError("limit must be positive")

        scores = defaultdict(float)
        for term in dict.fromkeys(_tokens(query)):
            for chunk_id, frequency in self._postings.get(term, ()):
                scores[chunk_id] += (
                    self._idf[term] * frequency * (self._k1 + 1)
                    / (frequency + self._normalization[chunk_id])
                )
        ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
        return [self._chunks[chunk_id] for chunk_id in ranked_ids[:limit]]


def reciprocal_rank_fusion(
    rankings: Iterable[Iterable[Chunk]],
    limit: int = 10,
    rank_constant: int = 60,
) -> list[Chunk]:
    """Combine rankings by ID, counting each chunk's first occurrence per list."""
    if limit < 1 or rank_constant < 0:
        raise ValueError("limit must be positive and rank_constant must be nonnegative")

    chunks = {}
    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, chunk in enumerate(ranking, start=1):
            chunk_id = chunk.id
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            chunks.setdefault(chunk_id, chunk)
            scores[chunk_id] += 1 / (rank_constant + rank)
    ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [chunks[chunk_id] for chunk_id in ranked_ids[:limit]]


class CrossEncoderReranker:
    """Score query/chunk pairs with a single-output Sentence Transformers model."""

    def __init__(
        self,
        model_name: str | Path,
        *,
        device: str = "cpu",
        local_files_only: bool = True,
    ):
        try:
            from sentence_transformers import CrossEncoder
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise ModuleNotFoundError(
                "Cross-encoder reranking requires sentence-transformers."
            ) from error

        self._model = CrossEncoder(
            str(model_name), device=device, local_files_only=local_files_only,
        )

    def rerank(self, query: str, candidates: Sequence[Chunk]) -> list[Chunk]:
        """Reorder all candidates by score while preserving input order for ties."""
        if not candidates:
            return []
        values = self._model.predict([(query, chunk.text) for chunk in candidates])
        if getattr(values, "ndim", 1) != 1 or len(values) != len(candidates):
            raise ValueError("expected one cross-encoder score per candidate")
        scores = [float(value) for value in values]
        if not all(isfinite(score) for score in scores):
            raise ValueError("cross-encoder scores must be finite")
        return [candidates[index] for index in sorted(range(len(scores)), key=lambda i: -scores[i])]
