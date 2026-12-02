"""Paired retrieval evaluation against chunk-level relevance judgments."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log2
from time import perf_counter

from .core import Chunk


@dataclass(frozen=True)
class Query:
    text: str
    relevance: Mapping[str, int]


@dataclass(frozen=True)
class Metrics:
    recall_at_k: float
    ndcg_at_k: float
    mean_latency_ms: float


@dataclass(frozen=True)
class Evaluation:
    query_count: int
    k: int
    candidate_k: int
    candidate_recall: float
    baseline: Metrics
    reranked: Metrics | None
    mean_rerank_ms: float | None


def _dcg(grades: Iterable[int]) -> float:
    return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def _quality(ranking: Sequence[Chunk], relevance: Mapping[str, int], k: int) -> tuple[float, float]:
    relevant = [grade for grade in relevance.values() if grade > 0]
    if not relevant:
        return 0.0, 0.0

    grades = [relevance.get(chunk.id, 0) for chunk in ranking[:k]]
    recall = sum(grade > 0 for grade in grades) / len(relevant)
    ideal = _dcg(sorted(relevant, reverse=True)[:k])
    return recall, _dcg(grades) / ideal


def evaluate(
    queries: Iterable[Query],
    retrieve: Callable[[str, int], Iterable[Chunk]],
    rerank: Callable[[str, Sequence[Chunk]], Iterable[Chunk]] | None = None,
    *,
    candidate_k: int = 20,
    k: int = 5,
) -> Evaluation:
    """Measure macro quality and mean latency on the same candidates per query.

    Positive grades count toward recall. nDCG uses exponential gain and
    an ideal ranking over all judgments, including unretrieved chunks.
    Queries without positive judgments contribute zero to both metrics.
    Measured latency excludes metrics, model initialization, and index construction.
    """
    if not 1 <= k <= candidate_k:
        raise ValueError("cutoffs must satisfy 1 <= k <= candidate_k")

    candidate_recalls = []
    baseline_scores = []
    reranked_scores = []
    rerank_timings = []
    for query in queries:
        if any(isinstance(g, bool) or not isinstance(g, int) or g < 0 for g in query.relevance.values()):
            raise ValueError("relevance grades must be nonnegative integers")
        started = perf_counter()
        candidates = tuple(retrieve(query.text, candidate_k))
        retrieval_ms = (perf_counter() - started) * 1000
        if len(candidates) > candidate_k:
            raise ValueError("retriever returned more than candidate_k candidates")
        candidate_ids = {chunk.id for chunk in candidates}
        if len(candidate_ids) != len(candidates):
            raise ValueError("retriever returned duplicate candidate IDs")

        relevant_ids = {chunk_id for chunk_id, grade in query.relevance.items() if grade > 0}
        candidate_recalls.append(len(candidate_ids & relevant_ids) / len(relevant_ids) if relevant_ids else 0.0)
        baseline_scores.append((*_quality(candidates, query.relevance, k), retrieval_ms))

        if rerank is not None:
            started = perf_counter()
            reordered = tuple(rerank(query.text, candidates))
            rerank_ms = (perf_counter() - started) * 1000
            if Counter(reordered) != Counter(candidates):
                raise ValueError("reranker must return a permutation of the candidates")
            rerank_timings.append(rerank_ms)
            reranked_scores.append(
                (*_quality(reordered, query.relevance, k), retrieval_ms + rerank_ms)
            )

    count = len(baseline_scores)
    if not count:
        raise ValueError("evaluation requires at least one query")

    return Evaluation(
        query_count=count,
        k=k,
        candidate_k=candidate_k,
        candidate_recall=sum(candidate_recalls) / count,
        baseline=Metrics(*(sum(column) / count for column in zip(*baseline_scores))),
        reranked=Metrics(*(sum(column) / count for column in zip(*reranked_scores)))
        if reranked_scores else None,
        mean_rerank_ms=sum(rerank_timings) / count if rerank_timings else None,
    )
