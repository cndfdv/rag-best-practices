"""Measure whether a retrieved chunk contains all reference evidence at its cited location."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from ragkit.core import Chunk
from ragkit.langchain import E5Embeddings, build_vector_store, from_document
from ragkit.plain import chunk_text
from ragkit.semantic import chunk_semantic

MAX_CHARS = 380
MIN_CHARS = 160
THRESHOLD = 0.78
DEPTH = 3
DEFAULT_DATA = Path(__file__).with_name("data") / "chunk_quality.json"


def citation_span(chunk: Chunk, original: str) -> tuple[int, int]:
    """Resolve the locators emitted for the pilot's plain, unindented paragraphs."""
    if match := re.fullmatch(r"chars:(\d+)-(\d+)", chunk.locator):
        start, end = map(int, match.groups())
    else:
        lines = original.splitlines(keepends=True)
        if match := re.fullmatch(r"lines:(\d+)-(\d+)", chunk.locator):
            first, last = map(int, match.groups())
            start = sum(map(len, lines[: first - 1]))
            end = sum(map(len, lines[: last - 1])) + len(lines[last - 1].rstrip("\n"))
        elif match := re.fullmatch(r"line:(\d+)@(\d+)", chunk.locator):
            first, offset = map(int, match.groups())
            start = sum(map(len, lines[: first - 1])) + offset
            end = start + len(chunk.text)
        else:
            raise ValueError(f"Unknown citation: {chunk}")
    if not 0 <= start < end <= len(original) or original[start:end] != chunk.text:
        raise ValueError(f"Citation does not resolve: {chunk.source}, {chunk.locator}")
    return start, end


def evidence_spans(query: dict, original: str) -> list[tuple[int, int]]:
    spans = []
    for quote in query["evidence"]:
        if not quote or original.count(quote) != 1:
            raise ValueError(f"Expected a unique reference quote for {query['id']}: {quote!r}")
        start = original.index(quote)
        spans.append((start, start + len(quote)))
    if not spans:
        raise ValueError(f"Missing evidence for {query['id']}")
    return spans


def evaluate(chunks, originals, queries, vectors, model):
    locations = {chunk.id: citation_span(chunk, originals[chunk.source]) for chunk in chunks}
    if any(len(chunk.text) > MAX_CHARS for chunk in chunks):
        raise ValueError("Chunk exceeds the pilot's budget")
    store = build_vector_store(chunks, model)
    results = []
    for query, vector in zip(queries, vectors, strict=True):
        source = query["source"]
        evidence = evidence_spans(query, originals[source])
        covered = {}
        for chunk in chunks:
            start, end = locations[chunk.id]
            covered[chunk.id] = {
                i
                for i, (a, b) in enumerate(evidence)
                if chunk.source == source and start <= a and b <= end
            }
        valid = {chunk_id for chunk_id, quotes in covered.items() if len(quotes) == len(evidence)}
        ranking = [from_document(doc) for doc in store.similarity_search_by_vector(vector, k=DEPTH)]
        rank = next((i for i, chunk in enumerate(ranking, 1) if chunk.id in valid), None)
        retrieved_quotes = set().union(*(covered[chunk.id] for chunk in ranking))
        results.append(
            {
                "id": query["id"],
                "full_chunk_exists": bool(valid),
                "first_full_rank_at_3": rank,
                "all_quotes_at_3": len(retrieved_quotes) == len(evidence),
                "top_3": [[chunk.source, chunk.locator] for chunk in ranking],
            }
        )
    return {
        "chunks": len(chunks),
        "questions": len(queries),
        "full_chunk_exists": sum(row["full_chunk_exists"] for row in results),
        "hits_at_1": sum(row["first_full_rank_at_3"] == 1 for row in results),
        "hits_at_3": sum(row["first_full_rank_at_3"] is not None for row in results),
        "all_quotes_at_3": sum(row["all_quotes_at_3"] for row in results),
        "per_query": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5", type=Path, default=Path(".venv/models/e5"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    raw = args.data.read_bytes()
    data = json.loads(raw)
    originals = {
        source: "\n\n".join(paragraphs) for source, paragraphs in data["documents"].items()
    }
    model = E5Embeddings(args.e5)
    queries = data["queries"]
    vectors = [model.embed_query(row["query"]) for row in queries]
    structural, semantic = [], []
    changed_boundaries = []
    for source, original in originals.items():
        structural.extend(chunk_text(original, source=source, max_chars=MAX_CHARS))
        semantic_chunks = list(
            chunk_semantic(
                original,
                source=source,
                embed=model.embed_documents,
                max_chars=MAX_CHARS,
                min_chars=MIN_CHARS,
                threshold=THRESHOLD,
            )
        )
        semantic.extend(semantic_chunks)
        # A constant vector disables topical cuts while keeping the same sentence units.
        packing_only = list(
            chunk_semantic(
                original,
                source=source,
                embed=lambda units: [[1.0]] * len(units),
                max_chars=MAX_CHARS,
                min_chars=MIN_CHARS,
                threshold=THRESHOLD,
            )
        )
        if semantic_chunks != packing_only:
            changed_boundaries.append(source)
    print(
        json.dumps(
            {
                "data_sha256": sha256(raw).hexdigest(),
                "max_chars": MAX_CHARS,
                "semantic_min_chars": MIN_CHARS,
                "semantic_threshold": THRESHOLD,
                "sources_with_different_cuts_from_sentence_packing": changed_boundaries,
                "structural": evaluate(structural, originals, queries, vectors, model),
                "semantic": evaluate(semantic, originals, queries, vectors, model),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
