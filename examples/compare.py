"""Compare BM25 with optional reranking on a document directory or JSONL corpus.

Run from the repository root with `python -m examples.compare CORPUS QUERIES`.
Corpus records have text, source, and locator fields. Query records have
text and a relevance list with source, locator, and integer grade fields.
Pass --model with a local single-output cross-encoder model to rerank.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from examples.search import load_chunks
from ragkit.core import Chunk
from ragkit.evaluation import Query, evaluate
from ragkit.search import BM25, CrossEncoderReranker


def _records(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Каталог документов или JSONL с готовыми чанками")
    parser.add_argument("queries", type=Path)
    parser.add_argument("--model", help="Path to a local cross-encoder model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    try:
        if args.corpus.is_dir():
            chunks = load_chunks(args.corpus, max_chars=1200)
        else:
            chunks = [Chunk(**row) for row in _records(args.corpus)]
        index = BM25(chunks)
        locations = {(chunk.source, chunk.locator): chunk.id for chunk in chunks}
        queries = []
        for row in _records(args.queries):
            relevance = {}
            for item in row["relevance"]:
                location = (item["source"], item["locator"])
                if location not in locations:
                    raise ValueError(f"unknown location in judgments: {location}")
                chunk_id = locations[location]
                if chunk_id in relevance:
                    raise ValueError(f"duplicate judgment for {location}")
                relevance[chunk_id] = item["grade"]
            queries.append(Query(row["text"], relevance))
        reranker = CrossEncoderReranker(args.model, device=args.device) if args.model else None
        result = evaluate(
            queries,
            index.search,
            reranker.rerank if reranker else None,
            candidate_k=args.candidate_k,
            k=args.k,
        )
    except (OSError, ValueError, TypeError, KeyError, ModuleNotFoundError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
