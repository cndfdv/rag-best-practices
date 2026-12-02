"""Compare chunk boundaries on the six-document Russian policy pilot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ragkit.core import Chunk
from ragkit.langchain import E5Embeddings, build_vector_store
from ragkit.plain import chunk_text

from .chunk_quality import DEFAULT_DATA, citation_span, evidence_spans
from .study_splitters import BUDGETS, MIN_CHARS, MODES as SPLITTER_MODES, StudySplitters


MODES = ("structural", *SPLITTER_MODES)
METRICS = (
    "full_chunk_exists",
    "full_at_1",
    "full_at_3",
    "all_quotes_at_3",
    "union_at_3",
)


def cover(spans, references, original):
    """Cover every non-whitespace character of each quote across the selected spans."""
    return all(
        original[index].isspace() or any(start <= index < end for start, end in spans)
        for left, right in references
        for index in range(left, right)
    )


def measure(groups, originals, queries, vectors, model, budget):
    chunks = [chunk for parts in groups.values() for chunk in parts]
    locations = {}
    for source, parts in groups.items():
        original = originals[source]
        cursor = 0
        for chunk in parts:
            if len(chunk.text) > budget:
                raise ValueError(f"{chunk.id} exceeds budget {budget}")
            start, end = citation_span(chunk, original)
            if start < cursor or original[cursor:start].strip():
                raise ValueError(f"Overlapping or missing text before {chunk.locator} in {source}")
            locations[chunk.id] = (start, end)
            cursor = end
        if original[cursor:].strip():
            raise ValueError(f"Missing text after final chunk in {source}")

    store = build_vector_store(chunks, model)
    rows = {}
    for query, vector in zip(queries, vectors, strict=True):
        source = query["source"]
        original = originals[source]
        references = evidence_spans(query, original)
        valid = {
            chunk.id for chunk in groups[source]
            if all(locations[chunk.id][0] <= left and right <= locations[chunk.id][1]
                   for left, right in references)
        }
        ranking = store.similarity_search_by_vector(vector, k=3)
        first_full = next((rank for rank, doc in enumerate(ranking, 1) if doc.id in valid), None)
        retrieved = [locations[doc.id] for doc in ranking if doc.metadata["source"] == source]
        rows[query["id"]] = {
            "full_chunk_exists": bool(valid),
            "full_at_1": first_full == 1,
            "full_at_3": first_full is not None,
            "all_quotes_at_3": all(
                any(start <= left and right <= end for start, end in retrieved)
                for left, right in references
            ),
            "union_at_3": cover(retrieved, references, original),
            "first_full_rank_at_3": first_full,
            "top_3": [[doc.metadata["source"], doc.metadata["locator"]] for doc in ranking],
        }
    return {
        "chunks": len(chunks),
        "counts": {metric: sum(row[metric] for row in rows.values()) for metric in METRICS},
        "per_query": rows,
    }


def split(originals, splitter, mode, budget):
    if mode == "structural":
        return {
            source: list(chunk_text(text, source=source, max_chars=budget))
            for source, text in originals.items()
        }
    return {
        source: [
            Chunk(text[start:end], source, f"chars:{start}-{end}")
            for start, end in splitter.spans(text, mode, budget)
        ]
        for source, text in originals.items()
    }


def cuts(groups, originals):
    return {
        source: {citation_span(chunk, originals[source])[1] for chunk in chunks[:-1]}
        for source, chunks in groups.items()
    }


def paired_changes(control, treatment):
    baseline, variant = control["per_query"], treatment["per_query"]
    return {
        metric: {
            "gains": [key for key, row in variant.items() if row[metric] and not baseline[key][metric]],
            "losses": [key for key, row in variant.items() if baseline[key][metric] and not row[metric]],
        }
        for metric in METRICS
    }


def run(data, model):
    originals = {
        source: "\n\n".join(paragraphs) for source, paragraphs in data["documents"].items()
    }
    queries = data["queries"]
    vectors = [model.embed_query(row["query"]) for row in queries]
    splitter = StudySplitters(model)
    splitter.prepare(list(originals.values()))
    results = {}
    for budget in BUDGETS:
        groups_by_mode = {mode: split(originals, splitter, mode, budget) for mode in MODES}
        baseline_cuts = cuts(groups_by_mode["sentences"], originals)
        scores = {
            mode: measure(groups, originals, queries, vectors, model, budget)
            for mode, groups in groups_by_mode.items()
        }
        for mode, result in scores.items():
            current = cuts(groups_by_mode[mode], originals)
            result["changed_sources_vs_sentences"] = [
                source for source in originals if baseline_cuts[source] != current[source]
            ]
            result["added_cuts_vs_sentences"] = sum(
                len(current[source] - baseline_cuts[source]) for source in originals
            )
            result["removed_cuts_vs_sentences"] = sum(
                len(baseline_cuts[source] - current[source]) for source in originals
            )
            result["paired_vs_sentences"] = paired_changes(scores["sentences"], result)
        results[str(budget)] = scores
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5", type=Path, default=Path(".venv/models/e5"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    raw = args.data.read_bytes()
    data = json.loads(raw)
    weights_digest = sha256()
    with (args.e5 / "model.safetensors").open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            weights_digest.update(block)
    result = {
        "data_sha256": sha256(raw).hexdigest(),
        "weights_sha256": weights_digest.hexdigest(),
        "documents": len(data["documents"]),
        "questions": len(data["queries"]),
        "settings": {
            "budgets": BUDGETS,
            "soft_min_chars": MIN_CHARS,
            "threshold": 0.78,
            "percentile": 0.80,
            "depth": 3,
            "query_prefix": "query: ",
            "document_prefix": "passage: ",
        },
        "results": run(data, E5Embeddings(args.e5)),
    }
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(output, end="")
    else:
        args.output.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
