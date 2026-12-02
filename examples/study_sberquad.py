"""Paired retrieval study on 200 pinned SberQuAD validation contexts."""

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq
import torch

from examples.study_splitters import BUDGETS, MIN_CHARS, MODES, StudySplitters
from ragkit.langchain import E5Embeddings
from ragkit.sentences import _sentence_spans

DATA_REVISION = "deb870ee29b280657470f2c3851e9b23899fdbc3"
DATA_HASH = "6a2617d1212cb32e26e5a19f95a3e36a9c89fca8e60f6bcc9fe363ea78610d6f"
WEIGHTS_HASH = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"
SAMPLE_SIZE = 200
MIN_CONTEXT = 600
CONTEXT_BUDGET = 760
SCAN_DEPTH = 10
METRICS = ("answer_at_1", "answer_at_3", "sentence_at_1", "sentence_at_3", "answer_in_760")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Case:
    question_id: str
    question: str
    context: str
    answer: tuple[int, int]
    sentence: tuple[int, int] | None


def load_cases(path):
    if sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("SberQuAD validation SHA-256 mismatch")
    rows = pq.read_table(path).to_pylist()
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question IDs in validation")
    eligible = []
    long_count = 0
    for row in rows:
        context = row["context"]
        if len(context) < MIN_CONTEXT:
            continue
        long_count += 1
        starts, texts = row["answers"]["answer_start"], row["answers"]["text"]
        if len(starts) != 1 or len(texts) != 1:
            raise ValueError("Expected one annotation per question in this revision")
        a, answer = starts[0], texts[0]
        b = a + len(answer)
        if not answer.strip() or a < 0 or context[a:b] != answer:
            continue
        eligible.append((digest(str(row["id"])), row, (a, b)))
    eligible.sort(key=lambda item: item[0])
    cases, seen = [], set()
    for _, row, (a, b) in eligible:
        context = row["context"]
        if context in seen:
            continue
        seen.add(context)
        sentence = next(((s, e) for s, e in _sentence_spans(context) if s <= a and b <= e), None)
        cases.append(Case(str(row["id"]), row["question"], context, (a, b), sentence))
        if len(cases) == SAMPLE_SIZE:
            break
    if len(cases) != SAMPLE_SIZE:
        raise ValueError("Too few independent contexts")
    stats = {
        "validation_rows": len(rows),
        "long_rows": long_count,
        "eligible_rows": len(eligible),
        "eligible_distinct_contexts": len({row["context"] for _, row, _ in eligible}),
        "sample": len(cases),
        "sentence_denominator": sum(c.sentence is not None for c in cases),
        "context_chars_min_median_max": [
            min(len(c.context) for c in cases),
            median(len(c.context) for c in cases),
            max(len(c.context) for c in cases),
        ],
        "ordered_id_sha256": digest("\n".join(c.question_id for c in cases)),
    }
    return cases, stats


def validate_spans(text, spans, limit):
    previous = 0
    for a, b in spans:
        if not previous <= a < b <= len(text) or b - a > limit or text[previous:a].strip():
            raise ValueError("Invalid or incomplete source spans")
        previous = b
    if text[previous:].strip():
        raise ValueError("Uncovered end of source")


def summarize(grades):
    return {name: sum(row[i] == 1 for row in grades) for i, name in enumerate(METRICS)}


def paired(grades, reference):
    return {
        name: {
            "gains": sum(
                row[i] == 1 and base[i] == 0 for row, base in zip(grades, reference, strict=True)
            ),
            "losses": sum(
                row[i] == 0 and base[i] == 1 for row, base in zip(grades, reference, strict=True)
            ),
        }
        for i, name in enumerate(METRICS)
    }


def score(cases, layouts, query_vectors, model, cache):
    chunks = [(i, a, b) for i, spans in enumerate(layouts) for a, b in spans]
    texts = [cases[i].context[a:b] for i, a, b in chunks]
    missing = list(dict.fromkeys(t for t in texts if t not in cache))
    if missing:
        vectors = np.asarray(model.embed_documents(missing), dtype=np.float32)
        cache.update(zip(missing, vectors, strict=True))
    passages = np.stack([cache[t] for t in texts])
    similarities = query_vectors @ passages.T
    # Stable ties follow the freeze order of sources and increasing start offset.
    order = np.argsort(-similarities, axis=1, kind="stable")[:, :SCAN_DEPTH]
    grades = []
    for i, (case, ranking) in enumerate(zip(cases, order, strict=True)):
        answer_hits, sentence_hits = [], []
        remaining, packed_hit = CONTEXT_BUDGET, 0
        for index in ranking:
            j, a, b = chunks[index]
            answer_hit = j == i and a <= case.answer[0] and case.answer[1] <= b
            answer_hits.append(answer_hit)
            sentence_hits.append(
                j == i
                and case.sentence is not None
                and a <= case.sentence[0]
                and case.sentence[1] <= b
            )
            if b - a <= remaining:
                remaining -= b - a
                packed_hit |= int(answer_hit)
        grades.append(
            [
                int(answer_hits[0]),
                int(any(answer_hits[:3])),
                int(sentence_hits[0]) if case.sentence else None,
                int(any(sentence_hits[:3])) if case.sentence else None,
                packed_hit,
            ]
        )
    return len(chunks), grades


def run(data_path, model_path):
    with (model_path / "model.safetensors").open("rb") as file:
        weights = sha256()
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            weights.update(block)
    if weights.hexdigest() != WEIGHTS_HASH:
        raise ValueError("Local E5 weights mismatch")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cases, selection = load_cases(data_path)
    model = E5Embeddings(model_path)
    splitter = StudySplitters(model)
    splitter.prepare([case.context for case in cases])
    query_vectors = model.model.encode(
        ["query: " + case.question for case in cases],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    cache, results = {}, {}
    for limit in BUDGETS:
        baseline = [splitter.spans(case.context, "sentences", limit) for case in cases]
        entries = {}
        for mode in MODES:
            print(f"Retrieving: max_chars={limit}, mode={mode}", file=sys.stderr, flush=True)
            layouts = (
                baseline
                if mode == "sentences"
                else [splitter.spans(case.context, mode, limit) for case in cases]
            )
            for case, spans in zip(cases, layouts, strict=True):
                validate_spans(case.context, spans, limit)
            count, grades = score(cases, layouts, query_vectors, model, cache)
            entries[mode] = {
                "chunks": count,
                "changed_sources_vs_sentences": sum(
                    x != y for x, y in zip(layouts, baseline, strict=True)
                ),
                "hits": summarize(grades),
                "grades": grades,
            }
        for entry in entries.values():
            entry["paired_vs_sentences"] = paired(entry["grades"], entries["sentences"]["grades"])
        results[str(limit)] = entries
    return {
        "dataset_revision": DATA_REVISION,
        "parquet_sha256": DATA_HASH,
        "model_sha256": WEIGHTS_HASH,
        "selection": selection,
        "soft_min_chars": MIN_CHARS,
        "context_budget": CONTEXT_BUDGET,
        "scan_depth": SCAN_DEPTH,
        "metrics": list(METRICS),
        "environment": {
            "python": platform.python_version(),
            **{
                p: version(p)
                for p in (
                    "torch",
                    "sentence-transformers",
                    "transformers",
                    "numpy",
                    "pyarrow",
                    "langchain-core",
                )
            },
        },
        "question_ids": [c.question_id for c in cases],
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".venv/sberquad-validation.parquet"))
    parser.add_argument("--e5", type=Path, default=Path(".venv/models/e5"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.data, args.e5)
    # Keep one compact query-grade vector per question; metric order is in the header.
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
