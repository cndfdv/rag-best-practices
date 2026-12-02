"""Measure two local cross-encoders on the frozen Russian retrieval holdout."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import platform
from subprocess import check_output
from statistics import mean
from time import perf_counter

from ragkit.core import Chunk
from ragkit.evaluation import Query, evaluate
from ragkit.search import BM25, CrossEncoderReranker

CANDIDATE_K = 20
K = 5
THREADS = 4
WARMUPS = 3
DATA_HASHES = {
    "passages.jsonl": "43367254877d1b2c97eb91030e9077170c380cad83c45c1e7cfa365496a788d5",
    "queries.jsonl": "9310769aac163ae11b4dc7ffc05aafb81134bdd2f7cfa6c9aa7d3a7a2c249133",
    "queries.v3-frozen.jsonl": "19cb89f43352fefd1cc20da4999243f2ff4c8a87ff9235c2519434b6baad2297",
}
MODEL_REVISIONS = {
    "mmarco": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1@1427fd652930e4ba29e8149678df786c240d8825",
    "rubert": "DiTy/cross-encoder-russian-msmarco@9029bab08103ad171724b510d312befa5b476293",
}

WEIGHT_HASHES = {
    "mmarco": "5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4",
    "rubert": "bfc63666c65953f11502be8f26f633cc47f704c62360117cacb6ec181a4f9ebc",
}


def frozen_rows(data_dir: Path, name: str) -> list[dict]:
    raw = (data_dir / name).read_bytes()
    if sha256(raw).hexdigest() != DATA_HASHES[name]:
        raise ValueError(f"{name} does not match the benchmark SHA-256")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def latency(values: list[float]) -> dict[str, float]:
    return {"mean_ms": mean(values), "p95_ms": sorted(values)[ceil(0.95 * len(values)) - 1]}


def quality(query: Query, ranking: list[Chunk]) -> dict:
    metrics = evaluate([query], lambda _query, _limit: ranking, candidate_k=CANDIDATE_K, k=K)
    return {
        "recall_at_5": metrics.baseline.recall_at_k,
        "ndcg_at_5": metrics.baseline.ndcg_at_k,
        "candidate_recall": metrics.candidate_recall,
    }


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def benchmark(data_dir: Path, model_paths: dict[str, Path]) -> dict:
    import sentence_transformers
    import torch
    import transformers

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    passages = frozen_rows(data_dir, "passages.jsonl")
    current = [row for row in frozen_rows(data_dir, "queries.jsonl") if row["split"] == "holdout"]
    original = [
        row for row in frozen_rows(data_dir, "queries.v3-frozen.jsonl") if row["split"] == "holdout"
    ]
    if current != original or len(current) != 20 or len(passages) != 168:
        raise ValueError("unexpected holdout or corpus")
    chunks_by_passage = {
        row["id"]: Chunk(row["text"], row["doc_id"], row["id"]) for row in passages
    }
    queries = [
        Query(row["query"], {chunks_by_passage[pid].id: 1 for pid in row["relevant"]})
        for row in current
    ]

    index = BM25(chunks_by_passage.values())
    warmup_query = "условия предоставления услуг"
    for _ in range(WARMUPS):
        index.search(warmup_query, CANDIDATE_K)

    candidates_per_query = []
    per_query = []
    for row, query in zip(current, queries):
        started = perf_counter()
        candidates = index.search(query.text, CANDIDATE_K)
        baseline_ms = (perf_counter() - started) * 1000
        candidates_per_query.append(candidates)
        per_query.append({
            "query_id": row["id"],
            "candidate_count": len(candidates),
            "candidate_passage_ids": [chunk.locator for chunk in candidates],
            "baseline": {
                **quality(query, candidates),
                "latency_ms": baseline_ms,
            },
        })

    model_files = {}
    for model_key, path in model_paths.items():
        model_files[model_key] = {
            file.name: file_hash(file) for file in sorted(path.iterdir())
            if file.suffix in {".json", ".model", ".safetensors", ".txt"}
        }
        if model_files[model_key].get("model.safetensors") != WEIGHT_HASHES[model_key]:
            raise ValueError(f"{model_key} weights do not match the benchmark SHA-256")
        reranker = CrossEncoderReranker(path)
        # Match the measured maximum batch without using measured query text.
        warmup_candidates = list(chunks_by_passage.values())[:CANDIDATE_K]
        for _ in range(WARMUPS):
            reranker.rerank(warmup_query, warmup_candidates)
        for query, candidates, result in zip(queries, candidates_per_query, per_query):
            started = perf_counter()
            reranked = reranker.rerank(query.text, candidates)
            rerank_ms = (perf_counter() - started) * 1000
            if len(reranked) != len(candidates) or set(reranked) != set(candidates):
                raise ValueError(f"{model_key} changed the candidates")
            baseline = result["baseline"]
            reranked_quality = quality(query, reranked)
            result[model_key] = {
                "recall_at_5": reranked_quality["recall_at_5"],
                "ndcg_at_5": reranked_quality["ndcg_at_5"],
                "delta_recall_at_5": reranked_quality["recall_at_5"] - baseline["recall_at_5"],
                "delta_ndcg_at_5": reranked_quality["ndcg_at_5"] - baseline["ndcg_at_5"],
                "top_5_passage_ids": [chunk.locator for chunk in reranked[:K]],
                "rerank_ms": rerank_ms,
                "latency_ms": baseline["latency_ms"] + rerank_ms,
            }
        del reranker

    aggregate = {}
    for mode in ("baseline", *model_paths):
        runs = [row[mode] for row in per_query]
        aggregate[mode] = {
            "recall_at_5": mean(run["recall_at_5"] for run in runs),
            "ndcg_at_5": mean(run["ndcg_at_5"] for run in runs),
            "latency": latency([run["latency_ms"] for run in runs]),
        }
        if mode != "baseline":
            aggregate[mode]["rerank_latency"] = latency([run["rerank_ms"] for run in runs])
            aggregate[mode]["delta_recall_at_5"] = mean(run["delta_recall_at_5"] for run in runs)
            aggregate[mode]["delta_ndcg_at_5"] = mean(run["delta_ndcg_at_5"] for run in runs)
            aggregate[mode]["ndcg_delta_counts"] = {
                "improved": sum(run["delta_ndcg_at_5"] > 0 for run in runs),
                "unchanged": sum(run["delta_ndcg_at_5"] == 0 for run in runs),
                "worsened": sum(run["delta_ndcg_at_5"] < 0 for run in runs),
            }

    return {
        "environment": {
            "platform": platform.platform(),
            "processor": check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if platform.system() == "Darwin" else platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "torch_threads": THREADS,
            "torch_interop_threads": 1,
            "warmup_calls_per_mode": WARMUPS,
        },
        "data_sha256": DATA_HASHES,
        "model_revisions": MODEL_REVISIONS,
        "model_file_sha256": model_files,
        "passages": len(passages),
        "queries": len(queries),
        "candidate_k": CANDIDATE_K,
        "k": K,
        "candidate_recall_at_20": mean(row["baseline"]["candidate_recall"] for row in per_query),
        "aggregate": aggregate,
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../models_comparison/data"))
    parser.add_argument("--mmarco", type=Path, default=Path(".venv/models/mmarco"))
    parser.add_argument("--rubert", type=Path, default=Path(".venv/models/rubert"))
    args = parser.parse_args()
    result = benchmark(args.data_dir, {"mmarco": args.mmarco, "rubert": args.rubert})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
