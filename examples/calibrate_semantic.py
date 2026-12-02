"""Fit an adjacent-sentence cosine threshold and audit it on different documents."""

import argparse
import hashlib
import json
from math import fsum, hypot
from pathlib import Path

from ragkit.langchain import E5Embeddings

DATA = Path(__file__).with_name("data") / "topic_boundaries.json"


def boundaries(documents, partition, encoder):
    rows = []
    for doc in documents:
        if doc["partition"] != partition:
            continue
        sentences = doc["sentences"]
        if len(doc["labels"]) != len(sentences) - 1 or len(doc["reasons"]) != len(doc["labels"]):
            raise ValueError(f"Every boundary needs one label and reason: {doc['document']}")
        vectors = encoder.embed_documents(sentences)
        for i, (left, right) in enumerate(zip(vectors, vectors[1:])):
            cosine = fsum(a * b for a, b in zip(left, right)) / (hypot(*left) * hypot(*right))
            label = doc["labels"][i]
            if label not in {"same", "split"}:
                raise ValueError(f"Unknown boundary label: {label}")
            rows.append(
                {
                    "document": doc["document"],
                    "after_sentence": i + 1,
                    "expected": label,
                    "cosine": cosine,
                    "reason": doc["reasons"][i],
                }
            )
    if {r["expected"] for r in rows} != {"same", "split"}:
        raise ValueError(f"Both classes must occur in partition {partition}")
    return rows


def evaluate(rows, threshold):
    counts = {"same": 0, "split": 0}
    correct = {"same": 0, "split": 0}
    errors = []
    for row in rows:
        expected = row["expected"]
        predicted = "split" if row["cosine"] < threshold else "same"
        counts[expected] += 1
        if expected == predicted:
            correct[expected] += 1
        else:
            errors.append({**row, "predicted": predicted})
    balanced = (correct["same"] / counts["same"] + correct["split"] / counts["split"]) / 2
    return {"counts": counts, "correct": correct, "balanced_accuracy": balanced, "errors": errors}


def choose_threshold(rows):
    # Ascending grid and a strict improvement keep the smallest threshold at a tie.
    # With fixed class counts this integer score orders balanced accuracy exactly.
    best_score = -1
    for step in range(-1000, 1001):
        threshold = step / 1000
        result = evaluate(rows, threshold)
        correct, counts = result["correct"], result["counts"]
        score = correct["split"] * counts["same"] + correct["same"] * counts["split"]
        if score > best_score:
            best_score, best_threshold = score, threshold
    return best_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".venv/models/e5"))
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    documents = json.loads(raw)
    if len({d["document"] for d in documents}) != len(documents):
        raise ValueError("Use a unique document in a single partition")
    if {d["partition"] for d in documents} != {"tune", "check"}:
        raise ValueError("Use the partitions tune and check")
    encoder = E5Embeddings(args.model)
    tune = boundaries(documents, "tune", encoder)
    threshold = choose_threshold(tune)
    check = boundaries(documents, "check", encoder)
    result = {
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "threshold": threshold,
        "tune": evaluate(tune, threshold),
        "check": evaluate(check, threshold),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
