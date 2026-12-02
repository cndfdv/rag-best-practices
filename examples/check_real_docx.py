"""Paired DOCX retrieval check with source annotations kept outside the repository."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from docx import Document
from docx.text.paragraph import Paragraph

from ragkit import chunk_file
from ragkit.langchain import E5Embeddings, build_vector_store, from_document
from ragkit.pipeline import load_documents
from ragkit.search import BM25

BUDGET = 1200
RANGE = re.compile(r"body:(\d+)/paragraph@(\d+)-body:(\d+)/paragraph@(\d+)")
PARAGRAPH = re.compile(r"body:(\d+)/paragraph")


def positions(paragraphs, spans):
    """Sets of original, non-whitespace character positions, scoped to one file."""
    result = set()
    for block, start, end in spans:
        if not (1 <= block <= len(paragraphs) and 0 <= start <= end <= len(paragraphs[block - 1])):
            raise ValueError(f"Invalid source range in block {block}: [{start},{end})")
        result.update(
            (block, offset) for offset in range(start, end)
            if not paragraphs[block - 1][offset].isspace()
        )
    return result


def decode(chunk, paragraphs):
    """Reconstruct the text directly from the original paragraph(s)."""
    if match := RANGE.fullmatch(chunk.locator):
        first, start, last, end = map(int, match.groups())
        if not (1 <= first <= last <= len(paragraphs)):
            raise ValueError(f"Invalid block numbers in {chunk.locator}")
        spans = [
            (block, start if block == first else 0,
             end if block == last else len(paragraphs[block - 1]))
            for block in range(first, last + 1)
        ]
    elif match := PARAGRAPH.fullmatch(chunk.locator):
        block = int(match[1])
        if not 1 <= block <= len(paragraphs):
            raise ValueError(f"Invalid block number in {chunk.locator}")
        raw = paragraphs[block - 1]
        spans = [(block, len(raw) - len(raw.lstrip()), len(raw.rstrip()))]
    else:
        raise ValueError(f"This study expects paragraph ranges or whole paragraphs: {chunk.locator}")
    covered = positions(paragraphs, spans)
    passage = "\n\n".join(paragraphs[p - 1][a:b] for p, a, b in spans)
    if not covered or not (chunk.text == passage or chunk.text.endswith("\n" + passage)):
        raise ValueError(f"Original passage differs from indexed text: {chunk.source}/{chunk.locator}")
    return covered


def read_corpus(documents, base):
    corpus = {}
    for source, info in documents.items():
        path = base / info["path"]
        if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Document fingerprint changed: {source}")
        blocks = list(Document(path).iter_inner_content())
        if not all(isinstance(block, Paragraph) for block in blocks):
            raise ValueError("This paragraph-only study requires a corpus without tables.")
        corpus[source] = (path, [block.text for block in blocks])
    return corpus


def evaluate(corpus, cases, legacy, embeddings):
    options = {"split_prose": None} if legacy else {}
    chunks = []
    coverage = {}
    counts = {}
    for source, (path, paragraphs) in corpus.items():
        direct = list(chunk_file(path, source=source, max_chars=BUDGET, **options))
        adapted = load_documents(path, source=source, max_chars=BUDGET, **options)
        document_coverage = set()
        for chunk, doc in zip(direct, adapted, strict=True):
            if (
                doc.id != chunk.id or chunk.source != source or len(chunk.text) > BUDGET
                or chunk != from_document(doc)
            ):
                raise ValueError(f"Chunk size, identity or LangChain metadata differs: {chunk.locator}")
            covered = decode(chunk, paragraphs)
            coverage[chunk.id] = covered
            document_coverage.update(covered)
        entire_document = positions(paragraphs, [(i, 0, len(p)) for i, p in enumerate(paragraphs, 1)])
        if document_coverage != entire_document:
            raise ValueError(f"Some original content has no citable chunk: {source}")
        chunks.extend(direct)
        counts[source] = len(direct)

    index = BM25(chunks)
    dense = build_vector_store(chunks, embeddings) if embeddings is not None else None
    results = {}
    totals = Counter()
    for case in cases:
        source = case["source"]
        _, paragraphs = corpus[source]
        atoms = [positions(paragraphs, [span]) for span in case["spans"]]
        if not atoms or not all(atoms) or case["id"] in results:
            raise ValueError("Missing evidence or duplicate case ID")
        gold = set.union(*atoms)
        rankings = {"bm25": index.search(case["query"], limit=3)}
        if dense is not None:
            rankings["e5"] = [from_document(d) for d in dense.similarity_search(case["query"], k=3)]
        row = {"one_chunk": any(
            chunk.source == source and gold <= coverage[chunk.id] for chunk in chunks
        )}
        for method, hits in rankings.items():
            for k in (1, 3):
                found = set().union(*(coverage[hit.id] for hit in hits[:k] if hit.source == source))
                row[f"{method}_top{k}"] = gold <= found
        results[case["id"]] = row
        totals.update(row)
    return {"chunks": counts, "complete_sets": dict(totals), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Local JSON with documents and annotated cases")
    parser.add_argument("--e5", type=Path, help="Local E5 snapshot for exact cosine retrieval")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    corpus = read_corpus(manifest["documents"], args.manifest.parent)
    cases = manifest["cases"]
    if not cases:
        parser.error("The manifest must contain annotated cases")
    embeddings = E5Embeddings(args.e5) if args.e5 else None
    digest = sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    print(json.dumps({
        "annotations_sha256": digest,
        "documents_sha256": {s: info["sha256"] for s, info in manifest["documents"].items()},
        "max_chars": BUDGET,
        "default": evaluate(corpus, cases, legacy=False, embeddings=embeddings),
        "legacy": evaluate(corpus, cases, legacy=True, embeddings=embeddings),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
