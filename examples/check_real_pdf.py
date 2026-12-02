"""Measure single-chunk evidence and PDF page hits on two public papers."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

from pypdf import PdfReader
from pypdf import __version__ as pypdf_version

from ragkit.pdf import chunk_pdf
from ragkit.search import BM25
from ragkit.sentences import pack_sentences

GOLD = Path(__file__).with_name("data") / "real-pdf.json"


def download(source, spec, cache):
    path = cache / f"{source}.pdf"
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(spec["url"], timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError(f"{source}: PDF SHA-256 differs from the annotated version")
    if not path.exists():
        path.write_bytes(content)
    return path


def compact(text):
    return " ".join(text.split())


def evidence(case, page):
    """Resolve the visually annotated passage between two anchors on the page."""
    if "layout_loss" in case:
        # Keep the manual layout judgement tied to the observed extraction.
        if not all(token in page for token in ("Sentence Semantic Token Code", "0.606 0.609")):
            raise ValueError("Figure 2 text layer changed; inspect the original figure again")
        return None
    text = compact(page)
    end = text.index(case["end"]) + len(case["end"])
    start = text.rindex(case["start"], 0, end)
    passage = text[start:end]
    if case.get("row", "") not in passage or case["number"] not in passage:
        raise ValueError(f"Annotation no longer matches {case['id']}")
    return passage


def verify_locator(chunk, pages):
    """Check that the recorded location reproduces the indexed text."""
    page_id, location = chunk.locator.split("/")
    page = int(page_id.removeprefix("page:"))
    if not 1 <= page <= len(pages):
        raise ValueError(f"Invalid page: {chunk.locator}")
    page_text = pages[page - 1]
    units, span = location.split(":")
    if units == "chars":
        start, end = map(int, span.split("-"))
        valid = page_text[start:end] == chunk.text
    elif units == "lines":
        start, end = map(int, span.split("-"))
        valid = compact(" ".join(page_text.splitlines()[start - 1 : end])) == compact(chunk.text)
    elif units == "line":
        line, offset = map(int, span.split("@"))
        valid = page_text.splitlines()[line - 1].strip()[offset:].startswith(chunk.text)
    else:
        raise ValueError(f"Unknown locator: {chunk.locator}")
    if not valid:
        raise ValueError(f"Text differs at {chunk.source}/{chunk.locator}")
    return page


def evaluate(mode, split_prose, paths, pages, cases, max_chars):
    chunks = [
        c
        for source, path in paths.items()
        for c in chunk_pdf(path, source=source, max_chars=max_chars, split_prose=split_prose)
    ]
    locations = {c.id: (c.source, verify_locator(c, pages[c.source])) for c in chunks}
    search = BM25(chunks)
    print(f"\n{mode} | chunks={len(chunks)} | verified_locators={len(locations)}")
    totals = [0] * 6
    for case in cases:
        target = (case["source"], case["page"])
        passage = evidence(case, pages[target[0]][target[1] - 1])
        correct_page = [c for c in chunks if locations[c.id] == target]
        complete = {c.id for c in correct_page if passage and passage in compact(c.text)}
        top = search.search(case["query"], limit=3)
        number = re.compile(r"(?<![.\d])" + re.escape(case["number"]) + r"(?!\d|\.\d)")
        metrics = []
        for k in (1, 3):
            on_page = [c for c in top[:k] if locations[c.id] == target]
            metrics.extend(
                (
                    bool(on_page),
                    any(number.search(c.text) for c in on_page),
                    any(c.id in complete for c in on_page),
                )
            )
        if not passage:
            cause = "extraction"
        elif not complete:
            cause = "split"
        elif not metrics[-1]:
            cause = "ranking>3"
        elif not metrics[2]:
            cause = "ranking>1"
        else:
            cause = "ok"
        totals = [a + b for a, b in zip(totals, metrics, strict=True)]
        ranks = " ".join(f"{c.source}/{c.locator}" for c in top)
        print(case["id"], *(int(value) for value in metrics), cause, ranks, sep=" | ")
    print("totals (page, number, evidence @1 then @3):", *totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".venv/real-pdf"))
    parser.add_argument("--max-chars", type=int, default=1200)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    data = json.loads(GOLD.read_text(encoding="utf-8"))
    paths = {name: download(name, spec, args.cache) for name, spec in data["sources"].items()}
    pages = {
        name: [page.extract_text() for page in PdfReader(path).pages]
        for name, path in paths.items()
    }
    print(f"pypdf={pypdf_version} | max_chars={args.max_chars} | BM25(k1=1.2, b=0.75)")
    for mode, split_prose in (("sentences", pack_sentences), ("lines (PDF default)", None)):
        evaluate(mode, split_prose, paths, pages, data["cases"], args.max_chars)


if __name__ == "__main__":
    main()
