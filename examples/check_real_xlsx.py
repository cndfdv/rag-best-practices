"""Reproduce the row citation and single-chunk evidence check on Bank of Russia reports."""

import argparse
import json
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook
from openpyxl.utils import coordinate_to_tuple, get_column_letter, quote_sheetname

from ragkit.core import Chunk
from ragkit.office import chunk_xlsx
from ragkit.search import BM25

FIXTURE = Path(__file__).with_name("data") / "real-xlsx.json"
DEFAULT_CACHE = FIXTURE.parents[2] / ".venv" / "real-xlsx"


def source_file(book: dict, directory: Path) -> Path:
    path = directory / book["file"]
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(book["url"], timeout=30) as response:
            data = response.read()
    if sha256(data).hexdigest() != book["sha256"]:
        raise ValueError(f"{path.name}: file differs from the annotated edition")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


@dataclass(frozen=True)
class Evidence:
    file: str
    locator: str
    region_field: str
    field: str
    period: str
    unit: str
    subject: str

    def at_row(self, chunk: Chunk) -> bool:
        return chunk.source == self.file and chunk.locator.split("/part:")[0] == self.locator

    def paired(self, chunk: Chunk) -> bool:
        # Compare whole fields: 5 must not match 56, or a zero in a different column.
        fields = chunk.text.splitlines()[-1].split(" | ")
        return self.at_row(chunk) and self.region_field in fields and self.field in fields

    def complete(self, chunk: Chunk) -> bool:
        # For counts the indicator itself names both the unit and the entity counted.
        has_unit = self.unit in chunk.text or self.field.startswith("Количество ")
        return (
            self.paired(chunk)
            and self.period in chunk.text
            and has_unit
            and self.subject in chunk.text
        )


def read_reference(sheet, book: dict, case: dict) -> Evidence:
    row, col = coordinate_to_tuple(case["cell"])
    period_cell, period = book["period"]
    unit_cell, unit = book["unit"]
    region = sheet[f"A{row}"].value.strip()
    value = sheet[case["cell"]].value
    if (
        region != case["region"]
        or value != case["value"]
        or sheet[period_cell].value != period
        or unit not in sheet[unit_cell].value
    ):
        raise ValueError(f"Original cells differ from the annotation for {case['id']}")
    header_row = book["header_row"]
    header = sheet[f"{get_column_letter(col)}{header_row}"].value
    region_header = sheet[f"A{header_row}"].value or "A"
    subject = "Объем ипотечных жилищных кредитов" if case["book"] == "mortgage" else ""
    return Evidence(
        book["file"],
        f"sheet:{quote_sheetname(sheet.title)}!row:{row}",
        f"{region_header}: {region}",
        f"{header}: {value}",
        period,
        unit,
        subject,
    )


def rank(chunks, matches):
    return next((i for i, chunk in enumerate(chunks, 1) if matches(chunk)), None)


def evaluate(cases, references, chunks):
    search = BM25(chunks)
    results = []
    for case in cases:
        gold = references[case["id"]]
        top = search.search(case["question"], limit=3)
        results.append(
            {
                "id": case["id"],
                "row_rank": rank(top, gold.at_row),
                "pair_exists": any(map(gold.paired, chunks)),
                "pair_rank": rank(top, gold.paired),
                "full_exists": any(map(gold.complete, chunks)),
                "full_rank": rank(top, gold.complete),
            }
        )
    counts = {
        f"{what}@{k}": sum(r[key] is not None and r[key] <= k for r in results)
        for what, key in [("row", "row_rank"), ("pair", "pair_rank"), ("full", "full_rank")]
        for k in (1, 3)
    }
    return {
        "chunks": len(chunks),
        "questions": len(results),
        "pairs_in_index": sum(r["pair_exists"] for r in results),
        "full_in_index": sum(r["full_exists"] for r in results),
        **counts,
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    books, cases = fixture["books"], fixture["cases"]
    paths = {name: source_file(book, args.cache) for name, book in books.items()}
    references = {}
    for name, book in books.items():
        with closing(load_workbook(paths[name], read_only=True, data_only=True)) as workbook:
            for case in cases:
                if case["book"] == name:
                    references[case["id"]] = read_reference(workbook[case["sheet"]], book, case)

    report = {}
    for mode in ("default", "header", "header_context"):
        chunks = []
        for name, book in books.items():
            options = {}
            if mode != "default":
                options["header_row"] = book["header_row"]
            if mode == "header_context":
                options["context_rows"] = (1, coordinate_to_tuple(book["period"][0])[0])
            chunks.extend(chunk_xlsx(paths[name], source=book["file"], max_chars=1200, **options))
        report[mode] = evaluate(cases, references, chunks)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
