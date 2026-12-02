from pathlib import Path
import subprocess
import sys

from openpyxl import Workbook
import pytest

from ragkit import Chunk, chunk_file, chunk_text
from ragkit.context import build_context
from ragkit.search import BM25


def test_markdown_sections_and_long_lines_have_bounded_stable_locations():
    text = "# Регламент\n## Сроки\nПервая строка\n\nВторая строка\n\n" + "Ж" * 100
    chunks = list(chunk_text(text, source="p.md", markdown=True, max_chars=50))
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(0 < len(c.text) <= 50 for c in chunks)
    assert chunks[2].text == "Регламент > Сроки\nПервая строка\n\nВторая строка"
    assert chunks[2].locator == "lines:3-5"
    assert sum(c.text.count("Ж") for c in chunks) == 100
    assert chunks == list(chunk_text(text, source="p.md", markdown=True, max_chars=50))


def test_fenced_heading_is_part_of_code_and_txt_preserves_literal_hash():
    body = "# A\n```py\n# example\n```\n## B\npolicy"
    chunks = list(chunk_text(body, source="p", markdown=True))
    assert [c.text for c in chunks] == ["# A", "A\n```py\n# example\n```", "## B", "A > B\npolicy"]
    assert list(chunk_text(body, source="text"))[0].text == body


def test_context_keeps_complete_evidence_and_resolvable_labels():
    a, b = Chunk("X" * 100, "long", "1"), Chunk("short", "small", "2")
    result = build_context([a, b, b], max_chars=32)
    assert result.sources == {"S1": b}
    assert result.text == "[S1] small · 2\nshort"
    assert not build_context([b], max_chars=1).sources


def test_real_sheet_to_ranked_citation_through_command(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Оборудование"
    sheet.append(["Код", "Цена"])
    sheet.append(["УЧ-417", 4800])
    sheet.append(["УЧ-418", 800])
    nested = tmp_path / "сметы"
    nested.mkdir()
    workbook.save(nested / "план.xlsx")
    cmd = [sys.executable, "-m", "examples.search", str(tmp_path), "УЧ-417", "--k", "1"]
    run = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "сметы/план.xlsx · sheet:'Оборудование'!row:2" in run.stdout
    assert "Цена: 4800" in run.stdout
    assert "УЧ-418" not in run.stdout


def test_file_api_uses_explicit_source_and_checks_unsupported_format():
    path = Path(__file__).parents[1] / "examples/documents/командировки.md"
    chunks = list(chunk_file(path, source="политики/поездки.md"))
    found = BM25(chunks).search("лимит проживания", 1)[0]
    assert found.source == "политики/поездки.md"
    assert "4800" in found.text
    with pytest.raises(ValueError, match="Unsupported"):
        chunk_file("table.xls", source="xls")


def test_langchain_index_round_trips_public_documents_and_ids():
    pytest.importorskip("langchain_core")
    pytest.importorskip("numpy")
    from langchain_core.embeddings import Embeddings
    from ragkit.langchain import build_vector_store, from_document

    class TestEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(t) for t in texts]

        def embed_query(self, text):
            return [1.0, 0.0] if "срок" in text else [0.0, 1.0]

    chunks = [Chunk("срок 5 дней", "a", "1"), Chunk("бюджет", "b", "2")]
    store = build_vector_store(chunks, TestEmbeddings())
    doc = store.similarity_search("какой срок", k=1)[0]
    assert doc.id == chunks[0].id
    assert from_document(doc) == chunks[0]


def test_grounded_answer_returns_only_resolvable_citations():
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from ragkit.answer import answer_question

    chunk = Chunk("Лимит 4800 рублей.", "policy.docx", "body:2")
    model = FakeListChatModel(responses=["Лимит 4800 рублей [S1].", "4900 [S9]"])
    assert answer_question("Сколько?", [], model).citations == {}
    answer = answer_question("Сколько?", [chunk], model)
    assert answer.citations == {"S1": chunk}
    assert answer.text == "Лимит 4800 рублей [S1]."
    assert answer_question("Сколько?", [chunk], model).citations == {}


def test_compare_rejects_stale_ground_truth(tmp_path):
    import json
    from dataclasses import asdict

    corpus = tmp_path / "corpus.jsonl"
    queries = tmp_path / "queries.jsonl"
    corpus.write_text(json.dumps(asdict(Chunk("лимит", "file", "1"))), encoding="utf-8")
    queries.write_text(json.dumps({
        "text": "лимит", "relevance": [{"source": "file", "locator": "2", "grade": 1}],
    }), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "examples.compare", str(corpus), str(queries)],
        capture_output=True, text=True,
    )
    assert run.returncode == 2
    assert "unknown location in judgments" in run.stderr
