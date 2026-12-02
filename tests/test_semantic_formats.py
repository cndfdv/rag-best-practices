import re

from openpyxl import Workbook

from ragkit import SemanticPolicy, chunk_file


def test_markdown_preserves_section_and_literal_fences_and_crlf(tmp_path):
    raw = "# А\r\nПроза.\r\n```py\r\n# код\r\n```\r\n## Б\r\nЕщё текст.\r\n"
    path = tmp_path / "note.md"
    path.write_bytes(raw.encode("utf-8-sig"))
    encoded = []

    def embed(texts):
        encoded.extend(texts)
        return [[1.0]] * len(texts)

    chunks = list(chunk_file(path, source="note", semantic=SemanticPolicy(embed)))
    assert encoded == ["Проза.", "Ещё текст."]
    assert chunks[-1].text == "А > Б\nЕщё текст."
    for chunk in chunks:
        start, end = map(int, re.fullmatch(r"chars:(\d+)-(\d+)", chunk.locator).groups())
        assert chunk.text.endswith(raw[start:end])
    assert len({c.id for c in chunks}) == len(chunks)


def test_xlsx_keeps_row_context_with_semantic_policy(tmp_path):
    path = tmp_path / "budget.xlsx"
    workbook = Workbook()
    workbook.active.append(["Код", "Лимит"])
    workbook.active.append(["Г-1", 4800])
    workbook.save(path)

    def unexpected(_):
        raise AssertionError("табличная строка не требует семантического энкодера")

    policy = SemanticPolicy(unexpected)
    chunks = list(chunk_file(path, source="v1", semantic=policy))
    assert chunks == list(chunk_file(path, source="v1"))
    assert "Код: Г-1 | Лимит: 4800" in chunks[-1].text
