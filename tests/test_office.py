import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from openpyxl import Workbook
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula

from ragkit.office import chunk_docx, chunk_xlsx


def test_xlsx_preserves_worksheet_row_and_header_context(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "О'Бюджет!"
    sheet.append(["План на год"])
    sheet.append(["Регион", "Сумма"])
    sheet.append([])
    sheet.append(["Москва", 0, False, "  "])
    sheet.append([None, "=SUM(B4:B4)"])
    second = workbook.create_sheet("Итоги")
    second.append([])
    second.append(["Категория"])
    second.append(["Обучение"])
    workbook.create_sheet("Пустой лист")
    path = tmp_path / "budget.xlsx"
    workbook.save(path)

    chunks = list(chunk_xlsx(path, source="budget", header_row=2))

    assert [chunk.text for chunk in chunks] == [
        "О'Бюджет! · Row 1\nПлан на год",
        "О'Бюджет! · Row 2\nРегион | Сумма",
        "О'Бюджет! · Row 4\nРегион: Москва | Сумма: 0 | C: False",
        "О'Бюджет! · Row 5\nСумма: =SUM(B4:B4)",
        "Итоги · Row 2\nКатегория",
        "Итоги · Row 3\nКатегория: Обучение",
    ]
    assert [chunk.locator for chunk in chunks] == [
        "sheet:'О''Бюджет!'!row:1",
        "sheet:'О''Бюджет!'!row:2",
        "sheet:'О''Бюджет!'!row:4",
        "sheet:'О''Бюджет!'!row:5",
        "sheet:'Итоги'!row:2",
        "sheet:'Итоги'!row:3",
    ]
    assert all(chunk.source == "budget" for chunk in chunks)


def test_legacy_docx_preserves_body_order_section_paths_and_table_rows(tmp_path):
    document = Document()
    document.add_paragraph("Введение")
    document.add_heading("Условия", level=1)
    document.add_heading("Сроки", level=3)
    document.add_paragraph("Перед таблицей")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).merge(table.cell(1, 0)).text = "Этап"
    table.cell(0, 1).text = "Понедельник"
    table.cell(1, 1).text = "Пятница"
    document.add_paragraph("После таблицы")
    document.add_heading("Оплата", level=2)
    document.add_paragraph()
    document.add_paragraph("В рублях")
    path = tmp_path / "terms.docx"
    document.save(path)

    chunks = list(chunk_docx(path, source="terms", split_prose=None))

    assert [chunk.text for chunk in chunks] == [
        "Введение",
        "Условия",
        "Условия\nСроки",
        "Условия > Сроки\nПеред таблицей",
        "Условия > Сроки\nЭтап | Понедельник",
        "Условия > Сроки\nЭтап | Пятница",
        "Условия > Сроки\nПосле таблицы",
        "Условия\nОплата",
        "Условия > Оплата\nВ рублях",
    ]
    assert [chunk.locator for chunk in chunks] == [
        "body:1/paragraph",
        "body:2/paragraph",
        "body:3/paragraph",
        "body:4/paragraph",
        "body:5/table/row:1",
        "body:5/table/row:2",
        "body:6/paragraph",
        "body:7/paragraph",
        "body:9/paragraph",
    ]
    assert all(chunk.source == "terms" for chunk in chunks)


@pytest.mark.parametrize("max_chars", [1, 40])
@pytest.mark.parametrize("chunker", [chunk_xlsx, chunk_docx])
def test_long_text_remains_complete_bounded_and_stable(tmp_path, chunker, max_chars):
    long_text = "Ж" * 123 + " Ъ" * 60
    if chunker is chunk_xlsx:
        document = Workbook()
        document.active.append(["Заголовок"])
        document.active.append([long_text])
        path = tmp_path / "long.xlsx"
    else:
        document = Document()
        document.add_heading("Раздел", level=1)
        document.add_paragraph(long_text)
        path = tmp_path / "long.docx"
    document.save(path)

    chunks = list(chunker(path, source="long", max_chars=max_chars))
    repeated = list(chunker(path, source="long", max_chars=max_chars))

    assert chunks == repeated
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(1 <= len(chunk.text) <= max_chars for chunk in chunks)
    assert sum(chunk.text.count("Ж") for chunk in chunks) == 123
    assert sum(chunk.text.count("Ъ") for chunk in chunks) == 60


def test_empty_documents_and_invalid_limits(tmp_path):
    xlsx = tmp_path / "empty.xlsx"
    Workbook().save(xlsx)
    docx = tmp_path / "empty.docx"
    Document().save(docx)

    for chunker, path in [(chunk_xlsx, xlsx), (chunk_docx, docx)]:
        assert list(chunker(path, source="empty")) == []
        with pytest.raises(ValueError, match="max_chars"):
            list(chunker(path, source="empty", max_chars=0))
    with pytest.raises(ValueError, match="header_row"):
        list(chunk_xlsx(xlsx, source="empty", header_row=0))


def test_xlsx_wide_row_splits_between_fields_and_repeats_long_cell_label(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Policy"
    sheet.append(["Region", "Plan", "Rule", "Status"])
    sheet.append(["West", "Annual", "Ж" * 75, "Active"])
    path = tmp_path / "policy.xlsx"
    workbook.save(path)

    chunks = list(chunk_xlsx(path, source="policy", max_chars=45))
    fields = [chunk.text.split("\n", 1)[1] for chunk in chunks[1:]]

    assert fields[0] == "Region: West | Plan: Annual"
    assert fields[-1] == "Status: Active"
    assert all(field.startswith("Rule: ") for field in fields[1:-1])
    assert "".join(field.removeprefix("Rule: ") for field in fields[1:-1]) == "Ж" * 75
    assert all(len(chunk.text) <= 45 for chunk in chunks)


def test_docx_repeating_headers_and_merged_cells_keep_row_context(tmp_path):
    document = Document()
    document.add_heading("Условия", level=1)
    table = document.add_table(rows=4, cols=3)
    for row in table.rows[:2]:
        flag = OxmlElement("w:tblHeader")
        row._tr.get_or_add_trPr().append(flag)
    table.cell(0, 0).text = "Группа"
    table.cell(0, 1).merge(table.cell(0, 2)).text = "Обучение"
    table.cell(1, 1).text = "Срок"
    table.cell(1, 2).text = "Стоимость"
    table.cell(2, 0).merge(table.cell(3, 0)).text = "Новые сотрудники"
    table.cell(2, 1).text = "1 месяц"
    table.cell(2, 2).text = "3000 ₽"
    table.cell(3, 1).merge(table.cell(3, 2)).text = "По согласованию"
    path = tmp_path / "policy.docx"
    document.save(path)

    chunks = list(chunk_docx(path, source="policy"))

    assert [chunk.text for chunk in chunks[1:]] == [
        "Условия\nГруппа | Обучение",
        "Условия\nСрок | Стоимость",
        "Условия\nГруппа: Новые сотрудники | Обучение > Срок: 1 месяц | "
        "Обучение > Стоимость: 3000 ₽",
        "Условия\nГруппа: Новые сотрудники | Обучение > Срок > Стоимость: По согласованию",
    ]
    assert [chunk.locator for chunk in chunks[1:]] == [
        f"body:2/table/row:{row}" for row in range(1, 5)
    ]


def test_docx_explicitly_disabled_header_does_not_label_data(tmp_path):
    document = Document()
    table = document.add_table(rows=2, cols=1)
    flag = OxmlElement("w:tblHeader")
    flag.set(qn("w:val"), "false")
    table.rows[0]._tr.get_or_add_trPr().append(flag)
    table.cell(0, 0).text = "Условия"
    table.cell(1, 0).text = "Оплата"
    path = tmp_path / "policy.docx"
    document.save(path)

    chunks = list(chunk_docx(path, source="policy"))

    assert [chunk.text for chunk in chunks] == ["Условия", "Оплата"]


def test_xlsx_cached_formulas_include_zero_and_keep_uncached_expression(tmp_path):
    from io import BytesIO
    from zipfile import ZipFile

    workbook = Workbook()
    workbook.active.append(["Cached zero", "Uncached", "Cached result"])
    workbook.active.append(["=3-3", "=1+2", "=6*7"])
    original = tmp_path / "original.xlsx"
    workbook.save(original)
    stream = BytesIO()
    with ZipFile(original) as source, ZipFile(stream, "w") as rewritten:
        for name in source.namelist():
            content = source.read(name)
            if name == "xl/worksheets/sheet1.xml":
                # openpyxl writes empty caches. Supply two saved results as Excel would.
                content = content.replace(b"<f>3-3</f><v></v>", b"<f>3-3</f><v>0</v>")
                content = content.replace(b"<f>6*7</f><v></v>", b"<f>6*7</f><v>42</v>")
            rewritten.writestr(name, content)

    expressions = list(chunk_xlsx(stream, source="formulas"))
    cached = list(chunk_xlsx(stream, source="formulas", formula_values="cached"))

    assert expressions[1].text.endswith("Cached zero: =3-3 | Uncached: =1+2 | Cached result: =6*7")
    assert cached[1].text.endswith("Cached zero: 0 | Uncached: =1+2 | Cached result: 42")
    assert expressions[1].locator == cached[1].locator
    with pytest.raises(ValueError, match="formula_values"):
        list(chunk_xlsx(stream, source="formulas", formula_values="invalid"))


def test_docx_table_header_override_handles_unmarked_and_marked_tables(tmp_path):
    document = Document()
    for marked in (False, True):
        table = document.add_table(rows=2, cols=1)
        if marked:
            flag = OxmlElement("w:tblHeader")
            table.rows[0]._tr.get_or_add_trPr().append(flag)
        table.cell(0, 0).text = "Условия"
        table.cell(1, 0).text = "Оплата"
    path = tmp_path / "policy.docx"
    document.save(path)

    default = list(chunk_docx(path, source="policy"))
    forced = list(chunk_docx(path, source="policy", table_header_rows=1))
    disabled = list(chunk_docx(path, source="policy", table_header_rows=0))

    assert [chunk.text for chunk in default[1::2]] == ["Оплата", "Условия: Оплата"]
    assert [chunk.text for chunk in forced[1::2]] == ["Условия: Оплата"] * 2
    assert [chunk.text for chunk in disabled[1::2]] == ["Оплата"] * 2
    with pytest.raises(ValueError, match="table_header_rows"):
        list(chunk_docx(path, source="policy", table_header_rows=-1))


def test_xlsx_special_formulas_keep_searchable_stable_text(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Array", "Table"])
    sheet["A2"] = ArrayFormula("A2:A3", "=ROW(A2:A3)")
    sheet["B2"] = DataTableFormula("B2:B3")
    path = tmp_path / "special.xlsx"
    workbook.save(path)

    default = list(chunk_xlsx(path, source="special"))
    cached = list(chunk_xlsx(path, source="special", formula_values="cached"))

    assert default == cached
    assert default[1].text.endswith("Array: =ROW(A2:A3) | Table: Data table formula (B2:B3)")


def test_docx_semantic_groups_adjacent_rules_and_flushes_at_structure(tmp_path):
    from ragkit.strategies import SemanticPolicy

    document = Document()
    document.add_heading("Условия", level=1)
    first = "  Ставка работника рассчитана по окладу.  "
    second = "\tДля стажёра ставка рассчитывается отдельно.  "
    document.add_paragraph(first)
    document.add_paragraph()
    document.add_paragraph(second)
    document.add_paragraph("Отпуск согласуют заранее.")
    table = document.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Документы сотрудника"
    document.add_paragraph("Отпуск вносят в календарь.")
    document.add_heading("Порядок", level=1)
    document.add_paragraph("Отпуск подтверждает руководитель.")
    document.add_heading("Приложение", level=1)
    path = tmp_path / "policy.docx"
    document.save(path)

    seen = []

    def embed(units):
        seen.extend(units)
        return [(1, 0) if "ставка" in unit.lower() else (0, 1) for unit in units]

    semantic = SemanticPolicy(embed=embed, min_chars=0)
    chunks = list(chunk_docx(path, source="policy", semantic=semantic))
    assert [(chunk.text, chunk.locator) for chunk in chunks] == [
        ("Условия", "body:1/paragraph"),
        (
            "Условия\n" + "\n\n".join([first, "", second]).strip(),
            f"body:2/paragraph@2-body:4/paragraph@{len(second.rstrip())}",
        ),
        ("Условия\nОтпуск согласуют заранее.", "body:5/paragraph@0-body:5/paragraph@25"),
        ("Условия\nДокументы сотрудника", "body:6/table/row:1"),
        ("Условия\nОтпуск вносят в календарь.", "body:7/paragraph@0-body:7/paragraph@26"),
        ("Порядок", "body:8/paragraph"),
        ("Порядок\nОтпуск подтверждает руководитель.", "body:9/paragraph@0-body:9/paragraph@33"),
        ("Приложение", "body:10/paragraph"),
    ]
    assert "Документы сотрудника" not in seen
    assert "Порядок" not in seen
    assert all(chunk.source == "policy" for chunk in chunks)


def test_docx_semantic_tiny_budget_maps_each_fragment_back_to_untrimmed_text(tmp_path):
    import re

    from ragkit.strategies import SemanticPolicy

    document = Document()
    document.add_heading("Длинный заголовок", level=1)
    original = " \t А🦊Б ВГД\nЕЁЖ  "
    document.add_paragraph(original)
    path = tmp_path / "tiny.docx"
    document.save(path)

    semantic = SemanticPolicy(embed=lambda units: [(1,)] * len(units))
    chunks = list(chunk_docx(path, source="tiny", semantic=semantic, max_chars=1))
    paragraphs = [chunk for chunk in chunks if "/paragraph@" in chunk.locator]

    assert paragraphs
    assert all(1 <= len(chunk.text) <= 1 for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    previous = 0
    for chunk in paragraphs:
        match = re.fullmatch(r"body:2/paragraph@(\d+)-body:2/paragraph@(\d+)", chunk.locator)
        assert match is not None
        start, end = map(int, match.groups())
        assert previous <= start < end
        assert original[previous:start].strip() == ""
        assert original[start:end] == chunk.text
        previous = end
    assert original[previous:].strip() == ""


def test_xlsx_data_rows_repeat_selected_sheet_preamble(tmp_path):
    workbook = Workbook()
    for title, unit in [("Лимиты", "рубли"), ("Длительность", "дни")]:
        sheet = workbook.active if title == "Лимиты" else workbook.create_sheet()
        sheet.title = title
        for row in [[unit], [], ["2024"], ["Регион", "Лимит"], ["Север", 20]]:
            sheet.append(row)
    path = tmp_path / "report.xlsx"
    workbook.save(path)

    chunks = list(chunk_xlsx(path, source="report", header_row=4, context_rows=(1, 3)))
    data = [chunk for chunk in chunks if chunk.locator.endswith("!row:5")]
    assert [chunk.text for chunk in data] == [
        "Лимиты · Row 5\nрубли\n2024\nРегион: Север | Лимит: 20",
        "Длительность · Row 5\nдни\n2024\nРегион: Север | Лимит: 20",
    ]
    with pytest.raises(ValueError, match="context_rows"):
        list(chunk_xlsx(path, source="report", header_row=4, context_rows=(4,)))

    fragments = list(
        chunk_xlsx(path, source="report", header_row=4, context_rows=(1, 3), max_chars=43)
    )
    data = [chunk for chunk in fragments if "!row:5" in chunk.locator]
    assert len(data) > 2
    assert all(len(chunk.text) <= 43 and "\n2024\n" in chunk.text for chunk in data)
    with pytest.raises(ValueError, match="max_chars is too small for context_rows"):
        list(chunk_xlsx(path, source="report", header_row=4, context_rows=(1, 3), max_chars=10))


def test_default_docx_loads_rule_and_exception_as_one_langchain_document(tmp_path):
    from ragkit.pipeline import load_documents

    doc = Document()
    doc.add_heading("Лимиты", level=1)
    doc.add_paragraph("  Заявку подают в пятницу.")
    doc.add_paragraph("Для филиала срок — среда. ")
    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Сумма"
    doc.add_heading("Оплата", level=1)
    doc.add_paragraph("Счёт подтверждает бухгалтер.")
    path = tmp_path / "limits.docx"
    doc.save(path)

    chunks = list(load_documents(path, source="limits"))
    assert [chunk.page_content for chunk in chunks] == [
        "Лимиты",
        "Лимиты\nЗаявку подают в пятницу.\n\nДля филиала срок — среда.",
        "Лимиты\nСумма",
        "Оплата",
        "Оплата\nСчёт подтверждает бухгалтер.",
    ]
    assert chunks[1].metadata["locator"] == (
        f"body:2/paragraph@2-body:3/paragraph@{len('Для филиала срок — среда.')}"
    )
    assert chunks[2].metadata["locator"] == "body:4/table/row:1"
