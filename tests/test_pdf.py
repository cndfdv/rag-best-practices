import pytest

from ragkit.pdf import chunk_pdf

pytest.importorskip("pypdf")
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _write_pdf(path, page_texts):
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=200, height=200)
        if text is None:
            continue
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Font"),
                                NameObject("/Subtype"): NameObject("/Type1"),
                                NameObject("/BaseFont"): NameObject("/Helvetica"),
                            }
                        )
                    }
                )
            }
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 12 150 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(content)
    writer.write(path)


def test_pdf_chunks_remain_bounded_and_cite_original_pages(tmp_path):
    path = tmp_path / "policy.pdf"
    _write_pdf(path, [None, "Invoice payment approval", None, "Travel reimbursement"])

    with pytest.warns(UserWarning, match=r"'policy'.*page:1, page:3"):
        chunks = list(chunk_pdf(path, source="policy", max_chars=12, split_prose=None))
    from ragkit import chunk_file

    with pytest.warns(UserWarning):
        repeated = list(chunk_file(path, source="policy", max_chars=12))

    assert chunks == repeated
    assert [(chunk.text, chunk.locator) for chunk in chunks] == [
        ("Invoice", "page:2/line:1@0"),
        ("payment", "page:2/line:1@8"),
        ("approval", "page:2/line:1@16"),
        ("Travel", "page:4/line:1@0"),
        ("reimbursemen", "page:4/line:1@7"),
        ("t", "page:4/line:1@19"),
    ]
    assert all(chunk.source == "policy" and 0 < len(chunk.text) <= 12 for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_pdf_without_a_text_layer_fails_with_ocr_guidance(tmp_path):
    path = tmp_path / "scan.pdf"
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    image = DecodedStreamObject()
    image.set_data(b"q 50 0 0 50 12 100 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x00 EI Q")
    page.replace_contents(image)
    writer.write(path)

    with pytest.raises(ValueError, match=r"'scan'.*no extractable PDF text.*OCR"):
        list(chunk_pdf(path, source="scan"))


def test_pdf_invalid_chunk_size_fails_before_reading(tmp_path):
    with pytest.raises(ValueError, match="max_chars"):
        list(chunk_pdf(tmp_path / "missing.pdf", source="policy", max_chars=0))


@pytest.mark.parametrize("use_semantic", [False, True])
def test_pdf_never_groups_different_pages(tmp_path, use_semantic):
    from ragkit import SemanticPolicy, chunk_file, pack_sentences

    path = tmp_path / "policy.pdf"
    _write_pdf(path, ["Travel reimbursement.", "Travel exception."])
    policy = SemanticPolicy(lambda texts: [[1.0]] * len(texts))
    chunks = list(chunk_file(path, source="terms", split_prose=pack_sentences,
                             semantic=policy if use_semantic else None))
    assert [(chunk.text, chunk.locator) for chunk in chunks] == [
        ("Travel reimbursement.", "page:1/chars:0-21"),
        ("Travel exception.", "page:2/chars:0-17"),
    ]
