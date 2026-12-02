import re

import pytest

from ragkit.semantic import chunk_semantic, semantic_spans


def _topics(units):
    return [(1, 0) if "зарплат" in unit.lower() else (0, 1) for unit in units]


def _check_exact_spans(text, chunks, max_chars):
    offset = 0
    for chunk in chunks:
        match = re.fullmatch(r"chars:(\d+)-(\d+)", chunk.locator)
        assert match is not None
        start, end = map(int, match.groups())
        assert offset <= start < end <= len(text)
        assert not text[offset:start].strip()
        assert chunk.text == text[start:end]
        assert chunk.text.strip() and len(chunk.text) <= max_chars
        offset = end
    assert not text[offset:].strip()
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_adjacent_topic_similarity_and_soft_minimum_control_cuts():
    text = "Зарплату выдают дважды. Зарплата приходит на карту.\n\nОтпуск согласуют заранее."

    chunks = list(chunk_semantic(text, source="policy", embed=_topics, min_chars=20))
    assert [chunk.text for chunk in chunks] == [
        "Зарплату выдают дважды. Зарплата приходит на карту.",
        "Отпуск согласуют заранее.",
    ]
    assert [chunk.source for chunk in chunks] == ["policy", "policy"]
    _check_exact_spans(text, chunks, 1200)
    assert list(semantic_spans(text, embed=_topics, min_chars=20)) == [
        (0, text.index("\n")), (text.index("Отпуск"), len(text))
    ]
    assert len(list(chunk_semantic(text, source="policy", embed=_topics))) == 1
    assert len(list(chunk_semantic(
        text, source="policy", embed=_topics, min_chars=0, threshold=0
    ))) == 1


def test_encoder_sees_sentences_and_paragraphs_without_splitting_abbreviations():
    received = []

    def embed(units):
        received.extend(units)
        return [(1, 1)] * len(units)

    text = (
        "Адрес: г. Тверь, ул. Садовая, д. 5. «Готово!»\n\n"
        "В т. ч. сканы и т. д. приложены. Запись А. С. Петрова"
    )
    chunks = list(chunk_semantic(
        text, source="policy", embed=embed, min_chars=0, threshold=1.0
    ))

    assert received == [
        "Адрес: г. Тверь, ул. Садовая, д. 5.",
        "«Готово!»",
        "В т. ч. сканы и т. д. приложены.",
        "Запись А. С. Петрова",
    ]
    assert [chunk.text for chunk in chunks] == [text]


@pytest.mark.parametrize("max_chars", [1, 5, 37])
def test_long_sentences_and_unicode_keep_all_non_whitespace(max_chars):
    text = "  " + "Ё" * 150 + " 🐾\n\t" + "читать " * 90 + "\r\n\r\nФинал!  "
    batches = []

    def embed(units):
        batches.append(units)
        return ((1e308, 1e308) for _ in units)

    chunks = list(chunk_semantic(text, source="policy", embed=embed, max_chars=max_chars))

    _check_exact_spans(text, chunks, max_chars)
    assert all(1 <= len(batch) <= 32 for batch in batches)
    assert all(1 <= len(unit) <= max_chars for batch in batches for unit in batch)
    if max_chars == 1:
        assert len(batches) > 1


def test_empty_input_never_calls_embed():
    def unexpected(_):
        pytest.fail("the encoder should not receive blank text")

    assert list(chunk_semantic(" \n\t", source="policy", embed=unexpected)) == []


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (None, "one vector per unit"),
        ([], "one vector per unit"),
        ([(1,), (1,)], "one vector per unit"),
        ([1], "numeric vector"),
        ([()], "nonempty"),
        ([("1",)], "numeric"),
        ([(True,)], "numeric"),
        ([(float("nan"),)], "finite"),
        ([(float("inf"),)], "finite"),
        ([(0, 0)], "nonzero norm"),
    ],
)
def test_encoder_output_validation(payload, message):
    with pytest.raises(ValueError, match=message):
        list(chunk_semantic("Отпуск.", source="policy", embed=lambda _: payload))


def test_encoder_dimension_is_checked_across_batches():
    calls = 0

    def embed(units):
        nonlocal calls
        calls += 1
        return [tuple(range(1, calls + 1))] * len(units)

    with pytest.raises(ValueError, match="consistent dimensions"):
        list(chunk_semantic("Отпуск. " * 33, source="policy", embed=embed))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_chars": 0}, "max_chars"),
        ({"min_chars": -1}, "min_chars"),
        ({"threshold": float("nan")}, "threshold"),
        ({"threshold": 1.1}, "threshold"),
    ],
)
def test_semantic_parameters_are_validated(options, message):
    with pytest.raises(ValueError, match=message):
        list(chunk_semantic("Отпуск.", source="policy", embed=_topics, **options))
