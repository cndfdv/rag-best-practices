from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from examples import first_answer

DOCUMENTS = Path(__file__).resolve().parents[1] / "examples" / "documents"
QUESTION = "Какой лимит проживания в Северном городе?"


def test_cli_prints_the_answer_and_original_evidence(monkeypatch, capsys):
    pytest.importorskip("ollama")
    answer_text = "4800 рублей за ночь [S1]."
    monkeypatch.setattr(
        first_answer, "make_chat_model", lambda: FakeListChatModel(responses=[answer_text])
    )

    first_answer.main([str(DOCUMENTS), QUESTION])

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == answer_text
    _, locator = lines[2].split(" · ")
    assert lines[2].startswith("[S1] командировки.md · chars:")
    start, end = map(int, locator.removeprefix("chars:").split("-"))
    original = (DOCUMENTS / "командировки.md").read_text(encoding="utf-8")
    assert original[start:end] == lines[4]
    assert "4800 рублей за ночь" in lines[4]


def test_cli_rejects_a_blank_question(capsys):
    with pytest.raises(SystemExit) as error:
        first_answer.main([str(DOCUMENTS), "   "])

    assert error.value.code == 2
    assert "Введите непустой вопрос" in capsys.readouterr().err
