"""Получить ответ по локальным документам через BM25 и Ollama."""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.runnables import RunnableLambda

from examples.search import load_chunks
from ragkit.langchain import to_document
from ragkit.pipeline import build_rag
from ragkit.search import BM25

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

DEFAULT_MODEL = "qwen3:1.7b"


def make_chat_model() -> "BaseChatModel":
    """Create the local chat model shared by the RAG examples."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=DEFAULT_MODEL, temperature=0, reasoning=False, client_kwargs={"timeout": 120}
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Один файл или каталог документов")
    parser.add_argument("question", help="Вопрос по документам")
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("Введите непустой вопрос.")

    try:
        chunks = load_chunks(args.path, max_chars=1200)
        if not chunks:
            parser.error("Нет текста для индексации. Проверьте путь, формат и текстовый слой.")
        index = BM25(chunks)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        from httpx import RequestError
        from ollama import ResponseError

        model = make_chat_model()
    except ImportError:
        parser.error("Установите клиент командой python -m pip install 'langchain-ollama>=1,<2'.")

    def retrieve(question):
        return [to_document(chunk) for chunk in index.search(question, limit=5)]

    try:
        answer = build_rag(RunnableLambda(retrieve), model).invoke(args.question)
    except (ConnectionError, RequestError):
        parser.error("Ollama недоступна. Запустите ollama serve и проверьте OLLAMA_HOST.")
    except ResponseError as error:
        if error.status_code == 404:
            parser.error(f"Модель не найдена. Выполните ollama pull {DEFAULT_MODEL}.")
        parser.error(f"Ошибка Ollama ({error.status_code}). Проверьте журнал ollama serve.")

    print(answer.text)
    for label, chunk in answer.citations.items():
        print(f"\n[{label}] {chunk.source} · {chunk.locator}")
        print(chunk.text)


if __name__ == "__main__":
    main()
