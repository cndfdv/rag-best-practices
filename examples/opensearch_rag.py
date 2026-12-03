"""Run hybrid retrieval and optional cited generation on the sample corpus."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from examples.search import load_chunks
from ragkit.context import build_context
from ragkit.core import Chunk
from ragkit.langchain import E5Embeddings, from_document, to_document
from ragkit.pipeline import build_rag
from ragkit.search import reciprocal_rank_fusion

if TYPE_CHECKING:
    from opensearchpy import OpenSearch


CLUSTER = "ragkit-demo"
INDEX = "ragkit-demo-v1"
URL = "http://127.0.0.1:19200"
DIMENSION = 384
CORPUS = Path(__file__).with_name("documents")
QUESTION = "Какой лимит проживания в Северном городе?"


def check_cluster(client: "OpenSearch") -> None:
    if client.info()["cluster_name"] != CLUSTER:
        raise ValueError(f"Ожидался учебный кластер {CLUSTER} по адресу {URL}.")


def index_chunks(client: "OpenSearch", chunks: list[Chunk], embeddings: Embeddings) -> None:
    """Write the sample corpus with stable IDs and wait until it is searchable."""
    check_cluster(client)
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise ValueError("В корпусе повторяются адреса фрагментов.")
    fingerprint = sha256(json.dumps([asdict(chunk) for chunk in chunks]).encode()).hexdigest()
    metadata = {"recipe": INDEX, "corpus_sha256": fingerprint}
    if not client.indices.exists(index=INDEX):
        # A concurrent run can win the index creation. Check ownership either way.
        from opensearchpy import RequestError

        try:
            client.indices.create(
                index=INDEX,
                body={
                    "settings": {"index.knn": True, "number_of_shards": 1, "number_of_replicas": 0},
                    "mappings": {
                        "_meta": metadata,
                        "dynamic": "strict",
                        "properties": {
                            "text": {"type": "text", "analyzer": "russian", "similarity": "BM25"},
                            "source": {"type": "keyword"},
                            "locator": {"type": "keyword"},
                            "embedding": {
                                "type": "knn_vector",
                                "dimension": DIMENSION,
                                "method": {
                                    "engine": "lucene",
                                    "name": "hnsw",
                                    "space_type": "cosinesimil",
                                },
                            },
                        },
                    },
                },
            )
        except RequestError as error:
            if error.error != "resource_already_exists_exception":
                raise
    stored = client.indices.get_mapping(index=INDEX)
    if stored.get(INDEX, {}).get("mappings", {}).get("_meta") != metadata:
        raise ValueError(f"Индекс {INDEX} принадлежит другому корпусу или имеет другую схему.")

    vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
    operations = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        operations.extend(
            [
                {"index": {"_id": chunk.id}},
                {**asdict(chunk), "embedding": vector},
            ]
        )
    result = client.bulk(index=INDEX, body=operations, refresh="wait_for")
    if result["errors"]:
        first = next(item["index"]["error"] for item in result["items"] if "error" in item["index"])
        raise ValueError(f"Ошибка записи чанков в {INDEX}: {first['reason']}")


def retrieve(
    client: "OpenSearch",
    embeddings: Embeddings,
    question: str,
    *,
    k: int,
    candidate_k: int,
) -> list[Document]:
    """Fuse the OpenSearch BM25 and k-NN rankings, keeping citation metadata."""
    queries = [
        {"match": {"text": question}},
        {"knn": {"embedding": {"vector": embeddings.embed_query(question), "k": candidate_k}}},
    ]
    rankings = []
    for query in queries:
        result = client.search(
            index=INDEX,
            body={
                "query": query,
                "size": candidate_k,
                "_source": ["text", "source", "locator"],
            },
        )
        rankings.append([Chunk(**hit["_source"]) for hit in result["hits"]["hits"]])
    return [to_document(chunk) for chunk in reciprocal_rank_fusion(rankings, limit=k)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default=QUESTION)
    parser.add_argument("--e5", type=Path, default=Path(".venv/models/e5"))
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--candidate-k", type=int, default=20)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index", action="store_true", help="Загрузить учебный корпус в индекс")
    mode.add_argument(
        "--answer", action="store_true", help="Сгенерировать ответ локальной чат-моделью"
    )
    args = parser.parse_args()
    question = args.question.strip()
    if not question or not 1 <= args.k <= args.candidate_k <= 10000:
        parser.error("Нужны непустой вопрос и 1 <= k <= candidate-k <= 10000.")
    if not (args.e5 / "modules.json").is_file():
        parser.error(f"Модель E5 не найдена в {args.e5}. См. docs/opensearch.md.")

    try:
        from opensearchpy import OpenSearch, OpenSearchException
    except ImportError as error:
        parser.exit(2, f"{error}. Установите opensearch-py по инструкции docs/opensearch.md.\n")

    try:
        with OpenSearch(URL, timeout=10) as client:
            if not args.index:
                check_cluster(client)
                if not client.indices.exists(index=INDEX):
                    raise ValueError(
                        f"Индекс {INDEX} не найден. Выполните python -m examples.opensearch_rag --index."
                    )
                stored = client.indices.get_mapping(index=INDEX)
                mapping = stored.get(INDEX, {}).get("mappings", {})
                if mapping.get("_meta", {}).get("recipe") != INDEX:
                    raise ValueError(f"Индекс {INDEX} не принадлежит учебному рецепту.")
            embeddings = E5Embeddings(args.e5)
            if args.index:
                chunks = load_chunks(CORPUS, max_chars=1200)
                if not chunks:
                    raise ValueError("Учебный корпус пуст.")
                index_chunks(client, chunks, embeddings)
                print(f"{INDEX}: записано фрагментов — {len(chunks)}.")
                return

            def search(query: str) -> list[Document]:
                return retrieve(client, embeddings, query, k=args.k, candidate_k=args.candidate_k)

            if args.answer:
                from httpx import RequestError
                from ollama import ResponseError

                from examples.first_answer import DEFAULT_MODEL, make_chat_model

                try:
                    answer = build_rag(RunnableLambda(search), make_chat_model()).invoke(question)
                except (ConnectionError, RequestError) as error:
                    raise ValueError(
                        "Ollama недоступна. Запустите ollama serve и проверьте OLLAMA_HOST."
                    ) from error
                except ResponseError as error:
                    if error.status_code == 404:
                        raise ValueError(
                            f"Модель не найдена. Выполните ollama pull {DEFAULT_MODEL}."
                        ) from error
                    raise ValueError(
                        f"Ошибка Ollama ({error.status_code}). Проверьте журнал ollama serve."
                    ) from error
                print(answer.text)
                for label, chunk in answer.citations.items():
                    print(f"[{label}] {chunk.source} · {chunk.locator}\n{chunk.text}")
            else:
                print(build_context(map(from_document, search(question))).text)
    except (ImportError, OpenSearchException, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\nПроверьте шаги в docs/opensearch.md.\n")


if __name__ == "__main__":
    main()
