"""LangChain document and embedding adapters for the application’s retrieval pipeline."""
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from .core import Chunk


def to_document(chunk: Chunk) -> Document:
    return Document(
        id=chunk.id, page_content=chunk.text,
        metadata={"source": chunk.source, "locator": chunk.locator},
    )


def from_document(doc: Document) -> Chunk:
    return Chunk(doc.page_content, doc.metadata["source"], doc.metadata["locator"])


class E5Embeddings(Embeddings):
    """Asymmetric E5 retrieval on CPU from an explicitly downloaded snapshot."""

    def __init__(self, path: str | Path):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(path), device="cpu", local_files_only=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(
            ["passage: " + text for text in texts], normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode("query: " + text, normalize_embeddings=True).tolist()


def build_vector_store(chunks: Iterable[Chunk], embeddings: Embeddings) -> InMemoryVectorStore:
    """Build an exact cosine-search reference index with portable citation metadata."""
    docs = [to_document(chunk) for chunk in chunks]
    if len({doc.id for doc in docs}) != len(docs):
        raise ValueError("duplicate chunk location in vector index")
    store = InMemoryVectorStore(embeddings)
    if docs:
        store.add_documents(docs)
    return store
