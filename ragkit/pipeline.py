"""Load citable LangChain documents and compose a retrieval-to-answer chain."""

from collections.abc import Iterator, Mapping
from operator import itemgetter
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_core.vectorstores import InMemoryVectorStore

from . import chunk_file
from .answer import _QUESTION_PROMPT, _SYSTEM_PROMPT, Answer, _abstain, _validate_answer
from .context import Evidence, build_context
from .langchain import from_document, to_document
from .sentences import ProseSplitter
from .strategies import SemanticPolicy


def load_documents(
    path: str | Path,
    *,
    source: str,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | Literal["auto"] | None = "auto",
    max_chars: int = 1200,
) -> Iterator[Document]:
    """Load a local file as LangChain documents with stable source metadata."""
    for chunk in chunk_file(
        path, source=source, semantic=semantic, split_prose=split_prose, max_chars=max_chars,
    ):
        yield to_document(chunk)


def build_rag(
    retriever: BaseRetriever | Runnable[str, list[Document]],
    model: BaseChatModel,
    *,
    max_chars: int = 6000,
) -> Runnable[str, Answer]:
    """Build an LCEL chain that takes a question and returns a cited answer.

    Retrieved documents must carry source and locator metadata, as produced
    by load_documents. The model runs only when at least one piece of evidence
    fits the context budget. Answers need at least one valid evidence label.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")

    def make_evidence(documents: list[Document]) -> Evidence:
        return build_context(map(from_document, documents), max_chars=max_chars)

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        ("human", _QUESTION_PROMPT),
    ])
    retrieve = RunnableParallel(
        question=RunnablePassthrough(),
        evidence=retriever | RunnableLambda(make_evidence),
    )
    generate = (
        RunnableLambda(
            lambda state: {"question": state["question"], "fragments": state["evidence"].text}
        )
        | prompt
        | model
        | StrOutputParser()
    )
    cited_answer = (
        RunnableParallel(text=generate, evidence=itemgetter("evidence"))
        | RunnableLambda(lambda state: _validate_answer(state["text"], state["evidence"]))
    )
    return retrieve | RunnableBranch(
        (lambda state: bool(state["evidence"].sources), cited_answer),
        RunnableLambda(lambda _: _abstain()),
    )


def build_file_rag(
    files: Mapping[str, str | Path],
    *,
    embeddings: Embeddings,
    chat_model: BaseChatModel,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | Literal["auto"] | None = "auto",
    chunk_chars: int = 1200,
    context_chars: int = 6000,
    k: int = 5,
) -> Runnable[str, Answer]:
    """Build once per corpus. Map stable source identifiers to their local file paths.

    The default store performs exact cosine search in memory. For an existing
    production index, call build_rag with that index's LangChain retriever.
    """
    if k < 1:
        raise ValueError("k must be positive")
    store = InMemoryVectorStore(embeddings)
    for source, path in files.items():
        documents = list(load_documents(
            path, source=source, semantic=semantic, split_prose=split_prose, max_chars=chunk_chars,
        ))
        if documents:
            store.add_documents(documents)
    return build_rag(store.as_retriever(search_kwargs={"k": k}), chat_model, max_chars=context_chars)
