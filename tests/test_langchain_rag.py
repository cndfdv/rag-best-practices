import pytest

pytest.importorskip("langchain_core")

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from ragkit.answer import answer_question
from ragkit.langchain import build_vector_store, from_document
from ragkit.pipeline import build_rag, load_documents


class _PolicyEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "гостиниц" in text.lower() else [0.0, 1.0]


class _CaptureChat(BaseCallbackHandler):
    def __init__(self):
        self.messages = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.messages.extend(messages)


def test_load_documents_and_real_vector_retriever_produce_resolvable_citation(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text(
        "Лимит расходов на гостиницу — 4800 ₽.\n\n"
        "Такси оплачивают после согласования.",
        encoding="utf-8",
    )
    documents = list(load_documents(path, source="hr/policy.txt", max_chars=40))
    assert len(documents) == 2
    assert [doc.id for doc in documents] == [from_document(doc).id for doc in documents]

    store = build_vector_store((from_document(doc) for doc in documents), _PolicyEmbeddings())
    retriever = store.as_retriever(search_kwargs={"k": 1})
    model = FakeListChatModel(responses=["Лимит 4800 ₽ [S1]."])
    chain = build_rag(retriever, model)
    capture = _CaptureChat()
    question = "Каков лимит расходов на гостиницу?"
    answer = chain.invoke(question, config={"callbacks": [capture]})

    assert answer.text == "Лимит 4800 ₽ [S1]."
    assert answer.citations == {"S1": from_document(documents[0])}
    assert answer == answer_question(question, [from_document(documents[0])], model)
    assert question in capture.messages[0][-1].text
    assert "[S1] hr/policy.txt · chars:0-37" in capture.messages[0][-1].text
    assert "Такси" not in capture.messages[0][-1].text


@pytest.mark.parametrize("reply", ["Гостиница [S1] и такси [S9].", "Цитата отсутствует."])
def test_runnable_retriever_and_invalid_citations_abstain(tmp_path, reply):
    path = tmp_path / "policy.md"
    path.write_text("Лимит гостиницы — 4800 ₽.", encoding="utf-8")
    documents = list(load_documents(path, source="policy.md"))
    questions = []

    def retrieve(question):
        questions.append(question)
        return documents

    model = FakeListChatModel(responses=[reply])
    chain = build_rag(RunnableLambda(retrieve), model)
    result = chain.invoke("Сколько?")

    assert questions == ["Сколько?"]
    assert result == answer_question("Сколько?", [], model)


def test_empty_or_over_budget_evidence_bypasses_the_chat_model(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Командировка", encoding="utf-8")
    documents = list(load_documents(path, source="policy.txt"))
    model = FakeListChatModel(responses=[])
    capture = _CaptureChat()

    missing = build_rag(RunnableLambda(lambda _: []), model)
    too_long = build_rag(RunnableLambda(lambda _: documents), model, max_chars=1)

    for chain in (missing, too_long):
        result = chain.invoke("Сколько?", config={"callbacks": [capture]})
        assert result == answer_question("Сколько?", [], model)
    assert capture.messages == []


def test_complete_file_rag_joins_loader_index_retriever_and_chat(tmp_path):
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from ragkit.pipeline import build_file_rag
    from ragkit.strategies import SemanticPolicy

    class Encoder(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(t) for t in texts]

        def embed_query(self, text):
            return [1.0, 0.0] if "ночь" in text else [0.0, 1.0]

    a, b = tmp_path / "policy.txt", tmp_path / "goods.txt"
    a.write_text("За ночь возмещают 4800 рублей.", encoding="utf-8")
    b.write_text("Склад заказал новый стеллаж.", encoding="utf-8")
    encoder = Encoder()
    chain = build_file_rag(
        {"policy-v3": a, "goods-v1": b}, embeddings=encoder,
        semantic=SemanticPolicy(encoder.embed_documents), k=1,
        chat_model=FakeListChatModel(responses=["4800 рублей [S1]."]),
    )
    result = chain.invoke("Сколько за ночь?")
    assert result.citations["S1"].source == "policy-v3"
    assert result.citations["S1"].text == a.read_text(encoding="utf-8")
    assert result.text == "4800 рублей [S1]."
