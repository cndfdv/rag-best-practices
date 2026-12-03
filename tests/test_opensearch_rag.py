from unittest.mock import Mock, call

import pytest

from examples.opensearch_rag import CLUSTER, INDEX, QUESTION, index_chunks, retrieve
from ragkit.core import Chunk


def test_retrieve_fuses_both_rankings_and_preserves_locator():
    client = Mock()
    embeddings = Mock()
    embeddings.embed_query.return_value = [0.5]
    evidence = {
        "text": "4800 рублей за ночь.",
        "source": "командировки.md",
        "locator": "chars:31-159",
    }
    distractor = {"text": "Смета закупки.", "source": "закупки.txt", "locator": "chars:1-20"}
    client.search.side_effect = [
        {"hits": {"hits": [{"_source": distractor}, {"_source": evidence}]}},
        {"hits": {"hits": [{"_source": evidence}]}},
    ]

    documents = retrieve(client, embeddings, QUESTION, k=1, candidate_k=2)

    assert len(documents) == 1
    assert documents[0].page_content == evidence["text"]
    assert documents[0].metadata == {"source": evidence["source"], "locator": evidence["locator"]}
    embeddings.embed_documents.assert_not_called()
    client.bulk.assert_not_called()
    assert client.search.call_args_list == [
        call(
            index=INDEX,
            body={
                "query": {"match": {"text": QUESTION}},
                "size": 2,
                "_source": ["text", "source", "locator"],
            },
        ),
        call(
            index=INDEX,
            body={
                "query": {"knn": {"embedding": {"vector": [0.5], "k": 2}}},
                "size": 2,
                "_source": ["text", "source", "locator"],
            },
        ),
    ]


def test_index_refuses_to_write_to_an_unowned_index():
    client = Mock()
    client.info.return_value = {"cluster_name": CLUSTER}
    client.indices.exists.return_value = True
    client.indices.get_mapping.return_value = {INDEX: {"mappings": {}}}
    embeddings = Mock()

    with pytest.raises(ValueError, match="принадлежит другому корпусу"):
        index_chunks(client, [Chunk("текст", "образец.md", "chars:0-5")], embeddings)

    client.indices.create.assert_not_called()
    embeddings.embed_documents.assert_not_called()
    client.bulk.assert_not_called()
