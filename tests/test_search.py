import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ragkit.core import Chunk
from ragkit.evaluation import Query, evaluate
from ragkit.search import BM25, CrossEncoderReranker, reciprocal_rank_fusion


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.strong = Chunk("резерв резерв", "guide", "1")
        self.weak = Chunk("резерв отгул", "guide", "2")
        self.unrelated = Chunk("другие условия", "guide", "3")

    def test_bm25_matches_cyrillic_case_insensitively_and_ranks_frequency(self):
        index = BM25([self.unrelated, self.weak, self.strong])
        self.assertEqual(index.search("РЕЗЕРВ!"), [self.strong, self.weak])
        self.assertEqual(index.search("резерв", limit=1), [self.strong])
        self.assertEqual(index.search("выплаты"), [])
        self.assertEqual(BM25([]).search("резерв"), [])
        with self.assertRaises(ValueError):
            index.search("резерв", limit=0)

    def test_ranking_ties_are_stable_across_input_order(self):
        other = Chunk(self.strong.text, "other", "1")
        expected = sorted([self.strong, other], key=lambda chunk: chunk.id)
        self.assertEqual(BM25(reversed(expected)).search("резерв"), expected)
        self.assertEqual(reciprocal_rank_fusion([[expected[1]], [expected[0]]]), expected)

    def test_fusion_rewards_agreement_and_counts_a_chunk_once_per_list(self):
        rankings = [[self.strong, self.strong, self.weak], [self.unrelated, self.weak]]
        self.assertEqual(reciprocal_rank_fusion(rankings, limit=1), [self.weak])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(rankings, rank_constant=-1)

    def test_cross_encoder_is_optional_and_stably_sorts_scores(self):
        model = Mock()
        model.predict.return_value = [0.2, 0.8, 0.8]
        constructor = Mock(return_value=model)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(CrossEncoder=constructor)}):
            rerank = CrossEncoderReranker("local-checkpoint").rerank
        candidates = [self.strong, self.unrelated, self.weak]
        self.assertEqual(rerank("запрос", []), [])
        self.assertEqual(rerank("запрос", candidates), [self.unrelated, self.weak, self.strong])
        constructor.assert_called_once_with("local-checkpoint", device="cpu", local_files_only=True)
        model.predict.assert_called_once_with([("запрос", chunk.text) for chunk in candidates])

    def test_evaluation_shares_candidates_and_counts_unretrieved_relevance(self):
        missing = Chunk("ещё один резерв", "guide", "4")
        retrieve = Mock(return_value=[self.unrelated, self.weak, self.strong])
        rerank = Mock(return_value=[self.strong, self.weak, self.unrelated])
        query = Query("резерв", {self.strong.id: 2, self.weak.id: 1, missing.id: 1})
        with patch("ragkit.evaluation.perf_counter", side_effect=[0, 0.125, 0.25, 0.5]):
            result = evaluate([query], retrieve, rerank, k=1, candidate_k=3)
        retrieve.assert_called_once_with("резерв", 3)
        rerank.assert_called_once_with("резерв", (self.unrelated, self.weak, self.strong))
        self.assertEqual(result.candidate_recall, 2 / 3)
        self.assertEqual(result.baseline.recall_at_k, 0)
        self.assertEqual(result.baseline.ndcg_at_k, 0)
        self.assertEqual(result.reranked.recall_at_k, 1 / 3)
        self.assertEqual(result.reranked.ndcg_at_k, 1)
        self.assertEqual(result.baseline.mean_latency_ms, 125)
        self.assertEqual(result.mean_rerank_ms, 250)
        self.assertEqual(result.reranked.mean_latency_ms, 375)

    def test_graded_ndcg_and_invalid_evaluation(self):
        query = Query("резерв", {self.strong.id: 2, self.weak.id: 1})
        retrieve = lambda _query, _limit: [self.weak, self.strong]
        result = evaluate([query], retrieve, candidate_k=2, k=2)
        discount = math.log2(3)
        self.assertAlmostEqual(result.baseline.ndcg_at_k, (1 + 3 / discount) / (3 + 1 / discount))
        self.assertIsNone(result.reranked)
        with self.assertRaises(ValueError):
            evaluate([query], retrieve, candidate_k=1, k=2)
        with self.assertRaises(ValueError):
            evaluate([query], retrieve, lambda _query, _chunks: [self.unrelated])
        with self.assertRaises(ValueError):
            evaluate([], retrieve)
