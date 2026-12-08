import unittest

from evaluation.chunking_benchmark import ChunkingBenchmarkCase
from evaluation.reranker_ab import compare_vector_and_reranker
from rag.schemas import DocumentChunk, SearchHit


def _hit(chunk_id: str, doc_id: str, text: str, rank: int) -> SearchHit:
    return SearchHit(
        DocumentChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=text,
            title=f"标题-{doc_id}",
            section_path=["章节"],
            chunk_index=rank - 1,
            char_start=0,
            char_end=len(text),
        ),
        score=1.0 / rank,
        rank=rank,
    )


class _FakeRetriever:
    def __init__(self, responses: dict[str, list[SearchHit]]) -> None:
        self.responses = responses

    def retrieve(self, query: str, top_k: int) -> list[SearchHit]:
        return self.responses[query][:top_k]


class RerankerABTests(unittest.TestCase):
    def test_compares_fixed_final_top_k_and_classifies_rank_improvements(self) -> None:
        cases = [
            ChunkingBenchmarkCase("one", "q1", "doc-a", ("gold-a",)),
            ChunkingBenchmarkCase("two", "q2", "doc-b", ("gold-b",)),
        ]
        vector = _FakeRetriever({
            "q1": [
                _hit("x1", "doc-x", "other", 1),
                _hit("a1", "doc-a", "gold-a", 2),
            ],
            "q2": [
                _hit("b1", "doc-b", "gold-b", 1),
            ],
        })
        reranker = _FakeRetriever({
            "q1": [
                _hit("a1", "doc-a", "gold-a", 1),
                _hit("x1", "doc-x", "other", 2),
            ],
            "q2": [
                _hit("b1", "doc-b", "gold-b", 1),
            ],
        })

        result = compare_vector_and_reranker(
            vector,
            reranker,
            cases,
            candidate_pool_size=20,
            final_top_k=5,
        )

        self.assertEqual(result["vector_only"]["evidence_hit_at_1"], 0.5)
        self.assertEqual(result["vector_plus_reranker"]["evidence_hit_at_1"], 1.0)
        self.assertEqual(result["rank_movement"]["eligible_count"], 1)
        self.assertEqual(result["rank_movement"]["promoted_to_rank1_count"], 1)
        self.assertEqual(result["rank_movement"]["dropped_out_of_top5_count"], 0)
        self.assertEqual(result["vector_only"]["provenance_complete_rate"], 1.0)

