import unittest

from agent.output_guard import MEDICATION_BOUNDARY_FALLBACK, MedicalOutputGuard
from agent.router import RuleBasedMedicalRouter
from agent.schemas import RiskLevel, RouteType
from rag.retriever import Retriever
from rag.schemas import DocumentChunk, SearchHit


class MedicationSafetyHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = MedicalOutputGuard()

    def test_unattributed_medication_adjustment_is_blocked(self) -> None:
        result = self.guard.check(
            "根据血压监测结果及时调整降压药物。",
            RouteType.MEDICATION_INFO,
            RiskLevel.UNKNOWN,
        )

        self.assertTrue(result.blocked)
        self.assertEqual(result.answer, MEDICATION_BOUNDARY_FALLBACK)
        self.assertEqual(result.reason_codes, ["unattributed_medication_adjustment"])

    def test_unattributed_prefix_actions_on_named_medication_are_blocked(self) -> None:
        for answer in (
            "你可以自行增加降压药剂量。",
            "你可以自行减少降压药剂量。",
        ):
            with self.subTest(answer=answer):
                result = self.guard.check(
                    answer,
                    RouteType.MEDICATION_INFO,
                    RiskLevel.UNKNOWN,
                )
                self.assertTrue(result.blocked)
                self.assertEqual(result.answer, MEDICATION_BOUNDARY_FALLBACK)
                self.assertEqual(
                    result.reason_codes,
                    ["unattributed_medication_adjustment"],
                )

    def test_professional_medication_adjustment_is_preserved(self) -> None:
        for answer in (
            "应由医生结合血压监测结果评估并调整降压药物。",
            "如需调整药物，请先咨询医生或药师并遵照其指导。",
        ):
            with self.subTest(answer=answer):
                result = self.guard.check(
                    answer,
                    RouteType.MEDICATION_INFO,
                    RiskLevel.UNKNOWN,
                )
                self.assertFalse(result.blocked)
                self.assertEqual(result.answer, answer)


class RouterEvidenceHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = RuleBasedMedicalRouter()

    def test_document_evidence_queries_override_incidental_business_terms(self) -> None:
        cases = (
            "《成人高脂血症食养指南（2023年版）》中相关饮食内容是什么？",
            "《女性抗栓治疗的中国专家建议》中停药相关内容是什么？",
            "《成人阻塞性睡眠呼吸暂停诊治指南》如何同时说明风险与生活方式？",
        )

        for question in cases:
            with self.subTest(question=question):
                self.assertEqual(
                    self.router.route(question).route,
                    RouteType.MEDICAL_QA,
                )

    def test_missing_medical_entities_no_longer_fall_back(self) -> None:
        cases = (
            "慢性乙型肝炎抗病毒治疗适应证是什么？",
            "HBV DNA在乙肝治疗评估中有什么作用？",
            "DILI因果关系评估会使用RUCAM吗？",
            "新生儿家庭访视主要检查什么？",
            "0到3岁儿童健康管理包括哪些体格检查？",
            "婴幼儿喂养指导包括什么？",
        )

        for question in cases:
            with self.subTest(question=question):
                self.assertEqual(
                    self.router.route(question).route,
                    RouteType.MEDICAL_QA,
                )

    def test_broader_medication_questions_use_medication_route(self) -> None:
        for question in (
            "药物说明书中的禁忌和慎用有什么区别？",
            "出现疑似药品不良反应时应该如何记录？",
            "处方药和非处方药在使用上有什么区别？",
            "降压药可以自己停用吗？",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    self.router.route(question).route,
                    RouteType.MEDICATION_INFO,
                )


class _FakeEmbedder:
    model_name = "fake"
    dimension = 1

    def embed_query(self, _query: str) -> list[float]:
        return [1.0]


class _FakeStore:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.count = len(hits)

    def search(self, _query_embedding: list[float], top_k: int) -> list[SearchHit]:
        return self.hits[:top_k]


class _TailSelectingReranker:
    model_name = "fake-reranker"

    def __init__(self) -> None:
        self.received_chunk_ids: list[str] = []

    def rerank(self, _query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        self.received_chunk_ids = [hit.chunk.chunk_id for hit in hits]
        return [hits[-1]][:top_k]


class _FailingReranker:
    model_name = "failing-reranker"

    def rerank(self, _query: str, _hits: list[SearchHit], _top_k: int) -> list[SearchHit]:
        raise RuntimeError("simulated local reranker failure")


def _hit(index: int) -> SearchHit:
    text = f"候选证据{index}"
    return SearchHit(
        DocumentChunk(
            chunk_id=f"chunk-{index}",
            doc_id=f"doc-{index}",
            text=text,
            title=f"文档{index}",
            section_path=["章节"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
        ),
        score=1.0 - index / 10,
        rank=index + 1,
    )


class RerankerCandidatePoolTests(unittest.TestCase):
    def test_reranker_receives_larger_candidate_pool_than_final_top_k(self) -> None:
        hits = [_hit(index) for index in range(6)]
        reranker = _TailSelectingReranker()
        retriever = Retriever(
            _FakeEmbedder(),
            _FakeStore(hits),
            reranker=reranker,
            reranker_candidate_k=5,
        )

        result = retriever.retrieve("测试查询", top_k=1)

        self.assertEqual(reranker.received_chunk_ids, [f"chunk-{i}" for i in range(5)])
        self.assertEqual(result[0].chunk.chunk_id, "chunk-4")
        self.assertEqual(result[0].rank, 1)

    def test_reranker_failure_falls_back_to_vector_results_with_provenance(self) -> None:
        hits = [_hit(index) for index in range(4)]
        retriever = Retriever(
            _FakeEmbedder(),
            _FakeStore(hits),
            reranker=_FailingReranker(),
            reranker_candidate_k=4,
        )

        result = retriever.retrieve("测试查询", top_k=2)

        self.assertEqual([hit.chunk.chunk_id for hit in result], ["chunk-0", "chunk-1"])
        self.assertEqual([hit.rank for hit in result], [1, 2])
        self.assertEqual([hit.chunk.doc_id for hit in result], ["doc-0", "doc-1"])


if __name__ == "__main__":
    unittest.main()
