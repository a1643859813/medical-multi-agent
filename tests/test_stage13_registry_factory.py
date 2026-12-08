from __future__ import annotations

import unittest

from agent.model_client import MockModelClient, ModelReply
from agent.schemas import RouteType
from agent.skills.factory import build_skill_registry
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex
from pathlib import Path


class FakeRetriever:
    def __init__(self) -> None:
        self.vector_store = InMemoryVectorStore()

    def retrieve(self, query: str, top_k: int = 5, score_threshold=None, max_chunks_per_document=None):
        chunk = DocumentChunk(
            "g", "d", "测试证据", "测试资料", ["章节"], 0, 0, 4,
            {"source_type": "clinical_guideline", "publisher": "fixture"},
        )
        return [SearchHit(chunk, 1.0, 1)]


class RegistryFactoryTests(unittest.TestCase):
    def test_01_factory_registers_all_seven_business_routes(self) -> None:
        registry = build_skill_registry(MockModelClient(ModelReply(content="回答")))
        self.assertEqual(registry.registered_routes(), {
            RouteType.MEDICAL_QA, RouteType.SYMPTOM_COLLECTION, RouteType.RISK_TRIAGE,
            RouteType.MEDICATION_INFO, RouteType.CLINICAL_GUIDELINE,
            RouteType.LIFESTYLE_ADVICE, RouteType.ICD10_LOOKUP,
        })

    def test_02_factory_injects_shared_optional_retriever(self) -> None:
        retriever = FakeRetriever()
        registry = build_skill_registry(MockModelClient(ModelReply(content="回答")), retriever)
        self.assertIs(registry.get(RouteType.MEDICAL_QA).retriever, retriever)
        self.assertIs(registry.get(RouteType.CLINICAL_GUIDELINE).retriever, retriever)
        self.assertIs(registry.get(RouteType.LIFESTYLE_ADVICE).retriever, retriever)

    def test_03_factory_injects_optional_icd_index(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "icd10_fixture.csv"
        index = ICD10SearchIndex(load_icd10(fixture))
        registry = build_skill_registry(MockModelClient(), icd10_index=index)
        self.assertIs(registry.get(RouteType.ICD10_LOOKUP).index, index)


if __name__ == "__main__":
    unittest.main()
