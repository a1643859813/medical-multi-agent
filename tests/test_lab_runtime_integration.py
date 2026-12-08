"""Regression tests for the Windows-to-lab real RAG integration path."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.harness import HarnessFactory
from agent.harness.defaults import DEFAULT_HARNESS_CONFIG
from agent.harness.loader import load_harness_config
from agent.model_client import MockModelClient, ModelReply, OpenAICompatibleModelClient
from agent.output_guard import MEDICATION_BOUNDARY_FALLBACK, MedicalOutputGuard
from agent.schemas import RiskLevel, RouteResult, RouteType, SafetyResult, SkillRequest
from agent.skills.clinical_guideline import (
    GUIDELINE_EVIDENCE_INSUFFICIENT,
    ClinicalGuidelineSkill,
)
from agent.skills.lifestyle_advice import (
    LIFESTYLE_EVIDENCE_INSUFFICIENT,
    LifestyleAdviceSkill,
)
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.supervisor.complexity_gate import ComplexityGate
from rag.schemas import DocumentChunk, IndexManifest, SearchHit


class _FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        return json.dumps({
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        }).encode("utf-8")


class _FakeRetriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.calls = 0
        self.vector_store = MagicMock()

    def retrieve(self, _query, top_k=5, **_kwargs):
        self.calls += 1
        return self.hits[:top_k]


def _official_hit(
    document_type: str, title: str, *, source_type: str = "official"
) -> SearchHit:
    text = "这是来自正式资料的测试证据。"
    return SearchHit(
        DocumentChunk(
            chunk_id=f"chunk-{document_type}",
            doc_id=f"doc-{document_type}",
            text=text,
            title=title,
            section_path=["测试章节"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={
                "source_type": source_type,
                "document_type": document_type,
                "authority_level": "A",
                "publisher": "国家级测试机构",
                "source_url": "https://example.invalid/official",
            },
        ),
        score=0.9,
        rank=1,
    )


def _request(message: str, route: RouteType) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 0.9, "测试"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class LabRuntimeIntegrationTests(unittest.TestCase):
    def test_model_client_sends_bounded_max_tokens(self) -> None:
        client = OpenAICompatibleModelClient(
            "http://127.0.0.1:8000/v1",
            "glm4-med-30000",
            api_key="EMPTY",
            max_tokens=384,
        )
        with patch("agent.model_client.urllib.request.urlopen", return_value=_FakeResponse()) as urlopen:
            client.chat([{"role": "user", "content": "测试"}])
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["max_tokens"], 384)

    def test_model_client_rejects_invalid_max_tokens(self) -> None:
        for value in (True, 0, -1, 1.5):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                OpenAICompatibleModelClient("http://localhost/v1", "m", max_tokens=value)

    def test_medical_qa_skill_does_not_send_repetition_penalty(self) -> None:
        client = MockModelClient(ModelReply(content="一般健康信息。"))
        response = MedicalQASkill(client).run(
            _request("什么是高血压？", RouteType.MEDICAL_QA)
        )
        self.assertEqual(response.answer, "一般健康信息。")
        self.assertEqual(len(client.requests), 1)
        self.assertIsNone(client.requests[0].repetition_penalty)

    @staticmethod
    def _run_evidence_skill(
        skill_cls, route: RouteType, hit: SearchHit, reply: str = "证据摘要"
    ):
        client = MockModelClient(ModelReply(content=reply))
        skill = skill_cls(client, _FakeRetriever([hit]))
        response = skill.run(
            _request("高血压患者血压管理的临床指南推荐是什么？日常饮食需要注意什么？", route)
        )
        return client, response

    def test_clinical_guideline_accepts_stroke_prevention_norm(self) -> None:
        client, response = self._run_evidence_skill(
            ClinicalGuidelineSkill,
            RouteType.CLINICAL_GUIDELINE,
            _official_hit("疾病防治指导规范", "中国脑卒中防治指导规范（2021年版）"),
        )
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertTrue(response.metadata["rag_used"])
        self.assertIn("参考资料", response.answer)
        self.assertIn("中国脑卒中防治指导规范", response.answer)
        self.assertEqual(len(client.requests), 1)

    def test_clinical_guideline_accepts_hypertension_management_norm(self) -> None:
        client, response = self._run_evidence_skill(
            ClinicalGuidelineSkill,
            RouteType.CLINICAL_GUIDELINE,
            _official_hit("疾病管理规范", "中国高血压健康管理规范（2019）"),
        )
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertTrue(response.metadata["rag_used"])
        self.assertIn("参考资料", response.answer)
        self.assertIn("中国高血压健康管理规范", response.answer)
        self.assertEqual(len(client.requests), 1)

    def test_clinical_guideline_rejects_food_guideline_as_clinical_evidence(self) -> None:
        client, response = self._run_evidence_skill(
            ClinicalGuidelineSkill,
            RouteType.CLINICAL_GUIDELINE,
            _official_hit("临床/健康管理指南", "成人高血压食养指南（2023年版）"),
        )
        self.assertEqual(response.answer, GUIDELINE_EVIDENCE_INSUFFICIENT)
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertEqual(client.requests, [])

    def test_lifestyle_advice_accepts_food_guideline(self) -> None:
        client, response = self._run_evidence_skill(
            LifestyleAdviceSkill,
            RouteType.LIFESTYLE_ADVICE,
            _official_hit("临床/健康管理指南", "成人高血压食养指南（2023年版）"),
            reply="饮食建议",
        )
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertTrue(response.metadata["rag_used"])
        self.assertIn("参考资料", response.answer)
        self.assertIn("成人高血压食养指南", response.answer)
        self.assertEqual(len(client.requests), 1)

    def test_lifestyle_advice_rejects_non_lifestyle_norm(self) -> None:
        client, response = self._run_evidence_skill(
            LifestyleAdviceSkill,
            RouteType.LIFESTYLE_ADVICE,
            _official_hit("疾病防治指导规范", "中国脑卒中防治指导规范（2021年版）"),
        )
        self.assertEqual(response.answer, LIFESTYLE_EVIDENCE_INSUFFICIENT)
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertEqual(client.requests, [])

    def test_unknown_official_document_type_is_rejected(self) -> None:
        client, response = self._run_evidence_skill(
            ClinicalGuidelineSkill,
            RouteType.CLINICAL_GUIDELINE,
            _official_hit("新闻发布", "官方新闻稿"),
        )
        self.assertEqual(response.answer, GUIDELINE_EVIDENCE_INSUFFICIENT)
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertEqual(client.requests, [])

    def test_alias_does_not_bypass_source_type_check(self) -> None:
        client, response = self._run_evidence_skill(
            LifestyleAdviceSkill,
            RouteType.LIFESTYLE_ADVICE,
            _official_hit(
                "临床/健康管理指南",
                "成人高血压食养指南（2023年版）",
                source_type="news",
            ),
        )
        self.assertEqual(response.answer, LIFESTYLE_EVIDENCE_INSUFFICIENT)
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertEqual(client.requests, [])

    def test_guideline_evidence_is_delivered_in_one_system_message(self) -> None:
        client = MockModelClient(ModelReply(content="指南摘要"))
        skill = ClinicalGuidelineSkill(
            client,
            _FakeRetriever([
                _official_hit("疾病防治指导规范", "中国脑卒中防治指导规范（2021年版）")
            ]),
        )
        skill.run(
            _request(
                "高血压患者血压管理的临床指南推荐是什么？",
                RouteType.CLINICAL_GUIDELINE,
            )
        )
        messages = client.requests[0].messages
        system_messages = [m for m in messages if m["role"] == "system"]
        self.assertEqual(len(system_messages), 1)
        self.assertIn("[证据1]", system_messages[0]["content"])
        self.assertIn("中国脑卒中防治指导规范", system_messages[0]["content"])
        self.assertEqual(messages[-1]["role"], "user")

    def test_medical_qa_evidence_is_delivered_in_one_system_message(self) -> None:
        client = MockModelClient(ModelReply(content="一般健康信息"))
        skill = MedicalQASkill(
            client,
            _FakeRetriever([
                _official_hit("疾病防治指导规范", "中国脑卒中防治指导规范（2021年版）")
            ]),
        )
        skill.run(
            _request(
                "高血压患者血压管理的临床指南推荐是什么？",
                RouteType.MEDICAL_QA,
            )
        )
        messages = client.requests[0].messages
        system_messages = [m for m in messages if m["role"] == "system"]
        self.assertEqual(len(system_messages), 1)
        self.assertIn("[证据1]", system_messages[0]["content"])
        self.assertIn("中国脑卒中防治指导规范", system_messages[0]["content"])
        self.assertEqual(messages[-1]["role"], "user")

    def test_real_official_guideline_metadata_is_accepted(self) -> None:
        client = MockModelClient(ModelReply(content="指南摘要"))
        response = ClinicalGuidelineSkill(
            client,
            _FakeRetriever([_official_hit("临床指南/诊疗规范", "正式临床指南")]),
        ).run(_request("指南怎么说", RouteType.CLINICAL_GUIDELINE))
        self.assertTrue(response.metadata["rag_used"])
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertIn("正式临床指南", response.answer)

    def test_real_official_lifestyle_metadata_is_accepted(self) -> None:
        client = MockModelClient(ModelReply(content="生活方式摘要"))
        response = LifestyleAdviceSkill(
            client,
            _FakeRetriever([_official_hit("食养/生活方式", "成人食养指南")]),
        ).run(_request("饮食如何调整", RouteType.LIFESTYLE_ADVICE))
        self.assertTrue(response.metadata["rag_used"])
        self.assertIn("成人食养指南", response.answer)

    def test_official_label_alone_does_not_bypass_skill_filter(self) -> None:
        client = MockModelClient(ModelReply(content="不应调用"))
        response = ClinicalGuidelineSkill(
            client,
            _FakeRetriever([_official_hit("新闻通稿", "官方新闻")]),
        ).run(_request("指南怎么说", RouteType.CLINICAL_GUIDELINE))
        self.assertFalse(response.metadata["rag_used"])
        self.assertEqual(client.requests, [])

    def test_default_harness_uses_deterministic_rag_and_keeps_react_available(self) -> None:
        self.assertEqual(DEFAULT_HARNESS_CONFIG.react.enabled_routes, ())
        runtime = HarnessFactory(MockModelClient(), retriever=_FakeRetriever([])).build(
            DEFAULT_HARNESS_CONFIG
        )
        default_skill = runtime.skill_registry.get(RouteType.MEDICAL_QA)
        self.assertIsInstance(default_skill, MedicalQASkill)
        self.assertNotIsInstance(default_skill, ToolAssistedMedicalQASkill)

    def test_project_yaml_disables_react_by_default(self) -> None:
        config, source, error = load_harness_config(Path(__file__).resolve().parents[1])
        self.assertEqual(source, "yaml")
        self.assertIsNone(error)
        self.assertEqual(config.react.enabled_routes, ())

    def test_explicit_react_configuration_remains_supported(self) -> None:
        from dataclasses import replace

        config = replace(
            DEFAULT_HARNESS_CONFIG,
            react=replace(DEFAULT_HARNESS_CONFIG.react, enabled_routes=("medical_qa",)),
        )
        runtime = HarnessFactory(MockModelClient(), retriever=_FakeRetriever([])).build(config)
        self.assertIsInstance(
            runtime.skill_registry.get(RouteType.MEDICAL_QA),
            ToolAssistedMedicalQASkill,
        )

    def test_openai_compatible_index_runtime_is_validated_and_assembled(self) -> None:
        from rag.runtime import create_openai_compatible_retriever

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
                (root / name).write_bytes(b"fixture")
            store = MagicMock()
            store.count = 2605
            store.dimension = 1024
            store.manifest = IndexManifest(
                "rag-index-v1", "now", "openai-compatible", "text-embedding-v4",
                1024, "embedding_partition", {}, 39, 2605,
            )
            embedder = MagicMock(dimension=1024, model_name="text-embedding-v4")
            cache = root / "cache.sqlite3"
            with patch("rag.runtime.FaissVectorStore.load", return_value=store), patch(
                "rag.runtime.OpenAICompatibleEmbedder", return_value=embedder,
            ) as embedder_factory:
                retriever = create_openai_compatible_retriever(
                    root,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    model="text-embedding-v4",
                    api_key_env="SEMANTIC_CHUNK_API_KEY",
                    cache_path=cache,
                    dimensions=1024,
                )
            self.assertIs(retriever.vector_store, store)
            self.assertIs(retriever.embedder, embedder)
            embedder_factory.assert_called_once()

    def test_single_guideline_question_never_enters_supervisor(self) -> None:
        decision = ComplexityGate().decide(
            "高血压临床指南怎么说？", RouteType.CLINICAL_GUIDELINE,
        )
        self.assertFalse(decision.is_complex)

    def test_blanket_medication_instruction_is_blocked(self) -> None:
        result = MedicalOutputGuard().check(
            "降压药一般应联合用药，患者都需要这样处理。",
            RouteType.MEDICATION_INFO,
            RiskLevel.UNKNOWN,
        )
        self.assertTrue(result.blocked)
        self.assertEqual(result.answer, MEDICATION_BOUNDARY_FALLBACK)
        self.assertEqual(result.reason_codes, ["blanket_medication_instruction"])


if __name__ == "__main__":
    unittest.main()
