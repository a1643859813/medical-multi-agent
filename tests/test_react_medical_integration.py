"""End-to-end integration tests for the controlled single-turn ReAct pipeline.

These tests cover what the orchestrator actually sees when
``ToolAssistedMedicalQASkill`` is wired in, plus the cross-cutting safety
guarantees: safety alerts bypass the tool loop, the OutputGuard still
processes the final answer, the SessionStore only ever persists user
questions and the post-guard final answer, and the whole pipeline is
guaranteed to make zero network calls.
"""

from __future__ import annotations

import copy
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

from agent.model_client import ModelReply, ToolCall
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import DIAGNOSIS_BOUNDARY_FALLBACK
from agent.rag_context import RetrieverProtocol
from agent.router import RuleBasedMedicalRouter
from agent.safety import EMERGENCY_MEDICAL_ALERT, MedicalSafetyChecker
from agent.schemas import (
    ChatMessage,
    MessageRole,
    RiskLevel,
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.session_store import InMemorySessionStore
from agent.skills import build_skill_registry
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.registry import ToolRegistry
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


def _hit(chunk_id: str, text: str = "工程证据文本", title: str = "工程资料") -> SearchHit:
    return SearchHit(
        DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=["测试章节"],
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={
                "source_type": "clinical_guideline",
                "publisher": "fixture_org",
                "version": "v1",
                "publish_date": "2025-01-01",
                "source_url": "",
            },
        ),
        0.9,
        1,
    )


class _FakeRetriever(RetrieverProtocol):
    def __init__(self, hits: list[SearchHit] | None = None) -> None:
        self.vector_store = InMemoryVectorStore()
        self.hits = list(hits or [])
        self.calls = 0

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold=None,
        max_chunks_per_document=None,
    ) -> list[SearchHit]:
        self.calls += 1
        return list(self.hits[:top_k])


class _SequencedModelClient:
    def __init__(self, replies: list[ModelReply]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self._index = 0

    def chat(self, messages, tools=None):
        self.requests.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        reply = self.replies[min(self._index, len(self.replies) - 1)]
        self._index += 1
        return copy.deepcopy(reply)


def _build_executor(client, retriever=None, icd_index=None, limits=None) -> ControlledToolExecutor:
    registry = ToolRegistry()
    registry.register(RetrieveGeneralEvidenceTool(retriever, top_k=2))
    registry.register(LookupICD10CandidatesTool(icd_index, top_k=3))
    return ControlledToolExecutor(client, registry, limits=limits)


def _icd_index() -> ICD10SearchIndex:
    fixture = Path(__file__).parent / "fixtures" / "icd10_fixture.csv"
    return ICD10SearchIndex(load_icd10(fixture))


def _make_request(message: str = "请介绍高血压", route: RouteType = RouteType.MEDICAL_QA) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(route, 0.9, "测试"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class ToolAssistedQAIntegrationTests(unittest.TestCase):
    def test_01_factory_uses_tool_assisted_when_executor_provided(self) -> None:
        client = _SequencedModelClient([])
        executor = _build_executor(client)
        registry = build_skill_registry(client, tool_executor=executor)
        self.assertIsInstance(
            registry.get(RouteType.MEDICAL_QA), ToolAssistedMedicalQASkill
        )
        self.assertEqual(
            registry.registered_routes(),
            {
                RouteType.MEDICAL_QA,
                RouteType.SYMPTOM_COLLECTION,
                RouteType.RISK_TRIAGE,
                RouteType.MEDICATION_INFO,
                RouteType.CLINICAL_GUIDELINE,
                RouteType.LIFESTYLE_ADVICE,
                RouteType.ICD10_LOOKUP,
            },
        )

    def test_02_factory_uses_legacy_when_no_executor(self) -> None:
        from agent.skills.medical_qa import MedicalQASkill

        client = _SequencedModelClient([])
        registry = build_skill_registry(client)
        self.assertIsInstance(registry.get(RouteType.MEDICAL_QA), MedicalQASkill)

    def test_03_skill_no_tool_calls_returns_first_reply(self) -> None:
        client = _SequencedModelClient([ModelReply(content="直接回答")])
        executor = _build_executor(client)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("直接回答", response.answer)
        self.assertEqual(response.metadata["tool_used"], True)
        self.assertEqual(response.metadata["tool_calls_attempted"], 0)
        self.assertFalse(response.metadata["loop_fallback"])

    def test_04_skill_rag_tool_appends_citations(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据一")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="高血压需要长期管理。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("高血压需要长期管理", response.answer)
        self.assertIn("[1]", response.answer)
        self.assertIn("参考资料", response.answer)
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertEqual(retriever.calls, 1)

    def test_05_skill_icd_tool_appends_disclaimer(self) -> None:
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "lookup_icd10_candidates", {"query": "高血压"})],
        )
        second = ModelReply(content="可能涉及高血压相关编码。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, icd_index=_icd_index())
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("ICD-10", response.answer)
        self.assertIn("仅供参考", response.answer)
        self.assertGreaterEqual(response.metadata["icd_candidate_count"], 1)

    def test_06_skill_combined_two_tools(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据一")])
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"}),
                ToolCall("call_2", "lookup_icd10_candidates", {"query": "高血压"}),
            ],
        )
        second = ModelReply(content="综合两路证据后的回答")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever, icd_index=_icd_index())
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("综合两路证据", response.answer)
        self.assertIn("[1]", response.answer)
        self.assertIn("ICD-10", response.answer)
        self.assertEqual(response.metadata["tool_calls_attempted"], 2)
        self.assertEqual(
            sorted(response.metadata["tool_names_used"]),
            ["lookup_icd10_candidates", "retrieve_general_evidence"],
        )

    def test_07_skill_fallback_when_tool_loop_falls_back(self) -> None:
        client = _SequencedModelClient([ModelReply(content="never", tool_calls=[])])
        executor = _build_executor(client)
        executor.registry = ToolRegistry()  # No tools
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertTrue(response.metadata["loop_fallback"])
        self.assertEqual(response.metadata["loop_error_code"], "missing_dependency")

    def test_08_skill_strips_model_fabricated_references(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据一")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(
            content="正文\n参考资料：\n[1] 伪造 https://fake.invalid/abc"
        )
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertNotIn("fake.invalid", response.answer)
        self.assertIn("[1] 工程资料", response.answer)

    def test_09_skill_preserves_normal_brackets(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据一")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="步骤[1]用于正文编号。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("步骤[1]用于正文编号", response.answer)

    def test_10_skill_diagnosis_blocked_by_output_guard(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据一")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="你已经确诊为高血压。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=registry,
        )
        response = agent.handle("u", "s", "请介绍高血压")
        self.assertEqual(response.answer, DIAGNOSIS_BOUNDARY_FALLBACK)

    def test_11_emergency_input_bypasses_tool_loop(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "证据")])
        client = _SequencedModelClient([])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=registry,
        )
        response = agent.handle("u", "s", "我现在完全喘不上气")
        self.assertEqual(response.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(client._index, 0)
        self.assertEqual(retriever.calls, 0)

    def test_12_session_store_only_persists_user_and_final(self) -> None:
        retriever = _FakeRetriever(
            [_hit("c1", "完整检索证据不得持久化", title="公开标题")]
        )
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="综合回答")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            store,
            skill_registry=registry,
        )
        agent.handle("u", "s", "请介绍高血压")
        messages = store.get_messages("u", "s")
        joined = "\n".join(message.content for message in messages)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].role, MessageRole.USER)
        self.assertEqual(messages[1].role, MessageRole.ASSISTANT)
        self.assertNotIn("完整检索证据不得持久化", joined)
        self.assertNotIn("tool_calls", joined)

    def test_13_trace_does_not_record_query_or_arguments(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "私密文本")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "敏感词-高血压"})],
        )
        second = ModelReply(content="最终回答")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=registry,
        )
        response = agent.handle("u", "s", "请介绍高血压")
        flat = response.trace.to_dict()
        self.assertNotIn("敏感词", str(flat))
        self.assertNotIn("query", str(flat).lower().split("retrieved_count")[0])

    def test_14_legacy_medical_qa_skill_unchanged(self) -> None:
        from agent.skills.medical_qa import MedicalQASkill

        client = _SequencedModelClient([ModelReply(content="legacy reply")])
        retriever = _FakeRetriever([_hit("c1", "evidence")])
        legacy_skill = MedicalQASkill(client, retriever=retriever, rag_top_k=2)
        registry = build_skill_registry(client, retriever=retriever)
        self.assertIsInstance(registry.get(RouteType.MEDICAL_QA), MedicalQASkill)
        response = legacy_skill.run(_make_request())
        self.assertIn("legacy reply", response.answer)
        self.assertIn("参考资料", response.answer)
        self.assertEqual(retriever.calls, 1)

    def test_15_no_network_used_during_tool_loop(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "evidence")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            InMemorySessionStore(),
            skill_registry=registry,
        )
        with mock.patch.object(
            urllib.request, "urlopen", side_effect=AssertionError("network")
        ) as urlopen:
            agent.handle("u", "s", "请介绍高血压")
        urlopen.assert_not_called()

    def test_16_skill_loop_fallback_records_tool_names(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "evidence")])
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("call_1", "retrieve_general_evidence", {"query": "x"}),
                ToolCall("call_2", "mystery_tool", {"query": "x"}),
            ],
        )
        client = _SequencedModelClient([first])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertTrue(response.metadata["loop_fallback"])
        self.assertIn("retrieve_general_evidence", response.metadata["tool_names_used"])

    def test_17_empty_retriever_returns_loop_fallback_safely(self) -> None:
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=_FakeRetriever([]))
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertNotIn("参考资料", response.answer)
        self.assertIn("ok", response.answer)

    def test_18_no_retriever_provided_returns_missing_dependency(self) -> None:
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("call_1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=None)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertEqual(response.metadata["tool_used"], True)
        self.assertNotIn("参考资料", response.answer)

    def test_19_skill_exception_returns_safe_fallback(self) -> None:
        class _Boom:
            def run(self, *args, **kwargs):
                raise RuntimeError("boom")

        client = _SequencedModelClient([])
        executor = _build_executor(client)
        skill = ToolAssistedMedicalQASkill(client, executor)
        skill.executor = _Boom()
        response = skill.run(_make_request())
        self.assertTrue(response.metadata["loop_fallback"])
        self.assertEqual(response.metadata["loop_error_code"], "execution_error")

    def test_20_session_isolated_between_users(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "evidence")])
        first = ModelReply(content="", tool_calls=[])
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        registry = build_skill_registry(client, retriever=retriever, tool_executor=executor)
        store = InMemorySessionStore()
        agent = MedicalAgentOrchestrator(
            RuleBasedMedicalRouter(),
            MedicalSafetyChecker(),
            store,
            skill_registry=registry,
        )
        agent.handle("u1", "s1", "问题1")
        self.assertEqual(len(store.get_messages("u2", "s2")), 0)

    def test_21_fabricated_source_claim_stripped_when_no_evidence(self) -> None:
        """When the model calls tools but no successful data is returned,
        any "根据指南/检索结果显示/资料表明/文献显示" claim is rewritten to
        a benign phrase and a no-evidence notice is appended."""
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "高血压"})],
        )
        second = ModelReply(content="根据指南，应低盐饮食。资料表明需控制体重。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=_FakeRetriever([]))
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertNotIn("根据指南", response.answer)
        self.assertNotIn("资料表明", response.answer)
        self.assertIn("一般健康知识参考", response.answer)
        self.assertIn("本回答未使用外部检索证据", response.answer)

    def test_22_normal_brackets_preserved_even_without_evidence(self) -> None:
        """Plain bracketed text like 步骤[1] must not be confused with a
        citation even when the tool returned no data."""
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="步骤[1]用于正文编号。")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=_FakeRetriever([]))
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("步骤[1]用于正文编号", response.answer)

    def test_23_no_tool_calls_with_fabricated_claim_is_handled(self) -> None:
        """No tools called but the model reply still contains a fabricated
        source claim — the anti-fabrication rewrite must apply anyway."""
        client = _SequencedModelClient([
            ModelReply(content="根据指南，应低盐饮食。文献显示这能降低血压。"),
        ])
        executor = _build_executor(client)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertNotIn("根据指南", response.answer)
        self.assertNotIn("文献显示", response.answer)
        self.assertIn("一般健康知识参考", response.answer)
        self.assertIn("本回答未使用外部检索证据", response.answer)

    def test_24_no_tool_calls_normal_health_answer_body_unchanged(self) -> None:
        """No tools called, body has no source claim → body text is not
        rewritten, only the no-evidence notice is appended."""
        client = _SequencedModelClient([
            ModelReply(content="多喝水有助于保持水分平衡，规律作息同样重要。"),
        ])
        executor = _build_executor(client)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("多喝水有助于保持水分平衡，规律作息同样重要", response.answer)
        self.assertIn("本回答未使用外部检索证据", response.answer)

    def test_25_normal_brackets_preserved_when_no_tool_calls(self) -> None:
        """Plain bracketed text like 步骤[1] must not be confused with a
        citation when no tools were called either."""
        client = _SequencedModelClient([
            ModelReply(content="步骤[1]用于正文编号。"),
        ])
        executor = _build_executor(client)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("步骤[1]用于正文编号", response.answer)
        self.assertNotIn("[1] ", response.answer)

    def test_26_citation_strips_source_url(self) -> None:
        """Citations use only title/publisher/version/publish_date/section."""
        retriever = _FakeRetriever([_hit("c1", "evidence", title="公开指南")])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="回答")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertIn("[1] 公开指南", response.answer)
        self.assertNotIn("source_url", response.answer)
        self.assertNotIn("http", response.answer)

    def test_27_chunk_text_truncation_via_skill(self) -> None:
        long_text = "B" * 5000
        retriever = _FakeRetriever([_hit("c1", "clinical_guideline", long_text)])
        first = ModelReply(
            content="",
            tool_calls=[ToolCall("c1", "retrieve_general_evidence", {"query": "x"})],
        )
        second = ModelReply(content="ok")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        # The text is in rag_chunks, but the default citation only shows metadata
        self.assertNotIn("B" * 1000, response.answer)

    def test_28_oversized_query_rejected(self) -> None:
        retriever = _FakeRetriever([_hit("c1", "evidence")])
        first = ModelReply(
            content="",
            tool_calls=[
                ToolCall("c1", "retrieve_general_evidence", {"query": "x" * 500})
            ],
        )
        second = ModelReply(content="never")
        client = _SequencedModelClient([first, second])
        executor = _build_executor(client, retriever=retriever)
        skill = ToolAssistedMedicalQASkill(client, executor)
        response = skill.run(_make_request())
        self.assertTrue(response.metadata["loop_fallback"])
        self.assertEqual(response.metadata["loop_error_code"], "loop_override")


if __name__ == "__main__":
    unittest.main()
