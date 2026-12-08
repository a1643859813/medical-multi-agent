from __future__ import annotations

import unittest
import urllib.request
from typing import Any
from unittest.mock import patch

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import DIAGNOSIS_BOUNDARY_FALLBACK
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
from agent.skills.medical_qa import (
    EMPTY_MODEL_REPLY,
    RAG_NO_EVIDENCE_PROMPT,
    MedicalQASkill,
)
from rag.schemas import DocumentChunk, SearchHit
from rag.vector_store import InMemoryVectorStore


def make_hit(
    chunk_id: str,
    text: str,
    *,
    title: str = "高血压测试资料",
    publisher: str = "测试发布机构",
    source_url: str = "",
    section_path: list[str] | None = None,
    score: float = 0.9,
    rank: int = 1,
) -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text=text,
            title=title,
            section_path=list(section_path or ["定义"]),
            chunk_index=0,
            char_start=0,
            char_end=len(text),
            metadata={"publisher": publisher, "source_url": source_url},
        ),
        score=score,
        rank=rank,
    )


def make_request(
    message: str = "什么是高血压？",
    *,
    user_id: str = "user-1",
    session_id: str = "session-1",
    history: list[ChatMessage] | None = None,
) -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id=user_id,
        session_id=session_id,
        route_result=RouteResult(RouteType.MEDICAL_QA, 0.9, "一般医疗知识问题"),
        conversation_history=list(history or []),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class FakeRetriever:
    def __init__(
        self,
        hits: list[SearchHit] | None = None,
        error: BaseException | None = None,
        invalid_result: Any | None = None,
    ) -> None:
        self.hits = list(hits or [])
        self.error = error
        self.invalid_result = invalid_result
        self.vector_store = InMemoryVectorStore()
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = None,
        max_chunks_per_document: int | None = None,
    ) -> list[SearchHit]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "max_chunks_per_document": max_chunks_per_document,
            }
        )
        if self.error is not None:
            raise self.error
        if self.invalid_result is not None:
            return self.invalid_result
        return list(self.hits[:top_k])


class SequentialRetriever(FakeRetriever):
    def __init__(self, batches: list[list[SearchHit]]) -> None:
        super().__init__()
        self.batches = [list(batch) for batch in batches]

    def retrieve(self, query: str, top_k: int = 5, score_threshold=None, max_chunks_per_document=None):
        self.calls.append({"query": query, "top_k": top_k, "score_threshold": score_threshold})
        return self.batches.pop(0)[:top_k]


def build_agent(skill: MedicalQASkill, store: InMemorySessionStore | None = None):
    actual_store = store or InMemorySessionStore()
    return (
        MedicalAgentOrchestrator(
            router=RuleBasedMedicalRouter(),
            safety_checker=MedicalSafetyChecker(),
            session_store=actual_store,
            medical_qa_skill=skill,
        ),
        actual_store,
    )


class RAGMedicalQASkillIntegrationTests(unittest.TestCase):
    def test_01_legacy_constructor_still_calls_model_once(self) -> None:
        client = MockModelClient(ModelReply(content="普通回答"))
        response = MedicalQASkill(client).run(make_request())
        self.assertEqual(response.answer, "普通回答")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(len(client.requests[0].messages), 2)

    def test_02_legacy_metadata_is_unchanged(self) -> None:
        client = MockModelClient(ModelReply(content="普通回答"))
        response = MedicalQASkill(client).run(make_request())
        self.assertEqual(
            response.metadata,
            {"backend": "MockModelClient", "history_used": False},
        )

    def test_03_invalid_top_k_is_rejected(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MedicalQASkill(client, rag_top_k=value)  # type: ignore[arg-type]

    def test_04_invalid_score_threshold_is_rejected(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        for value in (True, "0.5"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                MedicalQASkill(client, rag_score_threshold=value)  # type: ignore[arg-type]

    def test_05_retriever_receives_query_top_k_and_threshold(self) -> None:
        retriever = FakeRetriever([make_hit("c1", "证据内容")])
        skill = MedicalQASkill(
            MockModelClient(ModelReply(content="回答")),
            retriever=retriever,
            rag_top_k=2,
            rag_score_threshold=0.42,
        )
        skill.run(make_request("唯一问题"))
        self.assertEqual(
            retriever.calls[0],
            {
                "query": "唯一问题",
                "top_k": 2,
                "score_threshold": 0.42,
                "max_chunks_per_document": None,
            },
        )

    def test_06_evidence_is_merged_into_the_single_system_message(self) -> None:
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client, FakeRetriever([make_hit("c1", "证据正文甲")])).run(make_request())
        messages = client.requests[0].messages
        system_messages = [item for item in messages if item["role"] == "system"]
        self.assertEqual(len(system_messages), 1)
        self.assertIn("健康知识问答助手", system_messages[0]["content"])
        self.assertIn("[证据1]", system_messages[0]["content"])
        self.assertIn("内容：证据正文甲", system_messages[0]["content"])

    def test_07_current_question_appears_once(self) -> None:
        question = "这是本轮唯一问题XYZ"
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client, FakeRetriever([make_hit("c1", "不同的证据")])).run(
            make_request(question)
        )
        contents = [message["content"] for message in client.requests[0].messages]
        self.assertEqual(sum(content.count(question) for content in contents), 1)
        self.assertEqual(client.requests[0].messages[-1], {"role": "user", "content": question})

    def test_08_evidence_order_and_format_follow_hits(self) -> None:
        hits = [
            make_hit("c1", "第一段", title="资料甲", section_path=["章一", "节一"]),
            make_hit("c2", "第二段", title="资料乙", section_path=["章二"], rank=2),
        ]
        client = MockModelClient(ModelReply(content="回答"))
        MedicalQASkill(client, FakeRetriever(hits)).run(make_request())
        context = client.requests[0].messages[0]["content"]
        self.assertLess(context.index("[证据1]"), context.index("[证据2]"))
        self.assertIn("标题：资料甲\n章节：章一 / 节一\n内容：第一段", context)

    def test_09_citations_are_generated_from_search_hits(self) -> None:
        hits = [
            make_hit("c1", "第一段", title="资料甲", publisher="机构甲", section_path=["定义"]),
            make_hit("c2", "第二段", title="资料乙", publisher="机构乙", section_path=["说明"], rank=2),
        ]
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="基于证据的回答")), FakeRetriever(hits)
        ).run(make_request())
        self.assertIn("[1] 资料甲｜机构甲｜定义", response.answer)
        self.assertIn("[2] 资料乙｜机构乙｜说明", response.answer)

    def test_10_real_source_url_is_preserved_by_code(self) -> None:
        hit = make_hit("c1", "证据", source_url="https://example.test/source")
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="回答")), FakeRetriever([hit])
        ).run(make_request())
        self.assertIn("https://example.test/source", response.answer)

    def test_11_empty_source_url_does_not_create_a_link(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="回答")),
            FakeRetriever([make_hit("c1", "证据", source_url="")]),
        ).run(make_request())
        self.assertNotIn("http", response.answer)
        self.assertNotIn("](", response.answer)

    def test_12_duplicate_chunk_is_not_cited_twice(self) -> None:
        hit = make_hit("same", "同一证据")
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="回答")), FakeRetriever([hit, hit])
        ).run(make_request())
        self.assertEqual(response.metadata["retrieved_count"], 1)
        self.assertEqual(response.metadata["citation_count"], 1)
        self.assertNotIn("[2]", response.answer)

    def test_13_rag_metadata_is_small_and_allowlisted(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="模型秘密回答")),
            FakeRetriever([make_hit("c1", "不可进入元数据的证据正文")]),
        ).run(make_request("不可进入元数据的用户问题"))
        # Stage 17B extends the allowlist by exactly one content-free trace key.
        self.assertEqual(
            set(response.metadata),
            {"rag_used", "retrieved_count", "citation_count", "retrieval_backend",
             "retrieval_trace"},
        )
        serialized = repr(response.metadata)
        self.assertNotIn("证据正文", serialized)
        self.assertNotIn("用户问题", serialized)
        self.assertNotIn("模型秘密回答", serialized)

    def test_14_no_hits_use_plain_answer_without_citations(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="普通知识回答")), FakeRetriever([])
        ).run(make_request())
        self.assertEqual(response.answer, "普通知识回答")
        self.assertFalse(response.metadata["rag_used"])
        self.assertEqual(response.metadata["retrieved_count"], 0)
        self.assertEqual(response.metadata["citation_count"], 0)
        self.assertNotIn("参考资料", response.answer)

    def test_15_no_hits_add_an_explicit_no_evidence_instruction(self) -> None:
        client = MockModelClient(ModelReply(content="普通回答"))
        MedicalQASkill(client, FakeRetriever([])).run(make_request())
        system_content = client.requests[0].messages[0]["content"]
        self.assertIn(RAG_NO_EVIDENCE_PROMPT, system_content)
        self.assertIn("不得声称回答依据了指南", system_content)

    def test_16_retriever_exception_degrades_without_error_text(self) -> None:
        private_error = "内部路径和用户症状不得泄露"
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="降级后的普通回答")),
            FakeRetriever(error=RuntimeError(private_error)),
        ).run(make_request())
        self.assertEqual(response.answer, "降级后的普通回答")
        self.assertFalse(response.metadata["rag_used"])
        self.assertEqual(response.metadata["retrieval_error_type"], "RuntimeError")
        self.assertNotIn(private_error, repr(response.metadata))
        self.assertNotIn(private_error, response.answer)

    def test_17_invalid_retriever_result_also_degrades(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="降级回答")),
            FakeRetriever(invalid_result={"not": "hits"}),
        ).run(make_request())
        self.assertEqual(response.answer, "降级回答")
        self.assertEqual(response.metadata["retrieval_error_type"], "TypeError")
        self.assertEqual(response.metadata["retrieved_count"], 0)

    def test_18_empty_model_reply_keeps_fixed_safe_fallback(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="   ")),
            FakeRetriever([make_hit("c1", "证据")]),
        ).run(make_request())
        self.assertEqual(response.answer, EMPTY_MODEL_REPLY)
        self.assertNotIn("参考资料", response.answer)

    def test_19_model_authored_reference_section_is_replaced(self) -> None:
        reply = "回答正文\n\n参考资料：\n[99] 伪造资料｜https://fake.invalid"
        response = MedicalQASkill(
            MockModelClient(ModelReply(content=reply)),
            FakeRetriever([make_hit("c1", "证据", title="真实测试资料")]),
        ).run(make_request())
        self.assertNotIn("伪造资料", response.answer)
        self.assertNotIn("fake.invalid", response.answer)
        self.assertIn("[1] 真实测试资料", response.answer)

    def test_20_model_authored_links_are_removed(self) -> None:
        reply = "可查看[伪造指南](https://fake.invalid/guide)，也可访问 https://bad.invalid/x"
        response = MedicalQASkill(
            MockModelClient(ModelReply(content=reply)), FakeRetriever([make_hit("c1", "证据")])
        ).run(make_request())
        self.assertNotIn("fake.invalid", response.answer)
        self.assertNotIn("bad.invalid", response.answer)
        self.assertIn("伪造指南", response.answer)

    def test_21_history_order_is_preserved_and_evidence_is_not_history(self) -> None:
        history = [
            ChatMessage(MessageRole.USER, "上一轮问题"),
            ChatMessage(MessageRole.ASSISTANT, "上一轮回答"),
        ]
        client = MockModelClient(ModelReply(content="本轮回答"))
        MedicalQASkill(client, FakeRetriever([make_hit("c1", "检索证据")])).run(
            make_request("本轮问题", history=history)
        )
        messages = client.requests[0].messages
        self.assertEqual([item["role"] for item in messages], ["system", "user", "assistant", "user"])
        self.assertIn("[证据1]", messages[0]["content"])
        self.assertEqual(messages[-3]["content"], "上一轮问题")
        self.assertEqual(messages[-1]["content"], "本轮问题")

    def test_22_session_store_saves_only_user_and_final_answer(self) -> None:
        chunk_text = "仅模型上下文可见的完整证据正文"
        client = MockModelClient(ModelReply(content="基于证据的简洁回答"))
        agent, store = build_agent(
            MedicalQASkill(client, FakeRetriever([make_hit("c1", chunk_text)]))
        )
        response = agent.handle("u1", "s1", "什么是高血压？")
        stored = store.get_messages("u1", "s1")
        self.assertEqual(len(stored), 2)
        self.assertEqual(stored[1].content, response.answer)
        self.assertNotIn(chunk_text, "\n".join(item.content for item in stored))

    def test_23_trace_does_not_contain_chunk_or_question(self) -> None:
        chunk_text = "trace不得包含的证据正文"
        question = "什么是高血压？"
        agent, _ = build_agent(
            MedicalQASkill(
                MockModelClient(ModelReply(content="回答")),
                FakeRetriever([make_hit("c1", chunk_text)]),
            )
        )
        response = agent.handle("u1", "s1", question)
        trace_text = repr(response.trace.to_dict())
        self.assertNotIn(chunk_text, trace_text)
        self.assertNotIn(question, trace_text)

    def test_24_output_guard_still_blocks_definitive_diagnosis(self) -> None:
        agent, _ = build_agent(
            MedicalQASkill(
                MockModelClient(ModelReply(content="你已经患有高血压。")),
                FakeRetriever([make_hit("c1", "测试证据")]),
            )
        )
        response = agent.handle("u1", "s1", "什么是高血压？")
        self.assertEqual(response.answer, DIAGNOSIS_BOUNDARY_FALLBACK)
        self.assertIn("output_guard_blocked", response.trace.events)
        self.assertNotIn("参考资料", response.answer)

    def test_25_emergency_precheck_bypasses_retriever_and_model(self) -> None:
        retriever = FakeRetriever([make_hit("c1", "不应使用")])
        client = MockModelClient(ModelReply(content="不应调用"))
        agent, _ = build_agent(MedicalQASkill(client, retriever))
        response = agent.handle("u1", "s1", "我现在完全喘不上气")
        self.assertEqual(response.answer, EMERGENCY_MEDICAL_ALERT)
        self.assertEqual(retriever.calls, [])
        self.assertEqual(client.requests, [])

    def test_26_different_sessions_do_not_share_retrieval_context(self) -> None:
        retriever = SequentialRetriever(
            [
                [make_hit("a", "会话甲证据", title="资料甲")],
                [make_hit("b", "会话乙证据", title="资料乙")],
            ]
        )
        client = MockModelClient(ModelReply(content="回答"))
        agent, store = build_agent(MedicalQASkill(client, retriever))
        first = agent.handle("u1", "s1", "什么是高血压？")
        second = agent.handle("u1", "s2", "什么是高血压？")
        self.assertIn("资料甲", first.answer)
        self.assertNotIn("资料乙", first.answer)
        self.assertIn("资料乙", second.answer)
        self.assertNotIn("资料甲", second.answer)
        self.assertEqual(len(store.get_messages("u1", "s1")), 2)
        self.assertEqual(len(store.get_messages("u1", "s2")), 2)

    def test_27_retrieval_backend_is_recorded_without_content(self) -> None:
        response = MedicalQASkill(
            MockModelClient(ModelReply(content="回答")),
            FakeRetriever([make_hit("c1", "后端测试证据")]),
        ).run(make_request())
        self.assertEqual(response.metadata["retrieval_backend"], "InMemoryVectorStore")
        self.assertNotIn("后端测试证据", repr(response.metadata))

    def test_28_integration_path_performs_no_network_request(self) -> None:
        with patch.object(urllib.request, "urlopen", side_effect=AssertionError("network forbidden")) as mocked:
            response = MedicalQASkill(
                MockModelClient(ModelReply(content="离线回答")),
                FakeRetriever([make_hit("c1", "离线证据")]),
            ).run(make_request())
        self.assertIn("离线回答", response.answer)
        mocked.assert_not_called()

    def test_29_long_evidence_is_bounded_and_citation_is_preserved(self) -> None:
        long_text = "长" * 1200
        client = MockModelClient(ModelReply(content="回答"))
        response = MedicalQASkill(
            client,
            FakeRetriever([
                make_hit("c1", long_text, title="长证据资料", publisher="机构甲")
            ]),
        ).run(make_request())
        system_content = client.requests[0].messages[0]["content"]
        # Stage 17B: block cap is 450 and one character is reserved for "…".
        self.assertIn("长" * 449, system_content)
        self.assertNotIn("长" * 450, system_content)
        self.assertIn("[1] 长证据资料", response.answer)
        self.assertIn("机构甲", response.answer)
        self.assertEqual(response.metadata["retrieved_count"], 1)


if __name__ == "__main__":
    unittest.main()
