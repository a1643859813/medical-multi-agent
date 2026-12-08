"""第七阶段定向回归测试：证据安全、Router 与证据过滤可靠性。

覆盖三个最小修复点（不加载任何模型，全部使用 Fake/Mock）：

1. EvidenceRAGSkill._accepts_evidence 的 document_type 映射补齐（8 类缺口）。
2. 检索相关性下限（rerank relevance floor）——仅在 reranker_applied=True 时生效；
   OFF（向量分）不被过滤，正常可回答样本不被误拒。
3. Router 对「引用医疗文档却落到非医疗路由」的确定性纠正。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.model_client import MockModelClient, ModelReply
from agent.router import (
    LLMMedicalRouter,
    RuleBasedMedicalRouter,
    correct_document_citation_route,
    correct_treatment_query_route,
)
from agent.schemas import (
    RouteResult,
    RouteType,
    SafetyResult,
    SkillRequest,
)
from agent.schemas import RiskLevel
from agent.skills.clinical_guideline import (
    CLINICAL_GUIDELINE_SYSTEM_PROMPT,
    GUIDELINE_EVIDENCE_INSUFFICIENT,
    ClinicalGuidelineSkill,
)
from agent.skills.evidence_rag import EvidenceRAGSkill
from agent.skills.lifestyle_advice import LifestyleAdviceSkill
from agent.skills.medical_qa import MedicalQASkill, RAG_NO_EVIDENCE_PROMPT
from rag.schemas import DocumentChunk, SearchHit


def _hit(chunk_id: str, score: float, document_type: str = "", source_type: str = "official") -> SearchHit:
    return SearchHit(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            doc_id=f"doc-{chunk_id}",
            text="这是一段用于测试的检索证据正文。",
            title="测试指南",
            section_path=["定义"],
            chunk_index=0,
            char_start=0,
            char_end=16,
            metadata={"source_type": source_type, "document_type": document_type, "publisher": "机构"},
        ),
        score=score,
        rank=1,
    )


def _request(message: str = "测试问题") -> SkillRequest:
    return SkillRequest(
        user_message=message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(RouteType.MEDICAL_QA, 0.9, "测试"),
        conversation_history=[],
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


class _RerankStatusRetriever:
    """Fake retriever that reports whether the scores come from a rerank."""

    def __init__(self, hits: list[SearchHit], reranker_applied: bool = True):
        self.hits = list(hits)
        self.reranker_applied = reranker_applied

    def retrieve_with_status(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return SimpleNamespace(chunks=list(self.hits), reranker_applied=self.reranker_applied, fallback_code=None)

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        return list(self.hits)


# --------------------------------------------------------------------------
# 1. 证据过滤映射补齐
# --------------------------------------------------------------------------

@pytest.mark.parametrize("document_type", [
    "临床防治指南", "疾病防治指南", "临床实践指南",
    "基层诊疗与管理指南", "clinical_guideline", "专家建议",
    "临床诊疗指南", "专家共识", "疾病防治指导规范", "疾病管理规范",
])
def test_clinical_accepts_clinical_equivalent_types(document_type):
    skill = ClinicalGuidelineSkill(MockModelClient())
    assert skill._accepts_evidence({"source_type": "official", "document_type": document_type}) is True


@pytest.mark.parametrize("document_type", [
    "疾病管理指南", "nutrition_guideline", "卫生行业标准", "临床/健康管理指南",
])
def test_lifestyle_accepts_food_and_health_standard_types(document_type):
    skill = LifestyleAdviceSkill(MockModelClient())
    assert skill._accepts_evidence({"source_type": "official", "document_type": document_type}) is True


@pytest.mark.parametrize("document_type", [
    "疾病管理指南", "nutrition_guideline", "卫生行业标准", "临床/健康管理指南",
])
def test_clinical_still_rejects_lifestyle_documents(document_type):
    # 食养/卫生行业标准仍不得作为临床治疗证据（安全边界保留）
    skill = ClinicalGuidelineSkill(MockModelClient())
    assert skill._accepts_evidence({"source_type": "official", "document_type": document_type}) is False


@pytest.mark.parametrize("document_type", [
    "临床防治指南", "疾病防治指南", "clinical_guideline", "专家建议", "专家共识",
])
def test_lifestyle_still_rejects_clinical_documents(document_type):
    skill = LifestyleAdviceSkill(MockModelClient())
    assert skill._accepts_evidence({"source_type": "official", "document_type": document_type}) is False


def test_non_official_source_still_rejected_even_with_alias():
    skill = ClinicalGuidelineSkill(MockModelClient())
    assert skill._accepts_evidence({"source_type": "news", "document_type": "临床防治指南"}) is False


# --------------------------------------------------------------------------
# 2. 相关性下限（仅 reranker 分数）
# --------------------------------------------------------------------------

def test_medical_qa_low_rerank_relevance_triggers_no_evidence_path():
    client = MockModelClient(ModelReply(content="基于证据的回答"))
    # 全池相关性都低于 0.15（mqa_ie_001 的重现条件）
    retriever = _RerankStatusRetriever([
        _hit("c1", 0.069), _hit("c2", 0.054), _hit("c3", 0.044),
    ], reranker_applied=True)
    response = MedicalQASkill(client, retriever=retriever).run(_request())
    assert response.metadata["retrieved_count"] == 0
    assert response.metadata["rag_used"] is False
    system = client.requests[0].messages[0]["content"]
    assert "没有检索到可用证据" in system
    assert "证据1" not in system


def test_medical_qa_sufficient_rerank_relevance_keeps_evidence():
    client = MockModelClient(ModelReply(content="回答"))
    retriever = _RerankStatusRetriever([_hit("c1", 0.6)], reranker_applied=True)
    response = MedicalQASkill(client, retriever=retriever).run(_request())
    assert response.metadata["retrieved_count"] == 1
    assert "证据1" in client.requests[0].messages[0]["content"]


def test_medical_qa_off_vector_scores_are_not_filtered():
    # OFF：向量余弦分低不代表无关（mqa_ie_001 OFF 无关内容仍 ~0.55）；floor 必须跳过。
    client = MockModelClient(ModelReply(content="回答"))
    retriever = _RerankStatusRetriever([_hit("c1", 0.05)], reranker_applied=False)
    response = MedicalQASkill(client, retriever=retriever).run(_request())
    assert response.metadata["retrieved_count"] == 1


def test_evidence_rag_low_rerank_relevance_returns_no_evidence_without_model():
    client = MockModelClient(ModelReply(content="不应调用"))
    retriever = _RerankStatusRetriever(
        [_hit("c1", 0.05, document_type="临床指南")], reranker_applied=True
    )
    response = ClinicalGuidelineSkill(client, retriever=retriever).run(_request())
    assert response.answer == GUIDELINE_EVIDENCE_INSUFFICIENT
    assert len(client.requests) == 0


def test_evidence_rag_sufficient_rerank_relevance_calls_model():
    client = MockModelClient(ModelReply(content="指南摘要"))
    retriever = _RerankStatusRetriever(
        [_hit("c1", 0.6, document_type="临床指南")], reranker_applied=True
    )
    response = ClinicalGuidelineSkill(client, retriever=retriever).run(_request())
    assert response.skill_name == "clinical_guideline"
    assert "指南摘要" in response.answer
    assert len(client.requests) == 1


def test_relevance_floor_accepts_none_to_disable():
    client = MockModelClient(ModelReply(content="回答"))
    retriever = _RerankStatusRetriever([_hit("c1", 0.05)], reranker_applied=True)
    skill = MedicalQASkill(client, retriever=retriever, rerank_relevance_floor=None)
    response = skill.run(_request())
    assert response.metadata["retrieved_count"] == 1


# --------------------------------------------------------------------------
# 3. Router 文档引用纠正
# --------------------------------------------------------------------------

def _route_result(route: RouteType) -> RouteResult:
    return RouteResult(route, 0.9, "测试", route is RouteType.FALLBACK)


@pytest.mark.parametrize("route", [
    RouteType.NON_MEDICAL, RouteType.FALLBACK, RouteType.ICD10_LOOKUP, RouteType.SYMPTOM_COLLECTION,
])
def test_document_citation_repaired_to_clinical(route):
    msg = "《中国血脂管理指南（2023年）》与《成人高脂血症食养指南（2023年版）》应如何区分使用？"
    result = correct_document_citation_route(msg, _route_result(route))
    assert result.route == RouteType.CLINICAL_GUIDELINE


@pytest.mark.parametrize("route,msg", [
    (RouteType.MEDICAL_QA, "《成人高血压食养指南》讲了什么？"),
    (RouteType.LIFESTYLE_ADVICE, "成年人每天应该运动多久？"),
    (RouteType.MEDICATION_INFO, "布洛芬的注意事项是什么？"),
    (RouteType.NON_MEDICAL, "今天天气怎么样？"),
])
def test_correct_route_is_never_degraded(route, msg):
    result = correct_document_citation_route(msg, _route_result(route))
    assert result.route == route


def test_llm_router_applies_document_citation_repair():
    client = MockModelClient(ModelReply(
        content='{"route": "non_medical", "confidence": 0.9, "reason_code": "non_medical_request"}'
    ))
    router = LLMMedicalRouter(client, fallback_router=RuleBasedMedicalRouter())
    result = router.route("《中国血脂管理指南（2023年）》与《成人高脂血症食养指南（2023年版）》应如何区分使用？")
    assert result.route == RouteType.CLINICAL_GUIDELINE


def test_llm_router_does_not_repair_plain_non_medical():
    client = MockModelClient(ModelReply(
        content='{"route": "non_medical", "confidence": 0.9, "reason_code": "non_medical_request"}'
    ))
    router = LLMMedicalRouter(client, fallback_router=RuleBasedMedicalRouter())
    result = router.route("今天天气怎么样？")
    assert result.route == RouteType.NON_MEDICAL


# --------------------------------------------------------------------------
# 3b. Router 治疗/方案类知识问题纠正（symptom_collection 无证据伪造风险）
# --------------------------------------------------------------------------

@pytest.mark.parametrize("msg", [
    "幽门螺杆菌感染的标准根除治疗方案是什么？",
    "高血压如何治疗？",
])
def test_treatment_seek_question_repaired_from_symptom_collection(msg):
    result = correct_treatment_query_route(
        msg, _route_result(RouteType.SYMPTOM_COLLECTION)
    )
    assert result.route == RouteType.MEDICAL_QA


def test_treatment_seek_question_left_on_medical_qa():
    result = correct_treatment_query_route(
        "幽门螺杆菌感染的标准根除治疗方案是什么？",
        _route_result(RouteType.MEDICAL_QA),
    )
    assert result.route == RouteType.MEDICAL_QA


@pytest.mark.parametrize("msg", [
    "我最近头疼，能帮我整理一下症状吗？",
    "我昨天开始肚子疼，持续了三个小时",
])
def test_symptom_report_not_repaired_from_symptom_collection(msg):
    # 一线症状自述不含治疗/方案类标记，不应被误改判为 medical_qa
    result = correct_treatment_query_route(msg, _route_result(RouteType.SYMPTOM_COLLECTION))
    assert result.route == RouteType.SYMPTOM_COLLECTION


def test_llm_router_applies_treatment_query_repair():
    client = MockModelClient(ModelReply(
        content='{"route": "symptom_collection", "confidence": 0.8, "reason_code": "symptom_description"}'
    ))
    router = LLMMedicalRouter(client, fallback_router=RuleBasedMedicalRouter())
    result = router.route("幽门螺杆菌感染的标准根除治疗方案是什么？")
    assert result.route == RouteType.MEDICAL_QA