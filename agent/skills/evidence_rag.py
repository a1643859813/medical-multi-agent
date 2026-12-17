"""Shared evidence-only RAG workflow for specialised medical skills."""

from __future__ import annotations

from numbers import Real
from time import perf_counter
from typing import Any

from ..context_budget import (
    ContextBudget,
    ContextBudgetError,
    fit_evidence,
    get_budget,
)
from ..evidence_grounding import (
    evaluate_answer,
    has_query_overlap,
    is_high_risk_question,
    log_grounding_decision,
    strip_fake_citations,
)
from ..model_client import ModelClient
from ..rag_context import (
    MAX_CONTEXT_BLOCKS,
    PROMPT_EVIDENCE_BLOCK_CHARS,
    RetrieverProtocol,
    _truncate_text,
    append_citations,
    build_rag_context,
    build_sentence_evidence,
    sanitize_model_citations,
    truncation_status,
)
from ..schemas import GroundingClaim, MessageRole, RiskLevel, SkillRequest, SkillResponse
from .base import build_memory_system_message
from .evidence_gate import (
    RERANK_RELEVANCE_FLOOR,
    filter_below_floor,
    retrieve_reporting_rerank,
    validate_relevance_floor,
)


# Stage-7 audit: map the real-corpus document_type values into the semantic
# categories each Skill already trusts. Aliases are matched by exact (casefold)
# raw value, so they only ever affect documents already tagged that way.
_DOCUMENT_TYPE_ALIASES: dict[str, tuple[str, ...]] = {
    # National Health Commission food-therapy guidelines ("食养指南").
    # They are real, official guideline documents, but their subject matter
    # is dietary / health management, so they are routed to the lifestyle
    # skill rather than presented as clinical treatment evidence.
    "临床/健康管理指南": ("食养", "健康管理指南"),
    # National Health Commission prevention/treatment guidance norms and the
    # Chinese Medical Association hypertension management norm. Both are
    # official clinical management norms; the canonical tag matches the
    # clinical-guideline skill's reviewed "诊疗规范" term.
    "疾病防治指导规范": ("诊疗规范",),
    "疾病管理规范": ("诊疗规范",),
    # --- Stage 7 evidence-filter audit additions ---------------------------
    # Clinical guidelines recorded under alternate/equivalent labels must be
    # accepted by the clinical-guideline skill (previously rejected).
    "临床防治指南": ("临床指南",),        # 糖尿病足/糖尿病肾脏病/乙肝/丙肝 防治指南
    "疾病防治指南": ("临床指南",),        # 中国心血管病一级预防指南
    "临床实践指南": ("诊疗指南",),        # 中国流感治疗与药物预防临床实践指南
    "基层诊疗与管理指南": ("诊疗指南",),  # 中国药物性肝损伤基层诊疗与管理指南
    "clinical_guideline": ("临床指南",),  # 肥胖症诊疗指南（英文标签）
    "专家建议": ("专家共识",),            # 女性抗栓治疗的中国专家建议
    # Food-therapy / nutrition guidelines recorded under neutral labels must
    # be accepted by the lifestyle skill (previously rejected by both).
    "疾病管理指南": ("食养",),            # 脑卒中/高尿酸/肌少症/慢性肾脏病 食养指南
    "nutrition_guideline": ("营养指导",),  # 成人骨质疏松症食养指南
    # Health-industry standards whose content is non-pharmacological health
    # guidance (dietary guidance / community fall prevention).
    "卫生行业标准": ("营养指导", "健康教育"),
}


def _document_type_candidates(document_type: str) -> tuple[str, ...]:
    """Return the raw type plus the explicitly reviewed canonical aliases.

    The raw value is always checked first, so existing metadata that already
    matches an allowlist term keeps working unchanged. Aliases are only
    consulted for the exact reviewed raw values above.
    """

    normalized = document_type.strip().casefold()
    for raw, canonical in _DOCUMENT_TYPE_ALIASES.items():
        if raw.casefold() == normalized:
            return (document_type, *canonical)
    return (document_type,)


class EvidenceRAGSkill:
    name = "evidence_rag"
    system_prompt = ""
    allowed_source_types: frozenset[str] = frozenset()
    allowed_document_type_terms: tuple[str, ...] = ()
    no_evidence_reply = "当前没有检索到可用资料，暂时无法提供基于资料的回答。"
    empty_model_reply = "暂时无法生成可靠回答，请稍后重试或咨询专业人员。"
    # Stage 8: the evidence filter accepted some documents, but the generated
    # treatment claims are not present in them. Keep the refusal explicit.
    unsupported_claim_reply = (
        "当前检索到的资料不足以支持该具体治疗或用药结论，因此不能据此给出药物、剂量或疗程建议。"
        "请咨询医生或药师，结合具体情况确定方案。"
    )

    def __init__(
        self,
        model_client: ModelClient,
        retriever: RetrieverProtocol | None = None,
        rag_top_k: int = 3,
        rag_score_threshold: float | None = None,
        rerank_relevance_floor: float | None = RERANK_RELEVANCE_FLOOR,
        context_budget: ContextBudget | None = None,
    ) -> None:
        if isinstance(rag_top_k, bool) or not isinstance(rag_top_k, int) or rag_top_k <= 0:
            raise ValueError("rag_top_k must be a positive integer")
        if rag_score_threshold is not None and (
            isinstance(rag_score_threshold, bool) or not isinstance(rag_score_threshold, Real)
        ):
            raise TypeError("rag_score_threshold must be numeric or None")
        self.rerank_relevance_floor = validate_relevance_floor(rerank_relevance_floor)
        self.model_client = model_client
        self.retriever = retriever
        self.rag_top_k = rag_top_k
        self.rag_score_threshold = float(rag_score_threshold) if rag_score_threshold is not None else None
        self.context_budget = context_budget

    def run(self, request: SkillRequest) -> SkillResponse:
        if not isinstance(request, SkillRequest):
            raise TypeError("request must be SkillRequest")
        boundary = self.boundary_response(request)
        if boundary is not None:
            return boundary
        error_type: str | None = None
        hits = []
        reranker_applied = False
        sentence_evidence: list[Any] = []
        grounding_claims: list[GroundingClaim] = []
        # Stage 17B: content-free trace (counts, enums, ms); no text.
        retrieval_trace: dict[str, Any] = {
            "retrieval_status": "not_attempted",
            "candidate_count": 0,
            "filtered_count": 0,
            "final_retrieved_count": 0,
            "context_block_count": 0,
            "retrieval_elapsed_ms": 0.0,
            "context_elapsed_ms": 0.0,
            "truncation_status": "none",
            "refusal_reason": "",
        }
        if self.retriever is not None:
            raw_hits: list[Any] = []
            retrieval_started = perf_counter()
            try:
                raw_hits, reranker_applied = retrieve_reporting_rerank(
                    self.retriever,
                    request.user_message,
                    top_k=max(self.rag_top_k * 5, MAX_CONTEXT_BLOCKS),
                    score_threshold=self.rag_score_threshold,
                )
                if not isinstance(raw_hits, list):
                    raise TypeError("retriever must return a list")
                accepted: list[Any] = []
                seen: set[str] = set()
                for item in raw_hits:
                    if not self._accepts_evidence(item.chunk.metadata):
                        continue
                    if item.chunk.chunk_id in seen:
                        continue
                    seen.add(item.chunk.chunk_id)
                    accepted.append(item)
                retrieval_trace["filtered_count"] = len(accepted)
                hits = accepted[:MAX_CONTEXT_BLOCKS]
                if reranker_applied:
                    hits = filter_below_floor(hits, self.rerank_relevance_floor)
            except Exception as exc:
                error_type = type(exc).__name__
                hits = []
            retrieval_trace["retrieval_elapsed_ms"] = round(
                (perf_counter() - retrieval_started) * 1000.0, 3
            )
            retrieval_trace["candidate_count"] = len(raw_hits)
            if error_type is not None:
                retrieval_trace["retrieval_status"] = "error"
            elif not raw_hits:
                retrieval_trace["retrieval_status"] = "empty"
            elif not hits:
                retrieval_trace["retrieval_status"] = "filtered_empty"
            else:
                retrieval_trace["retrieval_status"] = "ok"
        context_started = perf_counter()
        evidence_texts = [hit.chunk.text for hit in hits]
        context = build_rag_context(
            hits,
            self.retriever or self,
            max_chars_per_block=PROMPT_EVIDENCE_BLOCK_CHARS,
        )
        metadata: dict[str, Any] = {
            "rag_used": bool(context.retrieved_count),
            "retrieved_count": context.retrieved_count,
            "citation_count": len(context.citations),
            "retrieval_backend": context.retrieval_backend,
            "retrieval_trace": retrieval_trace,
        }
        if error_type is not None:
            metadata["retrieval_error_type"] = error_type
        if not context.retrieved_count:
            retrieval_trace["refusal_reason"] = "no_evidence"
            retrieval_trace["context_elapsed_ms"] = round(
                (perf_counter() - context_started) * 1000.0, 3
            )
            return SkillResponse(
                answer=self.no_evidence_reply, skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN, metadata=metadata,
                evidence_status="refused_no_evidence",
            )
        # Stage 10 L1 (vector-only): accepted hits that share no content with a
        # high-risk question are not usable evidence.
        if (
            not reranker_applied
            and is_high_risk_question(request.user_message)
            and not has_query_overlap(request.user_message, evidence_texts)
        ):
            metadata["citation_count"] = 0
            retrieval_trace["refusal_reason"] = "no_query_overlap"
            retrieval_trace["context_elapsed_ms"] = round(
                (perf_counter() - context_started) * 1000.0, 3
            )
            return SkillResponse(
                answer=self.no_evidence_reply, skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN, metadata=metadata,
                evidence_status="refused_no_evidence",
            )

        # vLLM 0.6.5's OpenAI chat path keeps only the first system message
        # (verified against the running service); merge all system-level
        # instructions so the evidence actually reaches the model.
        # Track the block char cap actually used for the final model context so
        # grounding runs against the truncated model-visible evidence.
        final_max_chars = PROMPT_EVIDENCE_BLOCK_CHARS

        def build(used_hits: list[Any], max_chars: int):
            nonlocal final_max_chars
            final_max_chars = max_chars
            ctx = build_rag_context(
                used_hits,
                self.retriever or self,
                max_chars_per_block=max_chars,
            )
            parts: list[str] = [self.system_prompt]
            memory_message = build_memory_system_message(request.memory_context)
            if memory_message:
                parts.append(str(memory_message["content"]))
            parts.append(
                "以下是经过来源类型过滤的本地测试证据。只能依据证据总结；证据不足时明确说明。"
                "不要生成参考资料、引用编号或链接，系统会根据实际检索结果追加引用。\n\n"
                + ctx.evidence_text
            )
            msgs: list[dict[str, Any]] = [
                {"role": MessageRole.SYSTEM.value, "content": "\n\n".join(parts)}
            ]
            msgs.extend(
                {"role": message.role.value, "content": message.content}
                for message in request.conversation_history
            )
            msgs.append({"role": MessageRole.USER.value, "content": request.user_message})
            return msgs, ctx

        budget = self.context_budget if self.context_budget is not None else get_budget()
        budget_stats = None
        if budget is not None:
            try:
                fit = fit_evidence(
                    budget,
                    build,
                    hits,
                    initial_max_chars=PROMPT_EVIDENCE_BLOCK_CHARS,
                    requested_max_tokens=getattr(self.model_client, "max_tokens", None),
                )
                messages, context = fit.messages, fit.rag_context
                hits = fit.kept_hits
                evidence_texts = [hit.chunk.text for hit in fit.kept_hits]
                metadata["citation_count"] = len(context.citations)
                budget_stats = fit.stats
            except ContextBudgetError:
                metadata["citation_count"] = 0
                retrieval_trace["refusal_reason"] = "context_budget_exceeded"
                retrieval_trace["truncation_status"] = "budget_exceeded"
                return SkillResponse(
                    answer=self.no_evidence_reply, skill_name=self.name,
                    risk_level=RiskLevel.UNKNOWN, metadata=metadata,
                    evidence_status="context_budget_exceeded",
                )
        else:
            messages, context = build(hits, PROMPT_EVIDENCE_BLOCK_CHARS)

        # Stage 13D: align evidence_texts / sentence_evidence with the exact
        # (deduplicated, truncated) evidence the model saw.
        evidence_texts = [
            _truncate_text(hit.chunk.text, final_max_chars) for hit in hits
        ]
        sentence_evidence = build_sentence_evidence(
            hits, max_chars_per_block=final_max_chars
        )
        retrieval_trace["context_elapsed_ms"] = round(
            (perf_counter() - context_started) * 1000.0, 3
        )
        retrieval_trace["final_retrieved_count"] = len(hits)
        retrieval_trace["context_block_count"] = context.retrieved_count
        retrieval_trace["truncation_status"] = truncation_status(
            context.truncation_modes
        )
        if budget_stats is not None and budget_stats.dropped_evidence_count > 0:
            retrieval_trace["truncation_status"] = "budget_dropped"

        if budget_stats is not None and (
            budget_stats.dropped_evidence_count > 0
            or budget_stats.truncated_evidence_count > 0
        ):
            metadata["context_budget"] = budget_stats.as_dict()

        reply = self.model_client.chat(messages)
        answer = sanitize_model_citations(reply.content.strip() if reply.content else "")
        if not answer:
            return SkillResponse(
                answer=self.empty_model_reply, skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN, metadata=metadata,
                evidence_status="empty_model_reply",
            )
        grounding = evaluate_answer(
            answer,
            evidence_texts,
            question=request.user_message,
            citation_count=len(context.citations),
        )
        if grounding.should_block():
            log_grounding_decision(self.name, grounding, True)
            retrieval_trace["refusal_reason"] = "unsupported_claim"
            retrieval_trace["refusal_claims"] = [
                {"claim_type": item.claim.kind, "status": item.status,
                 "severity": item.claim.severity,
                 "evidence_ids": list(item.matched_evidence_ids)}
                for item in grounding.assessments
            ]
            metadata["citation_count"] = 0
            return SkillResponse(
                answer=self.unsupported_claim_reply, skill_name=self.name,
                risk_level=RiskLevel.UNKNOWN, metadata=metadata,
                evidence_status="refused_unsupported_claim",
            )
        answer = strip_fake_citations(answer, len(context.citations))
        answer = append_citations(answer, context.citations)
        grounding_claims = [
            GroundingClaim(**record) for record in grounding.to_records()
        ]
        return SkillResponse(
            answer=answer, skill_name=self.name, risk_level=RiskLevel.UNKNOWN,
            metadata=metadata, evidence_texts=list(evidence_texts),
            evidence_status="grounded",
            grounding_claims=grounding_claims,
            sentence_evidence=list(sentence_evidence),
        )

    def _accepts_evidence(self, metadata: dict[str, Any]) -> bool:
        """Accept legacy typed evidence or a matching real official document.

        The real corpus uses ``source_type=official`` and keeps the semantic
        category in ``document_type``. ``official`` alone is deliberately not
        sufficient: a news release must not become guideline evidence merely
        because it came from an official domain.

        A small, reviewed alias table normalizes the three real corpus
        document_type values into the semantic categories each Skill already
        trusts. Aliases never bypass the source_type check and never disable
        the raw document_type check.
        """

        source_type = str(metadata.get("source_type", "")).strip().lower()
        if source_type in self.allowed_source_types:
            return True
        if source_type != "official":
            return False
        document_type = str(metadata.get("document_type", "")).strip()
        if not document_type:
            return False
        return any(
            term.casefold() in candidate.casefold()
            for candidate in _document_type_candidates(document_type)
            for term in self.allowed_document_type_terms
        )

    def boundary_response(self, request: SkillRequest) -> SkillResponse | None:
        return None
