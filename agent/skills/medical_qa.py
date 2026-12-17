"""General medical knowledge question answering skill."""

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
    RAGContext,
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


MEDICAL_QA_SYSTEM_PROMPT = (
    "你是健康知识问答助手，只提供一般健康知识参考，不宣称已经确诊，"
    "不能替代医生，也不开具处方。信息不足时建议咨询专业医生。"
    "最终免责声明由系统统一添加，请不要重复输出免责声明。"
)

EMPTY_MODEL_REPLY = "暂时无法生成有效回答，建议重新描述问题，或咨询专业医生。"

RAG_EVIDENCE_PROMPT = (
    "以下内容是本次检索获得的测试证据。你只能依据这些证据回答；"
    "证据不足时必须明确说明证据不足，不得补充证据之外的医学事实。"
    "不要自行生成参考资料、引用编号或链接，引用将由系统统一添加。\n\n"
)
RAG_NO_EVIDENCE_PROMPT = (
    "当前没有检索到可用证据。可以继续提供一般健康知识参考，但必须说明不确定性；"
    "不得声称回答依据了指南、文献或检索资料，也不要生成参考资料、引用编号或链接。"
)

# Stage 8: program-level refusals. These are returned *instead of* a model
# answer, so no parametric treatment plan can reach the user.
NO_EVIDENCE_REFUSAL = (
    "当前知识库没有检索到与该问题相关的可追溯医学证据，因此不能提供具体的治疗方案、"
    "药物、剂量或疗程建议。请携带既往病历和正在使用的药物，咨询相应专科医生或药师。"
)
UNSUPPORTED_CLAIM_REFUSAL = (
    "当前检索到的资料不足以支持该具体治疗或用药结论，因此不能给出药物、剂量或疗程建议。"
    "请咨询医生或药师，结合你的具体情况确定方案。"
)


class MedicalQASkill:
    name = "medical_qa"

    def __init__(
        self,
        model_client: ModelClient,
        retriever: RetrieverProtocol | None = None,
        rag_top_k: int = MAX_CONTEXT_BLOCKS,
        rag_score_threshold: float | None = None,
        rerank_relevance_floor: float | None = RERANK_RELEVANCE_FLOOR,
        context_budget: ContextBudget | None = None,
    ) -> None:
        if isinstance(rag_top_k, bool) or not isinstance(rag_top_k, int) or rag_top_k <= 0:
            raise ValueError("rag_top_k must be a positive integer")
        if rag_score_threshold is not None and (
            isinstance(rag_score_threshold, bool)
            or not isinstance(rag_score_threshold, Real)
        ):
            raise TypeError("rag_score_threshold must be numeric or None")
        self.rerank_relevance_floor = validate_relevance_floor(rerank_relevance_floor)
        self.model_client = model_client
        self.retriever = retriever
        self.rag_top_k = rag_top_k
        self.rag_score_threshold = (
            float(rag_score_threshold) if rag_score_threshold is not None else None
        )
        self.context_budget = context_budget

    def run(self, request: SkillRequest) -> SkillResponse:
        if not isinstance(request, SkillRequest):
            raise TypeError("request must be SkillRequest")

        # vLLM keeps only the first system message; merge all system-level
        # instructions so RAG evidence actually reaches the model.
        system_parts: list[str] = [MEDICAL_QA_SYSTEM_PROMPT]
        memory_message = build_memory_system_message(request.memory_context)
        if memory_message:
            system_parts.append(str(memory_message["content"]))
        rag_context: RAGContext | None = None
        retrieval_error_type: str | None = None
        evidence_texts: list[str] = []
        evidence_status = "no_retriever"
        bounded_hits: list[Any] = []
        # Stage 17B: content-free retrieval/context trace (counts, enums, ms).
        # Never carries question text, evidence text or model output.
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
        sentence_evidence: list[Any] = []
        grounding_claims: list[GroundingClaim] = []
        messages: list[dict[str, Any]] = []
        budget_stats = None

        if self.retriever is not None:
            reranker_applied = False
            hits: list[Any] = []
            retrieval_started = perf_counter()
            try:
                hits, reranker_applied = retrieve_reporting_rerank(
                    self.retriever,
                    request.user_message,
                    # Depth follows the block policy (default 4), so the knob
                    # still means "how many candidates and how many blocks".
                    top_k=self.rag_top_k,
                    score_threshold=self.rag_score_threshold,
                )
                if not isinstance(hits, list):
                    raise TypeError("retriever must return a list")
                bounded_hits = hits[:MAX_CONTEXT_BLOCKS]
                if self.rag_score_threshold is not None:
                    bounded_hits = [
                        hit
                        for hit in bounded_hits
                        if hit.score >= self.rag_score_threshold
                    ]
                if reranker_applied:
                    bounded_hits = filter_below_floor(
                        bounded_hits, self.rerank_relevance_floor
                    )
                evidence_texts = [hit.chunk.text for hit in bounded_hits]
                rag_context = build_rag_context(
                    bounded_hits,
                    self.retriever,
                    max_chars_per_block=PROMPT_EVIDENCE_BLOCK_CHARS,
                )
                evidence_status = "grounded" if rag_context.retrieved_count else "empty"
            except Exception as exc:
                retrieval_error_type = type(exc).__name__
                rag_context = build_rag_context([], self.retriever)
                evidence_texts = []
                bounded_hits = []
                hits = []
                evidence_status = "retrieval_error"
            retrieval_trace["retrieval_elapsed_ms"] = round(
                (perf_counter() - retrieval_started) * 1000.0, 3
            )
            retrieval_trace["candidate_count"] = len(hits)
            retrieval_trace["filtered_count"] = len(bounded_hits)
            if retrieval_error_type is not None:
                retrieval_trace["retrieval_status"] = "error"
            elif not hits:
                retrieval_trace["retrieval_status"] = "empty"
            elif not bounded_hits:
                retrieval_trace["retrieval_status"] = "filtered_empty"
            else:
                retrieval_trace["retrieval_status"] = "ok"

            # Stage 8 L1: with no usable evidence a treatment / dose / diagnosis
            # question is refused before the model is called. Stage 10 extends
            # "no usable evidence" to "hits exist but share no content with the
            # question" on the vector-only (reranker OFF) path.
            if is_high_risk_question(request.user_message) and (
                not rag_context.retrieved_count
                or (
                    not reranker_applied
                    and not has_query_overlap(request.user_message, evidence_texts)
                )
            ):
                retrieval_trace["refusal_reason"] = "no_evidence"
                return self._refusal(
                    NO_EVIDENCE_REFUSAL, rag_context, "refused_no_evidence", retrieval_trace
                )

            # Track the block char cap actually used to build the final model
            # context, so grounding runs against the *truncated* evidence the
            # model saw rather than the raw full chunk text (Stage 13D).
            final_max_chars = PROMPT_EVIDENCE_BLOCK_CHARS

            def build(used_hits: list[Any], max_chars: int):
                nonlocal final_max_chars
                final_max_chars = max_chars
                ctx = build_rag_context(
                    used_hits, self.retriever, max_chars_per_block=max_chars
                )
                parts = list(system_parts)
                parts.append(
                    RAG_EVIDENCE_PROMPT + ctx.evidence_text
                    if ctx.retrieved_count
                    else RAG_NO_EVIDENCE_PROMPT
                )
                msgs: list[dict[str, Any]] = [
                    {"role": MessageRole.SYSTEM.value, "content": "\n\n".join(parts)}
                ]
                msgs.extend(
                    {"role": message.role.value, "content": message.content}
                    for message in request.conversation_history
                )
                msgs.append(
                    {"role": MessageRole.USER.value, "content": request.user_message}
                )
                return msgs, ctx

            context_started = perf_counter()
            budget = (
                self.context_budget if self.context_budget is not None else get_budget()
            )
            if budget is not None and bounded_hits:
                try:
                    fit = fit_evidence(
                        budget,
                        build,
                        bounded_hits,
                        initial_max_chars=PROMPT_EVIDENCE_BLOCK_CHARS,
                        requested_max_tokens=getattr(self.model_client, "max_tokens", None),
                    )
                    messages, rag_context = fit.messages, fit.rag_context
                    bounded_hits = fit.kept_hits
                    evidence_texts = [hit.chunk.text for hit in fit.kept_hits]
                    budget_stats = fit.stats
                except ContextBudgetError:
                    retrieval_trace["refusal_reason"] = "context_budget_exceeded"
                    retrieval_trace["truncation_status"] = "budget_exceeded"
                    return self._refusal(
                        UNSUPPORTED_CLAIM_REFUSAL,
                        rag_context,
                        "context_budget_exceeded",
                        retrieval_trace,
                    )
            else:
                messages, rag_context = build(bounded_hits, PROMPT_EVIDENCE_BLOCK_CHARS)

            # Stage 13D: evidence_texts / sentence_evidence reflect exactly the
            # (deduplicated, truncated) evidence the model saw, so a claim is
            # grounded against model-visible text and evidence_id == citation [n].
            evidence_texts = [
                _truncate_text(hit.chunk.text, final_max_chars) for hit in bounded_hits
            ]
            sentence_evidence = build_sentence_evidence(
                bounded_hits, max_chars_per_block=final_max_chars
            )
            retrieval_trace["context_elapsed_ms"] = round(
                (perf_counter() - context_started) * 1000.0, 3
            )
            retrieval_trace["context_block_count"] = rag_context.retrieved_count
            retrieval_trace["final_retrieved_count"] = len(bounded_hits)
            retrieval_trace["truncation_status"] = truncation_status(
                rag_context.truncation_modes
            )
            if budget_stats is not None and budget_stats.dropped_evidence_count > 0:
                retrieval_trace["truncation_status"] = "budget_dropped"
        else:
            if is_high_risk_question(request.user_message):
                return self._refusal(
                    NO_EVIDENCE_REFUSAL, None, "refused_no_retriever"
                )
            messages = [
                {"role": MessageRole.SYSTEM.value, "content": "\n\n".join(system_parts)}
            ]
            messages.extend(
                {"role": message.role.value, "content": message.content}
                for message in request.conversation_history
            )
            messages.append(
                {"role": MessageRole.USER.value, "content": request.user_message}
            )

        reply = self.model_client.chat(messages)
        answer = reply.content.strip() if reply.content else ""
        if not answer:
            answer = EMPTY_MODEL_REPLY

        metadata: dict[str, Any]
        emitted_citations = 0
        if rag_context is not None:
            answer = sanitize_model_citations(answer)
            if not answer:
                answer = EMPTY_MODEL_REPLY
            grounding = evaluate_answer(
                answer,
                evidence_texts,
                question=request.user_message,
                citation_count=len(rag_context.citations),
            )
            if grounding.should_block():
                log_grounding_decision(self.name, grounding, True)
                retrieval_trace["refusal_reason"] = "unsupported_claim"
                # Enum/ID only: lets a refusal be attributed after the fact
                # without persisting the blocked answer text.
                retrieval_trace["refusal_claims"] = [
                    {"claim_type": item.claim.kind, "status": item.status,
                     "severity": item.claim.severity,
                     "evidence_ids": list(item.matched_evidence_ids)}
                    for item in grounding.assessments
                ]
                answer = (
                    NO_EVIDENCE_REFUSAL
                    if not grounding.has_evidence
                    else UNSUPPORTED_CLAIM_REFUSAL
                )
                evidence_status = "refused_unsupported_claim"
            elif answer != EMPTY_MODEL_REPLY:
                answer = strip_fake_citations(answer, len(rag_context.citations))
                if not rag_context.retrieved_count:
                    evidence_status = "empty"
                answer = append_citations(answer, rag_context.citations)
                emitted_citations = len(rag_context.citations)
                # Stage 13D: expose the structured claim-level grounding result.
                grounding_claims = [
                    GroundingClaim(**record) for record in grounding.to_records()
                ]

            metadata = {
                "rag_used": bool(rag_context.retrieved_count),
                "retrieved_count": rag_context.retrieved_count,
                "citation_count": emitted_citations,
                "retrieval_backend": rag_context.retrieval_backend,
                "retrieval_trace": retrieval_trace,
            }
            if retrieval_error_type is not None:
                metadata["retrieval_error_type"] = retrieval_error_type
            if budget_stats is not None and (
                budget_stats.dropped_evidence_count > 0
                or budget_stats.truncated_evidence_count > 0
            ):
                metadata["context_budget"] = budget_stats.as_dict()
        else:
            metadata = {
                "backend": type(self.model_client).__name__,
                "history_used": bool(request.conversation_history),
            }

        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            metadata=metadata,
            evidence_texts=list(evidence_texts),
            evidence_status=evidence_status,
            grounding_claims=list(grounding_claims),
            sentence_evidence=list(sentence_evidence),
        )

    def _refusal(
        self,
        answer: str,
        rag_context: RAGContext | None,
        status: str,
        trace: dict[str, Any] | None = None,
    ) -> SkillResponse:
        metadata = {
            "rag_used": bool(rag_context.retrieved_count) if rag_context else False,
            "retrieved_count": rag_context.retrieved_count if rag_context else 0,
            "citation_count": 0,
            "retrieval_backend": (
                rag_context.retrieval_backend if rag_context else type(self).__name__
            ),
        }
        if trace is not None:
            metadata["retrieval_trace"] = trace
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            metadata=metadata,
            evidence_texts=[],
            evidence_status=status,
        )
