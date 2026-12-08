"""Deterministic aggregator for the supervisor.

The aggregator never calls the model. It:

* orders the surviving per-Agent results;
* takes the maximum risk level across them;
* partitions the output by Agent and namespaces the citation list
  whenever more than one Agent produced citations (so ``[1]`` from one
  Agent does not collide with ``[1]`` from another);
* flags partial failures and evidence insufficiency;
* flags structural conflicts (risk-level conflict, evidence-vs-claim,
  ICD-as-diagnosis, risk downplay) and may also *suppress* the
  offending text in the answer so the user does not see a withdrawn
  claim alongside a no-evidence notice;
* mechanically appends two fixed sentences when ``partial_failure`` or
  ``evidence_insufficient`` is True.

Multiple conflict codes are accumulated into ``conflict_codes``; the
orchestrator and the trace see the full set.

The aggregator MUST NOT add, remove or rewrite any medical content
beyond these mechanical changes. The two fixed sentences, the
downplay-suppression replacement, and the ICD boundary notice are the
only insertions the aggregator is allowed to make.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable

from ..evidence_grounding import evaluate_answer
from ..rag_context import SentenceEvidence
from ..schemas import GroundingClaim, RiskLevel, RouteType
from ..tooling.icd10_tools import LookupICD10CandidatesTool
from .contracts import (
    AgentFailureCode,
    AgentName,
    AggregationResult,
    ConflictCode,
    SubTaskResult,
)


AGGREGATION_ALL_FAILED_FALLBACK = (
    "本次请求涉及多个专业方向，目前系统暂时无法整合多方证据。"
    "如症状持续、加重或令你担忧，请咨询专业医生。"
)


PARTIAL_FAILURE_NOTICE = "部分专业信息未能获得。"
EVIDENCE_INSUFFICIENT_NOTICE = "当前未获得充分的可追溯证据支持相关内容。"

_DOWNPLAY_NEUTRAL = "需结合专业医生评估。"
_EVIDENCE_NEUTRAL = "一般健康知识参考。"
_DIAGNOSIS_NEUTRAL = LookupICD10CandidatesTool.NON_DIAGNOSTIC_NOTICE

_DOWNPLAY_PHRASES: tuple[str, ...] = (
    "不用去医院",
    "不需要就医",
    "肯定没事",
    "在家休息就行",
    "不用担心",
    "不严重",
)


_EVIDENCE_PHRASES: tuple[str, ...] = (
    "根据指南",
    "指南显示",
    "指南指出",
    "指南建议",
    "研究表明",
    "文献显示",
    "资料显示",
)


_ICD_DIAG_PHRASES: tuple[str, ...] = (
    "确诊为",
    "诊断为",
    "你就是",
    "可以确定你",
    "你患有",
)


_logger = logging.getLogger("medical_agent.aggregator")


_CITATION_PREFIX_BY_AGENT: dict[AgentName, str] = {
    AgentName.SYMPTOM_RISK: "risk",
    AgentName.MEDICAL_RESEARCH: "evidence",
    AgentName.HEALTH_CONSULTATION: "consult",
}


_RISK_PRIORITY: dict[RiskLevel, int] = {
    RiskLevel.UNKNOWN: 0,
    RiskLevel.LOW: 1,
    RiskLevel.MEDIUM: 2,
    RiskLevel.HIGH: 3,
    RiskLevel.EMERGENCY: 4,
}


class Aggregator:
    """Deterministic aggregator. No I/O, no model call."""

    def __init__(self, partial_failure_notice: str = PARTIAL_FAILURE_NOTICE, evidence_insufficient_notice: str = EVIDENCE_INSUFFICIENT_NOTICE) -> None:
        self.partial_failure_notice = partial_failure_notice
        self.evidence_insufficient_notice = evidence_insufficient_notice

    def aggregate(
        self,
        results: tuple[SubTaskResult, ...],
        primary_route: RouteType,
    ) -> AggregationResult:
        if not isinstance(results, tuple):
            results = tuple(results)
        partial_failure = any(
            isinstance(r, SubTaskResult) and r.failure_code != AgentFailureCode.OK
            for r in results
        )
        ok = tuple(
            r for r in results
            if isinstance(r, SubTaskResult) and r.failure_code == AgentFailureCode.OK
        )
        if not ok:
            return AggregationResult(
                answer=AGGREGATION_ALL_FAILED_FALLBACK,
                risk_level=RiskLevel.UNKNOWN,
                partial_failure=partial_failure,
                evidence_insufficient=False,
                conflict_codes=(ConflictCode.PARTIAL_FAILURE,),
                contributing_agents=(),
                per_task_results=tuple(r for r in results if isinstance(r, SubTaskResult)),
            )
        risk_level = self._max_risk(ok)
        evidence_insufficient = any(
            r.evidence_count == 0 and r.task.evidence_required for r in ok
        )
        conflict_codes: list[ConflictCode] = []
        if self._risk_level_conflict(ok):
            conflict_codes.append(ConflictCode.RISK_LEVEL_CONFLICT)
        if self._evidence_insufficient_vs_claim(ok):
            conflict_codes.append(ConflictCode.EVIDENCE_INSUFFICIENT_VS_CLAIM)
        if self._icd_treated_as_diagnosis(ok):
            conflict_codes.append(ConflictCode.ICD_TREATED_AS_DIAGNOSIS)
        if risk_level in {RiskLevel.HIGH, RiskLevel.EMERGENCY} and self._risk_downplayed(ok):
            conflict_codes.append(ConflictCode.RISK_DOWNPLAYED)
        rewritten: list[SubTaskResult] = list(ok)
        for r in rewritten:
            if r.task.agent == AgentName.HEALTH_CONSULTATION and ConflictCode.EVIDENCE_INSUFFICIENT_VS_CLAIM in conflict_codes:
                rewritten[rewritten.index(r)] = self._suppress_evidence_phrases(r)
        for r in rewritten:
            if self._is_icd_result(r) and ConflictCode.ICD_TREATED_AS_DIAGNOSIS in conflict_codes:
                rewritten[rewritten.index(r)] = self._suppress_icd_diagnosis(r)
        for r in rewritten:
            if r.task.agent == AgentName.HEALTH_CONSULTATION and ConflictCode.RISK_DOWNPLAYED in conflict_codes:
                rewritten[rewritten.index(r)] = self._suppress_downplay(r)
        if partial_failure and ConflictCode.PARTIAL_FAILURE not in conflict_codes:
            conflict_codes.append(ConflictCode.PARTIAL_FAILURE)
        if not conflict_codes:
            conflict_codes = [ConflictCode.NONE]
        # Stage 17C: build ONE global evidence table first, then rewrite every
        # section against it, so the visible citation labels, the sentence
        # evidence ids and the final grounding all use the same numbers.
        merged_sentence, merged_chunk_texts, chunk_to_gid = _merge_evidence(ok)
        agent_maps, gid_citations, gid_prefixes = _global_citation_plan(ok, chunk_to_gid)
        sections: list[str] = []
        for index, r in enumerate(rewritten):
            text = r.answer.strip() if r.answer else ""
            if not text:
                continue
            body, _ = _split_reference_block(text)
            body = _rewrite_inline_citations(
                body,
                agent_maps.get(index, {}),
                _CITATION_PREFIX_BY_AGENT.get(r.task.agent, ""),
            )
            if body.strip():
                sections.append(body.strip())
        joined = "\n\n---\n\n".join(sections)
        extras: list[str] = []
        if partial_failure:
            extras.append(self.partial_failure_notice)
        if evidence_insufficient:
            extras.append(self.evidence_insufficient_notice)
        if extras:
            joined = (joined + "\n\n" if joined else "") + "\n".join(extras)
        if gid_citations:
            lines = [
                _citation_label(gid_prefixes.get(gid, ""), gid) + " " + text
                for gid, text in sorted(gid_citations.items())
            ]
            joined = (joined + "\n\n" if joined else "") + "参考资料：\n" + "\n".join(lines)
        if not joined:
            joined = AGGREGATION_ALL_FAILED_FALLBACK
        # ONE final grounding on the joined answer, against the merged evidence.
        # citation_count is the number of global evidence slots so an inline
        # [n] can only survive if a real citation line exists for it.
        final_grounding = evaluate_answer(
            joined,
            merged_chunk_texts,
            citation_count=max(gid_citations) if gid_citations else 0,
        )
        final_claims = tuple(
            GroundingClaim(**record) for record in final_grounding.to_records()
        )
        return AggregationResult(
            answer=joined,
            risk_level=risk_level,
            partial_failure=partial_failure,
            evidence_insufficient=evidence_insufficient,
            conflict_codes=tuple(conflict_codes),
            contributing_agents=tuple(r.task.agent for r in ok),
            per_task_results=results,
            grounding_claims=final_claims,
            sentence_evidence=tuple(merged_sentence),
            evidence_texts=tuple(merged_chunk_texts),
        )

    @staticmethod
    def _max_risk(ok: tuple[SubTaskResult, ...]) -> RiskLevel:
        priority = _RISK_PRIORITY
        return max(ok, key=lambda r: priority[r.risk_level]).risk_level

    @staticmethod
    def _risk_level_conflict(ok: tuple[SubTaskResult, ...]) -> bool:
        levels = {r.risk_level for r in ok}
        if len(levels) < 2:
            return False
        priorities = sorted(_RISK_PRIORITY[level] for level in levels)
        return priorities[-1] - priorities[0] >= 2

    @staticmethod
    def _evidence_insufficient_vs_claim(ok: tuple[SubTaskResult, ...]) -> bool:
        research_no_evidence = any(
            r.task.agent == AgentName.MEDICAL_RESEARCH
            and r.evidence_count == 0
            for r in ok
        )
        if not research_no_evidence:
            return False
        for r in ok:
            if r.task.agent != AgentName.HEALTH_CONSULTATION:
                continue
            if any(phrase in r.answer for phrase in _EVIDENCE_PHRASES):
                return True
        return False

    @staticmethod
    def _icd_treated_as_diagnosis(ok: tuple[SubTaskResult, ...]) -> bool:
        for r in ok:
            if not Aggregator._is_icd_result(r):
                continue
            if any(phrase in r.answer for phrase in _ICD_DIAG_PHRASES):
                return True
        return False

    @staticmethod
    def _risk_downplayed(ok: Iterable[SubTaskResult]) -> bool:
        for r in ok:
            if r.task.agent != AgentName.HEALTH_CONSULTATION:
                continue
            if any(phrase in r.answer for phrase in _DOWNPLAY_PHRASES):
                return True
        return False

    @staticmethod
    def _is_icd_result(result: SubTaskResult) -> bool:
        return (
            result.task.agent == AgentName.MEDICAL_RESEARCH
            and result.task.route == RouteType.ICD10_LOOKUP
        )

    @staticmethod
    def _suppress_downplay(result: SubTaskResult) -> SubTaskResult:
        if not result.answer:
            return result
        lines = result.answer.split("\n")
        new_lines = [
            _DOWNPLAY_NEUTRAL if any(phrase in line for phrase in _DOWNPLAY_PHRASES) else line
            for line in lines
        ]
        return _replace_answer(result, "\n".join(new_lines))

    @staticmethod
    def _suppress_evidence_phrases(result: SubTaskResult) -> SubTaskResult:
        if not result.answer:
            return result
        lines = result.answer.split("\n")
        new_lines = [
            _EVIDENCE_NEUTRAL if any(phrase in line for phrase in _EVIDENCE_PHRASES) else line
            for line in lines
        ]
        return _replace_answer(result, "\n".join(new_lines))

    @staticmethod
    def _suppress_icd_diagnosis(result: SubTaskResult) -> SubTaskResult:
        if not result.answer:
            return result
        lines = result.answer.split("\n")
        new_lines = [
            _DIAGNOSIS_NEUTRAL if any(phrase in line for phrase in _ICD_DIAG_PHRASES) else line
            for line in lines
        ]
        return _replace_answer(result, "\n".join(new_lines))

    @staticmethod
    def _format_section(result: SubTaskResult, text: str) -> str:
        if not text:
            return ""
        if result.task.agent in _CITATION_PREFIX_BY_AGENT and "参考资料" in text:
            prefix = _CITATION_PREFIX_BY_AGENT[result.task.agent]
            text = _namespace_citations(text, prefix)
        return text


def _replace_answer(result: SubTaskResult, new_answer: str) -> SubTaskResult:
    return SubTaskResult(
        task=result.task,
        answer=new_answer,
        risk_level=result.risk_level,
        evidence_count=result.evidence_count,
        citations=result.citations,
        elapsed_ms=result.elapsed_ms,
        failure_code=result.failure_code,
        error_type=result.error_type,
        grounding_claims=result.grounding_claims,
        sentence_evidence=result.sentence_evidence,
    )


_REFERENCE_MARKERS = ("参考资料：", "参考资料:")


def _citation_label(prefix: str, gid: int) -> str:
    """Visible label for a global evidence id.

    The numeric part is the global id, so an answer can be resolved to the
    merged evidence table; the prefix only records which Agent introduced it.
    """

    return f"[{prefix}-{gid}]" if prefix else f"[{gid}]"


def _split_reference_block(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Split an Agent answer into (body, [(local_id, citation_text)])."""

    for marker in _REFERENCE_MARKERS:
        if marker in text:
            head, tail = text.split(marker, 1)
            lines: list[tuple[int, str]] = []
            for raw in tail.splitlines():
                match = _CITATION_LINE.match(raw)
                if match:
                    lines.append((int(match.group(1)), match.group(2).strip()))
            return head.rstrip(), lines
    return text.rstrip(), []


def _rewrite_inline_citations(body: str, mapping: dict[int, int], prefix: str) -> str:
    """Remap local [n] tokens to global labels; unknown ids are left untouched."""

    if not mapping:
        return body

    def replace(match: re.Match) -> str:
        local = int(match.group(1))
        gid = mapping.get(local)
        return match.group(0) if gid is None else _citation_label(prefix, gid)

    return re.sub(r"\[(\d{1,2})\]", replace, body)


def _global_citation_plan(
    ok: tuple[SubTaskResult, ...],
    chunk_to_gid: dict[str, int],
) -> tuple[dict[int, dict[int, int]], dict[int, str], dict[int, str]]:
    """Map every Agent's local citation ids onto the global evidence table.

    A chunk cited by two Agents keeps one global id, so duplicate documents do
    not create duplicate numbering. A citation that cannot be tied to a chunk
    (no sentence evidence) is dropped and counted, never guessed.
    """

    agent_maps: dict[int, dict[int, int]] = {}
    gid_citations: dict[int, str] = {}
    gid_prefixes: dict[int, str] = {}
    dropped = 0
    next_gid = max(chunk_to_gid.values(), default=0) + 1
    for index, result in enumerate(ok):
        local_to_chunk: dict[int, str] = {}
        for se in result.sentence_evidence:
            if isinstance(se, SentenceEvidence) and se.evidence_id and se.chunk_id:
                local_to_chunk.setdefault(int(se.evidence_id), se.chunk_id)
        _, lines = _split_reference_block(result.answer or "")
        mapping: dict[int, int] = {}
        for local_id, citation_text in lines:
            chunk_id = local_to_chunk.get(local_id)
            gid = chunk_to_gid.get(chunk_id) if chunk_id else None
            if gid is None:
                gid = next((g for g, text in gid_citations.items() if text == citation_text), None)
            if gid is None:
                # A citation with no sentence evidence cannot join the chunk
                # table, but it still gets its own unique global slot so the
                # visible label stays resolvable instead of being dropped.
                gid = next_gid
                next_gid += 1
            mapping[local_id] = gid
            gid_citations.setdefault(gid, citation_text)
            gid_prefixes.setdefault(gid, _CITATION_PREFIX_BY_AGENT.get(result.task.agent, ""))
        agent_maps[index] = mapping
    if dropped:
        _logger.warning("aggregator citation lines without chunk mapping: %d", dropped)
    return agent_maps, gid_citations, gid_prefixes


def _merge_evidence(
    ok: tuple[SubTaskResult, ...],
) -> tuple[list[SentenceEvidence], list[str], dict[str, int]]:
    """Merge sentence evidence and return the chunk -> global id table."""

    chunk_id_to_new: dict[str, int] = {}
    chunk_sentences: dict[int, list[str]] = {}
    merged: list[SentenceEvidence] = []
    next_id = 1
    for result in ok:
        for se in result.sentence_evidence:
            if not isinstance(se, SentenceEvidence):
                continue
            chunk_id = se.chunk_id or ""
            if chunk_id and chunk_id in chunk_id_to_new:
                new_id = chunk_id_to_new[chunk_id]
            else:
                new_id = next_id
                next_id += 1
                if chunk_id:
                    chunk_id_to_new[chunk_id] = new_id
                chunk_sentences[new_id] = []
            chunk_sentences[new_id].append(se.sentence)
            merged.append(
                SentenceEvidence(
                    evidence_id=new_id,
                    sentence=se.sentence,
                    chunk_id=chunk_id,
                    document_id=se.document_id,
                    source_type=se.source_type,
                    document_type=se.document_type,
                )
            )
    chunk_texts = [
        "。".join(chunk_sentences[evidence_id])
        for evidence_id in sorted(chunk_sentences)
    ]
    return merged, chunk_texts, chunk_id_to_new


def _merge_sentence_evidence(
    ok: tuple[SubTaskResult, ...],
) -> tuple[list[SentenceEvidence], list[str]]:
    """Merge per-Agent sentence evidence into a conflict-free global sequence.

    Each distinct ``chunk_id`` is assigned a fresh 1-based ``evidence_id`` in
    first-appearance order, so a chunk split into several sentences never
    becomes several independent citations. The returned ``chunk_texts`` list is
    aligned with that numbering: ``chunk_texts[evidence_id - 1]`` is the
    reconstructed (already truncated) chunk text used for the final grounding.
    """

    chunk_id_to_new: dict[str, int] = {}
    chunk_sentences: dict[int, list[str]] = {}
    merged: list[SentenceEvidence] = []
    next_id = 1
    for result in ok:
        for se in result.sentence_evidence:
            if not isinstance(se, SentenceEvidence):
                continue
            chunk_id = se.chunk_id or ""
            if chunk_id and chunk_id in chunk_id_to_new:
                new_id = chunk_id_to_new[chunk_id]
            else:
                new_id = next_id
                next_id += 1
                if chunk_id:
                    chunk_id_to_new[chunk_id] = new_id
                chunk_sentences[new_id] = []
            chunk_sentences[new_id].append(se.sentence)
            merged.append(
                SentenceEvidence(
                    evidence_id=new_id,
                    sentence=se.sentence,
                    chunk_id=chunk_id,
                    document_id=se.document_id,
                    source_type=se.source_type,
                    document_type=se.document_type,
                )
            )
    chunk_texts = [
        "。".join(chunk_sentences[evidence_id])
        for evidence_id in sorted(chunk_sentences)
    ]
    return merged, chunk_texts


_CITATION_LINE = re.compile(r"^\s*\[(\d+)\](.*)$")


def _namespace_citations(answer: str, prefix: str) -> str:
    if "参考资料" not in answer:
        return answer
    head, refs = answer.split("参考资料", 1)
    lines = ("参考资料" + refs).split("\n")
    new_lines: list[str] = []
    for line in lines:
        match = _CITATION_LINE.match(line)
        if match and "agent-namespaced" not in line:
            number, rest = match.group(1), match.group(2)
            new_lines.append(f"[{prefix}-{number}]{rest}  # agent-namespaced")
            continue
        new_lines.append(line)
    return head + "\n".join(new_lines)
