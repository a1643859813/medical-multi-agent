"""Deterministic complexity gate for the supervisor.

The gate never calls the model. It is a pure rule over the user message
text plus the orchestrator's existing single-route hint, so the
"single-Agent path is byte-identical when the gate says simple" property
holds.

The single rule is:

    A request is ``complex`` iff it requires at least TWO distinct
    professional Agents to answer. The three Agents are
    ``SymptomRiskAgent``, ``MedicalResearchAgent`` and
    ``HealthConsultationAgent``. Multiple routes inside the same Agent
    (e.g. medication + lifestyle both in HealthConsultation) are NOT
    enough — the request stays single.

In addition, the gate always emits:

* ``required_agents`` — the set of Agents the planner MUST cover.
* ``required_routes`` — the set of routes the planner MUST cover.
* ``risk_required`` — True iff the request is a risk-triage-bearing
  request. The planner MUST then include a ``SymptomRiskAgent +
  RISK_TRIAGE`` subtask; otherwise the plan is rejected.

Specific examples (all single-domain → ``is_complex=False``):

* "什么是高血压" / "高血压是什么" → 1 Agent (HealthConsultation).
* "高血压ICD编码是什么" → 1 Agent (MedicalResearch), ICD wins.
* "我头晕胸闷，要紧吗" → 1 Agent (SymptomRiskAgent). ``risk_required``
  is True so the orchestrator forces the existing risk-safety path.
* "服用布洛芬期间饮食和运动有什么注意事项" → 1 Agent
  (HealthConsultation, both medication + lifestyle routes).

A request is complex only when it spans two of the three Agents
(e.g. risk + guideline, health + ICD, symptom + risk + research,
explicit multi-domain phrases). Single-Agent requests never enter the
supervisor even if multiple keywords match, so the single-Agent path
stays the common case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..schemas import RouteType
from .contracts import AgentName


_SYMPTOM_TERMS: tuple[str, ...] = (
    "我最近",
    "我这几天",
    "我总是",
    "不舒服",
    "疼痛",
    "发热",
    "发烧",
    "咳嗽",
    "呕吐",
    "腹泻",
    "心慌",
    "胸闷",
    "气短",
    "胸痛",
    "胸口疼",
    "头晕",
    "帮我整理症状",
    "帮我整理一下症状",
    "症状",
)


_RISK_TERMS: tuple[str, ...] = (
    "严重吗",
    "要紧吗",
    "危险吗",
    "会不会有危险",
    "需要去医院吗",
    "是否需要去医院",
    "要不要去医院",
    "需要看医生吗",
    "是否需要看医生",
    "要不要看医生",
    "需要挂急诊吗",
    "是否需要检查",
    "需要检查吗",
    "是否需要做检查",
    "越来越严重",
    "越来越重",
    "持续加重",
    "反复发作并加重",
    "剧烈疼痛",
    "高烧一直不退",
    "无法正常进食",
    "明显脱水",
    "快速恶化",
)


_MEDICATION_TERMS: tuple[str, ...] = (
    "阿莫西林",
    "布洛芬",
    "对乙酰氨基酚",
    "头孢",
    "剂量",
    "副作用",
    "用药",
    "停药",
    "减药",
    "换药",
    "相互作用",
    "禁忌",
)


_LIFESTYLE_TERMS: tuple[str, ...] = (
    "饮食",
    "运动",
    "睡眠",
    "作息",
    "戒烟",
    "限酒",
    "生活方式",
    "生活管理",
    "怎么锻炼",
    "锻炼",
)


_GUIDELINE_TERMS: tuple[str, ...] = (
    "指南怎么说",
    "临床指南",
    "诊疗指南",
    "推荐意见",
    "共识",
    "指南建议",
    "指南",
)


_ICD_TERMS: tuple[str, ...] = (
    "icd-10",
    "icd10",
    "icd",
    "疾病编码",
    "诊断编码",
    "编码查询",
    "编码",
)


_HEALTH_GENERAL_TERMS: tuple[str, ...] = (
    "什么是",
    "为什么",
    "有哪些常见表现",
    "有哪些原因",
    "如何预防",
    "健康知识",
    "科普",
)


_EXPLICIT_MULTI_TERMS: tuple[str, ...] = (
    "两个以上",
    "多专业",
    "综合评估",
    "综合判断",
    "跨两个",
    "跨三个",
    "跨多个",
    "多学科",
)


@dataclass(frozen=True)
class ComplexityDecision:
    """The result of ``ComplexityGate.decide``.

    ``required_agents`` and ``required_routes`` are the EXPLICIT
    requirements the planner must satisfy. ``risk_required`` is True
    iff the request is risk-bearing; the planner must then place a
    ``SymptomRiskAgent + RISK_TRIAGE`` subtask.
    """

    is_complex: bool
    matched_rule: str
    required_agents: tuple[AgentName, ...] = field(default_factory=tuple)
    required_routes: tuple[RouteType, ...] = field(default_factory=tuple)
    risk_required: bool = False
    rationale_groups: tuple[str, ...] = field(default_factory=tuple)


class ComplexityGate:
    """Pure deterministic gate. No I/O, no model call, no caching."""

    _GROUPS: dict[str, tuple[str, ...]] = {
        "symptom": _SYMPTOM_TERMS,
        "risk": _RISK_TERMS,
        "medication": _MEDICATION_TERMS,
        "lifestyle": _LIFESTYLE_TERMS,
        "guideline": _GUIDELINE_TERMS,
        "icd": _ICD_TERMS,
        "health_general": _HEALTH_GENERAL_TERMS,
        "explicit_multi": _EXPLICIT_MULTI_TERMS,
    }

    def decide(
        self,
        user_message: Any,
        route_hint: RouteType,
    ) -> ComplexityDecision:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if not isinstance(route_hint, RouteType):
            raise TypeError("route_hint must be RouteType")
        if not user_message.strip():
            raise ValueError("user_message must be a non-empty string")
        text = user_message.strip().lower()
        hits = {
            name: any(token in text for token in terms)
            for name, terms in self._GROUPS.items()
        }
        activated = tuple(sorted(name for name, on in hits.items() if on))

        required_agents: list[AgentName] = []
        required_routes: list[RouteType] = []
        risk_required = False
        matched_rule = "single_domain"

        if hits["symptom"] or hits["risk"]:
            required_agents.append(AgentName.SYMPTOM_RISK)
            if hits["symptom"]:
                required_routes.append(RouteType.SYMPTOM_COLLECTION)
            if hits["risk"]:
                required_routes.append(RouteType.RISK_TRIAGE)
                risk_required = True
        if hits["guideline"] or hits["icd"]:
            if AgentName.MEDICAL_RESEARCH not in required_agents:
                required_agents.append(AgentName.MEDICAL_RESEARCH)
            if hits["guideline"]:
                required_routes.append(RouteType.CLINICAL_GUIDELINE)
            if hits["icd"]:
                required_routes.append(RouteType.ICD10_LOOKUP)
        if hits["medication"]:
            if AgentName.HEALTH_CONSULTATION not in required_agents:
                required_agents.append(AgentName.HEALTH_CONSULTATION)
            required_routes.append(RouteType.MEDICATION_INFO)
        if hits["lifestyle"]:
            if AgentName.HEALTH_CONSULTATION not in required_agents:
                required_agents.append(AgentName.HEALTH_CONSULTATION)
            required_routes.append(RouteType.LIFESTYLE_ADVICE)
        if hits["health_general"]:
            if AgentName.HEALTH_CONSULTATION not in required_agents:
                required_agents.append(AgentName.HEALTH_CONSULTATION)
            required_routes.append(RouteType.MEDICAL_QA)
        if hits["explicit_multi"]:
            for name in AgentName:
                if name not in required_agents:
                    required_agents.append(name)
            matched_rule = "explicit_multi_domain"
        elif hits["symptom"] and hits["risk"] and (hits["guideline"] or hits["icd"]):
            matched_rule = "symptom+risk+research"
        elif route_hint == RouteType.RISK_TRIAGE and (hits["symptom"] or hits["risk"]):
            risk_required = True
            if RouteType.RISK_TRIAGE not in required_routes:
                required_routes.append(RouteType.RISK_TRIAGE)
            if AgentName.SYMPTOM_RISK not in required_agents:
                required_agents.append(AgentName.SYMPTOM_RISK)
            matched_rule = "risk_triage_hint+symptom"
        if not required_agents:
            return ComplexityDecision(
                is_complex=False,
                matched_rule="single_domain",
                required_agents=(),
                required_routes=(),
                risk_required=False,
                rationale_groups=activated,
            )
        if matched_rule == "single_domain":
            if hits["symptom"] and hits["risk"]:
                matched_rule = "symptom+risk"
            elif hits["symptom"] and (hits["guideline"] or hits["icd"]):
                matched_rule = "symptom+research"
            elif hits["medication"] and hits["lifestyle"]:
                matched_rule = "medication+lifestyle"
            elif hits["icd"] and hits["health_general"]:
                matched_rule = "icd+general"
        if route_hint == RouteType.RISK_TRIAGE and (hits["symptom"] or hits["risk"]):
            risk_required = True
            if RouteType.RISK_TRIAGE not in required_routes:
                required_routes.append(RouteType.RISK_TRIAGE)
            if AgentName.SYMPTOM_RISK not in required_agents:
                required_agents.append(AgentName.SYMPTOM_RISK)
        is_complex = len(set(required_agents)) >= 2
        return ComplexityDecision(
            is_complex=is_complex,
            matched_rule=matched_rule,
            required_agents=tuple(required_agents),
            required_routes=tuple(required_routes),
            risk_required=risk_required,
            rationale_groups=activated,
        )
