"""One explicit registry assembly point for all medical business routes.

The factory preserves its legacy behaviour: when no ``tool_executor`` is
provided, the deterministic ``MedicalQASkill`` is registered for the
medical_qa route, exactly as before. When a ``tool_executor`` is provided,
the ``ToolAssistedMedicalQASkill`` is registered instead and the rest of
the routes continue to use their deterministic skills.
"""

from __future__ import annotations

from ..model_client import ModelClient
from ..rag_context import RetrieverProtocol
from ..schemas import RouteType
from ..tooling.executor import ControlledToolExecutor
from tools.icd10.search import ICD10SearchIndex
from .clinical_guideline import ClinicalGuidelineSkill
from .icd10_lookup import ICD10LookupSkill
from .lifestyle_advice import LifestyleAdviceSkill
from .medical_qa import MedicalQASkill
from .medication_info import MedicationInfoSkill
from .registry import SkillRegistry
from .risk_triage import RiskTriageSkill
from .symptom_collection import SymptomCollectionSkill
from .tool_assisted_qa import ToolAssistedMedicalQASkill


def build_skill_registry(
    model_client: ModelClient,
    retriever: RetrieverProtocol | None = None,
    icd10_index: ICD10SearchIndex | None = None,
    tool_executor: ControlledToolExecutor | None = None,
) -> SkillRegistry:
    if tool_executor is None:
        medical_qa_skill: object = MedicalQASkill(model_client, retriever=retriever)
    else:
        medical_qa_skill = ToolAssistedMedicalQASkill(model_client, tool_executor)
    registry = SkillRegistry()
    for route, skill in (
        (RouteType.MEDICAL_QA, medical_qa_skill),
        (RouteType.SYMPTOM_COLLECTION, SymptomCollectionSkill(model_client)),
        (RouteType.RISK_TRIAGE, RiskTriageSkill(model_client)),
        (RouteType.MEDICATION_INFO, MedicationInfoSkill(model_client)),
        (RouteType.CLINICAL_GUIDELINE, ClinicalGuidelineSkill(model_client, retriever=retriever)),
        (RouteType.LIFESTYLE_ADVICE, LifestyleAdviceSkill(model_client, retriever=retriever)),
        (RouteType.ICD10_LOOKUP, ICD10LookupSkill(icd10_index)),
    ):
        registry.register(route, skill)
    return registry
