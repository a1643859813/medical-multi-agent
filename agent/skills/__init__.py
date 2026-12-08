"""Skills available to the medical Agent."""

from .base import BaseSkill
from .clinical_guideline import ClinicalGuidelineSkill
from .factory import build_skill_registry
from .icd10_lookup import ICD10LookupSkill
from .lifestyle_advice import LifestyleAdviceSkill
from .medical_qa import MedicalQASkill
from .medication_info import MedicationInfoSkill
from .registry import SkillRegistry
from .risk_triage import RiskTriageSkill
from .symptom_collection import SymptomCollectionSkill
from .tool_assisted_qa import ToolAssistedMedicalQASkill

__all__ = [
    "BaseSkill",
    "ClinicalGuidelineSkill",
    "ICD10LookupSkill",
    "LifestyleAdviceSkill",
    "MedicationInfoSkill",
    "MedicalQASkill",
    "RiskTriageSkill",
    "SkillRegistry",
    "SymptomCollectionSkill",
    "ToolAssistedMedicalQASkill",
    "build_skill_registry",
]
