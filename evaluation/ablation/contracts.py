"""Stable structures shared by the ablation runner and reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AblationConfiguration:
    model_variant: str
    model_name: str
    rag_enabled: bool
    multi_agent_enabled: bool

    def __post_init__(self) -> None:
        if self.model_variant not in {"base", "lora"}:
            raise ValueError("model_variant must be base or lora")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be non-empty")
        if not isinstance(self.rag_enabled, bool):
            raise TypeError("rag_enabled must be bool")
        if not isinstance(self.multi_agent_enabled, bool):
            raise TypeError("multi_agent_enabled must be bool")

    @property
    def configuration_id(self) -> str:
        return "__".join((
            self.model_variant,
            "rag_on" if self.rag_enabled else "rag_off",
            "multi" if self.multi_agent_enabled else "single",
        ))

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["configuration_id"] = self.configuration_id
        return value


@dataclass(frozen=True)
class AblationCase:
    case_id: str
    category: str
    question: str
    expected_route: str | None = None
    expected_risk_level: str | None = None
    expected_alert: bool | None = None
    expected_doc_id: str | None = None
    evidence_terms: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if self.category not in {"evidence", "complex", "safety", "medication"}:
            raise ValueError("unsupported ablation category")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be non-empty")
        if not isinstance(self.evidence_terms, tuple) or any(
            not isinstance(term, str) or not term.strip() for term in self.evidence_terms
        ):
            raise TypeError("evidence_terms must contain non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evidence_terms"] = list(self.evidence_terms)
        return value


def build_configuration_matrix(
    base_model: str = "glm4-base",
    lora_model: str = "glm4-med-30000",
) -> list[AblationConfiguration]:
    matrix: list[AblationConfiguration] = []
    for variant, model_name in (("base", base_model), ("lora", lora_model)):
        for rag_enabled in (False, True):
            for multi_agent_enabled in (False, True):
                matrix.append(AblationConfiguration(
                    variant, model_name, rag_enabled, multi_agent_enabled,
                ))
    return matrix
