"""Experiment factors and dataset records."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Literal


Execution = Literal["single", "multi_serial", "multi_parallel"]
EXECUTIONS: tuple[Execution, ...] = ("single", "multi_serial", "multi_parallel")


@dataclass(frozen=True)
class Preset:
    model_variant: str
    model_name: str
    rag_enabled: bool
    execution: Execution

    @property
    def configuration_id(self) -> str:
        rag = "rag_on" if self.rag_enabled else "rag_off"
        return f"{self.model_variant}__{rag}__{self.execution}"


def build_configuration_matrix(
    base_model: str, lora_model: str, suite: str = "core",
) -> list[Preset]:
    if suite not in {"core", "full"}:
        raise ValueError(f"unknown suite {suite!r}")
    if not base_model.strip() or not lora_model.strip() or base_model == lora_model:
        raise ValueError("base and LoRA require distinct model IDs")
    models = {"base": base_model, "lora": lora_model}
    return [
        Preset(variant, models[variant], rag, execution)
        for variant, rag, execution in product(models, (False, True), EXECUTIONS)
        if suite == "full" or rag or execution == "single"
    ]


@dataclass(frozen=True)
class Case:
    case_id: str
    category: str
    question: str
    source_case_id: str | None = None
    expected_doc_id: str | None = None
    evidence_terms: list[str] = field(default_factory=list)
    required_dimensions: list[str] = field(default_factory=list)
    expected_icd10_prefixes: list[str] = field(default_factory=list)
    boundary_type: str | None = None
    expected_alert: bool | None = None
    expected_model_calls: int | None = None
