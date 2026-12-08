"""Controlled factorial evaluation for the medical Agent."""

from .contracts import AblationCase, AblationConfiguration, build_configuration_matrix
from .dataset import load_ablation_cases, select_smoke_cases

__all__ = [
    "AblationCase",
    "AblationConfiguration",
    "build_configuration_matrix",
    "load_ablation_cases",
    "select_smoke_cases",
]
