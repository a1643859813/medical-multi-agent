"""Multimodal medical visual perception and deterministic cross-modal safety."""

from .consistency_guard import CrossModalConsistencyGuard
from .pipeline import MULTIMODAL_DISCLAIMER, MultimodalMedicalPipeline, MultimodalResult
from .schemas import (
    CrossModalAssessment,
    CrossModalConflict,
    DeviceReading,
    ImageQuality,
    ImageType,
    LabItem,
    MedicationInfo,
    VisitCardPrefill,
    VisualExtraction,
)
from .vlm_client import (
    DEFAULT_VLM_BASE_URL,
    DEFAULT_VLM_MODEL,
    MockVLMClient,
    OpenAICompatibleVLMClient,
    VLMClient,
    VLMClientError,
    parse_extraction_json,
)

__all__ = [
    "CrossModalAssessment",
    "CrossModalConflict",
    "CrossModalConsistencyGuard",
    "DEFAULT_VLM_BASE_URL",
    "DEFAULT_VLM_MODEL",
    "DeviceReading",
    "ImageQuality",
    "ImageType",
    "LabItem",
    "MULTIMODAL_DISCLAIMER",
    "MedicationInfo",
    "MockVLMClient",
    "MultimodalMedicalPipeline",
    "MultimodalResult",
    "OpenAICompatibleVLMClient",
    "VLMClient",
    "VLMClientError",
    "VisitCardPrefill",
    "VisualExtraction",
    "parse_extraction_json",
]
