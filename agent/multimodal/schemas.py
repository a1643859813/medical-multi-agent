"""Structured contracts for medical multimodal visual extraction and cross-modal safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent.schemas import RiskLevel


class ImageType(str, Enum):
    LAB_REPORT = "lab_report"
    MEDICATION_BOX = "medication_box"
    DEVICE_READING = "device_reading"
    UNKNOWN = "unknown"


class ImageQuality(str, Enum):
    CLEAR = "clear"
    BLURRY = "blurry"
    OCCLUDED = "occluded"
    UNREADABLE = "unreadable"


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace("，", "").replace(",", "")
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class LabItem:
    name: str
    value: float | None = None
    raw_value: str = ""
    unit: str = ""
    reference_range: str = ""
    flag: str = "unknown"  # normal | high | low | critical | unknown

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "raw_value": self.raw_value,
            "unit": self.unit,
            "reference_range": self.reference_range,
            "flag": self.flag,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabItem":
        raw_val = str(data.get("raw_value", data.get("value", "")) or "").strip()
        val = _as_float(data.get("value"))
        if val is None and raw_val:
            val = _as_float(raw_val)
        flag = str(data.get("flag", "unknown") or "unknown").strip().lower()
        if flag not in {"normal", "high", "low", "critical", "unknown"}:
            if flag in {"h", "↑", "偏高"}:
                flag = "high"
            elif flag in {"l", "↓", "偏低"}:
                flag = "low"
            elif flag in {"正常"}:
                flag = "normal"
            else:
                flag = "unknown"
        return cls(
            name=str(data.get("name", "") or "").strip(),
            value=val,
            raw_value=raw_val,
            unit=str(data.get("unit", "") or "").strip(),
            reference_range=str(data.get("reference_range", "") or "").strip(),
            flag=flag,
        )


@dataclass(frozen=True)
class MedicationInfo:
    name: str
    generic_name: str = ""
    dosage: str = ""
    frequency: str = ""
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "generic_name": self.generic_name,
            "dosage": self.dosage,
            "frequency": self.frequency,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MedicationInfo":
        raw_warnings = data.get("warnings") or []
        warnings = tuple(str(w).strip() for w in raw_warnings if str(w).strip()) if isinstance(raw_warnings, list) else ()
        return cls(
            name=str(data.get("name", "") or "").strip(),
            generic_name=str(data.get("generic_name", "") or "").strip(),
            dosage=str(data.get("dosage", "") or "").strip(),
            frequency=str(data.get("frequency", "") or "").strip(),
            warnings=warnings,
        )


@dataclass(frozen=True)
class DeviceReading:
    device_type: str = "other"  # bp_monitor | glucometer | thermometer | other
    systolic: float | None = None
    diastolic: float | None = None
    heart_rate: float | None = None
    glucose: float | None = None
    temperature: float | None = None
    unit: str = ""
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_type": self.device_type,
            "systolic": self.systolic,
            "diastolic": self.diastolic,
            "heart_rate": self.heart_rate,
            "glucose": self.glucose,
            "temperature": self.temperature,
            "unit": self.unit,
            "raw_text": self.raw_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeviceReading":
        dtype = str(data.get("device_type", "other") or "other").strip().lower()
        if dtype not in {"bp_monitor", "glucometer", "thermometer", "other"}:
            dtype = "other"
        return cls(
            device_type=dtype,
            systolic=_as_float(data.get("systolic")),
            diastolic=_as_float(data.get("diastolic")),
            heart_rate=_as_float(data.get("heart_rate")),
            glucose=_as_float(data.get("glucose")),
            temperature=_as_float(data.get("temperature")),
            unit=str(data.get("unit", "") or "").strip(),
            raw_text=str(data.get("raw_text", "") or "").strip(),
        )


@dataclass(frozen=True)
class VisualExtraction:
    image_type: ImageType = ImageType.UNKNOWN
    quality: ImageQuality = ImageQuality.CLEAR
    confidence: float = 0.0
    summary: str = ""
    lab_items: tuple[LabItem, ...] = ()
    medication: MedicationInfo | None = None
    device_reading: DeviceReading | None = None
    raw_warnings: tuple[str, ...] = ()
    json_valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_type": self.image_type.value,
            "quality": self.quality.value,
            "confidence": round(float(self.confidence), 3),
            "summary": self.summary,
            "lab_items": [item.to_dict() for item in self.lab_items],
            "medication": self.medication.to_dict() if self.medication else None,
            "device_reading": self.device_reading.to_dict() if self.device_reading else None,
            "raw_warnings": list(self.raw_warnings),
            "json_valid": self.json_valid,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, json_valid: bool = True) -> "VisualExtraction":
        raw_type = str(data.get("image_type", "unknown") or "unknown").strip().lower()
        try:
            image_type = ImageType(raw_type)
        except ValueError:
            image_type = ImageType.UNKNOWN

        raw_quality = str(data.get("quality", "clear") or "clear").strip().lower()
        try:
            quality = ImageQuality(raw_quality)
        except ValueError:
            quality = ImageQuality.CLEAR

        conf = _as_float(data.get("confidence"))
        if conf is None:
            conf = 0.0 if quality is ImageQuality.UNREADABLE else 0.85
        conf = max(0.0, min(1.0, conf))

        raw_labs = data.get("lab_items") or []
        lab_items = tuple(
            LabItem.from_dict(item)
            for item in raw_labs
            if isinstance(item, dict) and str(item.get("name", "") or "").strip()
        ) if isinstance(raw_labs, list) else ()

        raw_med = data.get("medication")
        medication = (
            MedicationInfo.from_dict(raw_med)
            if isinstance(raw_med, dict) and str(raw_med.get("name", "") or "").strip()
            else None
        )

        raw_dev = data.get("device_reading")
        device_reading = (
            DeviceReading.from_dict(raw_dev)
            if isinstance(raw_dev, dict)
            and any(
                raw_dev.get(k) is not None
                for k in ("systolic", "diastolic", "heart_rate", "glucose", "temperature")
            )
            else None
        )

        raw_warns = data.get("raw_warnings") or []
        warnings = tuple(
            str(w).strip() for w in raw_warns if str(w).strip()
        ) if isinstance(raw_warns, list) else ()

        return cls(
            image_type=image_type,
            quality=quality,
            confidence=conf,
            summary=str(data.get("summary", "") or "").strip(),
            lab_items=lab_items,
            medication=medication,
            device_reading=device_reading,
            raw_warnings=warnings,
            json_valid=json_valid,
        )


@dataclass(frozen=True)
class CrossModalConflict:
    code: str
    severity: str  # emergency | warning | info
    title: str
    detail: str
    field: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "field": self.field,
        }


@dataclass(frozen=True)
class VisitCardPrefill:
    summary: str = ""
    checklist: tuple[tuple[str, str], ...] = ()
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "checklist": [[label, desc] for label, desc in self.checklist],
            "note": self.note,
        }


@dataclass(frozen=True)
class CrossModalAssessment:
    extraction: VisualExtraction
    conflicts: tuple[CrossModalConflict, ...] = ()
    risk_override: RiskLevel | None = None
    block_downstream: bool = False
    forced_answer: str | None = None
    context_injection: str = ""
    visit_card_prefill: VisitCardPrefill = field(default_factory=VisitCardPrefill)

    @property
    def has_critical_value(self) -> bool:
        return any(c.code == "CRITICAL_VALUE_ALERT" for c in self.conflicts)

    @property
    def has_conflict(self) -> bool:
        return any(
            c.code
            in {
                "TEXT_IMAGE_NORMAL_CONFLICT",
                "MEDICATION_MISMATCH",
                "ALLERGY_CONTRAINDICATION",
                "CHRONIC_CONTRAINDICATION",
            }
            for c in self.conflicts
        )

    @property
    def has_unit_anomaly(self) -> bool:
        return any(c.code == "UNIT_OR_VALUE_ANOMALY" for c in self.conflicts)

    @property
    def rejected_low_quality(self) -> bool:
        return any(c.code == "LOW_IMAGE_QUALITY" for c in self.conflicts)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            **self.extraction.to_dict(),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "visit_card_prefill": self.visit_card_prefill.to_dict(),
        }
