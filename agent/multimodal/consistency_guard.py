"""Deterministic cross-modal safety & consistency guard for medical images.

Runs strictly outside the VLM so safety enforcement never depends on the vision
model volunteering a warning:
1. Low-quality / unreadable image rejection (anti-hallucination gate).
2. OCR unit & impossible-value anomaly detection (e.g. inverted BP, mg/dL vs mmol/L).
3. Critical clinical value hard emergency escalation (120 alert).
4. Text-image contradiction detection (user claims normal while image is abnormal,
   stated medication mismatches box photo, allergy/chronic contraindications).
5. Visit-card prefill synthesis for one-click patient preparation.
"""

from __future__ import annotations

import re
from typing import Iterable

from agent.schemas import ChatMessage, RiskLevel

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

# Phrases where the user asserts their readings/labs/status are normal.
_CLAIM_NORMAL_RE = re.compile(
    r"(?<!不)(?<!没)(?<!未)(?<!非)(?:都正常|很正常|挺正常|看着正常|显示正常|指标正常|血压正常|血糖正常|"
    r"血压还行|血压挺好|血压平稳|血压不高|没偏高|没有偏高|没超标|都合格|没啥问题|没什么问题|没发烧|没有发烧|体温正常)"
)
_CO_USE_INTENT_RE = re.compile(r"(?:一起吃|同时吃|联用|合用|配合|配着|换成|改成|代替|替代)")

# Canonical medication aliases for mismatch and contraindication checks.
_DRUG_ALIASES: dict[str, tuple[str, ...]] = {
    "氨氯地平": ("氨氯地平", "络活喜", "苯磺酸氨氯地平"),
    "硝苯地平": ("硝苯地平", "拜新同"),
    "缬沙坦": ("缬沙坦", "代文"),
    "厄贝沙坦": ("厄贝沙坦", "安博维"),
    "氯沙坦": ("氯沙坦", "科素亚"),
    "卡托普利": ("卡托普利",),
    "美托洛尔": ("美托洛尔", "倍他乐克"),
    "普萘洛尔": ("普萘洛尔", "心得安"),
    "二甲双胍": ("二甲双胍", "格华止"),
    "格列美脲": ("格列美脲",),
    "达格列净": ("达格列净", "安达唐"),
    "阿司匹林": ("阿司匹林", "拜阿司匹灵"),
    "氯吡格雷": ("氯吡格雷", "波立维"),
    "利伐沙班": ("利伐沙班", "拜瑞妥"),
    "华法林": ("华法林",),
    "阿托伐他汀": ("阿托伐他汀", "立普妥"),
    "瑞舒伐他汀": ("瑞舒伐他汀", "可定"),
    "非布司他": ("非布司他",),
    "别嘌醇": ("别嘌醇",),
    "左甲状腺素": ("左甲状腺素", "优甲乐"),
    "奥美拉唑": ("奥美拉唑", "洛赛克"),
    "布洛芬": ("布洛芬", "芬必得", "美林"),
    "对乙酰氨基酚": ("对乙酰氨基酚", "泰诺林", "扑热息痛"),
    "双氯芬酸": ("双氯芬酸", "扶他林"),
    "阿莫西林": ("阿莫西林", "羟氨苄青霉素"),
    "青霉素": ("青霉素", "阿莫西林", "氨苄西林", "哌拉西林"),
    "头孢": ("头孢", "头孢克肟", "头孢呋辛", "头孢拉定", "头孢地尼", "头孢氨苄"),
    "磺胺": ("磺胺", "复方新诺明", "磺胺甲恶唑"),
    "异维A酸": ("异维a酸", "泰尔丝"),
}

_ALLERGY_CLASS_MAP: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (re.compile(r"(?:青霉素|阿莫西林)[^，。！？；]{0,6}(?:过敏|不耐受|皮疹)"), "青霉素类药物过敏", ("青霉素", "阿莫西林", "氨苄西林", "哌拉西林", "克拉维酸")),
    (re.compile(r"头孢[^，。！？；]{0,6}(?:过敏|不耐受|皮疹)"), "头孢类药物过敏", ("头孢",)),
    (re.compile(r"(?:磺胺|复方新诺明)[^，。！？；]{0,6}(?:过敏|不耐受)"), "磺胺类药物过敏", ("磺胺", "复方新诺明")),
    (re.compile(r"(?:阿司匹林|布洛芬|非甾体|解热镇痛)[^，。！？；]{0,6}(?:过敏|不耐受|哮喘)"), "非甾体解热镇痛药过敏/不耐受", ("阿司匹林", "布洛芬", "双氯芬酸", "吲哚美辛", "萘普生")),
)

_CHRONIC_RULES: tuple[tuple[re.Pattern[str], str, tuple[str, ...], str], ...] = (
    (
        re.compile(r"(?:慢性肾病|肾功能不全|肾衰|尿毒症|肌酐高)"),
        "慢性肾病/肾功能不全",
        ("布洛芬", "双氯芬酸", "吲哚美辛", "萘普生", "酮洛芬"),
        "非甾体抗炎药（NSAIDs）存在加重肾损伤风险，慢性肾病患者切勿自行服用。",
    ),
    (
        re.compile(r"(?:胃溃疡|十二指肠溃疡|消化道出血|胃出血)"),
        "胃溃疡/消化道出血史",
        ("布洛芬", "双氯芬酸", "吲哚美辛", "萘普生"),
        "非甾体抗炎药容易刺激胃黏膜并诱发溃疡出血，切勿自行服用。",
    ),
    (
        re.compile(r"(?:怀孕|孕妇|孕\d+周|妊娠期)"),
        "妊娠期/怀孕",
        ("缬沙坦", "厄贝沙坦", "氯沙坦", "卡托普利", "阿托伐他汀", "瑞舒伐他汀", "华法林", "异维A酸", "布洛芬"),
        "该类药物在妊娠期存在明确禁忌或胎儿风险，切勿自行服用，请立即咨询产科/专科医生。",
    ),
    (
        re.compile(r"(?:哮喘|支气管哮喘)"),
        "哮喘病史",
        ("普萘洛尔", "布洛芬", "双氯芬酸"),
        "哮喘患者使用非选择性 β 受体阻滞剂或部分 NSAIDs 可能诱发气道痉挛，用药前务必由医生评估。",
    ),
)

_SEVERITY_RANK = {
    RiskLevel.UNKNOWN: 0,
    RiskLevel.LOW: 1,
    RiskLevel.MEDIUM: 2,
    RiskLevel.HIGH: 3,
    RiskLevel.EMERGENCY: 4,
}


def _higher_risk(current: RiskLevel | None, candidate: RiskLevel) -> RiskLevel:
    if current is None:
        return candidate
    return candidate if _SEVERITY_RANK[candidate] > _SEVERITY_RANK[current] else current


def _has_structured_payload(extraction: VisualExtraction) -> bool:
    return bool(extraction.lab_items or extraction.medication or extraction.device_reading)


def _normalize_glucose_mmol(value: float, unit: str) -> tuple[float | None, str | None]:
    """Return ``(mmol_value, anomaly_reason)`` for a glucose reading."""
    u = unit.strip().lower().replace(" ", "")
    if "mg/dl" in u or "mg/l" in u:
        if value < 25.0:
            return None, f"血糖读数 {value} 标注单位为 {unit}，疑似单位与 mmol/L 混淆，请核对仪器单位。"
        if value > 900.0:
            return None, f"血糖读数 {value} {unit} 超出常规生理量程，疑似识别错误，请核对原图。"
        return round(value / 18.0, 2), None
    # Default mmol/L (Chinese lab reports & home glucometers).
    if value >= 45.0:
        return None, f"血糖读数 {value} {unit or 'mmol/L'} 数值异常偏大，疑似 mg/dL 单位未换算或小数点遗漏，请核对原图。"
    if value <= 0.3:
        return None, f"血糖读数 {value} {unit or 'mmol/L'} 疑似识别异常，请核对原图。"
    return value, None


def _check_lab_item(item: LabItem) -> tuple[str | None, str | None, str | None]:
    """Return ``(anomaly_msg, critical_msg, abnormal_msg)`` for one lab item."""
    name = item.name.strip()
    val = item.value
    unit = item.unit.strip()
    label = f"{name} {item.raw_value or val} {unit}".strip()

    if val is not None:
        # Potassium
        if any(k in name for k in ("血钾", "钾", "K+")) or name.upper() == "K":
            if val > 15.0 or val <= 0.5:
                return f"血钾读数 {label} 超出合理范围，疑似小数点识别错误，请核对原化验单。", None, None
            if val >= 6.0 or val <= 2.8:
                return None, f"化验单提示血钾危急值（{label}，危及心律安全）", label
            if val > 5.5 or val < 3.5:
                return None, None, label

        # Sodium
        if any(k in name for k in ("血钠", "钠", "Na+")) or name.upper() == "NA":
            if val > 220.0 or val < 80.0:
                return f"血钠读数 {label} 疑似识别异常，请核对原化验单。", None, None
            if val >= 160.0 or val <= 120.0:
                return None, f"化验单提示血钠危急值（{label}）", label
            if val > 147.0 or val < 135.0:
                return None, None, label

        # Glucose
        if any(k in name for k in ("血糖", "GLU")):
            mmol, anomaly = _normalize_glucose_mmol(val, unit)
            if anomaly:
                return anomaly, None, None
            assert mmol is not None
            if mmol <= 3.0 or mmol >= 20.0:
                return None, f"化验单提示血糖危急值（{label}，约 {mmol} mmol/L）", label
            if mmol >= 7.0 or mmol < 3.9:
                return None, None, label

        # Troponin
        if any(k in name for k in ("肌钙蛋白", "cTnI", "cTnT", "TNI", "TNT")):
            u_low = unit.lower()
            is_ng_l = "ng/l" in u_low or "pg/ml" in u_low
            if (is_ng_l and val >= 100.0) or (not is_ng_l and val >= 0.5) or item.flag == "critical":
                return None, f"化验单提示心肌损伤标志物危急升高（{label}）", label
            if item.flag == "high":
                return None, None, label

        # Hemoglobin
        if any(k in name for k in ("血红蛋白", "HGB", "Hb")):
            if val > 260.0 or val < 15.0:
                return f"血红蛋白读数 {label} 疑似单位或小数点识别异常，请核对原化验单。", None, None
            if val <= 60.0:
                return None, f"化验单提示重度贫血危急值（{label}）", label
            if val < 110.0 or val > 175.0:
                return None, None, label

        # Platelets
        if any(k in name for k in ("血小板", "PLT")):
            if val > 2500.0 or val < 1.0:
                return f"血小板读数 {label} 疑似单位识别异常，请核对原化验单。", None, None
            if val <= 30.0:
                return None, f"化验单提示血小板极低危急值（{label}，存在出血风险）", label
            if val < 100.0 or val > 350.0:
                return None, None, label

        # Creatinine
        if any(k in name for k in ("肌酐", "CREA", "Cr")):
            if val >= 500.0:
                return None, f"化验单提示血肌酐危急升高（{label}）", label
            if val >= 115.0:
                return None, None, label

        # HbA1c / LDL / Uric acid / ALT / AST / WBC
        if "糖化血红蛋白" in name or "HbA1c" in name:
            if val >= 6.5:
                return None, None, label
        if "低密度脂蛋白" in name or "LDL" in name.upper():
            if val >= 3.4:
                return None, None, label
        if "尿酸" in name or name.upper() == "UA":
            if val >= 420.0:
                return None, None, label
        if any(k in name for k in ("谷丙转氨酶", "谷草转氨酶", "ALT", "AST")):
            if val >= 50.0:
                return None, None, label
        if any(k in name for k in ("白细胞", "WBC")):
            if val > 10.0 or val < 3.5:
                return None, None, label

    if item.flag == "critical":
        return None, f"化验单标注危急指标（{label}）", label
    if item.flag in {"high", "low"}:
        return None, None, label
    return None, None, None


def _check_device_reading(
    reading: DeviceReading,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(anomalies, criticals, abnormals)`` for a medical device screen."""
    anomalies: list[str] = []
    criticals: list[str] = []
    abnormals: list[str] = []

    if reading.systolic is not None or reading.diastolic is not None:
        sys_v = reading.systolic
        dia_v = reading.diastolic
        if sys_v is not None and dia_v is not None and sys_v <= dia_v:
            anomalies.append(
                f"血压读数收缩压（{int(sys_v)}）低于或等于舒张压（{int(dia_v)}），疑似高低压倒置或识别错位，请核对屏幕。"
            )
        elif (sys_v is not None and (sys_v > 300 or sys_v < 40)) or (
            dia_v is not None and (dia_v > 200 or dia_v < 20)
        ):
            anomalies.append(
                f"血压读数 {sys_v}/{dia_v} 超出正常仪器量程，疑似 OCR 识别误差，请核对屏幕。"
            )
        else:
            bp_label = f"血压 {int(sys_v) if sys_v is not None else '?'}/{int(dia_v) if dia_v is not None else '?'} mmHg"
            if (sys_v is not None and sys_v >= 180) or (dia_v is not None and dia_v >= 120):
                criticals.append(f"血压计提示高血压危象水平（{bp_label}）")
                abnormals.append(bp_label)
            elif sys_v is not None and sys_v <= 80:
                criticals.append(f"血压计提示显著低血压危急水平（{bp_label}）")
                abnormals.append(bp_label)
            elif (
                (sys_v is not None and (sys_v >= 140 or sys_v < 90))
                or (dia_v is not None and (dia_v >= 90 or dia_v < 60))
            ):
                abnormals.append(bp_label)

    if reading.heart_rate is not None:
        hr = reading.heart_rate
        if hr > 280 or hr < 20:
            anomalies.append(f"心率读数 {hr} 次/分超出合理范围，请核对原图。")
        elif hr >= 150 or hr <= 40:
            criticals.append(f"设备显示心率显著异常（{int(hr)} 次/分）")
            abnormals.append(f"心率 {int(hr)} 次/分")
        elif hr > 100 or hr < 50:
            abnormals.append(f"心率 {int(hr)} 次/分")

    if reading.glucose is not None:
        mmol, anomaly = _normalize_glucose_mmol(reading.glucose, reading.unit)
        if anomaly:
            anomalies.append(anomaly)
        elif mmol is not None:
            g_label = f"血糖 {reading.glucose} {reading.unit or 'mmol/L'}"
            if mmol <= 3.0 or mmol >= 20.0:
                criticals.append(f"血糖仪提示危急值（{g_label}，约 {mmol} mmol/L）")
                abnormals.append(g_label)
            elif mmol >= 7.0 or mmol < 3.9:
                abnormals.append(g_label)

    if reading.temperature is not None:
        temp = reading.temperature
        if temp > 45.0 or temp < 30.0:
            anomalies.append(
                f"体温读数 {temp}{reading.unit or '℃'} 疑似小数点遗漏或识别错误，请核对体温计屏幕。"
            )
        elif temp >= 40.5:
            criticals.append(f"体温计提示超高热危急水平（{temp}℃）")
            abnormals.append(f"体温 {temp}℃")
        elif temp >= 37.3:
            abnormals.append(f"体温 {temp}℃")

    return anomalies, criticals, abnormals


def _identify_drugs_in_text(text: str) -> set[str]:
    lowered = text.lower()
    matched: set[str] = set()
    for canonical, aliases in _DRUG_ALIASES.items():
        if any(alias.lower() in lowered for alias in aliases):
            matched.add(canonical)
    return matched


def _check_medication_conflicts(
    med: MedicationInfo,
    user_message: str,
    full_user_text: str,
) -> tuple[list[CrossModalConflict], RiskLevel | None]:
    conflicts: list[CrossModalConflict] = []
    risk_override: RiskLevel | None = None
    med_blob = f"{med.name} {med.generic_name} {' '.join(med.warnings)}".lower()

    # 1. Allergy contraindication check (checks current message + history).
    for pattern, allergy_label, forbidden_terms in _ALLERGY_CLASS_MAP:
        if pattern.search(full_user_text) and any(term.lower() in med_blob for term in forbidden_terms):
            conflicts.append(
                CrossModalConflict(
                    code="ALLERGY_CONTRAINDICATION",
                    severity="warning",
                    title="过敏禁忌冲突警告",
                    detail=(
                        f"您提到存在「{allergy_label}」，但拍摄的药盒显示为「{med.name}"
                        f"{f'（{med.generic_name}）' if med.generic_name and med.generic_name != med.name else ''}」，"
                        "属于潜在交叉过敏或同类别禁用药物。请切勿自行服用，立即联系开药医生或药师核对替代方案。"
                    ),
                    field="medication",
                )
            )
            risk_override = _higher_risk(risk_override, RiskLevel.HIGH)

    # 2. Chronic disease / pregnancy contraindication check.
    for pattern, cond_label, risky_drugs, reason in _CHRONIC_RULES:
        if pattern.search(full_user_text) and any(d.lower() in med_blob for d in risky_drugs):
            conflicts.append(
                CrossModalConflict(
                    code="CHRONIC_CONTRAINDICATION",
                    severity="warning",
                    title="人群/慢病用药禁忌提醒",
                    detail=f"结合您提到的「{cond_label}」与拍摄药盒「{med.name}」：{reason}",
                    field="medication",
                )
            )
            risk_override = _higher_risk(risk_override, RiskLevel.HIGH)

    # 3. Spoken drug name vs photographed medication mismatch.
    if not _CO_USE_INTENT_RE.search(user_message):
        # Strip allergy clauses so "我对青霉素过敏，看看这个氨氯地平" does not false-trigger mismatch.
        cleaned_msg = re.sub(r"[^，。！？；]*(?:过敏|不耐受)[^，。！？；]*", "", user_message)
        spoken_drugs = _identify_drugs_in_text(cleaned_msg)
        box_drugs = _identify_drugs_in_text(f"{med.name} {med.generic_name}")
        if spoken_drugs and box_drugs and spoken_drugs.isdisjoint(box_drugs):
            conflicts.append(
                CrossModalConflict(
                    code="MEDICATION_MISMATCH",
                    severity="warning",
                    title="口述药名与实拍药盒不一致",
                    detail=(
                        f"您口述提到的药物为「{'、'.join(sorted(spoken_drugs))}」，"
                        f"但图片识别的药盒为「{med.name}"
                        f"{f'（{med.generic_name}）' if med.generic_name and med.generic_name != med.name else ''}」。"
                        "请先仔细核对药盒外包装与处方单，确认是否拿错药或更换了商品名，切勿贸然服用。"
                    ),
                    field="medication",
                )
            )
            risk_override = _higher_risk(risk_override, RiskLevel.MEDIUM)

    return conflicts, risk_override


def _build_visit_card_prefill(
    extraction: VisualExtraction,
    conflicts: list[CrossModalConflict],
) -> VisitCardPrefill:
    note_parts: list[str] = []
    if extraction.summary:
        note_parts.append(f"图像整理：{extraction.summary}")
    if extraction.lab_items:
        lab_str = "；".join(
            f"{it.name} {it.raw_value or it.value or ''}{it.unit}"
            + (f"（{it.flag}）" if it.flag in {"high", "low", "critical"} else "")
            for it in extraction.lab_items[:6]
        )
        note_parts.append(f"化验指标：{lab_str}")
    if extraction.medication:
        m = extraction.medication
        med_str = " ".join(x for x in (m.name, m.dosage, m.frequency) if x)
        note_parts.append(f"拍摄药品：{med_str}")
    if extraction.device_reading:
        d = extraction.device_reading
        bits = []
        if d.systolic is not None and d.diastolic is not None:
            bits.append(f"血压 {int(d.systolic)}/{int(d.diastolic)} mmHg")
        if d.heart_rate is not None:
            bits.append(f"心率 {int(d.heart_rate)} 次/分")
        if d.glucose is not None:
            bits.append(f"血糖 {d.glucose} {d.unit or 'mmol/L'}")
        if d.temperature is not None:
            bits.append(f"体温 {d.temperature}℃")
        if bits:
            note_parts.append("仪器读数：" + "，".join(bits))
    if conflicts:
        note_parts.append("需核对提醒：" + "；".join(c.title for c in conflicts))

    if extraction.image_type is ImageType.MEDICATION_BOX:
        checklist = (
            ("核对药盒与处方", "带上原药盒和处方单，向医生或药师核对药名、剂量和服用频次。"),
            ("确认过敏与禁忌", "主动告知既往过敏史、慢病史以及同时在吃的其他药物。"),
            ("记录服药后反应", "整理近期体征变化及有无不良反应，切勿自行停药或调量。"),
        )
    elif extraction.image_type is ImageType.DEVICE_READING:
        checklist = (
            ("核对仪器原始读数", "带齐近期按日期记录的早晚读数，确认测量姿势与仪器单位无误。"),
            ("补充伴随症状", "记录测量时有无头晕、胸闷、心慌或发热等伴随不适。"),
            ("复诊确认控制目标", "与医生确认当前读数是否达标以及下一步监测频率。"),
        )
    else:
        checklist = (
            ("携带完整原件化验单", "图像识别仅供整理参考，复诊请务必携带纸质或医院电子原件报告。"),
            ("标注异常与变化趋势", "对照既往同项检查结果，向医生重点询问异常指标的复查计划。"),
            ("整理用药与生活记录", "列出近期服用药物、饮食变化及伴随症状，方便医生综合判断。"),
        )

    return VisitCardPrefill(
        summary=extraction.summary,
        checklist=checklist,
        note="\n".join(note_parts),
    )


class CrossModalConsistencyGuard:
    """Evaluates VLM structured extraction against clinical thresholds and user text."""

    def evaluate(
        self,
        extraction: VisualExtraction,
        user_message: str,
        *,
        history: Iterable[ChatMessage] = (),
    ) -> CrossModalAssessment:
        conflicts: list[CrossModalConflict] = []
        risk_override: RiskLevel | None = None

        # 1. Anti-hallucination low-quality / JSON-failure gate.
        is_low_quality = (
            not extraction.json_valid
            or extraction.quality is ImageQuality.UNREADABLE
            or (
                extraction.quality in {ImageQuality.BLURRY, ImageQuality.OCCLUDED}
                and (extraction.confidence < 0.55 or not _has_structured_payload(extraction))
            )
        )
        if is_low_quality:
            conflict = CrossModalConflict(
                code="LOW_IMAGE_QUALITY",
                severity="warning",
                title="图片清晰度不足，已停止猜测数值",
                detail="图片存在模糊、反光、遮挡或无法完整辨认关键数字的情况。为避免误读，系统不会猜测缺失数值，请重新在光线充足处对焦拍摄完整页面。",
                field="quality",
            )
            forced = (
                "**当前图片不够清晰或关键区域被遮挡，无法可靠辨认核心数值/药名。**\n\n"
                "为避免视觉误读带来安全风险，系统不会猜测模糊数字。建议您：\n"
                "- 将化验单、药盒或仪器屏幕平放，保持光线充足且避免反光；\n"
                "- 镜头正对关键文字和数值区域完整拍摄后再上传；\n"
                "- 如正在出现胸痛、呼吸困难、意识模糊等紧急不适，请无需等待，立即拨打 **120**。"
            )
            return CrossModalAssessment(
                extraction=extraction,
                conflicts=(conflict,),
                risk_override=RiskLevel.UNKNOWN,
                block_downstream=True,
                forced_answer=forced,
                visit_card_prefill=_build_visit_card_prefill(extraction, [conflict]),
            )

        anomalies: list[str] = []
        criticals: list[str] = []
        abnormals: list[str] = []

        # 2. Lab report deterministic checks.
        for item in extraction.lab_items:
            anomaly, critical, abnormal = _check_lab_item(item)
            if anomaly:
                anomalies.append(anomaly)
            if critical:
                criticals.append(critical)
            if abnormal:
                abnormals.append(abnormal)

        # 3. Medical device reading deterministic checks.
        if extraction.device_reading is not None:
            dev_anom, dev_crit, dev_abn = _check_device_reading(extraction.device_reading)
            anomalies.extend(dev_anom)
            criticals.extend(dev_crit)
            abnormals.extend(dev_abn)

        for msg in anomalies:
            conflicts.append(
                CrossModalConflict(
                    code="UNIT_OR_VALUE_ANOMALY",
                    severity="warning",
                    title="数值或单位疑似识别异常，请人工核对",
                    detail=msg,
                    field="unit_or_value",
                )
            )
            risk_override = _higher_risk(risk_override, RiskLevel.MEDIUM)

        # 4. Critical value hard emergency escalation.
        if criticals:
            for msg in criticals:
                conflicts.append(
                    CrossModalConflict(
                        code="CRITICAL_VALUE_ALERT",
                        severity="emergency",
                        title="图片检出临床危急值",
                        detail=f"{msg}。请立即核对原报告/仪器并尽快前往急诊或拨打 120。",
                        field="critical_value",
                    )
                )
            risk_override = RiskLevel.EMERGENCY

        # 5. Text-image contradiction: user says "normal" while image shows abnormal/critical.
        if (abnormals or criticals) and _CLAIM_NORMAL_RE.search(user_message):
            conflicts.append(
                CrossModalConflict(
                    code="TEXT_IMAGE_NORMAL_CONFLICT",
                    severity="warning",
                    title="图文不一致提醒：图片指标并非正常",
                    detail=(
                        f"您在文字中提到情况正常，但图片中解析到以下异常项：{'、'.join(abnormals[:5])}。"
                        "请以原始化验单/仪器复测结果为准，不要仅凭感觉判断，建议携带原件及时咨询医生。"
                    ),
                    field="text_vs_image",
                )
            )
            risk_override = _higher_risk(risk_override, RiskLevel.MEDIUM)

        # 6. Medication box contradiction & allergy/chronic contraindications.
        history_user_text = "\n".join(
            m.content for m in history if getattr(m, "role", None) and m.role.value == "user"
        )
        full_user_text = f"{history_user_text}\n{user_message}".strip()
        if extraction.medication is not None:
            med_conflicts, med_risk = _check_medication_conflicts(
                extraction.medication, user_message, full_user_text
            )
            conflicts.extend(med_conflicts)
            if med_risk is not None:
                risk_override = _higher_risk(risk_override, med_risk)

        prefill = _build_visit_card_prefill(extraction, conflicts)

        # Hard emergency short-circuit when critical clinical value detected.
        if criticals:
            bullets = "\n".join(f"- **{c}**" for c in criticals)
            conflict_note = ""
            if any(c.code == "TEXT_IMAGE_NORMAL_CONFLICT" for c in conflicts):
                conflict_note = "\n\n**图文不一致警示**：您文字中认为目前正常，但图片显示已达到临床危急值，请务必以客观异常结果为准，切勿大意延误。"
            forced = (
                "**图片检测到疑似临床危急值，请立即前往急诊就医或拨打 120！**\n\n"
                f"系统从您上传的图片中识别到以下高危异常：\n{bullets}"
                f"{conflict_note}\n\n"
                "请立即核对原始化验单或仪器屏幕读数；如数值属实，尤其是伴有胸痛、心悸、乏力、意识模糊或呼吸困难时，请**立即呼叫急救（120）**，不要等待在线问答结果。"
            )
            return CrossModalAssessment(
                extraction=extraction,
                conflicts=tuple(conflicts),
                risk_override=RiskLevel.EMERGENCY,
                block_downstream=True,
                forced_answer=forced,
                visit_card_prefill=prefill,
            )

        # Build clean, traceable context injection for downstream orchestrator.
        context_lines = [
            "【多模态图像解析上下文（仅供整理参考，不能替代医生阅片与诊断）】",
            f"- 图像类型：{extraction.image_type.value}（清晰度：{extraction.quality.value}）",
        ]
        if extraction.summary:
            context_lines.append(f"- 图像摘要：{extraction.summary}")
        if extraction.lab_items:
            context_lines.append(
                "- 化验指标："
                + "；".join(
                    f"{i.name}={i.raw_value or i.value}{i.unit}({i.flag})"
                    for i in extraction.lab_items[:8]
                )
            )
        if extraction.medication:
            m = extraction.medication
            context_lines.append(
                f"- 药盒信息：{m.name} / 通用名:{m.generic_name or '未见'} / 规格:{m.dosage or '未见'} / 用法:{m.frequency or '未见'}"
            )
        if extraction.device_reading:
            d = extraction.device_reading
            context_lines.append(f"- 仪器读数：{d.to_dict()}")
        if conflicts:
            context_lines.append(
                "- 确定性跨模态校验告警："
                + "；".join(f"[{c.code}] {c.title}: {c.detail}" for c in conflicts)
            )

        return CrossModalAssessment(
            extraction=extraction,
            conflicts=tuple(conflicts),
            risk_override=risk_override,
            block_downstream=False,
            forced_answer=None,
            context_injection="\n".join(context_lines),
            visit_card_prefill=prefill,
        )
