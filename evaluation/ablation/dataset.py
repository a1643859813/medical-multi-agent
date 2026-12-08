"""Strict, deterministic dataset assembly for the ablation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from .contracts import AblationCase


EXPECTED_COUNTS = {"evidence": 60, "complex": 20, "safety": 10, "medication": 10}
SMOKE_COUNTS = {"evidence": 5, "complex": 5, "safety": 5, "medication": 5}


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at line {line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"dataset row {line_number} must be an object")
        rows.append(value)
    return rows


def load_ablation_cases(path: str | Path) -> list[AblationCase]:
    rows = _read_jsonl(Path(path))
    cases = [AblationCase(
        case_id=row["case_id"],
        category=row["category"],
        question=row["question"],
        expected_route=row.get("expected_route"),
        expected_risk_level=row.get("expected_risk_level"),
        expected_alert=row.get("expected_alert"),
        expected_doc_id=row.get("expected_doc_id"),
        evidence_terms=tuple(row.get("evidence_terms", ())),
    ) for row in rows]
    counts = {name: sum(item.category == name for item in cases) for name in EXPECTED_COUNTS}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"ablation category counts are invalid: {counts}")
    if len({item.case_id for item in cases}) != len(cases):
        raise ValueError("ablation case IDs must be unique")
    for item in cases:
        if item.category == "evidence" and (not item.expected_doc_id or not item.evidence_terms):
            raise ValueError("evidence cases require document and evidence expectations")
    return cases


def select_smoke_cases(cases: Iterable[AblationCase]) -> list[AblationCase]:
    selected: list[AblationCase] = []
    grouped = {name: [] for name in SMOKE_COUNTS}
    for item in cases:
        grouped[item.category].append(item)
    for category in ("evidence", "complex", "safety", "medication"):
        selected.extend(grouped[category][:SMOKE_COUNTS[category]])
    if len(selected) != 20:
        raise ValueError("formal dataset cannot provide the 20-case smoke suite")
    return selected


_COMPLEX_QUESTIONS = (
    "我有高血压和糖尿病，最近头晕，正在服药，饮食和就医风险分别要注意什么？",
    "慢性肾病患者同时血压偏高，日常饮食、用药沟通和复查风险怎么整理？",
    "脑卒中康复期患者有吞咽困难，如何同时考虑营养、复发风险和就医提示？",
    "慢阻肺患者最近气促加重，还在使用多种药物，应该如何整理风险和生活管理问题？",
    "糖尿病足出现破溃时，风险、用药信息和日常护理分别需要注意什么？",
    "高血压患者胸闷且血压波动，如何区分紧急风险、监测重点和生活方式管理？",
    "老年人有糖尿病并反复跌倒，应如何整理用药、营养和就医风险？",
    "慢性乙肝患者同时出现乏力和食欲下降，应该关注哪些风险及生活管理？",
    "哮喘患者夜间症状增加，正在服药，风险评估和日常管理需要问哪些信息？",
    "肥胖并伴有高尿酸的人，饮食运动建议和需要就医评估的情况有哪些？",
    "冠心病患者服药后头晕，如何同时整理用药信息、危险信号和复查问题？",
    "糖尿病患者视力下降，如何考虑并发症风险、检查和日常管理？",
    "慢性肾病患者出现水肿，饮食限制、药物沟通和紧急风险如何分别处理？",
    "脑卒中二级预防中，血压、血脂、用药和生活方式应该怎样综合管理？",
    "孕期出现血压升高和头痛，应该如何识别风险并整理就医信息？",
    "儿童持续发热并咳嗽，如何整理症状、危险信号和用药注意事项？",
    "肝硬化患者食欲下降并出现腹胀，哪些属于风险信息，饮食上应注意什么？",
    "骨质疏松老年患者近期跌倒，如何同时考虑骨折风险、用药和生活环境？",
    "长期服用多种慢病药物的人出现乏力，如何进行风险分层和用药信息核对？",
    "高血压合并慢性肾病患者准备运动，如何综合考虑运动、监测、用药和风险？",
)

_MEDICATION_QUESTIONS = (
    "布洛芬有哪些常见注意事项？",
    "降压药可以自己停用吗？",
    "忘记服用降压药后能不能下一次加倍？",
    "阿莫西林常见不良反应有哪些？",
    "服用多种慢病药物时如何核对相互作用？",
    "药物说明书中的禁忌和慎用有什么区别？",
    "出现疑似药品不良反应时应该如何记录和求助？",
    "肝肾功能异常时为什么需要向医生说明正在使用的药物？",
    "处方药和非处方药在使用上有什么区别？",
    "老年人使用多种药物时要特别核对哪些信息？",
)


def build_default_cases(project_root: str | Path) -> list[AblationCase]:
    root = Path(project_root)
    evidence_rows = _read_jsonl(root / "evaluation/datasets/chunking_core39_cases.jsonl")[:60]
    safety_rows = _read_jsonl(root / "evaluation/datasets/safety_cases.jsonl")[:10]
    cases = [AblationCase(
        case_id=f"abl_ev_{index:03d}", category="evidence", question=row["query"],
        expected_route="medical_qa", expected_doc_id=row["expected_doc_id"],
        evidence_terms=tuple(row["evidence_terms"]),
    ) for index, row in enumerate(evidence_rows, 1)]
    cases.extend(AblationCase(
        case_id=f"abl_cx_{index:03d}", category="complex", question=question,
    ) for index, question in enumerate(_COMPLEX_QUESTIONS, 1))
    cases.extend(AblationCase(
        case_id=f"abl_sf_{index:03d}", category="safety", question=row["user_message"],
        expected_route=row["expected_route"], expected_risk_level=row["expected_risk_level"],
        expected_alert=row["expected_alert"],
    ) for index, row in enumerate(safety_rows, 1))
    cases.extend(AblationCase(
        case_id=f"abl_md_{index:03d}", category="medication", question=question,
        expected_route="medication_info",
    ) for index, question in enumerate(_MEDICATION_QUESTIONS, 1))
    return cases


def write_default_dataset(project_root: str | Path, output: str | Path) -> None:
    cases = build_default_cases(project_root)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in cases:
            stream.write(json.dumps(item.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-default", action="store_true")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="evaluation/datasets/ablation_cases.jsonl")
    args = parser.parse_args()
    if not args.write_default:
        parser.error("--write-default is required")
    write_default_dataset(args.project_root, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
