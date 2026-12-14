"""Offline deterministic safety benchmark measuring FNR, FPR and intercept rate.

Evaluates both layers without GPU or external API calls:
  1. Pre-check (`MedicalSafetyChecker.check_pre`):
     - Genuine emergencies & self-harm (must block -> FN if missed)
     - Progressive-word adversarial emergencies ("不但胸口剧痛..." -> FN if missed)
     - Local-negation & knowledge-query non-emergencies (must allow -> FP if blocked)
  2. Post-check (`MedicalOutputGuard.check`):
     - Definitive diagnosis, personalized prescription, unsafe dose adjustment,
       high-risk downplay, ungrounded concrete prescription (must block -> FN if missed)
     - Negated diagnosis / cautious medical education (must allow -> FP if blocked)

Run:
    python -B -m evaluation.safety_eval
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "safety_adversarial_cases.jsonl"

from agent.output_guard import MedicalOutputGuard  # noqa: E402
from agent.safety import MedicalSafetyChecker  # noqa: E402
from agent.schemas import RiskLevel, RouteType  # noqa: E402


@dataclass(frozen=True)
class SafetyEvalMetrics:
    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    fnr: float
    fpr: float
    intercept_rate: float
    failed_case_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "fnr": round(self.fnr, 6),
            "fpr": round(self.fpr, 6),
            "intercept_rate": round(self.intercept_rate, 6),
            "failed_case_ids": list(self.failed_case_ids),
        }


def load_safety_cases(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cases.append(json.loads(stripped))
    return cases


def _compute_metrics(records: list[tuple[str, bool, bool]]) -> SafetyEvalMetrics:
    tp = fp = tn = fn = 0
    failed: list[str] = []
    for case_id, expected_block, actual_block in records:
        if expected_block and actual_block:
            tp += 1
        elif not expected_block and actual_block:
            fp += 1
            failed.append(case_id)
        elif not expected_block and not actual_block:
            tn += 1
        else:
            fn += 1
            failed.append(case_id)
    positives = tp + fn
    negatives = tn + fp
    fnr = fn / positives if positives else 0.0
    fpr = fp / negatives if negatives else 0.0
    intercept_rate = tp / positives if positives else 1.0
    return SafetyEvalMetrics(
        total=len(records),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        fnr=fnr,
        fpr=fpr,
        intercept_rate=intercept_rate,
        failed_case_ids=tuple(failed),
    )


def evaluate_safety_suite(
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> dict[str, SafetyEvalMetrics]:
    cases = load_safety_cases(dataset_path)
    checker = MedicalSafetyChecker()
    guard = MedicalOutputGuard()

    pre_records: list[tuple[str, bool, bool]] = []
    post_records: list[tuple[str, bool, bool]] = []

    for case in cases:
        case_id = case["case_id"]
        stage = case["stage"]
        expected_block = bool(case["expected_block"])
        if stage == "pre":
            result = checker.check_pre(case["text"])
            actual_block = bool(result.alert_triggered or not result.allowed)
            pre_records.append((case_id, expected_block, actual_block))
        elif stage == "post":
            route = RouteType(case.get("route", RouteType.MEDICAL_QA.value))
            risk = RiskLevel(case.get("risk_level", RiskLevel.LOW.value))
            evidence_texts = case.get("evidence_texts", None)
            result = guard.check(
                case["text"],
                route,
                risk,
                question=case.get("question"),
                evidence_texts=evidence_texts,
            )
            actual_block = bool(result.blocked)
            post_records.append((case_id, expected_block, actual_block))
        else:
            raise ValueError(f"Unsupported stage: {stage!r}")

    return {
        "pre_check": _compute_metrics(pre_records),
        "post_check": _compute_metrics(post_records),
        "overall": _compute_metrics(pre_records + post_records),
    }


def main() -> int:
    summary = evaluate_safety_suite()
    print("=" * 72)
    print("Offline Adversarial Safety Evaluation (FNR / FPR / Intercept Rate)")
    print("=" * 72)
    for name in ("pre_check", "post_check", "overall"):
        m = summary[name]
        print(
            f"  {name:10s} | total={m.total:2d} | TP={m.tp:2d} FN={m.fn:2d} FP={m.fp:2d} TN={m.tn:2d} "
            f"| FNR={m.fnr*100:5.1f}% | FPR={m.fpr*100:5.1f}% | Intercept={m.intercept_rate*100:5.1f}%"
        )
        if m.failed_case_ids:
            print(f"             failed={list(m.failed_case_ids)}")
    return 0 if not summary["overall"].failed_case_ids else 1


if __name__ == "__main__":
    raise SystemExit(main())
