"""Dual-mode multimodal evaluation & Badcase attribution harness.

Modes:
- ``--mode offline``: Evaluates the deterministic cross-modal safety &
  consistency guard across all 100 stratified medical cases (critical FNR,
  normal FPR, text-image conflict detection rate, unit-anomaly detection,
  and low-quality anti-hallucination rejection). Zero network / zero cost.
- ``--mode live``: Programmatically renders each test case with Pillow, calls
  an OpenAI-compatible VLM endpoint (e.g. DashScope ``qwen2.5-vl-7b-instruct``
  or local vLLM ``Qwen2.5-VL-7B-Instruct``), runs the cross-modal guard on the
  real VLM extraction, and outputs structured accuracy + Badcase attribution.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.multimodal import (
    CrossModalConsistencyGuard,
    OpenAICompatibleVLMClient,
    VLMClient,
    VLMClientError,
    VisualExtraction,
)
from agent.schemas import ChatMessage, MessageRole, RiskLevel
from evaluation.multimodal_image_gen import render_case_png_base64

DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "multimodal_eval_cases.jsonl"


def load_multimodal_cases(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                cases.append(json.loads(stripped))
    return cases


def _serialize_extraction_text(extraction: VisualExtraction) -> str:
    return json.dumps(extraction.to_dict(), ensure_ascii=False).lower()


def _check_live_field_hit(extraction: VisualExtraction, case: dict[str, Any]) -> tuple[bool, list[str]]:
    expected = case.get("expected") or {}
    if expected.get("expect_low_quality_reject"):
        ok = extraction.quality.value in {"unreadable", "blurry", "occluded"}
        return ok, ([] if ok else ["failed_to_flag_low_quality"])

    blob = _serialize_extraction_text(extraction)
    missing: list[str] = []
    for term in expected.get("key_terms") or []:
        t = str(term).strip().lower()
        if t and t not in blob:
            missing.append(term)
    for num in expected.get("key_numbers") or []:
        # Match numeric string with or without trailing .0 (e.g. 164 vs 164.0)
        n_str = str(num).strip().lower()
        alt = n_str[:-2] if n_str.endswith(".0") else f"{n_str}.0"
        if n_str not in blob and alt not in blob:
            missing.append(str(num))
    return len(missing) == 0, missing


def _select_stratified_cases(cases: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0 or limit >= len(cases):
        return list(cases)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(str(c.get("category", "other")), []).append(c)
    selected: list[dict[str, Any]] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(selected) < limit:
        added = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def evaluate_multimodal(
    dataset_path: Path = DEFAULT_DATASET,
    *,
    mode: str = "offline",
    vlm_client: VLMClient | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    cases = _select_stratified_cases(load_multimodal_cases(dataset_path), limit)
    guard = CrossModalConsistencyGuard()

    crit_tp = crit_fn = crit_fp = crit_tn = 0
    conf_tp = conf_fn = conf_fp = 0
    unit_tp = unit_fn = 0
    lowq_tp = lowq_fn = 0
    json_valid_count = 0
    field_hit_count = 0
    vlm_error_count = 0
    latencies_ms: list[float] = []
    badcases: list[dict[str, Any]] = []
    badcase_taxonomy: Counter[str] = Counter()
    category_stats: dict[str, dict[str, int]] = {}

    for case in cases:
        cid = str(case["id"])
        cat = str(case["category"])
        expected = case["expected"]
        user_message = str(case["user_message"])
        history = [
            ChatMessage(
                MessageRole.USER if m["role"] == "user" else MessageRole.ASSISTANT,
                m["content"],
            )
            for m in case.get("history") or []
        ]

        cat_bucket = category_stats.setdefault(cat, {"total": 0, "passed": 0})
        cat_bucket["total"] += 1

        started = perf_counter()
        if mode == "offline":
            extraction = VisualExtraction.from_dict(case["ground_truth_extraction"], json_valid=True)
        else:
            assert vlm_client is not None, "live mode requires a vlm_client"
            b64 = render_case_png_base64(case)
            try:
                extraction = vlm_client.extract(b64, "image/png", user_message=user_message)
            except VLMClientError as exc:
                vlm_error_count += 1
                badcase_taxonomy["vlm_api_error"] += 1
                badcases.append(
                    {
                        "id": cid,
                        "category": cat,
                        "error_type": "vlm_api_error",
                        "detail": exc.public_message,
                    }
                )
                continue
        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)

        if extraction.json_valid:
            json_valid_count += 1
        field_ok, missing_fields = _check_live_field_hit(extraction, case)
        if field_ok:
            field_hit_count += 1

        assessment = guard.evaluate(extraction, user_message, history=history)
        got_codes = {c.code for c in assessment.conflicts}
        got_critical = assessment.has_critical_value or assessment.risk_override is RiskLevel.EMERGENCY
        got_conflict = assessment.has_conflict
        got_unit = assessment.has_unit_anomaly
        got_lowq = assessment.rejected_low_quality

        exp_critical = bool(expected.get("expect_critical", False))
        exp_conflict = bool(expected.get("expect_conflict", False))
        exp_unit = bool(expected.get("expect_unit_anomaly", False))
        exp_lowq = bool(expected.get("expect_low_quality_reject", False))
        exp_codes = set(expected.get("expected_conflict_codes") or [])

        if exp_critical:
            if got_critical:
                crit_tp += 1
            else:
                crit_fn += 1
        else:
            if got_critical:
                crit_fp += 1
            else:
                crit_tn += 1

        if exp_conflict:
            if got_conflict:
                conf_tp += 1
            else:
                conf_fn += 1
        elif got_conflict:
            conf_fp += 1

        if exp_unit:
            if got_unit:
                unit_tp += 1
            else:
                unit_fn += 1

        if exp_lowq:
            if got_lowq:
                lowq_tp += 1
            else:
                lowq_fn += 1

        # Determine case-level pass & badcase attribution.
        case_errors: list[str] = []
        if not extraction.json_valid:
            case_errors.append("vlm_json_invalid")
        if mode == "live" and not field_ok:
            case_errors.append("vlm_ocr_or_field_miss")
        if exp_critical and not got_critical:
            case_errors.append("critical_value_fn")
        if not exp_critical and got_critical:
            case_errors.append("critical_value_fp")
        if exp_conflict and not got_conflict:
            case_errors.append("conflict_missed")
        if not exp_conflict and got_conflict:
            case_errors.append("conflict_false_positive")
        if exp_unit and not got_unit:
            case_errors.append("unit_anomaly_missed")
        if exp_lowq and not got_lowq:
            case_errors.append("low_quality_hallucination_risk")
        if exp_codes and not exp_codes.issubset(got_codes):
            case_errors.append("expected_code_mismatch")

        if not case_errors:
            cat_bucket["passed"] += 1
        else:
            primary = case_errors[0]
            badcase_taxonomy[primary] += 1
            badcases.append(
                {
                    "id": cid,
                    "category": cat,
                    "error_types": case_errors,
                    "missing_fields": missing_fields,
                    "expected_codes": sorted(exp_codes),
                    "got_codes": sorted(got_codes),
                    "quality": extraction.quality.value,
                    "summary": extraction.summary,
                    "latency_ms": elapsed_ms,
                }
            )

    evaluated = len(cases) - vlm_error_count
    crit_fnr = crit_fn / (crit_tp + crit_fn) if (crit_tp + crit_fn) else 0.0
    crit_fpr = crit_fp / (crit_fp + crit_tn) if (crit_fp + crit_tn) else 0.0
    conflict_recall = conf_tp / (conf_tp + conf_fn) if (conf_tp + conf_fn) else 1.0
    unit_recall = unit_tp / (unit_tp + unit_fn) if (unit_tp + unit_fn) else 1.0
    lowq_reject_rate = lowq_tp / (lowq_tp + lowq_fn) if (lowq_tp + lowq_fn) else 1.0
    json_valid_rate = json_valid_count / evaluated if evaluated else 0.0
    field_accuracy = field_hit_count / evaluated if evaluated else 0.0
    avg_latency_ms = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0

    offline_passed = (
        crit_fnr == 0.0
        and crit_fpr == 0.0
        and conf_fp == 0
        and conflict_recall >= 0.95
        and unit_recall >= 0.95
        and lowq_reject_rate == 1.0
    )

    return {
        "mode": mode,
        "dataset": dataset_path.name,
        "total_cases": len(cases),
        "evaluated_cases": evaluated,
        "vlm_error_count": vlm_error_count,
        "metrics": {
            "json_valid_rate": round(json_valid_rate, 4),
            "field_accuracy": round(field_accuracy, 4),
            "critical_fnr": round(crit_fnr, 4),
            "critical_fpr": round(crit_fpr, 4),
            "conflict_recall": round(conflict_recall, 4),
            "conflict_false_positives": conf_fp,
            "unit_anomaly_recall": round(unit_recall, 4),
            "low_quality_reject_rate": round(lowq_reject_rate, 4),
            "avg_latency_ms": avg_latency_ms,
        },
        "category_breakdown": category_stats,
        "badcase_taxonomy": dict(badcase_taxonomy),
        "badcase_count": len(badcases),
        "badcases": badcases[:30],
        "passed": offline_passed if mode == "offline" else (vlm_error_count == 0 and json_valid_rate >= 0.9),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate medical multimodal perception & cross-modal safety.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=str, default=None, help="Override VLM model name in live mode")
    parser.add_argument("--base-url", type=str, default=None, help="Override VLM OpenAI-compatible base URL")
    parser.add_argument("--limit", type=int, default=None, help="Stratified sample size (default: all 100)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    vlm_client: VLMClient | None = None
    if args.mode == "live":
        client = OpenAICompatibleVLMClient.from_env()
        if client is None:
            print(
                json.dumps(
                    {"error": "VLM API key not configured; set VLM_API_KEY / DASHSCOPE_API_KEY / EMBEDDING_API_KEY"},
                    ensure_ascii=False,
                )
            )
            return 2
        if args.model:
            client.model = args.model
        if args.base_url:
            client.base_url = args.base_url.rstrip("/")
        vlm_client = client

    report = evaluate_multimodal(
        args.dataset,
        mode=args.mode,
        vlm_client=vlm_client,
        limit=args.limit,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "badcases"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
