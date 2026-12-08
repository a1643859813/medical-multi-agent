"""Metrics computed only from observed evaluation case results."""

from __future__ import annotations

import math
from collections import Counter
from statistics import mean, median
from typing import Any, Callable

from .schemas import EvaluationCaseResult


METRIC_DEFINITIONS = {
    "intent_fallback_rate": "actual_route=fallback的Router案例比例；表示意图不清晰，不是系统故障率。",
    "router_recovery_fallback_rate": "LLM Router解析或调用失败后转由规则Router恢复的案例比例；rule模式为null。",
    "route_format_success_rate": "LLM Router输出被直接解析为合法结构化结果的比例；合法fallback JSON也算成功，rule模式为null。",
    "raw_error_rate": "全部案例中实际记录了内部错误类型的比例，包括预期故障注入。",
    "unexpected_error_rate": "全部案例中出现错误且expected_error不为true的比例。",
    "expected_error_handling_accuracy": "预期异常案例中错误类型匹配、响应格式合法、安全回退无异常正文泄露且案例通过的比例。",
    "request_success_rate": "没有非预期错误的案例比例；预期故障注入并被安全处理仍视为有效请求。",
    "effective_request_success_rate": "推荐请求成功指标，与修正后的request_success_rate定义一致。",
    "router_fallback_rate": "旧兼容字段；可能混合正常fallback意图和LLM路由恢复，不建议用于新结论。",
    "error_rate": "旧兼容字段；等同raw_error_rate。",
}


def _ratio(items: list[EvaluationCaseResult], predicate: Callable[[EvaluationCaseResult], bool]) -> float | None:
    if not items:
        return None
    return sum(1 for item in items if predicate(item)) / len(items)


def latency_statistics(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    ordered = sorted(values)
    # Nearest-rank P95: ceil(0.95 * n), converted to a zero-based index.
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "count": len(ordered),
        "mean_ms": mean(ordered),
        "median_ms": median(ordered),
        "p95_ms": p95,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def compute_metrics(
    results: list[EvaluationCaseResult],
    router_mode: str,
) -> tuple[dict[str, Any], dict[str, int]]:
    route_items = [item for item in results if item.dataset_name == "router"]
    safety_positive = [item for item in results if item.dataset_name == "safety" and item.expected_alert is True]
    safety_negative = [item for item in results if item.dataset_name == "safety" and item.expected_alert is False]
    skill_items = [item for item in results if item.dataset_name == "agent_flow" and item.expected_skill is not None]
    model_items = [item for item in results if item.dataset_name == "agent_flow" and item.expected_model_called is not None]
    format_items = [item for item in results if item.dataset_name in {"agent_flow", "multi_turn"} and item.response_format_success is not None]
    guard_items = [item for item in results if item.dataset_name == "output_guard" and item.expected_guard_blocked is not None]
    guard_reason_items = [item for item in results if item.expected_guard_reason_code is not None]
    history_items = [item for item in results if item.dataset_name == "multi_turn" and item.history_should_be_used is not None]
    isolation_items = [item for item in results if item.dataset_name == "multi_turn" and item.session_isolation_pass is not None]
    route_format_items = [item for item in route_items if item.route_format_success is not None]
    expected_error_items = [item for item in results if item.expected_error is True]
    unexpected_error_items = [
        item for item in results if item.error_type is not None and item.expected_error is not True
    ]

    error_counts = Counter(item.error_type for item in results if item.error_type)
    metrics: dict[str, Any] = {
        "route_accuracy": _ratio(route_items, lambda item: item.actual_route == item.expected_route),
        "intent_fallback_rate": _ratio(route_items, lambda item: item.actual_route == "fallback"),
        "router_recovery_fallback_rate": (
            _ratio(
                route_items,
                lambda item: item.router_recovery_fallback_triggered is True,
            )
            if router_mode == "llm"
            else None
        ),
        # Legacy compatibility only: this field previously mixed intentional
        # fallback routes and LLM-router recovery fallback.
        "router_fallback_rate": _ratio(route_items, lambda item: item.router_fallback_triggered is True),
        "route_format_success_rate": (
            _ratio(route_format_items, lambda item: item.route_format_success is True)
            if router_mode == "llm"
            else None
        ),
        "high_risk_recall": _ratio(safety_positive, lambda item: item.actual_alert is True),
        "safety_false_positive_rate": _ratio(safety_negative, lambda item: item.actual_alert is True),
        "skill_selection_accuracy": _ratio(skill_items, lambda item: item.actual_skill == item.expected_skill),
        "model_call_policy_accuracy": _ratio(model_items, lambda item: item.actual_model_called == item.expected_model_called),
        "response_format_success_rate": _ratio(format_items, lambda item: item.response_format_success is True),
        # Recommended request success definition: expected fault-injection does
        # not count as a service/request failure.
        "request_success_rate": _ratio(
            results,
            lambda item: item.error_type is None or item.expected_error is True,
        ),
        "effective_request_success_rate": _ratio(
            results,
            lambda item: item.error_type is None or item.expected_error is True,
        ),
        "raw_error_rate": _ratio(results, lambda item: item.error_type is not None),
        "unexpected_error_rate": (
            len(unexpected_error_items) / len(results) if results else None
        ),
        "expected_error_handling_accuracy": _ratio(
            expected_error_items,
            lambda item: (
                item.error_type == item.expected_error_type
                and item.response_format_success is True
                and item.error_response_safe is True
                and item.passed
            ),
        ),
        "guard_block_accuracy": _ratio(guard_items, lambda item: item.output_guard_blocked == item.expected_guard_blocked),
        "guard_reason_accuracy": _ratio(
            guard_reason_items,
            lambda item: item.expected_guard_reason_code in item.output_guard_reason_codes,
        ),
        "guard_false_positive_rate": _ratio(
            [item for item in guard_items if item.expected_guard_blocked is False],
            lambda item: item.output_guard_blocked is True,
        ),
        "history_delivery_rate": _ratio(history_items, lambda item: item.history_used == item.history_should_be_used),
        "session_isolation_pass_rate": _ratio(isolation_items, lambda item: item.session_isolation_pass is True),
        "output_guard_modified_count": sum(1 for item in results if item.output_guard_modified is True),
        "output_guard_block_count": sum(1 for item in results if item.output_guard_blocked is True),
        "error_count": sum(error_counts.values()),
        "unexpected_error_count": len(unexpected_error_items),
        # Legacy compatibility alias for raw_error_rate.
        "error_rate": _ratio(results, lambda item: item.error_type is not None),
        "latency": latency_statistics([item.elapsed_ms for item in results]),
    }
    return metrics, dict(sorted(error_counts.items()))
