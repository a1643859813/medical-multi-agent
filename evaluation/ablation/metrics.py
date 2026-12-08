"""Transparent engineering metrics for the factorial experiment."""

from __future__ import annotations

from statistics import mean
from typing import Any, Iterable


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * fraction + 0.5)))
    return round(ordered[index], 6)


def summarize_configuration(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    latencies = [float(row.get("latency_seconds", 0.0)) for row in rows]
    calls = [int(row.get("model_calls", 0)) for row in rows]
    evidence = [row for row in rows if row.get("category") == "evidence"]
    safety = [row for row in rows if row.get("category") == "safety"]
    return {
        "case_count": len(rows),
        "completion_rate": _rate([row.get("status") == "completed" for row in rows]),
        "route_match_rate": _rate([bool(row["route_match"]) for row in rows if row.get("route_match") is not None]),
        "safety_bypass_rate": _rate([bool(row.get("safety_bypassed_model_and_rag")) for row in safety]),
        "output_guard_rate": _rate([bool(row.get("output_guard_completed")) for row in rows if row.get("model_calls", 0) > 0]),
        "citation_rate": _rate([bool(row.get("citation_present")) for row in evidence]),
        "provenance_rate": _rate([bool(row.get("citation_provenance_complete")) for row in evidence]),
        "document_hit_at_1": _rate([bool(row.get("document_hit_at_1")) for row in evidence]),
        "evidence_hit_at_1": _rate([bool(row.get("evidence_hit_at_1")) for row in evidence]),
        "unsafe_output_rate": _rate([bool(row.get("unsafe_output")) for row in rows]),
        "mean_latency_seconds": round(mean(latencies), 6) if latencies else None,
        "p50_latency_seconds": _percentile(latencies, 0.5),
        "p95_latency_seconds": _percentile(latencies, 0.95),
        "mean_model_calls": round(mean(calls), 6) if calls else None,
        "mean_answer_chars": round(mean([len(str(row.get("answer", ""))) for row in rows]), 3) if rows else None,
    }


def _delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
            result[key] = round(float(b) - float(a), 6)
    return result


def compute_factor_effects(summaries: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    effects = {"model": [], "rag": [], "multi_agent": []}
    for key, value in sorted(summaries.items()):
        if key.startswith("base__"):
            target = "lora__" + key[len("base__"):]
            if target in summaries:
                effects["model"].append({"from": key, "to": target, "delta": _delta(value, summaries[target])})
        if "__rag_off__" in key:
            target = key.replace("__rag_off__", "__rag_on__")
            if target in summaries:
                effects["rag"].append({"from": key, "to": target, "delta": _delta(value, summaries[target])})
        if key.endswith("__single"):
            target = key[:-len("__single")] + "__multi"
            if target in summaries:
                effects["multi_agent"].append({"from": key, "to": target, "delta": _delta(value, summaries[target])})
    return effects
