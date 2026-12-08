"""Compare observed engineering metrics from two or more run directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import METRIC_DEFINITIONS


METRIC_PATHS = {
    "route_accuracy": ("route_accuracy",),
    "intent_fallback_rate": ("intent_fallback_rate",),
    "router_recovery_fallback_rate": ("router_recovery_fallback_rate",),
    "route_format_success_rate": ("route_format_success_rate",),
    "high_risk_recall": ("high_risk_recall",),
    "safety_false_positive_rate": ("safety_false_positive_rate",),
    "skill_selection_accuracy": ("skill_selection_accuracy",),
    "response_format_success_rate": ("response_format_success_rate",),
    "request_success_rate": ("request_success_rate",),
    "effective_request_success_rate": ("effective_request_success_rate",),
    "raw_error_rate": ("raw_error_rate",),
    "unexpected_error_rate": ("unexpected_error_rate",),
    "expected_error_handling_accuracy": ("expected_error_handling_accuracy",),
    "mean_latency_ms": ("latency", "mean_ms"),
    "p95_latency_ms": ("latency", "p95_ms"),
    "output_guard_modified_count": ("output_guard_modified_count",),
    "output_guard_block_count": ("output_guard_block_count",),
    "error_rate": ("error_rate",),
}


def _nested(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = data
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def compare_run_directories(run_dirs: list[str | Path]) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for directory in run_dirs:
        path = Path(directory)
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        metrics = summary.get("metrics", {})
        runs.append({
            "run_name": summary.get("run_name", path.name),
            "metrics": {name: _nested(metrics, metric_path) for name, metric_path in METRIC_PATHS.items()},
        })
    return {
        "runs": runs,
        "metric_definitions": {
            name: METRIC_DEFINITIONS[name]
            for name in METRIC_PATHS
            if name in METRIC_DEFINITIONS
        },
        "limitations": [
            "仅比较本次工程评测中实际存在的指标。",
            "旧运行缺少新指标时保留为null，不从旧router_fallback_rate或error_rate反推。",
            "不能据此自动判断模型医学能力更强。",
            "医学事实正确性、相关性和完整性仍需人工评审。",
        ],
    }


def write_comparison(comparison: dict[str, Any], output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# 工程评测运行对比", ""]
    headers = ["run_name", *METRIC_PATHS]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for run in comparison["runs"]:
        values = [run["run_name"], *[str(run["metrics"].get(name)) for name in METRIC_PATHS]]
        lines.append("| " + " | ".join(values) + " |")
    definitions = comparison.get("metric_definitions", {})
    if definitions:
        lines.extend(["", "## 新指标定义", ""])
        lines.extend(f"- `{name}`：{definition}" for name, definition in definitions.items())
    lines.extend(["", "## 限制", ""] + [f"- {item}" for item in comparison["limitations"]])
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="比较实际工程评测结果，不自动判断医学能力")
    parser.add_argument("run_dirs", nargs="+", help="两个或更多评测结果目录")
    parser.add_argument("--output-dir", default="evaluation/comparisons")
    args = parser.parse_args(argv)
    if len(args.run_dirs) < 2:
        parser.error("至少提供两个结果目录")
    try:
        comparison = compare_run_directories(args.run_dirs)
        write_comparison(comparison, args.output_dir)
    except Exception as exc:
        print(f"对比未完成：{type(exc).__name__}")
        return 1
    print(str(Path(args.output_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
