"""Compare multimodal evaluation JSON reports (Base vs QLoRA vs Omni) into a Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_comparison_markdown(reports: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        "# Multimodal VLM / Omni A/B Evaluation Report",
        "",
        "| Label | Cases | JSON Valid | Field Acc | Crit FNR / FPR | Conflict Recall (FP) | Unit Trap Recall | Low-Q Reject | Avg Latency | Badcases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, data in reports:
        m = data.get("metrics") or {}
        total = data.get("total_cases", 0)
        lines.append(
            f"| {label} | {total} | {m.get('json_valid_rate', 0)*100:.1f}% | "
            f"{m.get('field_accuracy', 0)*100:.1f}% | "
            f"{m.get('critical_fnr', 0)*100:.1f}% / {m.get('critical_fpr', 0)*100:.1f}% | "
            f"{m.get('conflict_recall', 0)*100:.1f}% ({m.get('conflict_false_positives', 0)}) | "
            f"{m.get('unit_anomaly_recall', 0)*100:.1f}% | "
            f"{m.get('low_quality_reject_rate', 0)*100:.1f}% | "
            f"{m.get('avg_latency_ms', 0):.0f} ms | {data.get('badcase_count', 0)} |"
        )

    lines.extend(["", "## Badcase Taxonomy", ""])
    for label, data in reports:
        tax = data.get("badcase_taxonomy") or {}
        tax_str = ", ".join(f"`{k}`={v}" for k, v in tax.items()) if tax else "none (0 badcases)"
        lines.append(f"- **{label}**: {tax_str}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Markdown A/B comparison across multimodal eval JSONs.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Pairs in label=path.json format (or plain path.json)",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    reports: list[tuple[str, dict[str, Any]]] = []
    for raw in args.inputs:
        if "=" in raw:
            label, path_str = raw.split("=", 1)
        else:
            path_str = raw
            label = Path(path_str).stem
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        reports.append((label, data))

    md = render_comparison_markdown(reports)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
