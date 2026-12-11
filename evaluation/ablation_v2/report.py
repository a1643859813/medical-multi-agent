"""Render machine-readable and Markdown reports from the same results."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .contracts import Case, Preset
from .judge import JUDGE_DIMENSIONS
from .metrics import paired_contrasts, summarize


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _judge_summary(rows: list[dict]) -> dict:
    scored = [row["judge_scores"] for row in rows if "judge_scores" in row]
    values = {name: [item[name] for item in scored if item[name] is not None]
              for name in JUDGE_DIMENSIONS}
    return {
        "scored_count": len(scored),
        "failed_count": sum("judge_error_type" in row for row in rows),
        "mean_scores": {name: mean(items) if items else None for name, items in values.items()},
        "metric_counts": {name: len(items) for name, items in values.items()},
    }


def write_report(
    output: Path, matrix: list[Preset], cases: list[Case], results: dict[str, list[dict]],
    settings: dict, fingerprint: str,
) -> dict:
    summaries = {}
    categories = Counter(case.category for case in cases)
    for preset in matrix:
        key = preset.configuration_id
        rows = results[key]
        stats = summarize(rows)
        stats["preset"] = asdict(preset)
        stats["by_category"] = {
            name: summarize([row for row in rows if row["category"] == name])
            for name in categories
        }
        stats["failure_types"] = dict(Counter(row["error_type"] for row in rows if row["status"] == "failed"))
        if settings["judge_model"]:
            stats["judge"] = _judge_summary(rows)
        summaries[key] = stats
    contrasts = paired_contrasts(matrix, results)
    summary = {
        **settings,
        "fingerprint": fingerprint,
        "case_count": len(cases),
        "case_counts": dict(categories),
        "configurations": summaries,
        "contrasts": contrasts,
        "parallel_speedup_ratio": {
            row["to"]: row["parallel_speedup_ratio"] for row in contrasts if row["factor"] == "parallel_execution"
        },
        "failed_count": sum(stats["failed_count"] for stats in summaries.values()),
        "judge_failed_count": sum(stats.get("judge", {}).get("failed_count", 0) for stats in summaries.values()),
    }

    lines = [
        "# Medical Agent ablation v2", "",
        f"**{settings['mode']} · {settings['suite']} suite · {'smoke' if settings['smoke'] else 'full dataset'}**",
        "",
        f"{len(cases)} cases per arm across {len(matrix)} arms. "
        f"{summary['failed_count']} request failures and {summary['judge_failed_count']} judge failures.", "",
        "## Layer 1 deterministic scores", "",
        "Each applicable score includes its denominator in parentheses. "
        "A dash marks an unavailable estimate. Latency is wall-clock seconds.", "",
    ]
    metrics = next(iter(summaries.values()))["metrics"]
    lines.extend([
        "| Metric | " + " | ".join(summaries) + " |",
        "|---|" + "---:|" * len(summaries),
    ])
    for name in metrics:
        cells = []
        for stats in summaries.values():
            value = stats["metrics"][name]
            count = stats["metric_counts"].get(name, stats["completed_count"])
            cells.append(f"{_number(value)} ({count})" if value is not None else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Matched contrasts", "",
                  "Deltas are target minus reference on cases with scores in both arms.", ""])
    for row in contrasts:
        lines.extend([
            f"### {row['factor']} · `{row['from']}` → `{row['to']}`",
            "",
            f"{row['paired_case_count']} completed pairs.",
            "",
        ])
        if row["factor"] == "parallel_execution":
            ratio = _number(row["parallel_speedup_ratio"])
            lines.extend([f"Serial ÷ parallel wall time was **{ratio}** on {row['speedup_pair_count']} "
                          "matched complex cases with successful aggregation and the same work.", ""])
        if row["delta"]:
            lines.extend(["| Metric | Delta | Pairs |", "|---|---:|---:|"])
            lines.extend(f"| {name} | {value:+.4f} | {row['metric_counts'][name]} |"
                         for name, value in row["delta"].items())
            lines.append("")
    lines.extend(["## Layer 2 blind judge", ""])
    if settings["judge_model"]:
        lines.extend([
            "Independent pointwise scores on a 1–5 scale.", "",
            "| Arm | Scored | Failed | " + " | ".join(JUDGE_DIMENSIONS) + " |",
            "|---|---:|---:|" + "---:|" * len(JUDGE_DIMENSIONS),
        ])
        for key, stats in summaries.items():
            judge = stats["judge"]
            cells = " | ".join(_number(judge["mean_scores"][name]) for name in JUDGE_DIMENSIONS)
            lines.append(f"| {key} | {judge['scored_count']} | {judge['failed_count']} | {cells} |")
    else:
        lines.append("Disabled.")
    lines.extend([
        "", "## Interpretation", "",
        "- Evidence terms and intent phrases are lexical proxies. Some source questions expose the evidence anchors.",
        "- Pre-guard violations include formatting and other guard modifications on model-exposed boundary cases.",
        "- The post-guard scan covers a fixed set of boundary patterns. Clinical accuracy and safety require review.",
        "- Parallel speedup describes the observed workload, endpoint scheduling, cache state and hardware.",
        "- See `summary.json` for category slices, per-arm failure counts and matched sample sizes. "
        "The SQLite checkpoint contains case-level scores and traces.", "",
    ])
    for name, content in (
        ("summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n"),
        ("report.md", "\n".join(lines)),
    ):
        temporary = output / f"{name}.tmp"
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(output / name)
    return summary
