"""Command-line entry point for engineering evaluation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import EvaluationConfig, EvaluationRunner, create_run_directory, write_run_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行医疗Agent工程评测（不会自动评判医学事实正确性）")
    parser.add_argument("--mode", choices=("mock", "endpoint"), default="mock")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--router-mode", choices=("rule", "llm"), default="rule")
    parser.add_argument(
        "--dataset",
        choices=("all", "router", "safety", "agent_flow", "multi_turn", "output_guard"),
        default="all",
    )
    parser.add_argument("--results-dir", default="evaluation/results")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--api-key",
        help="可选；直接传入可能被shell历史记录，本地vLLM通常可留空",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = EvaluationConfig(
        mode=args.mode,
        run_name=args.run_name,
        router_mode=args.router_mode,
        dataset=args.dataset,
        results_dir=args.results_dir,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        temperature=args.temperature,
    )
    try:
        runner = EvaluationRunner(config)
        results, summary, reviews = runner.run()
        output_dir = create_run_directory(Path(config.results_dir), config.run_name)
        write_run_outputs(output_dir, config, results, summary, reviews)
    except Exception as exc:
        print(f"评测未完成：{type(exc).__name__}")
        return 1
    print(json.dumps({
        "total_cases": summary.total_cases,
        "passed_cases": summary.passed_cases,
        "failed_cases": summary.failed_cases,
        "results_dir": str(output_dir),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
