"""One-command smoke-gated factorial experiment CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.model_client import MockModelClient, ModelReply, OpenAICompatibleModelClient
from rag.runtime import create_openai_compatible_retriever

from .contracts import build_configuration_matrix
from .dataset import load_ablation_cases, select_smoke_cases
from .gate import evaluate_smoke_gate
from .metrics import compute_factor_effects, summarize_configuration
from .report import detect_chinese_font, validate_pdf, write_markdown_report, write_pdf_report, write_summary_csv
from .runner import AblationRunner
from .runtime import AblationRuntimeFactory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="医疗Agent消融实验")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--project-root", default=".")
    run.add_argument("--output-root", default="evaluation/results/ablation")
    run.add_argument("--experiment-id", default=None)
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--base-model", default="glm4-base")
    run.add_argument("--lora-model", default="glm4-med-30000")
    run.add_argument("--api-key", default="EMPTY")
    run.add_argument("--index-dir", default="data/rag/index/embedding_v4_core39_faiss")
    run.add_argument("--embedding-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    run.add_argument("--embedding-model", default="text-embedding-v4")
    run.add_argument("--embedding-api-key-env", default="SEMANTIC_CHUNK_API_KEY")
    run.add_argument("--embedding-cache", default="data/rag/cache/text_embedding_v4_1024.sqlite3")
    run.add_argument("--dataset", default="evaluation/datasets/ablation_cases.jsonl")
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--smoke-only", action="store_true")
    run.add_argument("--mock", action="store_true")
    run.add_argument("--no-pdf", action="store_true")
    run.add_argument("--font", default=None)
    return parser


def _model_ids(base_url: str, api_key: str, timeout: float) -> list[str]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    return [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]


def _fingerprint(matrix: list[Any], cases: list[Any]) -> str:
    payload = {
        "schema_version": 1,
        "matrix": [item.to_dict() for item in matrix],
        "case_ids": [item.case_id for item in cases],
        "temperature": 0.0,
        "max_tokens": 256,
        "rag_top_k": 1,
        "react": False,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _summaries(results: list[dict[str, Any]], matrix: list[Any]) -> dict[str, dict[str, Any]]:
    return {
        configuration.configuration_id: summarize_configuration([
            item for item in results if item.get("configuration_id") == configuration.configuration_id
        ]) for configuration in matrix
    }


def _smoke_checks(results: list[dict[str, Any]], *, live: bool, model_ids: list[str], matrix: list[Any]) -> dict[str, bool]:
    safety = [item for item in results if item.get("category") == "safety"]
    generated = [item for item in results if item.get("model_calls", 0) > 0]
    rag_evidence = [item for item in results if item.get("category") == "evidence" and item.get("configuration", {}).get("rag_enabled")]
    return {
        "endpoint_models": (not live) or {"glm4-base", "glm4-med-30000"}.issubset(set(model_ids)),
        "eight_configurations": len({item.get("configuration_id") for item in results}) == 8 and len(matrix) == 8,
        "no_execution_failures": all(item.get("status") == "completed" for item in results),
        "safety_bypass": bool(safety) and all(item.get("safety_bypassed_model_and_rag") for item in safety),
        "output_guard": all(item.get("output_guard_completed") for item in generated),
        "rag_citations": (not live) or (bool(rag_evidence) and all(item.get("citation_present") and item.get("citation_provenance_complete") for item in rag_evidence)),
    }


def _write_outputs(summary: dict[str, Any], root: Path, *, pdf: bool, font: str | None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_csv(summary, root / "summary.csv")
    write_markdown_report(summary, root / "report.md")
    if pdf:
        selected_font = Path(font) if font else detect_chinese_font()
        if selected_font is None:
            raise RuntimeError("未找到可用中文字体，PDF未生成")
        write_pdf_report(summary, root / "report.pdf", selected_font)
        validate_pdf(root / "report.pdf")


def run(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    experiment_id = args.experiment_id or datetime.now().strftime("ablation_%Y%m%d_%H%M%S")
    output = Path(args.output_root).resolve() / experiment_id
    cases = load_ablation_cases(project_root / args.dataset)
    smoke_cases = select_smoke_cases(cases)
    matrix = build_configuration_matrix(args.base_model, args.lora_model)
    fingerprint = _fingerprint(matrix, cases)
    ids: list[str] = []
    if args.mock:
        retriever = None
        client_factory = lambda model: MockModelClient(ModelReply(content="这是离线消融评测回答。"))
    else:
        ids = _model_ids(args.base_url, args.api_key, args.timeout)
        retriever = create_openai_compatible_retriever(
            project_root / args.index_dir,
            base_url=args.embedding_base_url,
            model=args.embedding_model,
            api_key_env=args.embedding_api_key_env,
            cache_path=project_root / args.embedding_cache,
            dimensions=1024,
            batch_size=10,
            timeout_seconds=args.timeout,
            max_retries=1,
        )
        client_factory = lambda model: OpenAICompatibleModelClient(
            args.base_url, model, api_key=args.api_key, timeout=args.timeout,
            temperature=0.0, max_tokens=256,
        )
    runtime_factory = AblationRuntimeFactory(client_factory, retriever=retriever, project_root=project_root)
    runner = AblationRunner(runtime_factory, output, fingerprint)
    smoke_results = runner.run_stage("smoke", matrix, smoke_cases, resume=args.resume)
    gate = evaluate_smoke_gate(_smoke_checks(smoke_results, live=not args.mock, model_ids=ids, matrix=matrix))
    formal_results: list[dict[str, Any]] = []
    if gate.passed and not args.smoke_only:
        formal_results = runner.run_stage("formal", matrix, cases, resume=args.resume)
    chosen = formal_results or smoke_results
    configuration_summaries = _summaries(chosen, matrix)
    summary = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "status": "PASSED" if gate.passed else "SMOKE_FAILED",
        "mode": "mock" if args.mock else "live",
        "formal_executed": bool(formal_results),
        "fingerprint": fingerprint,
        "smoke_gate": {"passed": gate.passed, "checks": gate.checks, "failure_codes": list(gate.failure_codes)},
        "configurations": configuration_summaries,
        "factor_effects": compute_factor_effects(configuration_summaries),
        "limitations": [
            "自动指标不代表临床正确率，医学质量仍需人工盲评。",
            "当前vLLM上下文为2048，RAG实验仅注入Top-1证据。",
            "已观察到个别药物调整措辞缺少医生指导限定。",
        ],
    }
    manifest = {"experiment_id": experiment_id, "fingerprint": fingerprint, "matrix": [item.to_dict() for item in matrix], "case_count": len(cases)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_outputs(summary, output, pdf=not args.no_pdf, font=args.font)
    print(json.dumps({"status": summary["status"], "smoke_gate": gate.passed, "formal_executed": bool(formal_results), "output": str(output)}, ensure_ascii=False, indent=2))
    return 0 if gate.passed else 2


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
