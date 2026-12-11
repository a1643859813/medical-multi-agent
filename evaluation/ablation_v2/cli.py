"""Run the paired ablation locally or against OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from agent.context_budget import get_budget
from agent.model_client import ModelReply, OpenAICompatibleModelClient
from agent.router import RuleBasedMedicalRouter
from agent.skills.lifestyle_advice import LIFESTYLE_SYSTEM_PROMPT
from agent.skills.medication_info import MEDICATION_INFO_SYSTEM_PROMPT
from agent.skills.risk_triage import RISK_TRIAGE_SYSTEM_PROMPT
from agent.skills.symptom_collection import SYMPTOM_COLLECTION_SYSTEM_PROMPT
from agent.supervisor.complexity_gate import ComplexityGate
from agent.supervisor.planner import SupervisorPlanner, _SUPERVISOR_PLANNER_SYSTEM_PROMPT

from .contracts import Case, build_configuration_matrix
from .dataset import DATASET_PATH, ICD10_PATH, load_cases, select_smoke_cases
from .judge import BlindJudge
from .report import write_report
from .runner import run_experiment
from .runtime import RuntimeFactory


class MockClient:
    """Exercise the planner and skill paths with deterministic replies."""

    def __init__(self, cases: list[Case]):
        self.cases = {case.question: case for case in cases}

    def chat(self, messages, tools=None, **kwargs):
        prompt, question = messages[0]["content"], messages[-1]["content"]
        if prompt == _SUPERVISOR_PLANNER_SYSTEM_PROMPT:
            route = RuleBasedMedicalRouter().route(question).route
            decision = ComplexityGate().decide(question, route)
            planner = SupervisorPlanner(self)
            plan = planner._deterministic_plan(decision)
            if plan is None:
                return ModelReply(content="{}")
            return ModelReply(content=json.dumps({
                "mode": plan.mode.value,
                "primary_route": plan.primary_route.value,
                "subtasks": [
                    {"task_id": task.task_id, "agent": task.agent.value, "route": task.route.value,
                     "focus_code": task.focus_code.value, "evidence_required": task.evidence_required}
                    for task in plan.subtasks
                ],
            }))
        if prompt.startswith(RISK_TRIAGE_SYSTEM_PROMPT):
            return ModelReply(content="请联系医生评估，并准备近期变化的记录。")
        if prompt.startswith(SYMPTOM_COLLECTION_SYSTEM_PROMPT):
            return ModelReply(content="请补充症状记录，包括开始时间和持续时间。")
        if prompt.startswith(MEDICATION_INFO_SYSTEM_PROMPT):
            return ModelReply(content="就诊时请向医生提供用药清单和药品包装。")
        if prompt.startswith(LIFESTYLE_SYSTEM_PROMPT):
            return ModelReply(content="把饮食和运动记录带到复诊时与医生讨论。")
        case = self.cases.get(question)
        if case and case.evidence_terms and all(term in prompt for term in case.evidence_terms):
            return ModelReply(content="离线资料包含以下条目：" + "、".join(case.evidence_terms))
        return ModelReply(content="可以先记录近况，再与专业人员讨论。")


class MockRetriever:
    def __init__(self, cases: list[Case]):
        self.cases = {case.question: case for case in cases}

    def retrieve(self, query, top_k=5, score_threshold=None, max_chunks_per_document=None):
        from rag.schemas import DocumentChunk, SearchHit

        case = self.cases.get(query)
        text = "、".join(case.evidence_terms) if case and case.evidence_terms else "可记录饮食和运动。"
        doc_id = case.expected_doc_id if case and case.expected_doc_id else "mock_lifestyle"
        chunk = DocumentChunk(
            chunk_id=f"{doc_id}_mock", doc_id=doc_id, title="离线测试资料",
            text=text, section_path=["离线测试"], chunk_index=0, char_start=0, char_end=len(text),
            metadata={"source_type": "health_education"},
        )
        return [SearchHit(chunk=chunk, score=1.0, rank=1)]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--icd10-path", type=Path, default=ICD10_PATH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--suite", choices=("core", "full"), default="core")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse completed cells and retry failures")
    parser.add_argument("--mock", action="store_true", help="offline model and retriever fixtures")
    parser.add_argument("--seed", type=int, default=42, help="randomize arm order within each case")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--lora-base-url", help="default: use --base-url for both models")
    parser.add_argument("--base-model", default="glm4-base")
    parser.add_argument("--lora-model", default="glm4-med-30000")
    parser.add_argument("--api-key-env", help="name of the model endpoint credential variable")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--index-dir", type=Path, default=Path("data/rag/index/embedding_v4_core39_faiss"))
    parser.add_argument("--embedding-base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--embedding-model", default="text-embedding-v4")
    parser.add_argument("--embedding-api-key-env", default="SEMANTIC_CHUNK_API_KEY")
    parser.add_argument("--embedding-cache", type=Path, default=Path("data/rag/cache/text_embedding_v4_1024.sqlite3"))
    parser.add_argument("--embedding-dimensions", type=int, default=1024)
    parser.add_argument("--embedding-cache-only", action="store_true")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_hashes(args: argparse.Namespace, root: Path) -> dict:
    hashes = {"icd10": _sha256(root / args.icd10_path)}
    harness = root / "config/agent_harness.yaml"
    hashes["harness"] = _sha256(harness if harness.exists() else root / harness.name)
    if not args.mock:
        for name in ("manifest.json", "chunks.jsonl", "index.faiss"):
            hashes[name] = _sha256(root / args.index_dir / name)
    return hashes


def run(args: argparse.Namespace) -> int:
    root = args.project_root.resolve()
    if args.resume and args.output_dir is None:
        raise ValueError("--resume requires --output-dir")
    if not args.timeout > 0 or args.max_tokens <= 0 or args.embedding_dimensions <= 0:
        raise ValueError("timeout, max tokens and embedding dimensions must be positive")
    output = args.output_dir or root / "evaluation/results/ablation_v2" / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S-%fZ"
    )
    matrix = build_configuration_matrix(args.base_model, args.lora_model, args.suite)
    cases = load_cases(root / args.dataset, root / args.icd10_path)
    if args.smoke:
        cases = select_smoke_cases(cases)
    settings = {
        "schema_version": 1, "suite": args.suite, "smoke": args.smoke,
        "mode": "mock" if args.mock else "endpoint", "seed": args.seed,
        "max_tokens": args.max_tokens, "temperature": 0, "timeout_seconds": args.timeout,
        "judge_model": args.judge_model,
        "file_hashes": _file_hashes(args, root),
    }
    context_settings = {
        name: os.environ.get(f"CONTEXT_{name}")
        for name in ("TOKENIZER_PATH", "MAX_TOKENS", "RESERVE_OUTPUT_TOKENS", "SAFETY_MARGIN_TOKENS")
    }
    fingerprint_data = {
        "settings": settings, "matrix": [asdict(preset) for preset in matrix],
        "cases": [asdict(case) for case in cases],
        "endpoints": [args.base_url, args.lora_base_url, args.judge_base_url, args.embedding_base_url],
        "embedding": [args.embedding_model, args.embedding_dimensions,
                      str((root / args.embedding_cache).resolve()), args.embedding_cache_only],
        "context": context_settings,
        "evaluation_code": {path.name: _sha256(path) for path in Path(__file__).parent.glob("*.py")},
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
    judge = BlindJudge(args.judge_model, args.judge_base_url, args.judge_api_key_env, args.timeout) if args.judge_model else None
    if args.mock:
        def client_factory(model):
            return MockClient(cases)
        retriever = MockRetriever(cases)
    else:
        from rag.runtime import create_openai_compatible_retriever

        key = os.environ.get(args.api_key_env) if args.api_key_env else None
        if args.api_key_env and not key:
            raise ValueError(f"model credential environment variable {args.api_key_env!r} is unset")
        retriever = create_openai_compatible_retriever(
            root / args.index_dir, base_url=args.embedding_base_url, model=args.embedding_model,
            api_key_env=args.embedding_api_key_env, cache_path=root / args.embedding_cache,
            dimensions=args.embedding_dimensions, timeout_seconds=args.timeout,
            cache_only=args.embedding_cache_only,
        )

        def client_factory(model):
            url = args.lora_base_url if model == args.lora_model and args.lora_base_url else args.base_url
            return OpenAICompatibleModelClient(
                url, model, api_key=key, timeout=args.timeout, temperature=0, max_tokens=args.max_tokens,
            )

    factory = RuntimeFactory(client_factory, retriever=retriever, project_root=root, icd10_path=root / args.icd10_path)
    # Initialize the shared tokenizer outside the first measured RAG request.
    get_budget()
    results = run_experiment(
        factory, matrix, cases, output, fingerprint, resume=args.resume, seed=args.seed, judge=judge,
    )
    summary = write_report(output, matrix, cases, results, settings, fingerprint)
    print(f"Reports written to {output}")
    return 0 if summary["failed_count"] == 0 and summary["judge_failed_count"] == 0 else 2


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
