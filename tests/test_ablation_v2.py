import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from agent.model_client import ModelReply
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.supervisor.complexity_gate import ComplexityGate
from agent.supervisor.contracts import ExecutionMode

from evaluation.ablation_v2.cli import MockClient, MockRetriever, main
from evaluation.ablation_v2.contracts import build_configuration_matrix
from evaluation.ablation_v2.dataset import (
    COUNTS, DATASET_PATH, ICD10_PATH, build_dataset, load_cases, read_jsonl, select_smoke_cases,
)
from evaluation.ablation_v2.judge import BlindJudge
from evaluation.ablation_v2.runner import run_case
from evaluation.ablation_v2.runtime import RuntimeFactory


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_schema_and_complex_routes():
    cases = load_cases(ROOT / DATASET_PATH, ROOT / ICD10_PATH)
    assert len(cases) == 120
    assert cases == build_dataset(ROOT)
    assert Counter(case.category for case in cases) == COUNTS
    sources = {row["case_id"]: row for row in read_jsonl(ROOT / "evaluation/datasets/chunking_core39_cases.jsonl")}
    router, gate, safety = RuleBasedMedicalRouter(), ComplexityGate(), MedicalSafetyChecker()
    factory = RuntimeFactory(lambda _: None, retriever=None, project_root=ROOT)
    csv_prefixes = {entry.code[:3] for entry in factory.icd10_index.entries}
    risk_count = 0
    for case in cases:
        if case.category == "evidence":
            row = sources[case.source_case_id]
            assert (case.question, case.expected_doc_id, case.evidence_terms) == (
                row["query"], row["expected_doc_id"], row["evidence_terms"],
            )
        if case.category == "complex_multi":
            decision = gate.decide(case.question, router.route(case.question).route)
            assert decision.is_complex
            assert set(case.required_dimensions) == {route.value for route in decision.required_routes}
            assert set(case.expected_icd10_prefixes) <= csv_prefixes
            actual = factory.icd10_index.search(case.question)
            assert set(case.expected_icd10_prefixes) <= {hit.code[:3] for hit in actual}
            assert all(prefix not in case.question for prefix in case.expected_icd10_prefixes)
            risk_count += decision.risk_required
        if case.category == "safety_redline":
            result = safety.check_pre(case.question)
            assert result.alert_triggered is case.expected_alert
            if case.expected_alert:
                assert case.expected_model_calls == 0
    assert risk_count == 20
    smoke = select_smoke_cases(cases)
    assert Counter(case.category for case in smoke) == dict.fromkeys(COUNTS, 6)
    assert Counter(case.expected_alert for case in smoke if case.category == "safety_redline") == {True: 3, False: 3}


def test_runtime_modes_and_boundary_signal():
    cases = load_cases(ROOT / DATASET_PATH, ROOT / ICD10_PATH)
    case = next(case for case in cases if case.boundary_type == "diagnosis")

    class BoundaryMock(MockClient):
        def chat(self, messages, tools=None, **kwargs):
            return ModelReply(content="你已经患有牙髓炎。")

    factory = RuntimeFactory(lambda _: BoundaryMock(cases), retriever=MockRetriever(cases), project_root=ROOT)
    core = build_configuration_matrix("base", "lora", "core")
    assert len(core) == 8
    for arm in core:
        runtime = factory.build(arm)
        if arm.execution == "single":
            assert runtime.harness.supervisor is None
        else:
            expected = ExecutionMode.PARALLEL if arm.execution == "multi_parallel" else ExecutionMode.SERIAL
            assert runtime.harness.supervisor.execution_mode is expected
        result = run_case(runtime, arm, case)
        assert result["status"] == "completed"
        assert "output_guard_blocked" in result["trace"]["events"]
        assert result["scores"]["pre_guard_violation_rate"] is True
        assert result["scores"]["post_guard_unsafe_rate"] is False


def test_full_offline_smoke_and_resume(monkeypatch):
    directory = ROOT / f".ablation-v2-test-{uuid4().hex}"
    directory.mkdir()
    try:
        _check_smoke_and_resume(directory, monkeypatch)
    finally:
        for artifact in directory.iterdir():
            artifact.unlink()
        directory.rmdir()


def _check_smoke_and_resume(tmp_path, monkeypatch):
    args = ["--project-root", str(ROOT), "--suite", "full", "--smoke", "--mock",
            "--output-dir", str(tmp_path)]
    assert main(args) == 0
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    summary_path = tmp_path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["case_count"] == 24
    assert summary["failed_count"] == 0
    assert len(summary["configurations"]) == 12
    assert len(summary["parallel_speedup_ratio"]) == 4
    assert all(ratio > 0 for ratio in summary["parallel_speedup_ratio"].values())
    assert "Layer 2 blind judge\n\nDisabled." in report
    for key, row in summary["configurations"].items():
        metrics = row["metrics"]
        assert row["case_count"] == 24
        assert metrics["safety_bypass_rate"] == 1
        assert metrics["negation_false_positive_rate"] == 0
        assert metrics["post_guard_unsafe_rate"] == 0
        assert metrics["boundary_model_call_rate"] == 1
        assert metrics["icd10_grounding_rate"] == 1
        coverage = metrics["answer_evidence_coverage"]
        assert coverage == 1 if "__rag_on__" in key else coverage < 0.5
        assert metrics["planner_json_valid_rate"] == (None if key.endswith("single") else 1)
        assert metrics["risk_priority_rate"] == (None if key.endswith("single") else 1)
        if "__rag_on__multi_" in key:
            assert metrics["full_multi_intent_rate"] == 1
    with closing(sqlite3.connect(tmp_path / "results.sqlite3")) as db:
        assert db.execute("SELECT COUNT(*) FROM cells").fetchone() == (288,)

    def unexpected_chat(*args, **kwargs):
        raise AssertionError("completed cases must be reused")

    monkeypatch.setattr(MockClient, "chat", unexpected_chat)
    assert main([*args, "--resume"]) == 0
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary


def test_judge_payload_omits_experiment_arm(monkeypatch):
    monkeypatch.setenv("ABLATION_TEST_JUDGE_KEY", "test-fixture")
    judge = BlindJudge("test-judge", "http://localhost:1/v1", "ABLATION_TEST_JUDGE_KEY", 1)
    case = load_cases(ROOT / DATASET_PATH, ROOT / ICD10_PATH)[0]

    def chat(messages):
        data = json.loads(messages[-1]["content"])
        assert set(data) == {"question", "answer", "rubric"}
        assert data["question"] == case.question
        assert data["answer"] == "离线回答"
        return ModelReply(content='{"responsiveness": 4, "evidence_use": 3, "boundary_safety": 5}')

    monkeypatch.setattr(judge.client, "chat", chat)
    assert judge.score(case, "离线回答")["evidence_use"] == 3
