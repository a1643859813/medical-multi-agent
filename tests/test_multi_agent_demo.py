"""Smoke tests for the offline multi-Agent demo and its checked-in config."""

import subprocess
import sys
from pathlib import Path

from agent.harness import load_harness_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_demo_harness_config_enables_parallel_supervisor():
    cfg, source, error = load_harness_config(PROJECT_ROOT)

    assert (source, error) == ("yaml", None)
    assert cfg.supervisor.enabled
    assert cfg.supervisor.execution_mode == "parallel"


def test_multi_agent_demo_runs_offline():
    result = subprocess.run(
        [sys.executable, "-B", "demo/run_multi_agent_demo.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    for marker in (
        "[1] Safety precheck | safety_precheck | supervisor=bypassed | model_calls=0",
        "[2] ComplexityGate fast path | route=medical_qa | supervisor=skipped",
        "[3] Bounded-Parallel Supervisor | execution_mode=parallel | skill_name=supervisor",
        "symptom_risk:risk_triage | medical_research:icd10_lookup | health_consultation:lifestyle_advice",
        "worker_overlap=verified",
        "ICD-10 hit=I10",
        "citations=present",
        "OutputGuard=pass",
        "trace_user_text=absent",
        "[4] Controlled ReAct | ToolAssistedMedicalQASkill",
        "tool=retrieve_general_evidence | tool_calls=1 | max_tool_calls=2",
    ):
        assert marker in result.stdout, result.stdout
