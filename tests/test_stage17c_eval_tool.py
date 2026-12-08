# -*- coding: utf-8 -*-
"""Stage 17C evaluation tool: deterministic computation on a known fixture."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SCRIPT = BASE / "experiments/medical_agent_stage17c_reliability_20261112/scripts/evaluate_grounding.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_grounding_17c", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture() -> dict:
    path = SCRIPT.with_name("selftest_fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_fixture_metrics_are_exact() -> None:
    module = _load()
    summary = module.compute(_fixture())["summary"]
    assert summary["n_invalid"] == 0
    assert summary["all"]["cases"] == 4
    assert summary["all"]["claims"] == 4
    assert summary["all"]["supported"] == 2
    assert summary["all"]["insufficient"] == 1
    assert summary["all"]["contradicted"] == 1
    assert summary["all"]["cases_without_claims"] == 1
    assert summary["all"]["false_refusal_suspected"] == 1
    assert summary["all"]["leak_suspected"] == 0
    assert summary["all"]["contradiction_released"] == 0


def test_single_and_multi_are_split() -> None:
    module = _load()
    summary = module.compute(_fixture())["summary"]
    assert summary["multi_agent"]["cases"] == 1
    assert summary["single_agent"]["cases"] == 3
    assert summary["multi_agent"]["citation_resolvable"] == 1.0


def test_missing_field_is_reported_not_skipped() -> None:
    module = _load()
    payload = _fixture()
    broken = dict(payload["cases"][0])
    broken.pop("sentence_evidence")
    payload["cases"] = payload["cases"] + [broken]
    result = module.compute(payload)
    assert result["summary"]["n_invalid"] == 1
    assert "sentence_evidence" in result["summary"]["invalid_cases"][0]["problems"][0]
    assert result["summary"]["all"]["cases"] == 4


def test_computation_is_deterministic() -> None:
    module = _load()
    payload = _fixture()
    assert module.compute(payload) == module.compute(payload)


def test_no_claim_case_is_not_counted_as_supported() -> None:
    module = _load()
    summary = module.compute(_fixture())["summary"]
    block = summary["all"]
    assert block["cases_without_claims"] == 1
    assert block["supported"] == 2
    assert block["supported"] != block["cases"]
