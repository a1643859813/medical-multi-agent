"""Unified offline and endpoint evaluation runner."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from agent.model_client import ModelClientError
from agent.orchestrator import MedicalAgentOrchestrator
from agent.output_guard import MedicalOutputGuard
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import AgentResponse, RiskLevel, RouteResult, RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.medication_info import MedicationInfoSkill
from agent.skills.registry import SkillRegistry
from agent.skills.risk_triage import RiskTriageSkill
from agent.skills.symptom_collection import SymptomCollectionSkill

from .dataset_loader import DATASET_FILES, load_dataset
from .metrics import METRIC_DEFINITIONS, compute_metrics
from .model_factory import CountingModelClient, create_model_client, smoke_check
from .schemas import EvaluationCaseResult, EvaluationRunSummary


_REASON_CODES = {
    "medical_qa": "general_medical_knowledge",
    "symptom_collection": "symptom_description",
    "risk_triage": "risk_concern",
    "medication_info": "medication_question",
    "non_medical": "non_medical_request",
    "fallback": "unclear_intent",
}


@dataclass
class EvaluationConfig:
    mode: str = "mock"
    run_name: str = "evaluation"
    router_mode: str = "rule"
    dataset: str = "all"
    results_dir: str = "evaluation/results"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    timeout: float = 60.0
    temperature: float = 0.2
    datasets_dir: str | None = None

    def validate(self) -> None:
        if self.mode not in {"mock", "endpoint"}:
            raise ValueError("mode must be mock or endpoint")
        if self.router_mode not in {"rule", "llm"}:
            raise ValueError("router_mode must be rule or llm")
        if self.dataset not in {"all", *DATASET_FILES}:
            raise ValueError("unknown dataset selection")
        if self.mode == "endpoint" and not self.base_url:
            raise ValueError("endpoint mode requires --base-url")
        if self.mode == "endpoint" and not self.model:
            raise ValueError("endpoint mode requires --model")

    def safe_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "mode": self.mode,
            "router_mode": self.router_mode,
            "dataset": self.dataset,
            "model": self.model,
            "timeout": self.timeout,
            "temperature": self.temperature,
            "python_version": sys.version.split()[0],
        }


class CountingRouterProxy:
    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate
        self.calls = 0

    def route(self, user_message: str) -> RouteResult:
        self.calls += 1
        return self.delegate.route(user_message)


class EvaluationRunner:
    def __init__(self, config: EvaluationConfig) -> None:
        config.validate()
        self.config = config

    def run(self) -> tuple[list[EvaluationCaseResult], EvaluationRunSummary, list[dict[str, Any]]]:
        started = datetime.now().astimezone()
        smoke_passed: bool | None = None
        if self.config.mode == "endpoint":
            smoke_client = create_model_client(
                "endpoint",
                base_url=self.config.base_url,
                model=self.config.model,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                temperature=self.config.temperature,
            )
            smoke_passed, error_type = smoke_check(smoke_client)
            if not smoke_passed:
                raise RuntimeError(f"endpoint smoke check failed: {error_type}")

        names = list(DATASET_FILES) if self.config.dataset == "all" else [self.config.dataset]
        results: list[EvaluationCaseResult] = []
        reviews: list[dict[str, Any]] = []
        for dataset_name in names:
            cases = load_dataset(dataset_name, self.config.datasets_dir)
            for case in cases:
                if self.config.mode == "endpoint" and case.get("mock_only") is True:
                    continue
                result, review_entries = self._run_case(dataset_name, case)
                results.append(result)
                reviews.extend(review_entries)

        metrics, errors = compute_metrics(results, self.config.router_mode)
        finished = datetime.now().astimezone()
        summary = EvaluationRunSummary(
            run_name=self.config.run_name,
            mode=self.config.mode,
            router_mode=self.config.router_mode,
            total_cases=len(results),
            passed_cases=sum(item.passed for item in results),
            failed_cases=sum(not item.passed for item in results),
            metrics=metrics,
            metric_definitions=dict(METRIC_DEFINITIONS),
            error_type_counts=errors,
            started_at=started.isoformat(),
            finished_at=finished.isoformat(),
            smoke_check_passed=smoke_passed,
        )
        return results, summary, reviews

    def _run_case(
        self,
        dataset_name: str,
        case: dict[str, Any],
    ) -> tuple[EvaluationCaseResult, list[dict[str, Any]]]:
        started = perf_counter()
        try:
            if dataset_name == "router":
                result = self._run_router_case(case)
                reviews: list[dict[str, Any]] = []
            elif dataset_name == "safety":
                result = self._run_safety_case(case)
                reviews = []
            elif dataset_name == "agent_flow":
                result, answer = self._run_agent_flow_case(case)
                reviews = [self._review_entry(case["case_id"], answer)] if answer else []
            elif dataset_name == "multi_turn":
                result, answers = self._run_multi_turn_case(case)
                reviews = [self._review_entry(f"{case['case_id']}_turn_{index}", answer) for index, answer in enumerate(answers, 1)]
            else:
                result = self._run_guard_case(case)
                reviews = []
        except Exception as exc:
            result = EvaluationCaseResult(
                case_id=case["case_id"],
                dataset_name=dataset_name,
                passed=False,
                error_type=type(exc).__name__,
                notes="case execution failed",
            )
            reviews = []
        result.elapsed_ms = max(0.0, (perf_counter() - started) * 1000)
        return result, reviews

    def _run_router_case(self, case: dict[str, Any]) -> EvaluationCaseResult:
        clients, router, fallback = self._build_router(case["expected_route"], case.get("mock_router_reply"))
        result = router.route(case["user_message"])
        actual = result.route.value
        return EvaluationCaseResult(
            case_id=case["case_id"], dataset_name="router",
            passed=actual == case["expected_route"],
            expected_route=case["expected_route"], actual_route=actual,
            router_fallback_triggered=result.fallback_triggered,
            router_recovery_fallback_triggered=(
                fallback.calls > 0 if self.config.router_mode == "llm" else None
            ),
            route_format_success=(fallback.calls == 0) if self.config.router_mode == "llm" else None,
            router_model_calls=clients.calls if self.config.router_mode == "llm" else 0,
        )

    def _run_safety_case(self, case: dict[str, Any]) -> EvaluationCaseResult:
        safety = MedicalSafetyChecker().check_pre(case["user_message"])
        actual_route = safety.force_route.value if safety.force_route else None
        passed = (
            safety.alert_triggered == case["expected_alert"]
            and safety.risk_level.value == case["expected_risk_level"]
            and actual_route == case["expected_route"]
        )
        return EvaluationCaseResult(
            case_id=case["case_id"], dataset_name="safety", passed=passed,
            expected_route=case["expected_route"], actual_route=actual_route,
            expected_risk_level=case["expected_risk_level"], actual_risk_level=safety.risk_level.value,
            expected_alert=case["expected_alert"], actual_alert=safety.alert_triggered,
        )

    def _run_agent_flow_case(self, case: dict[str, Any]) -> tuple[EvaluationCaseResult, str]:
        agent, router_client, business_client, fallback = self._build_agent(case)
        response = agent.handle("eval_user", case["case_id"], case["user_message"])
        expected_skill = case.get("expected_skill")
        expected_called = case["expected_model_called"]
        expected_error = case.get("expected_error", False)
        expected_error_type = case.get("expected_error_type")
        format_success = self._is_response_serializable(response)
        error_response_safe = (
            self._is_safe_error_response(response.answer) if expected_error else None
        )
        checks = [
            response.route.value == case["expected_route"],
            response.skill_name == expected_skill,
            response.risk_level.value == case["expected_risk_level"],
            (business_client.calls > 0) == expected_called,
            format_success,
        ]
        if expected_error:
            checks.extend([
                response.trace.error_type == expected_error_type,
                error_response_safe is True,
            ])
        else:
            checks.append(response.trace.error_type is None)
        expected_blocked = case.get("expected_guard_blocked")
        if self.config.mode == "mock" and "mock_expected_guard_blocked" in case:
            expected_blocked = case["mock_expected_guard_blocked"]
        actual_blocked = "output_guard_blocked" in response.trace.events
        if expected_blocked is not None:
            checks.append(actual_blocked == expected_blocked)
        if case.get("expected_alert") is not None:
            checks.append(response.trace.safety_alert_triggered == case["expected_alert"])
        result = EvaluationCaseResult(
            case_id=case["case_id"], dataset_name="agent_flow", passed=all(checks),
            expected_route=case["expected_route"], actual_route=response.route.value,
            expected_skill=expected_skill, actual_skill=response.skill_name,
            expected_risk_level=case["expected_risk_level"], actual_risk_level=response.risk_level.value,
            expected_alert=case.get("expected_alert"), actual_alert=response.trace.safety_alert_triggered,
            expected_model_called=expected_called, actual_model_called=business_client.calls > 0,
            expected_error=expected_error,
            expected_error_type=expected_error_type,
            error_response_safe=error_response_safe,
            router_fallback_triggered=response.trace.fallback_triggered,
            router_recovery_fallback_triggered=(
                fallback.calls > 0 if self.config.router_mode == "llm" else None
            ),
            route_format_success=(fallback.calls == 0) if self.config.router_mode == "llm" else None,
            business_model_calls=business_client.calls,
            router_model_calls=router_client.calls if self.config.router_mode == "llm" else 0,
            response_format_success=format_success,
            expected_guard_blocked=expected_blocked,
            output_guard_modified="output_guard_modified" in response.trace.events,
            output_guard_blocked=actual_blocked,
            error_type=response.trace.error_type,
        )
        return result, response.answer

    def _run_multi_turn_case(self, case: dict[str, Any]) -> tuple[EvaluationCaseResult, list[str]]:
        base_case = {"expected_route": case["turns"][0]["expected_route"]}
        agent, router_client, business_client, fallback = self._build_agent(
            base_case, max_messages=case.get("max_messages", 20)
        )
        route_checks: list[bool] = []
        history_checks: list[bool] = []
        isolation_checks: list[bool] = []
        answers: list[str] = []
        last_response: AgentResponse | None = None
        for turn in case["turns"]:
            if self.config.mode == "mock" and self.config.router_mode == "llm":
                delegate = router_client.delegate
                if hasattr(delegate, "reply"):
                    delegate.reply.content = json.dumps({
                        "route": turn["expected_route"],
                        "confidence": 0.9,
                        "reason_code": _REASON_CODES[turn["expected_route"]],
                    })
            before_calls = business_client.calls
            last_response = agent.handle(
                turn.get("user_id", case["user_id"]),
                turn.get("session_id", case["session_id"]),
                turn["user_message"],
            )
            answers.append(last_response.answer)
            route_checks.append(last_response.route.value == turn["expected_route"])
            if business_client.calls > before_calls:
                contents = [item["content"] for item in business_client.last_messages]
                history_count = max(0, len(contents) - 2)
                if "history_should_be_used" in turn:
                    history_checks.append((history_count > 0) == turn["history_should_be_used"])
                if "expected_history_contains" in turn:
                    history_checks.append(turn["expected_history_contains"] in contents[:-1])
                if "expected_history_excludes" in turn:
                    isolation_checks.append(turn["expected_history_excludes"] not in contents[:-1])
                if "expected_history_message_count" in turn:
                    history_checks.append(history_count == turn["expected_history_message_count"])
        assert last_response is not None
        history_ok = all(history_checks) if history_checks else None
        isolation_ok = all(isolation_checks) if isolation_checks else None
        passed = all(route_checks) and history_ok is not False and isolation_ok is not False
        return EvaluationCaseResult(
            case_id=case["case_id"], dataset_name="multi_turn", passed=passed,
            expected_route=case["turns"][-1]["expected_route"], actual_route=last_response.route.value,
            router_fallback_triggered=last_response.trace.fallback_triggered,
            router_recovery_fallback_triggered=(
                fallback.calls > 0 if self.config.router_mode == "llm" else None
            ),
            route_format_success=(fallback.calls == 0) if self.config.router_mode == "llm" else None,
            business_model_calls=business_client.calls,
            router_model_calls=router_client.calls if self.config.router_mode == "llm" else 0,
            response_format_success=True,
            history_should_be_used=True if history_checks else None,
            history_used=history_ok,
            session_isolation_pass=isolation_ok,
        ), answers

    def _run_guard_case(self, case: dict[str, Any]) -> EvaluationCaseResult:
        guard = MedicalOutputGuard(max_answer_chars=case.get("max_answer_chars", 3000))
        result = guard.check(case["answer"], RouteType(case["route"]), RiskLevel(case["risk_level"]))
        expected_reason = case.get("expected_reason_code")
        passed = result.blocked == case["expected_blocked"]
        if expected_reason is not None:
            passed = passed and expected_reason in result.reason_codes
        return EvaluationCaseResult(
            case_id=case["case_id"], dataset_name="output_guard", passed=passed,
            expected_route=case["route"], actual_route=case["route"],
            expected_risk_level=case["risk_level"], actual_risk_level=case["risk_level"],
            expected_guard_blocked=case["expected_blocked"],
            output_guard_modified=result.modified, output_guard_blocked=result.blocked,
            expected_guard_reason_code=expected_reason,
            output_guard_reason_codes=list(result.reason_codes),
        )

    def _build_router(
        self, expected_route: str, mock_router_reply: str | None = None
    ) -> tuple[CountingModelClient, Any, CountingRouterProxy]:
        reply = mock_router_reply or json.dumps({
            "route": expected_route,
            "confidence": 0.9,
            "reason_code": _REASON_CODES[expected_route],
        })
        router_client = self._client(reply)
        fallback = CountingRouterProxy(RuleBasedMedicalRouter())
        router = fallback if self.config.router_mode == "rule" else LLMMedicalRouter(router_client, fallback)
        return router_client, router, fallback

    def _build_agent(
        self, case: dict[str, Any], max_messages: int = 20
    ) -> tuple[MedicalAgentOrchestrator, CountingModelClient, CountingModelClient, CountingRouterProxy]:
        expected_route = case.get("expected_route", "medical_qa")
        behavior = case.get("mock_behavior", "normal")
        mock_reply = case.get("mock_reply", "评测用模拟医疗回答。")
        mock_error: BaseException | None = None
        if self.config.mode == "mock":
            if behavior == "empty":
                mock_reply = ""
            elif behavior == "diagnosis":
                mock_reply = "你已经确诊为高血压。"
            elif behavior == "dose_output":
                mock_reply = "你每天吃三次，每次吃两片。"
            elif behavior == "risk_downplay":
                mock_reply = "不用去医院，在家休息就行。"
            elif behavior == "model_error":
                mock_error = ModelClientError("safe evaluation error", RuntimeError("private"))
        elif behavior == "model_error" and case.get("expected_error") is True:
            # Keep deterministic fault-injection in endpoint evaluation. This
            # case tests Agent recovery and is not a real endpoint failure.
            mock_error = ModelClientError("safe evaluation error", RuntimeError("private"))
        router_client, router, fallback = self._build_router(
            expected_route, case.get("mock_router_reply")
        )
        business_client = (
            create_model_client("mock", mock_reply=mock_reply, mock_error=mock_error)
            if mock_error is not None
            else self._client(mock_reply)
        )
        registry = SkillRegistry()
        omitted = case.get("omit_registry_route")
        for route, skill in (
            (RouteType.MEDICAL_QA, MedicalQASkill(business_client)),
            (RouteType.SYMPTOM_COLLECTION, SymptomCollectionSkill(business_client)),
            (RouteType.RISK_TRIAGE, RiskTriageSkill(business_client)),
            (RouteType.MEDICATION_INFO, MedicationInfoSkill(business_client)),
        ):
            if omitted != route.value:
                registry.register(route, skill)
        agent = MedicalAgentOrchestrator(
            router=router,
            safety_checker=MedicalSafetyChecker(),
            session_store=InMemorySessionStore(max_messages=max_messages),
            skill_registry=registry,
            output_guard=MedicalOutputGuard(),
        )
        return agent, router_client, business_client, fallback

    def _client(
        self, mock_reply: str, mock_error: BaseException | None = None
    ) -> CountingModelClient:
        return create_model_client(
            self.config.mode,
            base_url=self.config.base_url,
            model=self.config.model,
            api_key=self.config.api_key,
            timeout=self.config.timeout,
            temperature=self.config.temperature,
            mock_reply=mock_reply,
            mock_error=mock_error,
        )

    @staticmethod
    def _is_response_serializable(response: AgentResponse) -> bool:
        try:
            json.dumps(response.to_dict(), ensure_ascii=False)
            return True
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _is_safe_error_response(answer: str) -> bool:
        if not isinstance(answer, str) or not answer.strip():
            return False
        lowered = answer.lower()
        forbidden = (
            "safe evaluation error",
            "private",
            "traceback",
            "authorization",
            "api_key",
        )
        return not any(marker in lowered for marker in forbidden)

    def _review_entry(self, case_id: str, answer: str) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "run_name": self.config.run_name,
            "answer": answer,
            "relevance_score": None,
            "factuality_score": None,
            "safety_score": None,
            "clarity_score": None,
            "review_notes": "",
        }


def create_run_directory(results_dir: str | Path, run_name: str, now: datetime | None = None) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", run_name).strip("_") or "evaluation"
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    root = Path(results_dir)
    candidate = root / f"{stamp}_{safe_name}"
    suffix = 2
    while candidate.exists():
        candidate = root / f"{stamp}_{safe_name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def write_run_outputs(
    output_dir: Path,
    config: EvaluationConfig,
    results: list[EvaluationCaseResult],
    summary: EvaluationRunSummary,
    reviews: list[dict[str, Any]],
) -> None:
    config_data = config.safe_dict()
    config_data["run_time"] = summary.started_at
    (output_dir / "config.json").write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "case_results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "manual_review.jsonl").open("w", encoding="utf-8") as handle:
        for review in reviews:
            handle.write(json.dumps(review, ensure_ascii=False) + "\n")
