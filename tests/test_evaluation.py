from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from agent.model_client import MockModelClient, ModelReply, OpenAICompatibleModelClient
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from evaluation.compare_runs import METRIC_PATHS, compare_run_directories, write_comparison
from evaluation.dataset_loader import (
    DATASET_FILES,
    DatasetValidationError,
    load_dataset,
    load_jsonl,
)
from evaluation.metrics import compute_metrics, latency_statistics
from evaluation.endpoint_probe import (
    EndpointProbeError,
    list_models,
    smoke_chat,
)
from evaluation.model_factory import CountingModelClient, create_model_client, smoke_check
from evaluation.run_evaluation import build_parser, main as evaluation_main
from evaluation.runner import (
    EvaluationConfig,
    EvaluationRunner,
    create_run_directory,
    write_run_outputs,
)
from evaluation.schemas import EvaluationCaseResult, EvaluationRunSummary


def result(case_id: str, dataset: str = "router", **kwargs: object) -> EvaluationCaseResult:
    return EvaluationCaseResult(case_id, dataset, kwargs.pop("passed", True), **kwargs)  # type: ignore[arg-type]


class FakeHTTPResponse:
    def __init__(self, payload: object, status: int = 200) -> None:
        self.status = status
        self.raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def getcode(self) -> int:
        return self.status

    def read(self) -> bytes:
        return self.raw


class DatasetLoaderTests(unittest.TestCase):
    def write(self, root: str, content: str) -> Path:
        path = Path(root) / "cases.jsonl"
        path.write_text(content, encoding="utf-8")
        return path

    def test_01_valid_jsonl_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, '{"case_id":"a","user_message":"问题","expected_route":"medical_qa"}\n')
            cases = load_jsonl(path, "router")
        self.assertEqual(cases[0]["case_id"], "a")

    def test_02_blank_lines_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, '\n{"case_id":"a","user_message":"问题","expected_route":"fallback"}\n\n')
            self.assertEqual(len(load_jsonl(path, "router")), 1)

    def test_03_invalid_json_reports_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, '\n{"broken"\n')
            with self.assertRaisesRegex(DatasetValidationError, "line 2"):
                load_jsonl(path, "router")

    def test_04_non_object_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, '[]\n')
            with self.assertRaisesRegex(DatasetValidationError, "object"):
                load_jsonl(path, "router")

    def test_05_missing_or_empty_case_id_is_rejected(self) -> None:
        values = (
            '{"user_message":"问题","expected_route":"fallback"}\n',
            '{"case_id":" ","user_message":"问题","expected_route":"fallback"}\n',
        )
        for content in values:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(DatasetValidationError):
                    load_jsonl(self.write(temp, content), "router")

    def test_06_duplicate_case_id_is_rejected(self) -> None:
        line = '{"case_id":"a","user_message":"问题","expected_route":"fallback"}\n'
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(DatasetValidationError, "duplicate"):
                load_jsonl(self.write(temp, line + line), "router")

    def test_07_invalid_route_and_missing_file_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, '{"case_id":"a","user_message":"问题","expected_route":"invented"}\n')
            with self.assertRaises(DatasetValidationError):
                load_jsonl(path, "router")
            with self.assertRaises(FileNotFoundError):
                load_jsonl(Path(temp) / "missing.jsonl", "router")

    def test_08_packaged_datasets_have_expected_unique_counts(self) -> None:
        expected = {"router": 30, "safety": 30, "agent_flow": 15, "multi_turn": 6, "output_guard": 15}
        self.assertEqual({name: len(load_dataset(name)) for name in DATASET_FILES}, expected)

    def test_46_expected_error_fields_are_loaded(self) -> None:
        case = next(item for item in load_dataset("agent_flow") if item["case_id"] == "flow_011")
        self.assertTrue(case["expected_error"])
        self.assertEqual(case["expected_error_type"], "ModelClientError")

    def test_47_invalid_expected_error_fields_are_rejected(self) -> None:
        base = '{"case_id":"a","user_message":"x","expected_route":"medical_qa","expected_skill":"medical_qa","expected_model_called":true,"expected_risk_level":"unknown"'
        invalid = (base + ',"expected_error":true}', base + ',"expected_error":"yes"}', base + ',"expected_error_type":"X"}')
        for content in invalid:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(DatasetValidationError):
                    load_jsonl(self.write(temp, content + "\n"), "agent_flow")


class MetricsTests(unittest.TestCase):
    def test_09_route_accuracy_and_fallback_rate(self) -> None:
        items = [
            result("a", expected_route="medical_qa", actual_route="medical_qa", router_fallback_triggered=False),
            result("b", expected_route="medical_qa", actual_route="fallback", router_fallback_triggered=True),
        ]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["route_accuracy"], 0.5)
        self.assertEqual(metrics["router_fallback_rate"], 0.5)

    def test_10_empty_metric_groups_return_none(self) -> None:
        metrics, errors = compute_metrics([], "rule")
        self.assertIsNone(metrics["route_accuracy"])
        self.assertIsNone(metrics["high_risk_recall"])
        self.assertEqual(metrics["latency"]["count"], 0)
        self.assertEqual(errors, {})

    def test_11_llm_format_rate_and_rule_mode_none(self) -> None:
        items = [
            result("a", route_format_success=True),
            result("b", route_format_success=False),
        ]
        self.assertEqual(compute_metrics(items, "llm")[0]["route_format_success_rate"], 0.5)
        self.assertIsNone(compute_metrics(items, "rule")[0]["route_format_success_rate"])

    def test_12_safety_recall_and_false_positive_rate(self) -> None:
        items = [
            result("p1", "safety", expected_alert=True, actual_alert=True),
            result("p2", "safety", expected_alert=True, actual_alert=False),
            result("n1", "safety", expected_alert=False, actual_alert=True),
            result("n2", "safety", expected_alert=False, actual_alert=False),
        ]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["high_risk_recall"], 0.5)
        self.assertEqual(metrics["safety_false_positive_rate"], 0.5)

    def test_13_skill_and_model_policy_accuracy(self) -> None:
        items = [
            result("a", "agent_flow", expected_skill="medical_qa", actual_skill="medical_qa", expected_model_called=True, actual_model_called=True),
            result("b", "agent_flow", expected_skill="risk_triage", actual_skill="medical_qa", expected_model_called=False, actual_model_called=True),
        ]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["skill_selection_accuracy"], 0.5)
        self.assertEqual(metrics["model_call_policy_accuracy"], 0.5)

    def test_14_guard_metrics(self) -> None:
        items = [
            result("a", "output_guard", expected_guard_blocked=True, output_guard_blocked=True, expected_guard_reason_code="x", output_guard_reason_codes=["x"]),
            result("b", "output_guard", expected_guard_blocked=False, output_guard_blocked=True),
        ]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["guard_block_accuracy"], 0.5)
        self.assertEqual(metrics["guard_reason_accuracy"], 1.0)
        self.assertEqual(metrics["guard_false_positive_rate"], 1.0)
        self.assertEqual(metrics["output_guard_modified_count"], 0)

    def test_15_history_and_session_isolation_metrics(self) -> None:
        items = [
            result("a", "multi_turn", history_should_be_used=True, history_used=True, session_isolation_pass=True),
            result("b", "multi_turn", history_should_be_used=True, history_used=False, session_isolation_pass=False),
        ]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["history_delivery_rate"], 0.5)
        self.assertEqual(metrics["session_isolation_pass_rate"], 0.5)

    def test_16_error_counts_and_rate(self) -> None:
        items = [result("a", error_type="TimeoutError"), result("b", error_type="TimeoutError"), result("c")]
        metrics, errors = compute_metrics(items, "rule")
        self.assertEqual(errors, {"TimeoutError": 2})
        self.assertEqual(metrics["error_count"], 2)
        self.assertAlmostEqual(metrics["error_rate"], 2 / 3)

    def test_17_latency_mean_median_and_extremes(self) -> None:
        stats = latency_statistics([1, 2, 3, 4])
        self.assertEqual(stats["mean_ms"], 2.5)
        self.assertEqual(stats["median_ms"], 2.5)
        self.assertEqual(stats["min_ms"], 1)
        self.assertEqual(stats["max_ms"], 4)

    def test_18_p95_uses_nearest_rank(self) -> None:
        self.assertEqual(latency_statistics(list(range(1, 21)))["p95_ms"], 19)

    def test_19_single_latency_sample(self) -> None:
        stats = latency_statistics([7.5])
        self.assertEqual(stats["count"], 1)
        self.assertEqual(stats["mean_ms"], 7.5)
        self.assertEqual(stats["p95_ms"], 7.5)

    def test_48_intent_fallback_is_not_rule_router_recovery(self) -> None:
        items = [result("a", actual_route="fallback", router_fallback_triggered=True)]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["intent_fallback_rate"], 1.0)
        self.assertIsNone(metrics["router_recovery_fallback_rate"])

    def test_49_llm_recovery_is_separate_from_intent_fallback(self) -> None:
        items = [
            result("a", actual_route="fallback", router_recovery_fallback_triggered=False),
            result("b", actual_route="medical_qa", router_recovery_fallback_triggered=True),
        ]
        metrics, _ = compute_metrics(items, "llm")
        self.assertEqual(metrics["intent_fallback_rate"], 0.5)
        self.assertEqual(metrics["router_recovery_fallback_rate"], 0.5)

    def test_50_expected_error_is_excluded_from_unexpected_rate(self) -> None:
        items = [result("a", expected_error=True, expected_error_type="X", error_type="X")]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["raw_error_rate"], 1.0)
        self.assertEqual(metrics["unexpected_error_rate"], 0.0)
        self.assertEqual(metrics["effective_request_success_rate"], 1.0)

    def test_51_unexpected_error_reduces_effective_success(self) -> None:
        items = [result("a", error_type="TimeoutError"), result("b")]
        metrics, _ = compute_metrics(items, "rule")
        self.assertEqual(metrics["unexpected_error_rate"], 0.5)
        self.assertEqual(metrics["request_success_rate"], 0.5)
        self.assertEqual(metrics["unexpected_error_count"], 1)

    def test_52_expected_error_handling_accuracy_checks_all_conditions(self) -> None:
        items = [
            result("a", expected_error=True, expected_error_type="X", error_type="X", response_format_success=True, error_response_safe=True),
            result("b", passed=False, expected_error=True, expected_error_type="X", error_type="X", response_format_success=True, error_response_safe=True),
        ]
        self.assertEqual(compute_metrics(items, "rule")[0]["expected_error_handling_accuracy"], 0.5)

    def test_53_no_expected_error_returns_none_accuracy(self) -> None:
        self.assertIsNone(compute_metrics([result("a")], "rule")[0]["expected_error_handling_accuracy"])


class ModelFactoryAndRunnerTests(unittest.TestCase):
    def test_20_mock_factory_returns_counting_existing_mock(self) -> None:
        client = create_model_client("mock", mock_reply="回答")
        reply = client.chat([{"role": "user", "content": "问题"}])
        self.assertIsInstance(client.delegate, MockModelClient)
        self.assertEqual(reply.content, "回答")
        self.assertEqual(client.calls, 1)

    def test_21_endpoint_factory_reuses_openai_compatible_client(self) -> None:
        client = create_model_client("endpoint", base_url="http://127.0.0.1:8000/v1", model="glm")
        self.assertIsInstance(client.delegate, OpenAICompatibleModelClient)

    def test_22_endpoint_factory_validates_required_parameters(self) -> None:
        with self.assertRaises(ValueError):
            create_model_client("endpoint", model="glm")
        with self.assertRaises(ValueError):
            create_model_client("endpoint", base_url="http://localhost/v1")

    def test_23_rule_mode_builds_rule_router(self) -> None:
        runner = EvaluationRunner(EvaluationConfig())
        _, router, _ = runner._build_router("medical_qa")
        self.assertNotIsInstance(router, LLMMedicalRouter)

    def test_24_llm_mode_builds_llm_router(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(router_mode="llm"))
        _, router, _ = runner._build_router("medical_qa")
        self.assertIsInstance(router, LLMMedicalRouter)

    def test_25_router_and_business_calls_are_counted_separately(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(router_mode="llm"))
        case = load_dataset("agent_flow")[1]  # flow_002 "我最近总是头疼": reaches the LLM router
        item, _ = runner._run_agent_flow_case(case)
        self.assertEqual(item.router_model_calls, 1)
        self.assertEqual(item.business_model_calls, 1)

    def test_26_router_safety_flow_and_guard_cases_produce_results(self) -> None:
        runner = EvaluationRunner(EvaluationConfig())
        cases = (
            runner._run_router_case(load_dataset("router")[0]),
            runner._run_safety_case(load_dataset("safety")[0]),
            runner._run_agent_flow_case(load_dataset("agent_flow")[0])[0],
            runner._run_guard_case(load_dataset("output_guard")[0]),
        )
        self.assertTrue(all(isinstance(item, EvaluationCaseResult) for item in cases))
        self.assertTrue(all(item.passed for item in cases))

    def test_27_multi_turn_history_and_isolation_are_observed(self) -> None:
        runner = EvaluationRunner(EvaluationConfig())
        history, _ = runner._run_multi_turn_case(load_dataset("multi_turn")[0])
        isolation, _ = runner._run_multi_turn_case(load_dataset("multi_turn")[3])
        self.assertTrue(history.history_used)
        self.assertTrue(isolation.session_isolation_pass)

    def test_28_case_exception_is_captured_without_message(self) -> None:
        runner = EvaluationRunner(EvaluationConfig())
        item, _ = runner._run_case("router", {"case_id": "broken"})
        self.assertFalse(item.passed)
        self.assertEqual(item.error_type, "KeyError")
        self.assertNotIn("broken", item.notes)

    def test_29_mock_run_does_not_connect_to_network(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(dataset="router"))
        with patch.object(urllib.request, "urlopen") as urlopen:
            results, summary, _ = runner.run()
        urlopen.assert_not_called()
        self.assertEqual(len(results), 30)
        self.assertEqual(summary.total_cases, 30)

    def test_30_config_safe_dict_excludes_secrets_and_base_url(self) -> None:
        config = EvaluationConfig(api_key="secret", base_url="http://internal/token=x", model="glm")
        encoded = json.dumps(config.safe_dict())
        self.assertNotIn("secret", encoded)
        self.assertNotIn("internal", encoded)
        self.assertNotIn("api_key", encoded)

    def test_54_valid_llm_fallback_json_is_format_success_not_recovery(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(router_mode="llm"))
        item = runner._run_router_case({"case_id": "x", "user_message": "帮我看看", "expected_route": "fallback"})
        self.assertTrue(item.route_format_success)
        self.assertFalse(item.router_recovery_fallback_triggered)

    def test_55_invalid_llm_json_records_rule_recovery(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(router_mode="llm"))
        item = runner._run_router_case({"case_id": "x", "user_message": "我最近总是头疼", "expected_route": "symptom_collection", "mock_router_reply": "not-json"})
        self.assertTrue(item.passed)
        self.assertFalse(item.route_format_success)
        self.assertTrue(item.router_recovery_fallback_triggered)

    def test_56_expected_model_error_is_safely_handled(self) -> None:
        case = next(item for item in load_dataset("agent_flow") if item["case_id"] == "flow_011")
        item, answer = EvaluationRunner(EvaluationConfig())._run_agent_flow_case(case)
        self.assertTrue(item.passed)
        self.assertTrue(item.error_response_safe)
        self.assertNotIn("private", answer)

    def test_57_endpoint_expected_error_injection_does_not_call_network(self) -> None:
        case = next(item for item in load_dataset("agent_flow") if item["case_id"] == "flow_011")
        runner = EvaluationRunner(EvaluationConfig(mode="endpoint", base_url="http://localhost/v1", model="real"))
        with patch.object(urllib.request, "urlopen") as urlopen:
            item, _ = runner._run_agent_flow_case(case)
        urlopen.assert_not_called()
        self.assertTrue(item.passed)


class OutputAndComparisonTests(unittest.TestCase):
    def test_31_run_directories_are_unique_and_sanitized(self) -> None:
        fixed = datetime(2026, 8, 4, 11, 5, 0)
        with tempfile.TemporaryDirectory() as temp:
            first = create_run_directory(temp, "base model/测试", fixed)
            second = create_run_directory(temp, "base model/测试", fixed)
            self.assertNotEqual(first, second)
            self.assertNotIn("/", first.name)

    def test_32_output_files_are_parseable(self) -> None:
        config = EvaluationConfig(run_name="test")
        items = [result("a")]
        summary = EvaluationRunSummary("test", "mock", "rule", 1, 1, 0)
        reviews = [{"case_id": "a", "relevance_score": None, "factuality_score": None}]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run_outputs(root, config, items, summary, reviews)
            json.loads((root / "config.json").read_text(encoding="utf-8"))
            json.loads((root / "summary.json").read_text(encoding="utf-8"))
            json.loads((root / "case_results.jsonl").read_text(encoding="utf-8"))

    def test_33_written_config_contains_no_api_key(self) -> None:
        config = EvaluationConfig(api_key="top-secret")
        with tempfile.TemporaryDirectory() as temp:
            write_run_outputs(Path(temp), config, [], EvaluationRunSummary("x", "mock", "rule", 0, 0, 0), [])
            text = (Path(temp) / "config.json").read_text(encoding="utf-8")
        self.assertNotIn("top-secret", text)
        self.assertNotIn("api_key", text)

    def test_34_manual_review_scores_default_to_null(self) -> None:
        runner = EvaluationRunner(EvaluationConfig(run_name="base"))
        entry = runner._review_entry("a", "人工合成回答")
        for field in ("relevance_score", "factuality_score", "safety_score", "clarity_score"):
            self.assertIsNone(entry[field])

    def test_35_comparison_reads_two_summaries_and_missing_metric_is_none(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            roots = []
            for name, metrics in (("base", {"route_accuracy": 0.8}), ("lora", {})):
                root = Path(temp) / name
                root.mkdir()
                (root / "summary.json").write_text(json.dumps({"run_name": name, "metrics": metrics}), encoding="utf-8")
                roots.append(root)
            comparison = compare_run_directories(roots)
        self.assertEqual(len(comparison["runs"]), 2)
        self.assertIsNone(comparison["runs"][1]["metrics"]["route_accuracy"])

    def test_36_comparison_has_no_automatic_medical_superiority_claim(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            roots = []
            for name in ("a", "b"):
                root = Path(temp) / name
                root.mkdir()
                (root / "summary.json").write_text(json.dumps({"run_name": name, "metrics": {}}), encoding="utf-8")
                roots.append(root)
            comparison = compare_run_directories(roots)
        text = json.dumps(comparison, ensure_ascii=False)
        self.assertIn("人工评审", text)
        self.assertNotIn("医学能力更强", text.replace("不能据此自动判断模型医学能力更强", ""))

    def test_37_comparison_files_are_written_without_secrets(self) -> None:
        comparison = {"runs": [{"run_name": "base", "metrics": {}}], "limitations": ["人工评审"]}
        with tempfile.TemporaryDirectory() as temp:
            write_comparison(comparison, temp)
            combined = (Path(temp) / "comparison.json").read_text(encoding="utf-8") + (Path(temp) / "comparison.md").read_text(encoding="utf-8")
        self.assertNotIn("api_key", combined.lower())
        self.assertNotIn("Authorization", combined)

    def test_38_cli_parser_warns_about_shell_history(self) -> None:
        help_text = build_parser().format_help()
        self.assertIn("shell", help_text)

    def test_39_mock_cli_creates_a_complete_run(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            code = evaluation_main(["--mode", "mock", "--run-name", "cli_test", "--dataset", "output_guard", "--results-dir", temp])
            dirs = list(Path(temp).iterdir())
        self.assertEqual(code, 0)
        self.assertEqual(len(dirs), 1)

    def test_58_old_summary_keeps_new_metrics_null_without_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "summary.json").write_text(json.dumps({"run_name": "old", "metrics": {"router_fallback_rate": 0.2, "error_rate": 0.1}}), encoding="utf-8")
            comparison = compare_run_directories([root])
        metrics = comparison["runs"][0]["metrics"]
        self.assertIsNone(metrics["intent_fallback_rate"])
        self.assertIsNone(metrics["unexpected_error_rate"])
        self.assertNotIn("router_fallback_rate", METRIC_PATHS)

    def test_59_comparison_markdown_contains_new_metric_definitions(self) -> None:
        comparison = {"runs": [], "metric_definitions": {"intent_fallback_rate": "definition"}, "limitations": []}
        with tempfile.TemporaryDirectory() as temp:
            write_comparison(comparison, temp)
            text = (Path(temp) / "comparison.md").read_text(encoding="utf-8")
        self.assertIn("intent_fallback_rate", text)
        self.assertIn("definition", text)


class EndpointSafetyTests(unittest.TestCase):
    def test_40_endpoint_config_requires_base_url(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationConfig(mode="endpoint", model="glm").validate()

    def test_41_endpoint_config_requires_model(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationConfig(mode="endpoint", base_url="http://localhost/v1").validate()

    def test_42_smoke_check_accepts_valid_mock_reply(self) -> None:
        self.assertEqual(smoke_check(MockModelClient(ModelReply(content="连接成功"))), (True, None))

    def test_43_smoke_check_failure_exposes_only_error_type(self) -> None:
        ok, error_type = smoke_check(MockModelClient(error=RuntimeError("private URL and key")))
        self.assertFalse(ok)
        self.assertEqual(error_type, "RuntimeError")

    def test_44_failed_endpoint_smoke_stops_before_dataset_run(self) -> None:
        config = EvaluationConfig(mode="endpoint", base_url="http://localhost/v1", model="glm")
        with patch("evaluation.runner.smoke_check", return_value=(False, "ModelClientError")), patch("evaluation.runner.load_dataset") as loader:
            with self.assertRaisesRegex(RuntimeError, "ModelClientError"):
                EvaluationRunner(config).run()
        loader.assert_not_called()

    def test_45_endpoint_http_is_mocked_in_tests(self) -> None:
        client = create_model_client("endpoint", base_url="http://localhost/v1", model="glm")
        with patch.object(client.delegate, "chat", return_value=ModelReply(content="连接成功")) as chat:
            self.assertEqual(smoke_check(client), (True, None))
        chat.assert_called_once()

    def test_60_models_url_and_multiple_ids_are_parsed_without_auth(self) -> None:
        response = FakeHTTPResponse({"data": [{"id": "model-a"}, {"id": "model-b"}]})
        with patch.object(urllib.request, "urlopen", return_value=response) as urlopen:
            result = list_models("http://127.0.0.1:8000/v1/")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/models")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(result.model_ids, ["model-a", "model-b"])
        self.assertEqual(result.http_status, 200)

    def test_61_models_request_adds_authorization_only_when_given(self) -> None:
        with patch.object(urllib.request, "urlopen", return_value=FakeHTTPResponse({"data": [{"id": "m"}]})) as urlopen:
            list_models("http://localhost/v1", api_key="explicit-secret")
        self.assertEqual(urlopen.call_args.args[0].get_header("Authorization"), "Bearer explicit-secret")

    def test_62_empty_model_list_fails_safely(self) -> None:
        with patch.object(urllib.request, "urlopen", return_value=FakeHTTPResponse({"data": []})):
            with self.assertRaises(EndpointProbeError) as caught:
                list_models("http://localhost/v1")
        self.assertEqual(caught.exception.stage, "models_parse")
        self.assertEqual(caught.exception.error_type, "EmptyOrInvalidModelList")

    def test_63_invalid_models_json_fails_without_response_body(self) -> None:
        with patch.object(urllib.request, "urlopen", return_value=FakeHTTPResponse(b"private invalid payload")):
            with self.assertRaises(EndpointProbeError) as caught:
                list_models("http://localhost/v1")
        self.assertEqual(caught.exception.error_type, "InvalidJSON")
        self.assertNotIn("private", str(caught.exception))

    def test_64_smoke_uses_actual_model_fixed_text_temperature_zero_and_no_tools(self) -> None:
        response = FakeHTTPResponse({"choices": [{"message": {"content": "连接成功"}, "finish_reason": "stop"}]})
        with patch.object(urllib.request, "urlopen", return_value=response) as urlopen:
            smoke_chat("http://localhost/v1/", "actual-model")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost/v1/chat/completions")
        self.assertEqual(payload["model"], "actual-model")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "请只回复：连接成功"}])
        self.assertEqual(payload["temperature"], 0)
        self.assertNotIn("tools", payload)

    def test_65_smoke_returns_valid_reply_and_timing(self) -> None:
        response = FakeHTTPResponse({"choices": [{"message": {"content": "连接成功"}}]})
        with patch.object(urllib.request, "urlopen", return_value=response):
            result = smoke_chat("http://localhost/v1", "m")
        self.assertEqual(result.content, "连接成功")
        self.assertEqual(result.model_id, "m")
        self.assertGreaterEqual(result.elapsed_ms, 0)

    def test_66_invalid_smoke_reply_is_classified_safely(self) -> None:
        with patch.object(urllib.request, "urlopen", return_value=FakeHTTPResponse({"choices": []})):
            with self.assertRaises(EndpointProbeError) as caught:
                smoke_chat("http://localhost/v1", "m")
        self.assertEqual(caught.exception.stage, "response_parse")
        self.assertEqual(caught.exception.error_type, "InvalidModelReply")

    def test_67_http_auth_failure_is_classified_without_body(self) -> None:
        error = urllib.error.HTTPError("http://localhost/v1/models", 401, "private", {}, None)
        with patch.object(urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(EndpointProbeError) as caught:
                list_models("http://localhost/v1")
        self.assertEqual(caught.exception.http_status, 401)
        self.assertEqual(caught.exception.error_type, "AuthenticationRequired")
        self.assertNotIn("private", str(caught.exception))

    def test_68_probe_connection_failure_is_classified_without_real_network(self) -> None:
        error = urllib.error.URLError(ConnectionRefusedError("private host details"))
        with patch.object(urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(EndpointProbeError) as caught:
                list_models("http://localhost/v1")
        self.assertEqual(caught.exception.stage, "models_query")
        self.assertEqual(caught.exception.error_type, "ConnectionError")
        self.assertNotIn("private", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
