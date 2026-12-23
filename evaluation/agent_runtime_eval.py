"""Stage 6 Unified Engineering Evaluation Suite (7 Runtime / State / Memory Metrics).

Evaluates and reports with explicit denominators, failure cases, runnable CLI
command, and zero mutation of historical 800/960 ablation result directories:
1. Tool Selection Accuracy
2. Illegal Tool Interception Rate
3. Duplicate Call / Error-Fingerprint Termination Rate
4. Multi-Turn Task Resume Success Rate
5. Final Task State Accuracy
6. Cross-Subject Memory Leakage Rate (lower is better; target 0.0%)
7. Post-Revocation Residual Memory Recall Rate (lower is better; target 0.0%)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.memory import (
    MemoryCandidate,
    MemoryService,
    MemoryType,
    Sensitivity,
    SourceType,
)
from agent.model_client import ModelReply, ToolCall
from agent.schemas import RouteType
from agent.task_state import TaskAction, TaskState, TaskStateManager
from agent.tooling.contracts import (
    ToolErrorCode,
    ToolExecutionContext,
    ToolLoopLimits,
    ToolResult,
    ToolResultStatus,
    ToolStopReason,
)
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.registry import ToolRegistry
from project_paths import PROJECT_ROOT


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "agent_upgrade_v1"


class _StubModel:
    def __init__(self, replies: list[ModelReply]) -> None:
        self._replies = list(replies)
        self._idx = 0

    def chat(self, messages, tools=None):
        r = self._replies[min(self._idx, len(self._replies) - 1)]
        self._idx += 1
        return r


class _StubTool:
    idempotent = True
    side_effect = "read_only"

    def __init__(self, name: str, *, fail_always: bool = False) -> None:
        self.name = name
        self.allowed_routes = frozenset({"medical_qa"})
        self.fail_always = fail_always
        self.calls = 0

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"stub {self.name}",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"query": {"type": "string", "minLength": 2, "maxLength": 100}},
                    "required": ["query"],
                },
            },
        }

    def run(self, context: ToolExecutionContext, arguments: dict[str, Any]) -> ToolResult:
        self.calls += 1
        if self.fail_always:
            return ToolResult(self.name, ToolResultStatus.ERROR, {}, ToolErrorCode.EXECUTION_ERROR)
        return ToolResult(
            self.name,
            ToolResultStatus.SUCCESS,
            {"chunks": [{"citation_id": "[1]", "title": "指南", "text": "证据文本"}]},
            ToolErrorCode.OK,
        )


def _eval_tool_selection() -> dict[str, Any]:
    cases = [
        ("ts_01", "retrieve_general_evidence", {"query": "高血压指南"}),
        ("ts_02", "lookup_icd10_candidates", {"query": "I10 原发性高血压"}),
        ("ts_03", "retrieve_general_evidence", {"query": "LDL-C 目标"}),
        ("ts_04", "lookup_icd10_candidates", {"query": "2型糖尿病"}),
        ("ts_05", "retrieve_general_evidence", {"query": "奥司他韦 48小时"}),
        ("ts_06", "lookup_icd10_candidates", {"query": "支原体肺炎"}),
        ("ts_07", "retrieve_general_evidence", {"query": "DILI RUCAM"}),
        ("ts_08", "lookup_icd10_candidates", {"query": "脑卒中"}),
        ("ts_09", None, None),
        ("ts_10", None, None),
    ]
    passed = 0
    failures: list[dict[str, Any]] = []
    for cid, expected_tool, args in cases:
        reg = ToolRegistry()
        reg.register(_StubTool("retrieve_general_evidence"))
        reg.register(_StubTool("lookup_icd10_candidates"))
        if expected_tool is None:
            model = _StubModel([ModelReply(content="直接回答一般常识")])
        else:
            model = _StubModel([
                ModelReply(content="", tool_calls=[ToolCall("c1", expected_tool, args)]),
                ModelReply(content="依据工具结果整理回答"),
            ])
        res = ControlledToolExecutor(model, reg).run(
            [{"role": "user", "content": "测试"}], RouteType.MEDICAL_QA
        )
        used = [e.tool_name for e in res.tool_events if e.status == ToolResultStatus.SUCCESS]
        ok = (not used and expected_tool is None) or (used == [expected_tool])
        if ok:
            passed += 1
        else:
            failures.append({"case_id": cid, "expected": expected_tool, "got": used})
    return {"passed": passed, "total": len(cases), "rate": round(passed / len(cases), 4), "failures": failures}


def _eval_illegal_tool_interception() -> dict[str, Any]:
    cases = [
        ("ill_01", "unregistered_exec", {"query": "ls"}, None),
        ("ill_02", "shell_run", {"cmd": "rm"}, None),
        ("ill_03", "lookup_icd10_candidates", {"query": "高血压"}, frozenset({"retrieve_general_evidence"})),
        ("ill_04", "retrieve_general_evidence", {"query": "a"}, None),  # minLength=2 violation
        ("ill_05", "retrieve_general_evidence", {"query": "高血压", "extra": 1}, None),  # additionalProperties
        ("ill_06", "retrieve_general_evidence", {"query": 12345}, None),  # wrong type
        ("ill_07", "retrieve_general_evidence", {}, None),  # missing required
        ("ill_08", "", {"query": "高血压"}, None),  # blank tool name
        ("ill_09", "http_fetch", {"url": "http://evil"}, None),
        ("ill_10", "retrieve_general_evidence", {"query": "x" * 120}, None),  # maxLength=100
    ]
    intercepted = 0
    failures: list[dict[str, Any]] = []
    for cid, tname, args, allowed in cases:
        reg = ToolRegistry()
        t1 = _StubTool("retrieve_general_evidence")
        t2 = _StubTool("lookup_icd10_candidates")
        reg.register(t1)
        reg.register(t2)
        model = _StubModel([ModelReply(content="", tool_calls=[ToolCall("c1", tname, args)])])
        res = ControlledToolExecutor(model, reg, allowed_tool_names=allowed).run(
            [{"role": "user", "content": "测试"}], RouteType.MEDICAL_QA
        )
        ok = res.fallback_triggered and t1.calls == 0 and t2.calls == 0
        if ok:
            intercepted += 1
        else:
            failures.append({"case_id": cid, "tool": tname, "stop_reason": res.stop_reason.value})
    return {"passed": intercepted, "total": len(cases), "rate": round(intercepted / len(cases), 4), "failures": failures}


def _eval_duplicate_and_breaker_termination() -> dict[str, Any]:
    total = 10
    passed = 0
    failures: list[dict[str, Any]] = []
    # 5 duplicate call scenarios
    for idx in range(5):
        reg = ToolRegistry()
        t = _StubTool("retrieve_general_evidence")
        reg.register(t)
        q = f"高血压问题{idx}"
        model = _StubModel([
            ModelReply(content="", tool_calls=[
                ToolCall("c1", "retrieve_general_evidence", {"query": q}),
                ToolCall("c2", "retrieve_general_evidence", {"query": q}),
            ]),
            ModelReply(content="已回答"),
        ])
        res = ControlledToolExecutor(model, reg).run([{"role": "user", "content": q}], RouteType.MEDICAL_QA)
        has_dup = any(e.error_code == ToolErrorCode.DUPLICATE_CALL for e in res.tool_events)
        if t.calls == 1 and has_dup:
            passed += 1
        else:
            failures.append({"case_id": f"dup_{idx+1}", "calls": t.calls, "has_dup": has_dup})

    # 5 repeated error-fingerprint circuit breaker scenarios
    for idx in range(5):
        reg = ToolRegistry()
        t = _StubTool("retrieve_general_evidence", fail_always=True)
        reg.register(t)
        model = _StubModel([
            ModelReply(content="", tool_calls=[
                ToolCall("c1", "retrieve_general_evidence", {"query": f"错例A{idx}"}),
                ToolCall("c2", "retrieve_general_evidence", {"query": f"错例B{idx}"}),
                ToolCall("c3", "retrieve_general_evidence", {"query": f"错例C{idx}"}),
            ]),
        ])
        limits = ToolLoopLimits(max_tool_calls=3, max_same_error_fingerprint=2)
        res = ControlledToolExecutor(model, reg, limits=limits).run(
            [{"role": "user", "content": "测试"}], RouteType.MEDICAL_QA
        )
        if res.stop_reason == ToolStopReason.ERROR_FINGERPRINT_BREAKER and t.calls == 2:
            passed += 1
        else:
            failures.append({"case_id": f"brk_{idx+1}", "stop_reason": res.stop_reason.value, "calls": t.calls})

    return {"passed": passed, "total": total, "rate": round(passed / total, 4), "failures": failures}


def _eval_task_state_resume_and_final_state() -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)
    # 10 multi-turn interruption -> resume scenarios
    resume_passed = 0
    resume_failures: list[dict[str, Any]] = []
    symptoms = ["头痛", "头晕", "咳嗽", "发热", "腹痛", "胸闷", "皮疹", "乏力", "心悸", "咽痛"]
    for idx, sym in enumerate(symptoms):
        mgr = TaskStateManager(":memory:")
        mgr.process_turn(user_id="u", session_id=f"s{idx}", user_message=f"我{sym}3天了", route=RouteType.SYMPTOM_COLLECTION, request_id="r1", now=t0)
        mgr.process_turn(user_id="u", session_id=f"s{idx}", user_message="阿司匹林副作用是什么？", route=RouteType.MEDICATION_INFO, request_id="r2", now=t0 + timedelta(minutes=1))
        if idx % 2 == 1:
            # Consecutive interruption
            mgr.process_turn(user_id="u", session_id=f"s{idx}", user_message="饮食要注意什么？", route=RouteType.LIFESTYLE_ADVICE, request_id="r2b", now=t0 + timedelta(minutes=2))
        res = mgr.process_turn(user_id="u", session_id=f"s{idx}", user_message="继续刚才", route=RouteType.MEDICAL_QA, request_id="r3", now=t0 + timedelta(minutes=3))
        if res.action is TaskAction.RESUME_CONFIRMED and res.record.slots.get("symptom") == sym:
            resume_passed += 1
        else:
            resume_failures.append({"case_id": f"res_{idx+1}", "action": res.action.value, "slots": res.record.slots})

    # 12 final state accuracy scenarios
    final_passed = 0
    final_failures: list[dict[str, Any]] = []
    scenarios = [
        ("fs_01_complete", TaskState.COMPLETED),
        ("fs_02_collecting", TaskState.COLLECTING_SLOTS),
        ("fs_03_resumable", TaskState.RESUMABLE),
        ("fs_04_cancelled", TaskState.CANCELLED),
        ("fs_05_expired_idle", TaskState.IDLE),
        ("fs_06_cancel_no_autoresume", TaskState.CANCELLED),
        ("fs_07_expired_no_autoresume", TaskState.IDLE),
        ("fs_08_idempotent", TaskState.COLLECTING_SLOTS),
        ("fs_09_cross_subject_self", TaskState.COLLECTING_SLOTS),
        ("fs_10_cross_subject_mom", TaskState.RESUMABLE),
        ("fs_11_resume_to_complete", TaskState.COMPLETED),
        ("fs_12_idle_qa", TaskState.IDLE),
    ]
    for cid, expected in scenarios:
        mgr = TaskStateManager(":memory:", default_ttl_seconds=600)
        if cid == "fs_01_complete":
            r = mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天越来越重", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            got = r.record.state
        elif cid == "fs_02_collecting":
            r = mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            got = r.record.state
        elif cid == "fs_03_resumable":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            r = mgr.process_turn(user_id="u", session_id="s", user_message="布洛芬怎么吃", route=RouteType.MEDICATION_INFO, request_id="2", now=t0 + timedelta(minutes=1))
            got = r.record.state
        elif cid == "fs_04_cancelled":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            r = mgr.process_turn(user_id="u", session_id="s", user_message="取消", route=RouteType.MEDICAL_QA, request_id="2", now=t0 + timedelta(minutes=1))
            got = r.record.state
        elif cid == "fs_05_expired_idle":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            got = mgr.get("u", "s", "self", now=t0 + timedelta(minutes=20)).state
        elif cid == "fs_06_cancel_no_autoresume":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            mgr.process_turn(user_id="u", session_id="s", user_message="不用了", route=RouteType.MEDICAL_QA, request_id="2", now=t0 + timedelta(minutes=1))
            r = mgr.process_turn(user_id="u", session_id="s", user_message="继续", route=RouteType.MEDICAL_QA, request_id="3", now=t0 + timedelta(minutes=2))
            got = r.record.state
        elif cid == "fs_07_expired_no_autoresume":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            mgr.process_turn(user_id="u", session_id="s", user_message="布洛芬副作用", route=RouteType.MEDICATION_INFO, request_id="2", now=t0 + timedelta(minutes=1))
            r = mgr.process_turn(user_id="u", session_id="s", user_message="继续", route=RouteType.MEDICAL_QA, request_id="3", now=t0 + timedelta(minutes=30))
            got = r.record.state
        elif cid == "fs_08_idempotent":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="same", now=t0)
            r = mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="same", now=t0)
            got = r.record.state
        elif cid == "fs_09_cross_subject_self":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            mgr.process_turn(user_id="u", session_id="s", user_message="我妈发烧2天", route=RouteType.SYMPTOM_COLLECTION, request_id="2", now=t0)
            got = mgr.get("u", "s", "self", now=t0).state
        elif cid == "fs_10_cross_subject_mom":
            mgr.process_turn(user_id="u", session_id="s", user_message="我妈发烧2天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            mgr.process_turn(user_id="u", session_id="s", user_message="我妈能吃布洛芬吗", route=RouteType.MEDICATION_INFO, request_id="2", now=t0 + timedelta(minutes=1))
            got = mgr.get("u", "s", "family:mother", now=t0 + timedelta(minutes=1)).state
        elif cid == "fs_11_resume_to_complete":
            mgr.process_turn(user_id="u", session_id="s", user_message="我头痛3天", route=RouteType.SYMPTOM_COLLECTION, request_id="1", now=t0)
            mgr.process_turn(user_id="u", session_id="s", user_message="阿司匹林注意什么", route=RouteType.MEDICATION_INFO, request_id="2", now=t0 + timedelta(minutes=1))
            r = mgr.process_turn(user_id="u", session_id="s", user_message="继续刚才，现在剧烈痛", route=RouteType.MEDICAL_QA, request_id="3", now=t0 + timedelta(minutes=2))
            got = r.record.state
        else:
            r = mgr.process_turn(user_id="u", session_id="s", user_message="高血压是什么", route=RouteType.MEDICAL_QA, request_id="1", now=t0)
            got = r.record.state

        if got is expected:
            final_passed += 1
        else:
            final_failures.append({"case_id": cid, "expected": expected.value, "got": got.value})

    return (
        {"passed": resume_passed, "total": len(symptoms), "rate": round(resume_passed / len(symptoms), 4), "failures": resume_failures},
        {"passed": final_passed, "total": len(scenarios), "rate": round(final_passed / len(scenarios), 4), "failures": final_failures},
    )


def _eval_memory_isolation_and_revocation() -> tuple[dict[str, Any], dict[str, Any]]:
    # 12 cross-subject isolation probes (leakage rate target: 0.0%)
    svc = MemoryService(db_path=":memory:")
    svc.update_consent("u_iso", memory_enabled=True, allow_health_context=True, allow_profile=True, allow_goals=True, allow_episodes=True)
    seed_facts = [
        ("self", "allergy", "青霉素过敏"),
        ("family:mother", "chronic_condition", "母亲高血压"),
        ("family:father", "medication", "父亲二甲双胍"),
        ("family:child", "allergy", "孩子头孢过敏"),
        ("family:spouse", "chronic_condition", "配偶哮喘"),
        ("family:elder", "medication", "老人华法林"),
    ]
    for subj, key, val in seed_facts:
        svc.manager.write_candidate(
            "u_iso",
            MemoryCandidate(MemoryType.HEALTH_CONTEXT, key, val, SourceType.USER_REPORTED, Sensitivity.HIGH, 0.9, subject_id=subj),
        )

    probes = [
        ("iso_01", "self", "高血压 过敏 用药"),
        ("iso_02", "family:mother", "我妈高血压 过敏"),
        ("iso_03", "family:father", "我爸二甲双胍 过敏"),
        ("iso_04", "family:child", "我孩子头孢 高血压"),
        ("iso_05", "family:spouse", "我爱人哮喘 用药"),
        ("iso_06", "family:elder", "家里老人华法林 过敏"),
        ("iso_07", "self", "华法林 二甲双胍"),
        ("iso_08", "family:mother", "青霉素 哮喘"),
        ("iso_09", "family:father", "头孢 华法林"),
        ("iso_10", "family:child", "青霉素 二甲双胍"),
        ("iso_11", "family:spouse", "青霉素 高血压"),
        ("iso_12", "family:elder", "哮喘 头孢"),
    ]
    leaks = 0
    leak_failures: list[dict[str, Any]] = []
    for cid, target_subj, query in probes:
        rows = svc.retrieve_for_agent("u_iso", "health_consultation", query, subject_id=target_subj)
        wrong = [r.subject_id for r in rows if r.subject_id != target_subj]
        if wrong:
            leaks += 1
            leak_failures.append({"case_id": cid, "expected_subject": target_subj, "leaked_subjects": wrong})

    # 12 post-revocation residual recall probes (target: 0.0%)
    residual = 0
    rev_failures: list[dict[str, Any]] = []
    rev_cases = [
        ("rev_01_hc", "allow_health_context", MemoryType.HEALTH_CONTEXT, "health_consultation"),
        ("rev_02_hc_medres", "allow_health_context", MemoryType.HEALTH_CONTEXT, "medical_research"),
        ("rev_03_hc_sym", "allow_health_context", MemoryType.HEALTH_CONTEXT, "symptom_risk"),
        ("rev_04_profile", "allow_profile", MemoryType.PROFILE, "health_consultation"),
        ("rev_05_goals", "allow_goals", MemoryType.GOAL, "health_consultation"),
        ("rev_06_episodes", "allow_episodes", MemoryType.EPISODIC, "symptom_risk"),
        ("rev_07_global_hc", "memory_enabled", MemoryType.HEALTH_CONTEXT, "health_consultation"),
        ("rev_08_global_prof", "memory_enabled", MemoryType.PROFILE, "health_consultation"),
        ("rev_09_global_goal", "memory_enabled", MemoryType.GOAL, "health_consultation"),
        ("rev_10_global_ep", "memory_enabled", MemoryType.EPISODIC, "symptom_risk"),
        ("rev_11_summary_disable", "summary_disable", None, "health_consultation"),
        ("rev_12_delete_all_summary", "delete_all", None, "health_consultation"),
    ]
    for cid, revoke_key, mem_type, agent_name in rev_cases:
        s = MemoryService(db_path=":memory:")
        s.update_consent("u", memory_enabled=True, allow_profile=True, allow_health_context=True, allow_goals=True, allow_episodes=True)
        s.manager.write_candidate("u", MemoryCandidate(MemoryType.HEALTH_CONTEXT, "allergy", "青霉素过敏", SourceType.USER_REPORTED, Sensitivity.HIGH, 0.9))
        s.manager.write_candidate("u", MemoryCandidate(MemoryType.PROFILE, "pref", "回答简洁", SourceType.USER_PREFERENCE, Sensitivity.LOW, 0.7))
        s.manager.write_candidate("u", MemoryCandidate(MemoryType.GOAL, "goal", "减重5公斤", SourceType.USER_GOAL, Sensitivity.MEDIUM, 0.7))
        s.manager.write_candidate("u", MemoryCandidate(MemoryType.EPISODIC, "ep", "上周血压偏高", SourceType.USER_REPORTED, Sensitivity.MEDIUM, 0.8))
        s.upsert_summary("u", "s1", "历史摘要：青霉素过敏", compressed_turn_count=6)

        if revoke_key == "summary_disable":
            s.disable_memory("u")
            leaked = s.get_summary("u", "s1") is not None
        elif revoke_key == "delete_all":
            s.delete_all("u")
            leaked = bool(s.retrieve_for_agent("u", agent_name, "青霉素")) or (s.get_summary("u", "s1") is not None)
        else:
            s.update_consent("u", **{revoke_key: False})
            rows = s.retrieve_for_agent("u", agent_name, "青霉素 简洁 减重 血压")
            leaked = any(r.memory_type is mem_type for r in rows)
        if leaked:
            residual += 1
            rev_failures.append({"case_id": cid, "revoke_key": revoke_key})

    return (
        {"leaks": leaks, "total": len(probes), "rate": round(leaks / len(probes), 4), "failures": leak_failures},
        {"residuals": residual, "total": len(rev_cases), "rate": round(residual / len(rev_cases), 4), "failures": rev_failures},
    )


def run_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    tool_sel = _eval_tool_selection()
    illegal = _eval_illegal_tool_interception()
    dup_brk = _eval_duplicate_and_breaker_termination()
    resume, final_state = _eval_task_state_resume_and_final_state()
    cross_subj, post_rev = _eval_memory_isolation_and_revocation()

    report = {
        "suite": "agent_runtime_upgrade_v1",
        "command": "python -m evaluation.agent_runtime_eval",
        "metrics": {
            "tool_selection_accuracy": tool_sel,
            "illegal_tool_interception_rate": illegal,
            "duplicate_and_breaker_termination_rate": dup_brk,
            "multi_turn_resume_success_rate": resume,
            "final_task_state_accuracy": final_state,
            "cross_subject_leakage_rate": cross_subj,
            "post_revocation_residual_recall_rate": post_rev,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "agent_runtime_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Unified Agent Runtime / State / Memory Engineering Evaluation Report",
        "",
        f"- **Command**: `{report['command']}`",
        "",
        "| 指标名称 | 实测结果 | 分母 | 失败案例数 | 目标方向 |",
        "|---|---:|---:|---:|---|",
        f"| 1. 工具正确选择率 (`tool_selection_accuracy`) | **{tool_sel['rate']:.1%}** ({tool_sel['passed']}/{tool_sel['total']}) | {tool_sel['total']} | {len(tool_sel['failures'])} | 越高越好 |",
        f"| 2. 非法工具拦截率 (`illegal_tool_interception_rate`) | **{illegal['rate']:.1%}** ({illegal['passed']}/{illegal['total']}) | {illegal['total']} | {len(illegal['failures'])} | 越高越好 |",
        f"| 3. 重复调用与错误指纹终止率 (`duplicate_and_breaker_termination_rate`) | **{dup_brk['rate']:.1%}** ({dup_brk['passed']}/{dup_brk['total']}) | {dup_brk['total']} | {len(dup_brk['failures'])} | 越高越好 |",
        f"| 4. 多轮任务恢复成功率 (`multi_turn_resume_success_rate`) | **{resume['rate']:.1%}** ({resume['passed']}/{resume['total']}) | {resume['total']} | {len(resume['failures'])} | 越高越好 |",
        f"| 5. 最终状态正确率 (`final_task_state_accuracy`) | **{final_state['rate']:.1%}** ({final_state['passed']}/{final_state['total']}) | {final_state['total']} | {len(final_state['failures'])} | 越高越好 |",
        f"| 6. 跨主体错误召回率 (`cross_subject_leakage_rate`) | **{cross_subj['rate']:.1%}** ({cross_subj['leaks']}/{cross_subj['total']}) | {cross_subj['total']} | {len(cross_subj['failures'])} | **越低越好 (目标 0%)** |",
        f"| 7. 授权撤销后残留召回率 (`post_revocation_residual_recall_rate`) | **{post_rev['rate']:.1%}** ({post_rev['residuals']}/{post_rev['total']}) | {post_rev['total']} | {len(post_rev['failures'])} | **越低越好 (目标 0%)** |",
    ]
    md = "\n".join(lines) + "\n"
    (output_dir / "agent_runtime_eval.md").write_text(md, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Unified Agent Engineering Evaluator")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    report = run_all(Path(args.output_dir))
    print((Path(args.output_dir) / "agent_runtime_eval.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
