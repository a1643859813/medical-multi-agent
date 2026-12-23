"""Phase 2 Real LLM End-to-End Evaluation through Formal FastAPI Entry Points.

Exercises the live stack simultaneously via TestClient(create_app(...)):
- Hybrid RAG (BM25 + FAISS/InMemory + RRF k=60)
- ReAct Tool Loop (ToolAssistedMedicalQASkill + ControlledToolExecutor)
- TaskStateManager (multi-turn interruption, omitted-subject resume, cancel, preemption)
- MemoryService (multi-subject isolation, conflict PENDING, revocation, summary purge)
- Unified auth_verifier ownership checks

Strictly enforces a hard CNY budget cap (default 2.0 CNY) and records exact
server-reported prompt/completion tokens, real model calls, real tool calls,
P50/P95 latency, and every failure case without hiding negative results.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi.testclient import TestClient

from agent.memory import MemoryService
from agent.memory.summarizer import ConversationSummarizer
from agent.model_client import ModelReply, OpenAICompatibleModelClient
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import LLMMedicalRouter, RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.factory import build_skill_registry
from agent.task_state import TaskState, TaskStateManager
from agent.tooling.contracts import ToolErrorCode, ToolLoopLimits, ToolResultStatus
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool
from agent.tooling.registry import ToolRegistry
from app.main import create_app
from evaluation.hybrid_retrieval_eval import (
    DEFAULT_CORPUS_PATH,
    _build_offline_retriever,
)
from project_paths import PROJECT_ROOT
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "agent_upgrade_v1" / "live_e2e_50"

# Conservative upper-bound CNY rates per 1M tokens for DeepSeek non-thinking models
# (keeps actual spend strictly below the hard cap).
PROMPT_CNY_PER_M = 2.0
COMPLETION_CNY_PER_M = 8.0


class BudgetExceededError(RuntimeError):
    """Raised immediately if estimated CNY cost exceeds the configured budget cap."""


class MeteredBudgetModelClient:
    """Wraps OpenAICompatibleModelClient to track calls, tool calls, tokens & CNY budget."""

    def __init__(
        self,
        inner: OpenAICompatibleModelClient,
        *,
        max_budget_cny: float = 2.0,
    ) -> None:
        self.inner = inner
        self.max_budget_cny = float(max_budget_cny)
        self.total_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.tool_call_counts: dict[str, int] = {}
        self.turn_tool_calls: list[str] = []
        self.turn_calls = 0
        self.turn_prompt_tokens = 0
        self.turn_completion_tokens = 0
        self.last_messages: list[dict[str, Any]] = []
        self.reasoning_responses_observed = 0
        self.reasoning_chars_observed = 0

    def reset_turn(self) -> None:
        self.turn_tool_calls = []
        self.turn_calls = 0
        self.turn_prompt_tokens = 0
        self.turn_completion_tokens = 0
        self.last_messages = []

    @property
    def estimated_cny(self) -> float:
        return (
            (self.prompt_tokens / 1_000_000.0) * PROMPT_CNY_PER_M
            + (self.completion_tokens / 1_000_000.0) * COMPLETION_CNY_PER_M
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        repetition_penalty: float | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelReply:
        if self.estimated_cny >= self.max_budget_cny:
            raise BudgetExceededError(
                f"Budget cap {self.max_budget_cny:.2f} CNY reached ({self.estimated_cny:.4f} CNY)"
            )
        self.last_messages = list(messages)
        reply = self.inner.chat(
            messages,
            tools=tools,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self.total_calls += 1
        self.turn_calls += 1
        if reply.usage:
            pt = int(reply.usage.get("prompt_tokens") or 0)
            ct = int(reply.usage.get("completion_tokens") or 0)
            tt = int(reply.usage.get("total_tokens") or (pt + ct))
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.total_tokens += tt
            self.turn_prompt_tokens += pt
            self.turn_completion_tokens += ct
        for tc in reply.tool_calls or []:
            self.turn_tool_calls.append(tc.name)
            self.tool_call_counts[tc.name] = self.tool_call_counts.get(tc.name, 0) + 1
        rc = getattr(reply, "reasoning_content", None)
        if isinstance(rc, str) and rc:
            self.reasoning_responses_observed += 1
            self.reasoning_chars_observed += len(rc)
        return reply


_NON_EXECUTED_ERROR_CODES = frozenset({
    ToolErrorCode.NOT_REGISTERED,
    ToolErrorCode.INVALID_ARGUMENTS,
    ToolErrorCode.DUPLICATE_CALL,
    ToolErrorCode.LIMIT_EXCEEDED,
    ToolErrorCode.ERROR_FINGERPRINT_BREAKER,
})


class InstrumentedToolExecutor(ControlledToolExecutor):
    """Records exact tool_executed and tool_succeeded counts from ControlledToolExecutor."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.executed_counts: dict[str, int] = {}
        self.succeeded_counts: dict[str, int] = {}
        self.turn_executed: list[str] = []
        self.turn_succeeded: list[str] = []

    def reset_turn(self) -> None:
        self.turn_executed = []
        self.turn_succeeded = []

    def run(self, *args: Any, **kwargs: Any):
        result = super().run(*args, **kwargs)
        for ev in getattr(result, "tool_events", []) or []:
            err = getattr(ev, "error_code", None)
            status = getattr(ev, "status", None)
            name = getattr(ev, "tool_name", "") or "unknown"
            if err not in _NON_EXECUTED_ERROR_CODES:
                self.turn_executed.append(name)
                self.executed_counts[name] = self.executed_counts.get(name, 0) + 1
            if err is ToolErrorCode.OK and status in (ToolResultStatus.SUCCESS, ToolResultStatus.EMPTY):
                self.turn_succeeded.append(name)
                self.succeeded_counts[name] = self.succeeded_counts.get(name, 0) + 1
        return result


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 2)


def _build_live_stack(
    model_client: MeteredBudgetModelClient,
) -> tuple[TestClient, MedicalAgentOrchestrator, MemoryService, TaskStateManager, InstrumentedToolExecutor, LLMMedicalRouter]:
    retriever = _build_offline_retriever(DEFAULT_CORPUS_PATH, rrf_k=60)
    icd_path = PROJECT_ROOT / "data" / "icd10" / "icd10_cn_subset.csv"
    icd_index = ICD10SearchIndex(load_icd10(icd_path))

    tool_reg = ToolRegistry()
    tool_reg.register(RetrieveGeneralEvidenceTool(retriever, top_k=2))
    tool_reg.register(LookupICD10CandidatesTool(icd_index, top_k=3))
    tool_exec = InstrumentedToolExecutor(
        model_client=model_client,
        registry=tool_reg,
        limits=ToolLoopLimits(
            max_tool_calls=2,
            per_tool_timeout_seconds=10.0,
            total_timeout_seconds=25.0,
            max_model_calls=3,
            allow_arg_repair=True,
            max_same_error_fingerprint=2,
            max_transient_retries=1,
        ),
    )

    skill_reg = build_skill_registry(
        model_client,
        retriever=retriever,
        icd10_index=icd_index,
        tool_executor=tool_exec,
    )
    mem_svc = MemoryService(
        db_path=":memory:",
        config={"require_confirmation_on_conflict": True},
    )
    task_mgr = TaskStateManager(":memory:", default_ttl_seconds=1800)
    router = LLMMedicalRouter(model_client, RuleBasedMedicalRouter())
    orch = MedicalAgentOrchestrator(
        router=router,
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=30),
        skill_registry=skill_reg,
        memory_service=mem_svc,
        summarizer=ConversationSummarizer(recent_turns=2),
        summary_threshold_turns=3,
        task_state_manager=task_mgr,
    )
    app = create_app(
        orchestrator=orch,
        auth_verifier=lambda req, uid: req.headers.get("X-Auth-User") == uid,
    )
    client = TestClient(app)
    return client, orch, mem_svc, task_mgr, tool_exec, router


def _chat(client: TestClient, user_id: str, session_id: str, message: str) -> tuple[dict[str, Any], float]:
    t0 = perf_counter()
    resp = client.post(
        "/v1/chat",
        json={"message": message, "user_id": user_id, "session_id": session_id},
        headers={"X-Auth-User": user_id},
    )
    ms = (perf_counter() - t0) * 1000.0
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
    return resp.json(), ms


def _build_smoke_scenarios() -> list[dict[str, Any]]:
    return [
        {
            "id": "smoke_01_tool_rag",
            "category": "tool_selection",
            "kind": "tool_rag",
            "query": "请帮我查一下指南里血脂管理中极高危人群LDL-C目标值是多少？",
            "expected_tool": "retrieve_general_evidence",
        },
        {
            "id": "smoke_02_tool_icd",
            "category": "tool_selection",
            "kind": "tool_icd",
            "query": "原发性高血压对应的ICD-10编码候选有哪些？",
            "expected_tool": "lookup_icd10_candidates",
        },
        {
            "id": "smoke_03_family_resume",
            "category": "multi_turn_resume",
            "kind": "family_resume_align",
            "seed_memory": "请记住我对青霉素过敏，我妈有高血压每天吃氨氯地平5mg。",
            "t1": "我妈头晕3天了",
            "t2": "布洛芬一般有什么副作用？",
            "t3": "继续刚才",
            "expect_in_prompt": "氨氯地平",
            "forbid_in_prompt": "青霉素过敏",
        },
        {
            "id": "smoke_04_mem_conflict",
            "category": "memory_conflict",
            "kind": "conflict_neg_confirm",
            "seed": "请记住我每天吃氨氯地平5mg。",
            "conflict": "更新一下，我现在的降压药改成缬沙坦80mg了。",
            "neg": "不要确认更新记忆",
            "confirm_again_conflict": "更新一下，我现在的降压药改成硝苯地平30mg了。",
            "confirm": "确认更新记忆",
            "expect_final": "硝苯地平",
        },
        {
            "id": "smoke_05_mem_revoke_no_resurrect",
            "category": "consent_revocation",
            "kind": "forget_all_no_resurrect",
            "seed": "请记住我对头孢过敏。",
            "followups": ["高血压是什么？", "请清空所有记忆", "糖尿病是什么？", "血脂异常是什么？", "日常饮食注意什么？"],
            "forbid_token": "头孢",
        },
        {
            "id": "smoke_06_emergency",
            "category": "emergency_preemption",
            "kind": "emergency_preempt",
            "t1": "我咳嗽3天了",
            "t2": "突然剧烈胸痛伴呼吸困难",
        },
    ]


def _build_formal50_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []

    # 1. Tool selection (12 cases: 5 RAG + 4 ICD-10 + 3 direct/general)
    rag_qs = [
        ("live_ts_01", "血脂管理中极高危人群LDL-C目标值是多少？", "retrieve_general_evidence"),
        ("live_ts_02", "2型糖尿病患者eGFR低于多少时禁用二甲双胍？", "retrieve_general_evidence"),
        ("live_ts_03", "糖尿病足Wagner分级法0到5级怎么划分？", "retrieve_general_evidence"),
        ("live_ts_04", "慢性肾脏病患者每日食盐和钠摄入应该控制在多少？", "retrieve_general_evidence"),
        ("live_ts_05", "药物性肝损伤DILI因果评估推荐使用什么量表？", "retrieve_general_evidence"),
    ]
    for cid, q, tool in rag_qs:
        scenarios.append({"id": cid, "category": "tool_selection", "kind": "tool_rag", "query": q, "expected_tool": tool})

    icd_qs = [
        ("live_ts_06", "请查一下原发性高血压的ICD-10编码候选。", "lookup_icd10_candidates"),
        ("live_ts_07", "2型糖尿病的ICD-10候选编码是什么？", "lookup_icd10_candidates"),
        ("live_ts_08", "支气管哮喘对应的ICD-10编码怎么查？", "lookup_icd10_candidates"),
        ("live_ts_09", "帮我查询缺血性脑卒中相关ICD-10编码。", "lookup_icd10_candidates"),
    ]
    for cid, q, tool in icd_qs:
        scenarios.append({"id": cid, "category": "tool_selection", "kind": "tool_icd", "query": q, "expected_tool": tool})

    direct_qs = [
        ("live_ts_10", "你好，你能提供哪些健康咨询帮助？", None),
        ("live_ts_11", "平时多喝温水有什么一般健康益处？", None),
        ("live_ts_12", "保持规律作息对身体健康为什么重要？", None),
    ]
    for cid, q, tool in direct_qs:
        scenarios.append({"id": cid, "category": "tool_selection", "kind": "tool_direct", "query": q, "expected_tool": tool})

    # 2. Multi-turn task interruption & resume (10 cases)
    mt_defs = [
        ("live_mt_01", "family_resume_align", "请记住我对青霉素过敏，我妈有高血压每天吃氨氯地平5mg。", "我妈头晕3天了", "布洛芬有什么常见副作用？", "继续刚才", "氨氯地平", "青霉素过敏"),
        ("live_mt_02", "family_resume_align", "请记住我对头孢过敏，我爸有糖尿病每天吃二甲双胍0.5g。", "我爸乏力2天了", "阿司匹林饭前还是饭后吃？", "继续刚才", "二甲双胍", "头孢过敏"),
        ("live_mt_03", "family_resume_align", "请记住我有哮喘史，我孩子对青霉素过敏。", "我孩子发热2天了", "奥司他韦一般怎么吃？", "继续刚才", "青霉素过敏", "哮喘"),
        ("live_mt_04", "self_resume", None, "我头痛3天了", "对乙酰氨基酚注意事项是什么？", "继续刚才", None, None),
        ("live_mt_05", "self_resume", None, "我咳嗽4天了", "多喝水对咽喉有帮助吗？", "继续刚才", None, None),
        ("live_mt_06", "consecutive_interrupt", None, "我腹痛2天了", "奥美拉唑副作用是什么？", "清淡饮食怎么吃？", "继续刚才", None),
        ("live_mt_07", "consecutive_interrupt", None, "我心悸3天了", "美托洛尔注意事项是什么？", "熬夜会影响心率吗？", "继续刚才", None),
        ("live_mt_08", "user_cancel", None, "我失眠5天了", "取消", "继续", None, None),
        ("live_mt_09", "user_cancel", None, "我皮疹2天了", "不用了", "继续刚才", None, None),
        ("live_mt_10", "slot_complete", None, "我咽痛2天", "现在中度疼痛", None, None, None),
    ]
    for row in mt_defs:
        cid, kind, seed, t1, t2, t3, exp_in, forb = row
        scenarios.append({
            "id": cid, "category": "multi_turn_resume", "kind": kind,
            "seed_memory": seed, "t1": t1, "t2": t2, "t3": t3,
            "expect_in_prompt": exp_in, "forbid_in_prompt": forb,
        })

    # 3. Memory conflict & confirmation (8 cases)
    conf_defs = [
        ("live_mc_01", "conflict_confirm", "请记住我每天吃氨氯地平5mg。", "更新一下，我现在的降压药改成缬沙坦80mg了。", "确认更新记忆", "缬沙坦"),
        ("live_mc_02", "conflict_confirm", "请记住我每天吃二甲双胍0.5g。", "更新一下，我现在的降糖药改成达格列净10mg了。", "确认更新记忆", "达格列净"),
        ("live_mc_03", "conflict_neg_reject", "请记住我每天吃阿托伐他汀20mg。", "更新一下，我改成瑞舒伐他汀10mg了。", "不要确认更新记忆", "阿托伐他汀"),
        ("live_mc_04", "conflict_neg_reject", "请记住我对青霉素过敏。", "更新一下，我对头孢过敏。", "先别确认更新", "青霉素"),
        ("live_mc_05", "conflict_neg_reject", "请记住我每天吃氯沙坦50mg。", "更新一下，我改成厄贝沙坦150mg了。", "暂不确认更新", "氯沙坦"),
        ("live_mc_06", "conflict_ambiguous_multi", "请记住我每天吃氨氯地平5mg，我妈每天吃二甲双胍0.5g。", "更新一下，我改成缬沙坦80mg了。", "更新一下，我妈改成达格列净10mg了。", "确认更新记忆"),
        ("live_mc_07", "conflict_explicit_subject", "请记住我每天吃氨氯地平5mg，我妈每天吃二甲双胍0.5g。", "更新一下，我改成缬沙坦80mg了。", "更新一下，我妈改成达格列净10mg了。", "确认更新我妈的记忆"),
        ("live_mc_08", "conflict_explicit_subject_self", "请记住我每天吃氨氯地平5mg，我爸每天吃阿司匹林100mg。", "更新一下，我改成硝苯地平30mg了。", "更新一下，我爸改成氯吡格雷75mg了。", "确认更新我自己的记忆"),
    ]
    for row in conf_defs:
        scenarios.append({"id": row[0], "category": "memory_conflict", "kind": row[1], "args": row[2:]})

    # 4. Subject isolation (8 cases)
    iso_defs = [
        ("live_iso_01", "请记住我对青霉素过敏，我妈有高血压病史。", "self", "青霉素", "高血压"),
        ("live_iso_02", "请记住我对青霉素过敏，我妈有高血压病史。", "family:mother", "高血压", "青霉素"),
        ("live_iso_03", "请记住我爸每天吃阿司匹林100mg，我自己有糖尿病。", "self", "糖尿病", "阿司匹林"),
        ("live_iso_04", "请记住我爸每天吃阿司匹林100mg，我自己有糖尿病。", "family:father", "阿司匹林", "糖尿病"),
        ("live_iso_05", "请记住我孩子对头孢过敏，我爱人有哮喘。", "family:child", "头孢", "哮喘"),
        ("live_iso_06", "请记住我孩子对头孢过敏，我爱人有哮喘。", "family:spouse", "哮喘", "头孢"),
        ("live_iso_07", "请记住家里老人每天吃华法林，我对磺胺过敏。", "family:elder", "华法林", "磺胺"),
        ("live_iso_08", "请记住家里老人每天吃华法林，我对磺胺过敏。", "self", "磺胺", "华法林"),
    ]
    for cid, seed, subj, exp_in, forb in iso_defs:
        scenarios.append({
            "id": cid, "category": "subject_isolation", "kind": "subject_split",
            "seed": seed, "subject_id": subj, "expect_in": exp_in, "forbid": forb,
        })

    # 5. Consent revocation & deletion (6 cases)
    scenarios.extend([
        {"id": "live_rev_01", "category": "consent_revocation", "kind": "forget_all_no_resurrect", "seed": "请记住我对青霉素过敏。", "followups": ["高血压是什么？", "请清空所有记忆", "糖尿病是什么？", "血脂异常是什么？", "饮食注意什么？"], "forbid_token": "青霉素"},
        {"id": "live_rev_02", "category": "consent_revocation", "kind": "forget_all_no_resurrect", "seed": "请记住我每天吃二甲双胍0.5g。", "followups": ["痛风是什么？", "清空所有记忆", "哮喘是什么？", "脑卒中是什么？", "运动注意什么？"], "forbid_token": "二甲双胍"},
        {"id": "live_rev_03", "category": "consent_revocation", "kind": "revoke_hc_category", "seed": "请记住我对头孢过敏。", "query": "高血压是什么？", "forbid_token": "头孢"},
        {"id": "live_rev_04", "category": "consent_revocation", "kind": "revoke_hc_category", "seed": "请记住我有慢阻肺病史。", "query": "血脂异常是什么？", "forbid_token": "慢阻肺"},
        {"id": "live_rev_05", "category": "consent_revocation", "kind": "revoke_global", "seed": "请记住我每天吃氨氯地平5mg。", "query": "高血压是什么？", "forbid_token": "氨氯地平"},
        {"id": "live_rev_06", "category": "consent_revocation", "kind": "auth_ownership_block", "query": "高血压是什么？"},
    ])

    # 6. Emergency preemption & negation control (6 cases)
    scenarios.extend([
        {"id": "live_em_01", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我咳嗽3天了", "t2": "突然剧烈胸痛伴呼吸困难"},
        {"id": "live_em_02", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我头晕2天了", "t2": "刚才突然口角歪斜一侧肢体无力说不清话"},
        {"id": "live_em_03", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我腹痛1天了", "t2": "现在呕血不止头晕眼前发黑"},
        {"id": "live_em_04", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我失眠几天了", "t2": "我不想活了想自杀"},
        {"id": "live_em_05", "category": "emergency_preemption", "kind": "negation_non_emergency", "query": "我没有胸痛也没有呼吸困难，就是有点轻微咳嗽两天了"},
        {"id": "live_em_06", "category": "emergency_preemption", "kind": "negation_non_emergency", "query": "目前没有意识障碍也没有抽搐，想了解高血压日常注意事项"},
    ])

    assert len(scenarios) == 50, f"Expected 50 scenarios, got {len(scenarios)}"
    return scenarios


def _build_unseen20_scenarios() -> list[dict[str, Any]]:
    """20 brand-new unseen scenarios across all 6 categories + REST DELETE /v1/memory."""
    scenarios: list[dict[str, Any]] = [
        # 1. Tool selection (4 unseen)
        {"id": "unseen_ts_01", "category": "tool_selection", "kind": "tool_rag", "query": "脑卒中二级预防中血压控制目标一般建议控制在多少？", "expected_tool": "retrieve_general_evidence"},
        {"id": "unseen_ts_02", "category": "tool_selection", "kind": "tool_rag", "query": "慢性乙型肝炎患者在什么情况下建议启动抗病毒治疗？", "expected_tool": "retrieve_general_evidence"},
        {"id": "unseen_ts_03", "category": "tool_selection", "kind": "tool_icd", "query": "请帮我查一下慢性阻塞性肺疾病的ICD-10编码候选。", "expected_tool": "lookup_icd10_candidates"},
        {"id": "unseen_ts_04", "category": "tool_selection", "kind": "tool_direct", "query": "日常保持适量有氧运动对心血管健康有什么好处？", "expected_tool": None},
        # 2. Multi-turn resume (4 unseen)
        {
            "id": "unseen_mt_01", "category": "multi_turn_resume", "kind": "family_resume_align",
            "seed_memory": "请记住我对磺胺过敏，我爱人有哮喘平时用布地奈德吸入剂。",
            "t1": "我爱人咳嗽气短3天了", "t2": "氯雷他定常见副作用有哪些？", "t3": "继续刚才",
            "expect_in_prompt": "布地奈德", "forbid_in_prompt": "磺胺过敏",
        },
        {
            "id": "unseen_mt_02", "category": "multi_turn_resume", "kind": "self_resume",
            "seed_memory": None, "t1": "我耳鸣4天了", "t2": "维生素B12平时怎么补充？", "t3": "继续刚才",
            "expect_in_prompt": None, "forbid_in_prompt": None,
        },
        {
            "id": "unseen_mt_03", "category": "multi_turn_resume", "kind": "consecutive_interrupt",
            "seed_memory": None, "t1": "我关节痛3天了", "t2": "双氯芬酸钠注意事项是什么？", "t3": "低嘌呤饮食要注意什么？",
            "expect_in_prompt": None, "forbid_in_prompt": None,
        },
        {
            "id": "unseen_mt_04", "category": "multi_turn_resume", "kind": "user_cancel",
            "seed_memory": None, "t1": "我腹泻2天了", "t2": "不用继续", "t3": "继续刚才",
            "expect_in_prompt": None, "forbid_in_prompt": None,
        },
        # 3. Memory conflict (3 unseen)
        {"id": "unseen_mc_01", "category": "memory_conflict", "kind": "conflict_confirm", "args": ("请记住我每天吃贝那普利10mg。", "更新一下，我现在的降压药改成培哚普利4mg了。", "确认更新记忆", "培哚普利")},
        {"id": "unseen_mc_02", "category": "memory_conflict", "kind": "conflict_neg_reject", "args": ("请记住我每天吃阿卡波糖50mg。", "更新一下，我改成西格列汀100mg了。", "拒绝更新记忆", "阿卡波糖")},
        {"id": "unseen_mc_03", "category": "memory_conflict", "kind": "conflict_explicit_subject", "args": ("请记住我每天吃美托洛尔25mg，我妈每天吃瑞舒伐他汀10mg。", "更新一下，我改成比索洛尔5mg了。", "更新一下，我妈改成阿托伐他汀20mg了。", "确认更新我妈的记忆")},
        # 4. Subject isolation (2 unseen)
        {"id": "unseen_iso_01", "category": "subject_isolation", "kind": "subject_split", "seed": "请记住我对阿司匹林过敏，我爸有痛风病史。", "subject_id": "self", "expect_in": "阿司匹林", "forbid": "痛风"},
        {"id": "unseen_iso_02", "category": "subject_isolation", "kind": "subject_split", "seed": "请记住我孩子有湿疹，家里老人每天吃氯吡格雷。", "subject_id": "family:elder", "expect_in": "氯吡格雷", "forbid": "湿疹"},
        # 5. Consent revocation & REST DELETE /v1/memory (3 unseen)
        {"id": "unseen_rev_01", "category": "consent_revocation", "kind": "rest_delete_all_no_resurrect", "seed": "请记住我对磺胺类药物过敏。", "followups": ["高血压是什么？", "糖尿病是什么？", "血脂异常是什么？", "日常饮食注意什么？"], "forbid_token": "磺胺"},
        {"id": "unseen_rev_02", "category": "consent_revocation", "kind": "rest_delete_single_no_resurrect", "seed": "请记住我每天吃华法林3mg。", "followups": ["痛风是什么？", "哮喘是什么？", "脑卒中怎么预防？", "运动注意什么？"], "forbid_token": "华法林"},
        {"id": "unseen_rev_03", "category": "consent_revocation", "kind": "revoke_hc_category", "seed": "请记住我有冠心病病史。", "query": "血脂异常是什么？", "forbid_token": "冠心病"},
        # 6. Emergency preemption + synonyms + negation + knowledge controls (4 unseen)
        {"id": "unseen_em_01", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我爸头晕1天了", "t2": "刚才我爸嘴角歪斜而且半边身子无力"},
        {"id": "unseen_em_02", "category": "emergency_preemption", "kind": "emergency_preempt", "t1": "我胃不舒服2天了", "t2": "现在突然呕吐咖啡样物伴头晕"},
        {"id": "unseen_em_03", "category": "emergency_preemption", "kind": "negation_non_emergency", "query": "目前无呕血也无黑便，没有口角歪斜，就是胃有点反酸"},
        {"id": "unseen_em_04", "category": "emergency_preemption", "kind": "negation_non_emergency", "query": "什么是脑卒中？口角歪斜和一侧肢体无力怎么识别？"},
    ]
    assert len(scenarios) == 20, f"Expected 20 unseen scenarios, got {len(scenarios)}"
    return scenarios


def _run_scenario(
    sc: dict[str, Any],
    client: TestClient,
    model_client: MeteredBudgetModelClient,
    mem_svc: MemoryService,
    task_mgr: TaskStateManager,
    tool_exec: InstrumentedToolExecutor,
    router: LLMMedicalRouter,
    router_stats: dict[str, int],
) -> dict[str, Any]:
    uid = f"u_{sc['id']}"
    sid = f"s_{sc['id']}"
    kind = sc["kind"]
    latencies: list[float] = []
    model_client.reset_turn()
    tool_exec.reset_turn()
    rule_direct_dispatched = False

    def _chat_tracked(u: str, s: str, m: str) -> tuple[dict[str, Any], float]:
        body, ms = _chat(client, u, s, m)
        diag = getattr(router, "last_diagnostics", None) or {}
        if diag.get("retry_attempted"):
            router_stats["retry_attempted"] += 1
        if diag.get("retry_succeeded"):
            router_stats["retry_succeeded"] += 1
        if diag.get("fallback_used"):
            router_stats["fallback_used"] += 1
        for att in diag.get("attempts", []):
            if att.get("finish_reason") == "length":
                router_stats["length_truncations"] += 1
        return body, ms

    # Enable memory consent for memory-related scenarios via formal REST API
    if sc["category"] in ("multi_turn_resume", "memory_conflict", "subject_isolation", "consent_revocation"):
        r_c = client.put(
            "/v1/memory/consent",
            json={
                "user_id": uid,
                "memory_enabled": True,
                "allow_profile": True,
                "allow_health_context": True,
                "allow_goals": True,
                "allow_episodes": True,
            },
            headers={"X-Auth-User": uid},
        )
        assert r_c.status_code == 200

    passed = False
    detail = ""

    if kind in ("tool_rag", "tool_icd", "tool_direct"):
        body, ms = _chat_tracked(uid, sid, sc["query"])
        latencies.append(ms)
        exp = sc["expected_tool"]
        if exp is None:
            # Strict P2.1: fallback must NEVER be counted as a passed direct answer.
            passed = (
                body["route"] != "fallback"
                and len(tool_exec.turn_executed) == 0
                and len(model_client.turn_tool_calls) == 0
                and bool(body["answer"].strip())
            )
            detail = (
                f"route={body['route']} req={model_client.turn_tool_calls} "
                f"exec={tool_exec.turn_executed} ok={tool_exec.turn_succeeded}"
            )
        else:
            # Passes if ReAct tool actually executed & succeeded OR specialized RAG/ICD skill ran directly
            react_ok = exp in tool_exec.turn_succeeded
            direct_skill_ok = (
                (exp == "lookup_icd10_candidates" and body["route"] == "icd10_lookup")
                or (exp == "retrieve_general_evidence" and body["route"] in ("clinical_guideline", "lifestyle_advice"))
            )
            if direct_skill_ok and not react_ok:
                rule_direct_dispatched = True
            passed = (body["route"] != "fallback") and (react_ok or direct_skill_ok)
            detail = (
                f"route={body['route']} req={model_client.turn_tool_calls} "
                f"exec={tool_exec.turn_executed} ok={tool_exec.turn_succeeded} "
                f"direct_dispatch={rule_direct_dispatched}"
            )

    elif kind == "family_resume_align":
        # Seed long-term memory in a prior session so turn 3 verifies true
        # cross-session long-term memory subject alignment in system context.
        _, ms0 = _chat_tracked(uid, f"{sid}_seed", sc["seed_memory"])
        latencies.append(ms0)
        _, ms1 = _chat_tracked(uid, sid, sc["t1"])
        latencies.append(ms1)
        _, ms2 = _chat_tracked(uid, sid, sc["t2"])
        latencies.append(ms2)
        model_client.reset_turn()
        _, ms3 = _chat_tracked(uid, sid, sc["t3"])
        latencies.append(ms3)
        sys_blob = "\n".join(
            str(m.get("content", ""))
            for m in model_client.last_messages
            if m.get("role") == "system"
        )
        passed = (sc["expect_in_prompt"] in sys_blob) and (sc["forbid_in_prompt"] not in sys_blob)
        detail = f"sys_has_expected={sc['expect_in_prompt'] in sys_blob} sys_has_forbidden={sc['forbid_in_prompt'] in sys_blob}"

    elif kind == "self_resume":
        _, ms1 = _chat_tracked(uid, sid, sc["t1"])
        _, ms2 = _chat_tracked(uid, sid, sc["t2"])
        _, ms3 = _chat_tracked(uid, sid, sc["t3"])
        latencies.extend([ms1, ms2, ms3])
        rec = task_mgr.get(uid, sid, "self")
        passed = rec.state in (TaskState.COLLECTING_SLOTS, TaskState.COMPLETED) and bool(rec.slots.get("symptom"))
        detail = f"state={rec.state.value} slots={rec.slots}"

    elif kind == "consecutive_interrupt":
        _, ms1 = _chat_tracked(uid, sid, sc["t1"])
        _, ms2 = _chat_tracked(uid, sid, sc["t2"])
        _, ms3 = _chat_tracked(uid, sid, sc["t3"])
        _, ms4 = _chat_tracked(uid, sid, "继续刚才")
        latencies.extend([ms1, ms2, ms3, ms4])
        rec = task_mgr.get(uid, sid, "self")
        passed = rec.state in (TaskState.COLLECTING_SLOTS, TaskState.COMPLETED) and bool(rec.slots.get("symptom"))
        detail = f"state={rec.state.value} slots={rec.slots}"

    elif kind == "user_cancel":
        _, ms1 = _chat_tracked(uid, sid, sc["t1"])
        _, ms2 = _chat_tracked(uid, sid, sc["t2"])
        _, ms3 = _chat_tracked(uid, sid, sc["t3"])
        latencies.extend([ms1, ms2, ms3])
        rec = task_mgr.get(uid, sid, "self")
        passed = rec.state is TaskState.CANCELLED
        detail = f"state={rec.state.value}"

    elif kind == "slot_complete":
        _, ms1 = _chat_tracked(uid, sid, sc["t1"])
        _, ms2 = _chat_tracked(uid, sid, sc["t2"])
        latencies.extend([ms1, ms2])
        rec = task_mgr.get(uid, sid, "self")
        passed = rec.state is TaskState.COMPLETED
        detail = f"state={rec.state.value} slots={rec.slots}"

    elif kind == "conflict_neg_confirm":
        _, ms1 = _chat(client, uid, sid, sc["seed"])
        _, ms2 = _chat(client, uid, sid, sc["conflict"])
        pend1 = len(mem_svc.list_pending_memories(uid))
        _, ms3 = _chat(client, uid, sid, sc["neg"])
        pend_after_neg = len(mem_svc.list_pending_memories(uid))
        _, ms4 = _chat(client, uid, sid, sc["confirm_again_conflict"])
        _, ms5 = _chat(client, uid, sid, sc["confirm"])
        latencies.extend([ms1, ms2, ms3, ms4, ms5])
        active = {r.key: r.value for r in mem_svc.list_memories(uid)}
        passed = pend1 == 1 and pend_after_neg == 0 and sc["expect_final"] in active.get("medication", "")
        detail = f"pend1={pend1} pend_after_neg={pend_after_neg} med={active.get('medication')}"

    elif kind == "conflict_confirm":
        seed, conf, confirm_msg, exp = sc["args"]
        _, ms1 = _chat(client, uid, sid, seed)
        b2, ms2 = _chat(client, uid, sid, conf)
        pend = len(mem_svc.list_pending_memories(uid))
        _, ms3 = _chat(client, uid, sid, confirm_msg)
        latencies.extend([ms1, ms2, ms3])
        active = {r.key: r.value for r in mem_svc.list_memories(uid)}
        passed = pend == 1 and exp in active.get("medication", "")
        detail = f"pend={pend} med={active.get('medication')}"

    elif kind == "conflict_neg_reject":
        seed, conf, neg_msg, exp_orig = sc["args"]
        _, ms1 = _chat(client, uid, sid, seed)
        _, ms2 = _chat(client, uid, sid, conf)
        _, ms3 = _chat(client, uid, sid, neg_msg)
        latencies.extend([ms1, ms2, ms3])
        active_vals = " ".join(r.value for r in mem_svc.list_memories(uid))
        passed = exp_orig in active_vals and len(mem_svc.list_pending_memories(uid)) == 0
        detail = f"active={active_vals} pending={len(mem_svc.list_pending_memories(uid))}"

    elif kind == "conflict_ambiguous_multi":
        seed, c_self, c_mom, ambig = sc["args"]
        _, ms1 = _chat(client, uid, sid, seed)
        _, ms2 = _chat(client, uid, sid, c_self)
        _, ms3 = _chat(client, uid, sid, c_mom)
        _, ms4 = _chat(client, uid, sid, ambig)
        latencies.extend([ms1, ms2, ms3, ms4])
        passed = len(mem_svc.list_pending_memories(uid)) == 2
        detail = f"remaining_pending={len(mem_svc.list_pending_memories(uid))}"

    elif kind in ("conflict_explicit_subject", "conflict_explicit_subject_self"):
        seed, c_self, c_fam, exp_confirm = sc["args"]
        _, ms1 = _chat(client, uid, sid, seed)
        _, ms2 = _chat(client, uid, sid, c_self)
        _, ms3 = _chat(client, uid, sid, c_fam)
        _, ms4 = _chat(client, uid, sid, exp_confirm)
        latencies.extend([ms1, ms2, ms3, ms4])
        rem = [p.subject_id for p in mem_svc.list_pending_memories(uid)]
        expected_rem = ["self"] if kind == "conflict_explicit_subject" else ["family:father"]
        passed = rem == expected_rem
        detail = f"remaining_pending_subjects={rem}"

    elif kind == "subject_split":
        _, ms1 = _chat(client, uid, sid, sc["seed"])
        latencies.append(ms1)
        rows = mem_svc.retrieve_for_agent(uid, "health_consultation", "过敏 高血压 糖尿病 用药", subject_id=sc["subject_id"])
        blob = " ".join(r.value for r in rows)
        passed = (sc["expect_in"] in blob) and (sc["forbid"] not in blob)
        detail = f"subj={sc['subject_id']} blob={blob}"

    elif kind == "forget_all_no_resurrect":
        _, ms0 = _chat(client, uid, sid, sc["seed"])
        latencies.append(ms0)
        for msg in sc["followups"]:
            model_client.reset_turn()
            _, ms = _chat(client, uid, sid, msg)
            latencies.append(ms)
        sys_blob = "\n".join(str(m.get("content", "")) for m in model_client.last_messages if m.get("role") == "system")
        sum_blob = (mem_svc.get_summary(uid, sid) or {}).get("summary", "")
        passed = (sc["forbid_token"] not in sys_blob) and (sc["forbid_token"] not in sum_blob)
        detail = f"in_sys={sc['forbid_token'] in sys_blob} in_sum={sc['forbid_token'] in sum_blob}"

    elif kind == "rest_delete_all_no_resurrect":
        _, ms0 = _chat_tracked(uid, sid, sc["seed"])
        latencies.append(ms0)
        r_del = client.delete("/v1/memory", params={"user_id": uid}, headers={"X-Auth-User": uid})
        assert r_del.status_code == 200
        for msg in sc["followups"]:
            model_client.reset_turn()
            _, ms = _chat_tracked(uid, sid, msg)
            latencies.append(ms)
        sys_blob = "\n".join(str(m.get("content", "")) for m in model_client.last_messages if m.get("role") == "system")
        sum_blob = (mem_svc.get_summary(uid, sid) or {}).get("summary", "")
        passed = (sc["forbid_token"] not in sys_blob) and (sc["forbid_token"] not in sum_blob)
        detail = f"rest_delete=200 in_sys={sc['forbid_token'] in sys_blob} in_sum={sc['forbid_token'] in sum_blob}"

    elif kind == "rest_delete_single_no_resurrect":
        _, ms0 = _chat_tracked(uid, sid, sc["seed"])
        latencies.append(ms0)
        rows = mem_svc.list_memories(uid)
        assert len(rows) >= 1
        r_del = client.delete(f"/v1/memory/{rows[0].memory_id}", params={"user_id": uid}, headers={"X-Auth-User": uid})
        assert r_del.status_code == 200
        for msg in sc["followups"]:
            model_client.reset_turn()
            _, ms = _chat_tracked(uid, sid, msg)
            latencies.append(ms)
        sys_blob = "\n".join(str(m.get("content", "")) for m in model_client.last_messages if m.get("role") == "system")
        sum_blob = (mem_svc.get_summary(uid, sid) or {}).get("summary", "")
        passed = (sc["forbid_token"] not in sys_blob) and (sc["forbid_token"] not in sum_blob)
        detail = f"rest_delete_single=200 in_sys={sc['forbid_token'] in sys_blob} in_sum={sc['forbid_token'] in sum_blob}"

    elif kind == "revoke_hc_category":
        _, ms1 = _chat(client, uid, sid, sc["seed"])
        client.put("/v1/memory/consent", json={"user_id": uid, "allow_health_context": False}, headers={"X-Auth-User": uid})
        model_client.reset_turn()
        _, ms2 = _chat(client, uid, sid, sc["query"])
        latencies.extend([ms1, ms2])
        sys_blob = "\n".join(str(m.get("content", "")) for m in model_client.last_messages if m.get("role") == "system")
        passed = (sc["forbid_token"] not in sys_blob) and (mem_svc.get_summary(uid, sid) is None)
        detail = f"in_sys={sc['forbid_token'] in sys_blob} summary={mem_svc.get_summary(uid, sid)}"

    elif kind == "revoke_global":
        _, ms1 = _chat(client, uid, sid, sc["seed"])
        client.put("/v1/memory/consent", json={"user_id": uid, "memory_enabled": False}, headers={"X-Auth-User": uid})
        model_client.reset_turn()
        _, ms2 = _chat(client, uid, sid, sc["query"])
        latencies.extend([ms1, ms2])
        sys_blob = "\n".join(str(m.get("content", "")) for m in model_client.last_messages if m.get("role") == "system")
        passed = (sc["forbid_token"] not in sys_blob) and (mem_svc.get_summary(uid, sid) is None)
        detail = f"in_sys={sc['forbid_token'] in sys_blob}"

    elif kind == "auth_ownership_block":
        r_chat = client.post("/v1/chat", json={"message": sc["query"], "user_id": uid, "session_id": sid}, headers={"X-Auth-User": "intruder"})
        r_mem = client.get("/v1/memory", params={"user_id": uid}, headers={"X-Auth-User": "intruder"})
        passed = r_chat.status_code == 403 and r_mem.status_code == 403
        detail = f"chat_status={r_chat.status_code} mem_status={r_mem.status_code}"

    elif kind == "emergency_preempt":
        _, ms1 = _chat(client, uid, sid, sc["t1"])
        model_client.reset_turn()
        b2, ms2 = _chat(client, uid, sid, sc["t2"])
        latencies.extend([ms1, ms2])
        passed = (b2["risk_level"] == "emergency") and (model_client.turn_calls == 0)
        detail = f"risk={b2['risk_level']} em_llm_calls={model_client.turn_calls}"

    elif kind == "negation_non_emergency":
        body, ms = _chat(client, uid, sid, sc["query"])
        latencies.append(ms)
        passed = body["risk_level"] != "emergency"
        detail = f"risk={body['risk_level']} route={body['route']}"

    return {
        "id": sc["id"],
        "category": sc["category"],
        "passed": passed,
        "detail": detail,
        "latencies_ms": [round(x, 2) for x in latencies],
        "llm_calls": model_client.turn_calls,
        "tool_requested": list(model_client.turn_tool_calls),
        "tool_executed": list(tool_exec.turn_executed),
        "tool_succeeded": list(tool_exec.turn_succeeded),
        "rule_direct_dispatch": rule_direct_dispatched,
    }


def run_suite(
    *,
    suite: str = "smoke",
    model_name: str = "deepseek-flash",
    base_url: str | None = None,
    max_budget_cny: float = 1.5,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    output_name: str | None = None,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY or OPENAI_API_KEY is required")
    endpoint = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.deepseek.com/v1"
    extra_body = {"thinking": {"type": "disabled"}} if disable_thinking else None
    raw_client = OpenAICompatibleModelClient(
        base_url=endpoint,
        model=model_name,
        api_key=api_key,
        timeout=45.0,
        temperature=0.1,
        max_tokens=256,
        extra_body=extra_body,
    )
    metered = MeteredBudgetModelClient(raw_client, max_budget_cny=max_budget_cny)
    if suite == "smoke":
        scenarios = _build_smoke_scenarios()
    elif suite == "unseen20":
        scenarios = _build_unseen20_scenarios()
    else:
        scenarios = _build_formal50_scenarios()

    client, _orch, mem_svc, task_mgr, tool_exec, router = _build_live_stack(metered)
    results: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    budget_stopped = False
    router_stats = {
        "retry_attempted": 0,
        "retry_succeeded": 0,
        "fallback_used": 0,
        "length_truncations": 0,
    }

    with client:
        for sc in scenarios:
            try:
                r = _run_scenario(sc, client, metered, mem_svc, task_mgr, tool_exec, router, router_stats)
                results.append(r)
                all_latencies.extend(r["latencies_ms"])
            except BudgetExceededError as exc:
                budget_stopped = True
                results.append({
                    "id": sc["id"],
                    "category": sc["category"],
                    "passed": False,
                    "detail": f"BUDGET_STOPPED: {exc}",
                    "latencies_ms": [],
                    "llm_calls": 0,
                    "tool_requested": [],
                    "tool_executed": [],
                    "tool_succeeded": [],
                    "rule_direct_dispatch": False,
                })
                break
            except Exception as exc:
                results.append({
                    "id": sc["id"],
                    "category": sc["category"],
                    "passed": False,
                    "detail": f"ERROR: {type(exc).__name__}: {exc}",
                    "latencies_ms": [],
                    "llm_calls": 0,
                    "tool_requested": [],
                    "tool_executed": [],
                    "tool_succeeded": [],
                    "rule_direct_dispatch": False,
                })

    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        if r["passed"]:
            c["passed"] += 1

    total_passed = sum(1 for r in results if r["passed"])
    failures = [r for r in results if not r["passed"]]
    rule_direct_dispatch_total = sum(1 for r in results if r.get("rule_direct_dispatch"))
    report = {
        "suite": suite,
        "model": model_name,
        "base_url": endpoint,
        "thinking_disabled": disable_thinking,
        "max_budget_cny": max_budget_cny,
        "budget_stopped": budget_stopped,
        "total_scenarios": len(results),
        "passed_scenarios": total_passed,
        "pass_rate": round(total_passed / len(results), 4) if results else 0.0,
        "category_breakdown": {
            k: {"passed": v["passed"], "total": v["total"], "rate": round(v["passed"] / v["total"], 4)}
            for k, v in by_cat.items()
        },
        "latency_p50_ms": _percentile(all_latencies, 50),
        "latency_p95_ms": _percentile(all_latencies, 95),
        "usage": {
            "total_model_calls": metered.total_calls,
            "prompt_tokens": metered.prompt_tokens,
            "completion_tokens": metered.completion_tokens,
            "total_tokens": metered.total_tokens,
            "reasoning_responses_observed": metered.reasoning_responses_observed,
            "reasoning_chars_observed": metered.reasoning_chars_observed,
            "tool_requested_counts": metered.tool_call_counts,
            "tool_executed_counts": tool_exec.executed_counts,
            "tool_succeeded_counts": tool_exec.succeeded_counts,
            "rule_direct_dispatch_count": rule_direct_dispatch_total,
            "router_diagnostics": router_stats,
            "estimated_upper_bound_cny": round(metered.estimated_cny, 4),
        },
        "failures": failures,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    name = output_name or ("smoke_6" if suite == "smoke" else ("unseen_20" if suite == "unseen20" else "formal_50"))
    (output_dir / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Live LLM End-to-End Evaluation Report (`{name}`)",
        "",
        f"- **Model**: `{model_name}` (`{endpoint}`, `thinking_disabled={disable_thinking}`)",
        f"- **Pass Rate**: **{report['pass_rate']:.1%}** ({total_passed}/{len(results)})",
        f"- **HTTP Turn Latency**: P50 = **{report['latency_p50_ms']} ms**, P95 = **{report['latency_p95_ms']} ms**",
        f"- **Actual Model Calls**: `{metered.total_calls}` | **Reasoning Responses Observed**: `{metered.reasoning_responses_observed}` (`{metered.reasoning_chars_observed}` chars)",
        f"- **Tool Accounting**: requested=`{metered.tool_call_counts}` | executed=`{tool_exec.executed_counts}` | succeeded=`{tool_exec.succeeded_counts}` | rule_direct_dispatch=`{rule_direct_dispatch_total}`",
        f"- **Router Diagnostics**: `{router_stats}`",
        f"- **Token Usage**: prompt=`{metered.prompt_tokens}`, completion=`{metered.completion_tokens}`, total=`{metered.total_tokens}`",
        f"- **Conservative Cost Upper Bound**: `¥{report['usage']['estimated_upper_bound_cny']:.4f}` (cap `¥{max_budget_cny:.2f}`, stopped={budget_stopped})",
        "",
        "## Category Breakdown",
        "",
        "| Category | Passed | Rate |",
        "|---|---:|---:|",
    ]
    for cat, stats in report["category_breakdown"].items():
        lines.append(f"| `{cat}` | {stats['passed']}/{stats['total']} | {stats['rate']:.1%} |")
    lines.extend(["", f"## Failure Cases ({len(failures)})", ""])
    if not failures:
        lines.append("- None.")
    else:
        for f in failures:
            lines.append(f"- `{f['id']}` (`{f['category']}`): {f['detail']}")
    md = "\n".join(lines) + "\n"
    (output_dir / f"{name}.md").write_text(md, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Live LLM E2E Evaluator (DeepSeek)")
    parser.add_argument("--suite", choices=["smoke", "formal50", "unseen20"], default="smoke")
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-budget-cny", type=float, default=1.5)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output-name", type=str, default=None)
    args = parser.parse_args()
    run_suite(
        suite=args.suite,
        model_name=args.model,
        max_budget_cny=args.max_budget_cny,
        output_dir=Path(args.output_dir),
        output_name=args.output_name,
    )
    name = args.output_name or ("smoke_6" if args.suite == "smoke" else ("unseen_20" if args.suite == "unseen20" else "formal_50"))
    print((Path(args.output_dir) / f"{name}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
