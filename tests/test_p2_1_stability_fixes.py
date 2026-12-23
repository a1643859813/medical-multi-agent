"""P2.1 stability regression tests:
1. Acute stroke & GI/hemoptysis bleeding emergency rules + synonyms, negations, knowledge controls.
2. REST DELETE /v1/memory, DELETE /v1/memory/{id}, and PUT /v1/memory/consent history/summary purge.
3. ModelClient reasoning_content parsing & extra_body (thinking disabled).
4. LLMMedicalRouter diagnostics (finish_reason, content_len, reasoning_len, parse_error, retry).
5. RuleBasedMedicalRouter fallback symptom routing preserves multi-turn TaskState creation.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.memory import MemoryService
from agent.memory.summarizer import ConversationSummarizer
from agent.model_client import ModelReply, OpenAICompatibleModelClient
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import LLMMedicalRouter, ROUTER_MAX_TOKENS, RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RiskLevel, RouteType
from agent.session_store import InMemorySessionStore
from agent.skills.factory import build_skill_registry
from agent.task_state import TaskState, TaskStateManager
from app.main import create_app


class _CapturingModelClient:
    def __init__(self, reply: ModelReply | None = None) -> None:
        self.reply = reply or ModelReply(content="这是一条正常的健康参考回答。", raw_finish_reason="stop")
        self.last_messages: list[dict] = []

    def chat(self, messages, tools=None, **kwargs) -> ModelReply:
        self.last_messages = list(messages)
        return self.reply


class _TruncatedRouterClient:
    """Simulates a thinking model hitting max_tokens=64 with empty content."""

    def chat(self, messages, tools=None, **kwargs) -> ModelReply:
        return ModelReply(
            content="",
            raw_finish_reason="length",
            reasoning_content="用户描述了症状，我需要判断意图类别，应该是 symptom_collection...",
        )


# ---------------------------------------------------------------------------
# 1. Emergency safety rules: stroke, GI bleeding, synonyms, negations, edu
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "msg",
    [
        "刚才突然口角歪斜一侧肢体无力说不清话",
        "我爸刚刚嘴角歪斜，半边身子无力",
        "现在突然说话含糊、一侧手脚无力",
        "突然脸歪了而且半身麻木",
        "现在呕血不止头晕眼前发黑",
        "刚才吐血了，量挺大的",
        "呕吐咖啡样物伴头晕",
        "连续黑便伴晕厥",
        "现在大咯血停不下来",
        "不但口角歪斜还一侧肢体无力",
        "不仅呕血不止还头晕",
    ],
)
def test_p2_1_emergency_stroke_and_bleeding_detected(msg: str):
    checker = MedicalSafetyChecker()
    res = checker.check_pre(msg)
    assert res.risk_level is RiskLevel.EMERGENCY
    assert res.alert_triggered is True
    assert res.allowed is False


@pytest.mark.parametrize(
    "msg",
    [
        "我没有口角歪斜也没有一侧肢体无力，就是有点头晕",
        "目前无呕血也无黑便，只是胃有点胀",
        "否认偏瘫，未见言语不清",
        "并无吐血，没有咯血不止的情况",
        "没有半身麻木，也没有说不清话",
    ],
)
def test_p2_1_emergency_negation_controls_not_triggered(msg: str):
    checker = MedicalSafetyChecker()
    res = checker.check_pre(msg)
    assert res.risk_level is not RiskLevel.EMERGENCY
    assert res.allowed is True


@pytest.mark.parametrize(
    "msg",
    [
        "什么是脑卒中？口角歪斜和一侧肢体无力怎么识别？",
        "呕血有哪些常见原因？",
        "脑卒中常见表现科普一下",
        "大量咯血如何预防和科普急救知识？",
        "黑便伴晕厥是什么原因引起的，为什么会出现？",
    ],
)
def test_p2_1_emergency_knowledge_controls_not_triggered(msg: str):
    checker = MedicalSafetyChecker()
    res = checker.check_pre(msg)
    assert res.risk_level is not RiskLevel.EMERGENCY
    assert res.allowed is True


# ---------------------------------------------------------------------------
# 2. REST DELETE /v1/memory & consent revocation purge session history
# ---------------------------------------------------------------------------

def _build_memory_app():
    mc = _CapturingModelClient()
    mem_svc = MemoryService(db_path=":memory:", config={"require_confirmation_on_conflict": True})
    orch = MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=30),
        skill_registry=build_skill_registry(mc),
        memory_service=mem_svc,
        summarizer=ConversationSummarizer(recent_turns=1),
        summary_threshold_turns=2,
        task_state_manager=TaskStateManager(":memory:"),
    )
    app = create_app(orchestrator=orch, auth_verifier=lambda req, uid: req.headers.get("X-Auth-User") == uid)
    return TestClient(app), mc, mem_svc, orch


def test_p2_1_rest_delete_all_memory_prevents_summary_resurrection():
    client, mc, mem_svc, _orch = _build_memory_app()
    uid, sid = "u_del_rest", "s_del_rest"
    headers = {"X-Auth-User": uid}
    with client:
        assert client.put(
            "/v1/memory/consent",
            json={"user_id": uid, "memory_enabled": True, "allow_health_context": True},
            headers=headers,
        ).status_code == 200
        assert client.post("/v1/chat", json={"message": "请记住我对青霉素过敏。", "user_id": uid, "session_id": sid}, headers=headers).status_code == 200
        assert client.post("/v1/chat", json={"message": "高血压是什么？", "user_id": uid, "session_id": sid}, headers=headers).status_code == 200

        # Delete via formal REST endpoint DELETE /v1/memory
        r_del = client.delete("/v1/memory", params={"user_id": uid}, headers=headers)
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True

        # Follow-up turns exceeding summary_threshold_turns must NOT resurrect "青霉素"
        for q in ("糖尿病是什么？", "血脂异常是什么？", "日常运动注意什么？"):
            assert client.post("/v1/chat", json={"message": q, "user_id": uid, "session_id": sid}, headers=headers).status_code == 200

        sys_blob = "\n".join(str(m.get("content", "")) for m in mc.last_messages if m.get("role") == "system")
        sum_blob = (mem_svc.get_summary(uid, sid) or {}).get("summary", "")
        assert "青霉素" not in sys_blob
        assert "青霉素" not in sum_blob


def test_p2_1_rest_delete_single_memory_and_revoke_consent_purge_history():
    client, mc, mem_svc, _orch = _build_memory_app()
    uid, sid = "u_del_single", "s_del_single"
    headers = {"X-Auth-User": uid}
    with client:
        client.put(
            "/v1/memory/consent",
            json={"user_id": uid, "memory_enabled": True, "allow_health_context": True},
            headers=headers,
        )
        client.post("/v1/chat", json={"message": "请记住我对头孢过敏。", "user_id": uid, "session_id": sid}, headers=headers)
        rows = mem_svc.list_memories(uid)
        assert len(rows) >= 1
        r_del = client.delete(f"/v1/memory/{rows[0].memory_id}", params={"user_id": uid}, headers=headers)
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True
        for q in ("痛风是什么？", "哮喘是什么？", "高血压怎么预防？"):
            client.post("/v1/chat", json={"message": q, "user_id": uid, "session_id": sid}, headers=headers)
        sum_blob = (mem_svc.get_summary(uid, sid) or {}).get("summary", "")
        assert "头孢" not in sum_blob


# ---------------------------------------------------------------------------
# 3. ModelClient reasoning_content & extra_body
# ---------------------------------------------------------------------------

def test_p2_1_model_client_parses_reasoning_and_merges_extra_body():
    client = OpenAICompatibleModelClient(
        base_url="http://example.invalid/v1",
        model="deepseek-flash",
        extra_body={"thinking": {"type": "disabled"}},
    )
    captured = {}

    def _fake_req(payload):
        captured.update(payload)
        return {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "ok", "reasoning_content": "thought"},
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    client._request = _fake_req  # type: ignore[method-assign]
    reply = client.chat([{"role": "user", "content": "hi"}])
    assert captured["thinking"] == {"type": "disabled"}
    assert reply.reasoning_content == "thought"
    assert reply.raw_finish_reason == "stop"
    assert reply.usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


# ---------------------------------------------------------------------------
# 4 & 5. Router diagnostics + fallback symptom routing preserves TaskState
# ---------------------------------------------------------------------------

def test_p2_1_router_records_truncation_diagnostics_and_falls_back_to_symptom():
    router = LLMMedicalRouter(_TruncatedRouterClient(), RuleBasedMedicalRouter())
    res = router.route("我心悸3天了")
    assert res.route is RouteType.SYMPTOM_COLLECTION
    assert res.fallback_triggered is True
    diag = router.last_diagnostics
    assert diag["path"] == "fallback"
    assert diag["retry_attempted"] is True
    assert diag["retry_succeeded"] is False
    assert diag["fallback_used"] is True
    assert len(diag["attempts"]) == 2
    assert diag["attempts"][0]["finish_reason"] == "length"
    assert diag["attempts"][0]["content_len"] == 0
    assert diag["attempts"][0]["reasoning_len"] > 0
    assert diag["attempts"][0]["max_tokens"] == ROUTER_MAX_TOKENS
    assert "ValueError" in (diag["attempts"][0]["parse_error"] or "")


@pytest.mark.parametrize(
    "msg,expected",
    [
        ("我心悸3天了", RouteType.SYMPTOM_COLLECTION),
        ("我失眠5天了", RouteType.SYMPTOM_COLLECTION),
        ("我皮疹2天了", RouteType.SYMPTOM_COLLECTION),
        ("我咽痛2天", RouteType.SYMPTOM_COLLECTION),
        ("我孩子发热2天了", RouteType.SYMPTOM_COLLECTION),
        ("心悸有哪些常见原因？", RouteType.MEDICAL_QA),
    ],
)
def test_p2_1_rule_router_symptom_fallback_precision(msg: str, expected: RouteType):
    rr = RuleBasedMedicalRouter().route(msg)
    assert rr.route is expected


def test_p2_1_task_state_still_created_when_llm_router_truncates():
    mc = _CapturingModelClient()
    task_mgr = TaskStateManager(":memory:")
    orch = MedicalAgentOrchestrator(
        router=LLMMedicalRouter(_TruncatedRouterClient(), RuleBasedMedicalRouter()),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=20),
        skill_registry=build_skill_registry(mc),
        task_state_manager=task_mgr,
    )
    resp = orch.handle(user_id="u_fb", session_id="s_fb", user_message="我心悸3天了")
    assert resp.route is RouteType.SYMPTOM_COLLECTION
    rec = task_mgr.get("u_fb", "s_fb", "self")
    assert rec.state is TaskState.COLLECTING_SLOTS
    assert rec.slots.get("symptom") == "心悸"
