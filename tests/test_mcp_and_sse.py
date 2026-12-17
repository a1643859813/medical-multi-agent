"""Tests for Track C (Ticket P2): MCP JSON-RPC 2.0 Server and FastAPI SSE /v1/chat/stream."""

from __future__ import annotations

import json
import unittest

from fastapi.testclient import TestClient

from agent.model_client import MockModelClient, ModelReply
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from app.main import create_app
from mcp_server import MedicalMCPServer, PROTOCOL_VERSION


def _make_orchestrator(reply: str = "高血压是指动脉血压持续升高，建议定期监测并遵医嘱管理。") -> MedicalAgentOrchestrator:
    model = MockModelClient(ModelReply(content=reply))
    return MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=20),
        medical_qa_skill=MedicalQASkill(model),
    )


class MCPServerProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = MedicalMCPServer()

    def test_initialize_and_tools_list(self) -> None:
        init_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["protocolVersion"], PROTOCOL_VERSION)

        list_resp = self.server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "check_safety_redflags",
                "lookup_icd10_candidates",
                "evaluate_multimodal_consistency",
                "compress_medical_history",
            },
        )

    def test_call_safety_and_multimodal_and_icd10_tools(self) -> None:
        # 1. Safety red-flag (progressive word emergency)
        r_em = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "check_safety_redflags", "arguments": {"message": "我不但胸口剧痛还出冷汗"}},
            }
        )
        assert r_em is not None
        em_data = json.loads(r_em["result"]["content"][0]["text"])
        self.assertTrue(em_data["is_emergency"])

        # 2. ICD-10 lookup (I10 for hypertension)
        r_icd = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "lookup_icd10_candidates", "arguments": {"query": "高血压", "limit": 3}},
            }
        )
        assert r_icd is not None
        icd_data = json.loads(r_icd["result"]["content"][0]["text"])
        self.assertTrue(icd_data["available"])
        self.assertTrue(any("I10" in c["code"] for c in icd_data["candidates"]))

        # 3. Multimodal consistency guard
        r_mm = self.server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "evaluate_multimodal_consistency",
                    "arguments": {
                        "user_message": "我对青霉素过敏，这盒药能吃吗？",
                        "extraction": {
                            "image_type": "medication_box",
                            "quality": "clear",
                            "confidence": 0.95,
                            "summary": "阿莫西林胶囊",
                            "medication": {"name": "阿莫西林胶囊", "generic_name": "阿莫西林", "dosage": "0.5g"},
                        },
                    },
                },
            }
        )
        assert r_mm is not None
        mm_data = json.loads(r_mm["result"]["content"][0]["text"])
        self.assertTrue(mm_data["has_conflict"])
        self.assertEqual(mm_data["risk_override"], "high")


class SSEStreamingEndpointTests(unittest.TestCase):
    def test_chat_stream_emits_stage_delta_and_done_events(self) -> None:
        app = create_app(orchestrator=_make_orchestrator())
        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/stream",
                json={"message": "什么是高血压？", "user_id": "u_sse", "session_id": "s_sse"},
            ) as resp:
                self.assertEqual(resp.status_code, 200)
                self.assertIn("text/event-stream", resp.headers["content-type"])
                raw = "".join(resp.iter_text())

        events: list[tuple[str, dict]] = []
        for block in raw.strip().split("\n\n"):
            ev_name = ""
            data_str = ""
            for line in block.splitlines():
                if line.startswith("event: "):
                    ev_name = line[7:].strip()
                elif line.startswith("data: "):
                    data_str = line[6:].strip()
            if ev_name and data_str:
                events.append((ev_name, json.loads(data_str)))

        names = [e[0] for e in events]
        self.assertIn("stage", names)
        self.assertIn("delta", names)
        self.assertEqual(names[-1], "done")

        done_payload = events[-1][1]
        self.assertEqual(
            set(done_payload.keys()),
            {"request_id", "answer", "route", "risk_level", "disclaimer", "follow_up_questions"},
        )
        reconstructed = "".join(d["text"] for name, d in events if name == "delta")
        self.assertEqual(reconstructed, done_payload["answer"])


if __name__ == "__main__":
    unittest.main()
