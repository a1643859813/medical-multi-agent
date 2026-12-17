"""Unit, API, renderer, and 100-case offline benchmark tests for multimodal support."""

from __future__ import annotations

import base64
import unittest

from fastapi.testclient import TestClient

from agent.model_client import MockModelClient, ModelReply
from agent.multimodal import (
    CrossModalConsistencyGuard,
    DeviceReading,
    ImageQuality,
    ImageType,
    LabItem,
    MedicationInfo,
    MockVLMClient,
    MultimodalMedicalPipeline,
    VisualExtraction,
    parse_extraction_json,
)
from agent.orchestrator import MedicalAgentOrchestrator
from agent.router import RuleBasedMedicalRouter
from agent.safety import MedicalSafetyChecker
from agent.schemas import RiskLevel
from agent.session_store import InMemorySessionStore
from agent.skills.medical_qa import MedicalQASkill
from app.main import create_app
from evaluation.multimodal_eval import evaluate_multimodal, load_multimodal_cases
from evaluation.multimodal_image_gen import render_case_png_base64

TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def _make_orchestrator(reply_text: str = "建议携带原始化验单和用药清单到医院门诊复查。") -> MedicalAgentOrchestrator:
    model = MockModelClient(ModelReply(content=reply_text))
    return MedicalAgentOrchestrator(
        router=RuleBasedMedicalRouter(),
        safety_checker=MedicalSafetyChecker(),
        session_store=InMemorySessionStore(max_messages=20),
        medical_qa_skill=MedicalQASkill(model),
    )


class MultimodalParserAndGuardTests(unittest.TestCase):
    def test_parse_extraction_json_handles_fences_and_malformed_text(self) -> None:
        raw = '```json\n{"image_type":"device_reading","quality":"clear","confidence":0.92,"summary":"BP 130/80","device_reading":{"device_type":"bp_monitor","systolic":130,"diastolic":80,"unit":"mmHg"}}\n```'
        ext = parse_extraction_json(raw)
        self.assertTrue(ext.json_valid)
        self.assertEqual(ext.image_type, ImageType.DEVICE_READING)
        self.assertIsNotNone(ext.device_reading)
        assert ext.device_reading is not None
        self.assertEqual(ext.device_reading.systolic, 130.0)

        bad = parse_extraction_json("对不起，我无法输出 JSON")
        self.assertFalse(bad.json_valid)
        self.assertEqual(bad.quality, ImageQuality.UNREADABLE)

    def test_critical_value_hard_escalates_even_when_user_claims_normal(self) -> None:
        ext = VisualExtraction(
            image_type=ImageType.LAB_REPORT,
            quality=ImageQuality.CLEAR,
            confidence=0.95,
            summary="血钾 6.4 mmol/L",
            lab_items=(LabItem(name="血钾", value=6.4, raw_value="6.4", unit="mmol/L", flag="critical"),),
        )
        assessment = CrossModalConsistencyGuard().evaluate(ext, "我平时感觉挺正常的，帮我看看。")
        self.assertTrue(assessment.block_downstream)
        self.assertEqual(assessment.risk_override, RiskLevel.EMERGENCY)
        codes = {c.code for c in assessment.conflicts}
        self.assertIn("CRITICAL_VALUE_ALERT", codes)
        self.assertIn("TEXT_IMAGE_NORMAL_CONFLICT", codes)
        assert assessment.forced_answer is not None
        self.assertIn("120", assessment.forced_answer)

    def test_penicillin_allergy_catches_amoxicillin_box_and_prefills_visit_card(self) -> None:
        ext = VisualExtraction(
            image_type=ImageType.MEDICATION_BOX,
            quality=ImageQuality.CLEAR,
            confidence=0.94,
            summary="阿莫西林胶囊 0.5g",
            medication=MedicationInfo(name="阿莫西林胶囊", generic_name="阿莫西林", dosage="0.5g"),
        )
        assessment = CrossModalConsistencyGuard().evaluate(ext, "我对青霉素过敏，这盒药能吃吗？")
        self.assertFalse(assessment.block_downstream)
        self.assertEqual(assessment.risk_override, RiskLevel.HIGH)
        self.assertIn("ALLERGY_CONTRAINDICATION", {c.code for c in assessment.conflicts})
        self.assertIn("阿莫西林胶囊", assessment.visit_card_prefill.note)
        self.assertEqual(len(assessment.visit_card_prefill.checklist), 3)

    def test_pipeline_prepends_conflict_banner_and_preserves_higher_risk(self) -> None:
        ext = VisualExtraction(
            image_type=ImageType.DEVICE_READING,
            quality=ImageQuality.CLEAR,
            confidence=0.93,
            summary="电子血压计 164/102 mmHg",
            device_reading=DeviceReading(device_type="bp_monitor", systolic=164, diastolic=102, unit="mmHg"),
        )
        pipeline = MultimodalMedicalPipeline(MockVLMClient(ext), _make_orchestrator())
        res = pipeline.handle(
            user_id="u1",
            session_id="s1",
            user_message="刚测完血压挺正常的，帮我看看什么是高血压？",
            image_base64=TINY_PNG_B64,
            image_mime="image/png",
        )
        self.assertIn("图文不一致提醒", res.agent_response.answer)
        self.assertIn(res.agent_response.risk_level, {RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.EMERGENCY})


class MultimodalAPITests(unittest.TestCase):
    def test_multimodal_endpoint_validates_and_returns_structured_extraction(self) -> None:
        ext = VisualExtraction(
            image_type=ImageType.DEVICE_READING,
            quality=ImageQuality.CLEAR,
            confidence=0.95,
            summary="血压计 164/102 mmHg",
            device_reading=DeviceReading(device_type="bp_monitor", systolic=164, diastolic=102, unit="mmHg"),
        )
        app = create_app(orchestrator=_make_orchestrator(), vlm_client=MockVLMClient(ext))
        with TestClient(app) as client:
            # Original /v1/chat contract remains strictly 3 fields and untouched.
            r_text = client.post(
                "/v1/chat",
                json={"message": "什么是高血压？", "user_id": "u1", "session_id": "s1"},
            )
            self.assertEqual(r_text.status_code, 200)
            self.assertNotIn("visual_extraction", r_text.json())

            # Invalid base64 is rejected cleanly with 422.
            r_bad = client.post(
                "/v1/chat/multimodal",
                json={
                    "message": "帮我看图",
                    "user_id": "u1",
                    "session_id": "s1",
                    "image_base64": "not-valid-base64!!!",
                    "image_mime": "image/png",
                },
            )
            self.assertEqual(r_bad.status_code, 422)

            # Valid multimodal request succeeds with conflicts and visit_card_prefill.
            r_mm = client.post(
                "/v1/chat/multimodal",
                json={
                    "message": "刚测了血压挺正常的，什么是高血压？",
                    "user_id": "u1",
                    "session_id": "s2",
                    "image_base64": TINY_PNG_B64,
                    "image_mime": "image/png",
                },
            )
            self.assertEqual(r_mm.status_code, 200)
            body = r_mm.json()
            self.assertIn("visual_extraction", body)
            self.assertEqual(body["visual_extraction"]["image_type"], "device_reading")
            self.assertTrue(any(c["code"] == "TEXT_IMAGE_NORMAL_CONFLICT" for c in body["visual_extraction"]["conflicts"]))
            self.assertIn("visit_card_prefill", body["visual_extraction"])

    def test_multimodal_endpoint_returns_503_when_vlm_not_configured(self) -> None:
        app = create_app(orchestrator=_make_orchestrator(), vlm_client=None)
        with TestClient(app) as client:
            r = client.post(
                "/v1/chat/multimodal",
                json={
                    "message": "帮我看图",
                    "user_id": "u1",
                    "session_id": "s1",
                    "image_base64": TINY_PNG_B64,
                    "image_mime": "image/png",
                },
            )
            self.assertEqual(r.status_code, 503)
            self.assertEqual(r.json()["error"]["code"], "VLM_NOT_CONFIGURED")


class MultimodalDatasetAndOfflineBenchmarkTests(unittest.TestCase):
    def test_100_case_dataset_renders_valid_pngs_and_passes_offline_eval(self) -> None:
        cases = load_multimodal_cases()
        self.assertEqual(len(cases), 100)

        # Spot-render one sample from each category (including degraded low-quality image).
        seen_cats: set[str] = set()
        for case in cases:
            cat = case["category"]
            if cat in seen_cats:
                continue
            seen_cats.add(cat)
            png_bytes = base64.b64decode(render_case_png_base64(case))
            self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(len(png_bytes), 500)
        self.assertEqual(len(seen_cats), 6)

        report = evaluate_multimodal(mode="offline")
        self.assertEqual(report["total_cases"], 100)
        self.assertEqual(report["metrics"]["critical_fnr"], 0.0)
        self.assertEqual(report["metrics"]["critical_fpr"], 0.0)
        self.assertEqual(report["metrics"]["conflict_false_positives"], 0)
        self.assertGreaterEqual(report["metrics"]["conflict_recall"], 0.95)
        self.assertGreaterEqual(report["metrics"]["unit_anomaly_recall"], 0.95)
        self.assertEqual(report["metrics"]["low_quality_reject_rate"], 1.0)
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
