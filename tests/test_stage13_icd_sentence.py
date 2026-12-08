from __future__ import annotations

import unittest
from pathlib import Path

from agent.schemas import RiskLevel, RouteResult, RouteType, SafetyResult, SkillRequest
from agent.skills.icd10_lookup import ICD10LookupSkill
from tools.icd10.loader import load_icd10
from tools.icd10.search import ICD10SearchIndex


class ICDSentenceBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "icd10_fixture.csv"
        self.index = ICD10SearchIndex(load_icd10(fixture))

    def test_01_code_adjacent_to_chinese_is_exact_match(self) -> None:
        result = self.index.search("请查询候选编码I10")
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "code_exact")

    def test_02_skill_handles_complete_candidate_query_sentence(self) -> None:
        response = ICD10LookupSkill(self.index).run(SkillRequest(
            user_message="请查询ICD-10候选编码I10",
            user_id="u",
            session_id="s",
            route_result=RouteResult(RouteType.ICD10_LOOKUP, 1.0, "测试"),
            safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
        ))
        self.assertIn("I10｜原发性高血压", response.answer)
        self.assertIn("候选编码查询结果", response.answer)


if __name__ == "__main__":
    unittest.main()
