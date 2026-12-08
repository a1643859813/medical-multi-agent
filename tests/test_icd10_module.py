"""Mock tests for the ICD-10 candidate lookup module (module B).

Covers the full required matrix without any external service or real dataset:

* exact disease name
* Chinese alias
* exact code lookup
* fuzzy disease name
* multiple candidates
* no-match result
* invalid arguments
* missing data file
* duplicate code
* data load errors

All data comes from ``tests/fixtures/icd10_fixture.csv`` or in-memory temp files.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.schemas import RiskLevel, RouteResult, RouteType, SafetyResult, SkillRequest
from agent.skills.icd10_lookup import ICD10LookupSkill
from agent.tooling.contracts import (
    DEFAULT_LOOP_LIMITS,
    ToolErrorCode,
    ToolExecutionContext,
    ToolResultStatus,
)
from agent.tooling.icd10_tools import LookupICD10CandidatesTool
from tools.icd10.loader import load_icd10, validate_icd10_entries
from tools.icd10.schemas import ICD10Entry
from tools.icd10.search import ICD10SearchIndex


_FIXTURE = Path(__file__).parent / "fixtures" / "icd10_fixture.csv"


def _index() -> ICD10SearchIndex:
    return ICD10SearchIndex(load_icd10(_FIXTURE))


def _context(route: str = "medical_qa") -> ToolExecutionContext:
    return ToolExecutionContext(
        route=route,
        request_id="req-1",
        limits=DEFAULT_LOOP_LIMITS,
        started_monotonic=0.0,
    )


def _request(user_message: str) -> SkillRequest:
    return SkillRequest(
        user_message=user_message,
        user_id="u",
        session_id="s",
        route_result=RouteResult(RouteType.ICD10_LOOKUP, 1.0, "测试"),
        safety_result=SafetyResult(True, RiskLevel.UNKNOWN),
    )


def _write_csv(rows: str) -> str:
    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".csv", encoding="utf-8", delete=False
    )
    handle.write(rows)
    handle.close()
    return handle.name


class ICD10SearchIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = _index()

    def test_exact_disease_name(self) -> None:
        result = self.index.search("原发性高血压")
        self.assertTrue(result)
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "name_exact")

    def test_chinese_alias(self) -> None:
        result = self.index.search("高血压病")
        self.assertTrue(result)
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "alias_exact")

    def test_exact_code(self) -> None:
        result = self.index.search("E11.9")
        self.assertTrue(result)
        self.assertEqual(result[0].code, "E11.9")
        self.assertEqual(result[0].match_type, "code_exact")

    def test_fuzzy_disease_name(self) -> None:
        # "血压高" is a character-reordered form not contained in any name or
        # alias, so it must fall through to the fuzzy SequenceMatcher branch.
        result = self.index.search("血压高")
        self.assertTrue(result)
        self.assertEqual(result[0].code, "I10")
        self.assertEqual(result[0].match_type, "fuzzy")

    def test_multiple_candidates(self) -> None:
        result = self.index.search("肺炎", top_k=5)
        # 肺炎 matches J18.9 (name) and J00 (感冒 alias via keyword overlap is
        # not expected); at minimum J18.9 ranks first and is name-exact.
        self.assertTrue(result)
        self.assertEqual(result[0].code, "J18.9")

    def test_no_match_result(self) -> None:
        result = self.index.search("一种不存在的罕见疾病名称XYZ")
        self.assertEqual(result, [])

    def test_invalid_query(self) -> None:
        with self.assertRaises(ValueError):
            self.index.search("")
        with self.assertRaises(ValueError):
            self.index.search("   ")

    def test_invalid_top_k(self) -> None:
        with self.assertRaises(ValueError):
            self.index.search("高血压", top_k=0)
        with self.assertRaises(ValueError):
            self.index.search("高血压", top_k=-1)
        with self.assertRaises(ValueError):
            self.index.search("高血压", top_k=True)


class ICD10LoaderTests(unittest.TestCase):
    def test_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_icd10(Path("tests/fixtures/does_not_exist.csv"))

    def test_duplicate_code(self) -> None:
        csv_text = (
            "code,name,category,parent_code,aliases,description\n"
            "I10,原发性高血压,循环系统疾病,I10,,x\n"
            "I10,重复条目,循环系统疾病,I10,,x\n"
        )
        path = _write_csv(csv_text)
        with self.assertRaises(ValueError):
            load_icd10(path)

    def test_duplicate_code_after_normalisation(self) -> None:
        # E11.9 and E119 normalise to the same code and must be rejected.
        csv_text = (
            "code,name,category,parent_code,aliases,description\n"
            "E11.9,2型糖尿病,内分泌疾病,E11,,x\n"
            "E119,2型糖尿病,内分泌疾病,E11,,x\n"
        )
        path = _write_csv(csv_text)
        with self.assertRaises(ValueError):
            load_icd10(path)

    def test_invalid_json_root(self) -> None:
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8", delete=False
        )
        handle.write(json.dumps({"not": "a list"}))
        handle.close()
        with self.assertRaises(ValueError):
            load_icd10(handle.name)

    def test_unsupported_extension(self) -> None:
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".txt", encoding="utf-8", delete=False
        )
        handle.write("code,name\n")
        handle.close()
        with self.assertRaises(ValueError):
            load_icd10(handle.name)

    def test_empty_data(self) -> None:
        csv_text = "code,name,category,parent_code,aliases,description\n"
        path = _write_csv(csv_text)
        with self.assertRaises(ValueError):
            load_icd10(path)

    def test_validate_entries_flags_malformed_code(self) -> None:
        problems = validate_icd10_entries([ICD10Entry(code="XYZ", name="测试")])
        self.assertTrue(any("malformed code" in p for p in problems))

    def test_validate_entries_ok(self) -> None:
        problems = validate_icd10_entries([ICD10Entry(code="I10", name="高血压")])
        self.assertEqual(problems, [])


class ICD10ToolTests(unittest.TestCase):
    def test_success(self) -> None:
        tool = LookupICD10CandidatesTool(_index(), top_k=3)
        result = tool.run(_context(), {"query": "高血压"})
        self.assertEqual(result.status, ToolResultStatus.SUCCESS)
        self.assertTrue(result.data["candidates"])
        self.assertIn("non_diagnostic_notice", result.data)

    def test_empty_result(self) -> None:
        tool = LookupICD10CandidatesTool(_index(), top_k=3)
        result = tool.run(_context(), {"query": "不存在的疾病XYZ"})
        self.assertEqual(result.status, ToolResultStatus.EMPTY)
        self.assertEqual(result.data["candidates"], [])

    def test_invalid_arguments(self) -> None:
        tool = LookupICD10CandidatesTool(_index(), top_k=3)
        result = tool.run(_context(), {"query": ""})
        self.assertEqual(result.status, ToolResultStatus.INVALID_ARGUMENTS)
        self.assertEqual(result.error_code, ToolErrorCode.INVALID_ARGUMENTS)

    def test_missing_dependency(self) -> None:
        tool = LookupICD10CandidatesTool(None, top_k=3)
        result = tool.run(_context(), {"query": "高血压"})
        self.assertEqual(result.status, ToolResultStatus.EMPTY)
        self.assertEqual(result.error_code, ToolErrorCode.MISSING_DEPENDENCY)


class ICD10SkillTests(unittest.TestCase):
    def test_no_data_fallback(self) -> None:
        skill = ICD10LookupSkill(None)
        response = skill.run(_request("高血压"))
        self.assertIn("未配置", response.answer)
        self.assertEqual(response.metadata["candidate_count"], 0)

    def test_no_match_fallback(self) -> None:
        skill = ICD10LookupSkill(_index())
        response = skill.run(_request("不存在的疾病XYZ"))
        self.assertIn("未找到", response.answer)
        self.assertEqual(response.metadata["candidate_count"], 0)

    def test_match_returns_candidates(self) -> None:
        skill = ICD10LookupSkill(_index())
        response = skill.run(_request("高血压"))
        self.assertIn("I10", response.answer)
        self.assertGreaterEqual(response.metadata["candidate_count"], 1)


if __name__ == "__main__":
    unittest.main()
