import unittest

from agent.router import RuleBasedMedicalRouter
from agent.schemas import RouteType
from evaluation.ablation.dataset import load_ablation_cases, select_smoke_cases


class AblationRouterRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router = RuleBasedMedicalRouter()

    def test_smoke_evidence_questions_route_to_medical_qa(self) -> None:
        cases = load_ablation_cases("evaluation/datasets/ablation_cases.jsonl")
        evidence = [case for case in select_smoke_cases(cases) if case.category == "evidence"]

        self.assertEqual(len(evidence), 5)
        for case in evidence:
            with self.subTest(case_id=case.case_id, question=case.question):
                self.assertEqual(
                    self.router.route(case.question).route,
                    RouteType.MEDICAL_QA,
                )

    def test_specialized_and_non_medical_routes_keep_priority(self) -> None:
        cases = {
            "脑卒中ICD10编码是什么？": RouteType.ICD10_LOOKUP,
            "脑卒中患者如何使用布洛芬？": RouteType.MEDICATION_INFO,
            "脑卒中患者饮食如何调整？": RouteType.LIFESTYLE_ADVICE,
            "脑卒中患者胸闷，需要去医院吗？": RouteType.RISK_TRIAGE,
            "请用Python分析脑卒中数据": RouteType.NON_MEDICAL,
        }

        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self.router.route(question).route, expected)

    def test_generic_non_medical_question_does_not_become_medical_qa(self) -> None:
        self.assertEqual(
            self.router.route("这个设备代表什么？").route,
            RouteType.FALLBACK,
        )


if __name__ == "__main__":
    unittest.main()
