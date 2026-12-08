"""ICD-10 candidate lookup skill without diagnostic inference."""

from __future__ import annotations

from ..schemas import RiskLevel, SkillRequest, SkillResponse
from tools.icd10.search import ICD10SearchIndex


ICD10_NO_DATA = "当前未配置本地ICD-10数据源，无法进行候选编码查询。"
ICD10_NO_MATCH = "当前本地资料中未找到匹配的ICD-10候选编码。"
ICD10_BOUNDARY = "以下仅为候选编码查询结果，不是诊断，也不是最终医疗编码。"


class ICD10LookupSkill:
    name = "icd10_lookup"

    def __init__(self, index: ICD10SearchIndex | None = None, top_k: int = 5) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        self.index = index
        self.top_k = top_k

    def run(self, request: SkillRequest) -> SkillResponse:
        if not isinstance(request, SkillRequest):
            raise TypeError("request must be SkillRequest")
        if self.index is None:
            return self._response(ICD10_NO_DATA, 0)
        candidates = self.index.search(request.user_message, self.top_k)
        if not candidates:
            return self._response(ICD10_NO_MATCH, 0)
        lines = [ICD10_BOUNDARY]
        for number, item in enumerate(candidates, 1):
            hierarchy = " > ".join(item.hierarchy)
            lines.append(f"[{number}] {item.code}｜{item.name}｜层级：{hierarchy}")
        return self._response("\n".join(lines), len(candidates))

    def _response(self, answer: str, count: int) -> SkillResponse:
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            metadata={"candidate_count": count, "lookup_type": "icd10_candidate"},
        )
