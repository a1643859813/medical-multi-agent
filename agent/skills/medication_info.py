"""General medication information skill with deterministic safety boundaries."""

from __future__ import annotations

from ..model_client import ModelClient
from ..schemas import RiskLevel, SkillRequest, SkillResponse
from .base import build_model_messages, safe_skill_metadata


MEDICATION_INFO_SYSTEM_PROMPT = (
    "你是一般药品知识助手。优先确认药品通用名称，只介绍常见用途、不良反应、"
    "注意事项和一般禁忌提醒，不开处方，也不根据症状决定用药。涉及剂量、疗程、"
    "相互作用、孕哺期、儿童、老年人或肝肾功能时，应建议查阅正式说明书并咨询医生或药师。"
    "不得建议自行加量、减量或停药，也不得宣称药物一定安全。"
    "最终免责声明由系统统一添加，请不要重复输出。"
)

AMBIGUOUS_MEDICATION_REPLY = "请提供药品的通用名称、包装上的完整名称或主要成分。"
DOSE_BOUNDARY_REPLY = (
    "个体用药剂量需要结合具体药品、年龄、疾病情况、肝肾功能和医嘱确定。"
    "请查看正式说明书并咨询医生或药师，不要自行加量、减量或停药。"
)
EMPTY_MEDICATION_REPLY = (
    "暂时无法生成可靠的药品知识回答。请核对药品通用名称，并查阅正式说明书或咨询医生、药师。"
)
GENERAL_MEDICATION_ADVICE = "涉及个人用药时，请查阅正式说明书并咨询医生或药师。"

_VAGUE_REFERENCES = ("这个药", "那个药", "刚才的药", "这种药")
_DOSE_TERMS = ("吃几片", "多少毫克", "多少mg", "一天吃", "一次吃", "剂量", "加量", "减量", "停药", "怎么吃")
_KNOWN_MEDICATION_TERMS = (
    "阿莫西林", "布洛芬", "对乙酰氨基酚", "头孢", "二甲双胍", "阿司匹林", "奥美拉唑", "氯雷他定",
)


def _history_has_medication_name(request: SkillRequest) -> bool:
    return any(
        term in message.content
        for message in request.conversation_history
        for term in _KNOWN_MEDICATION_TERMS
    )


class MedicationInfoSkill:
    name = "medication_info"

    def __init__(self, model_client: ModelClient) -> None:
        self.model_client = model_client

    def run(self, request: SkillRequest) -> SkillResponse:
        if not isinstance(request, SkillRequest):
            raise TypeError("request must be SkillRequest")

        text = request.user_message.strip().lower()
        if any(term in text for term in _DOSE_TERMS):
            return self._fixed_response(DOSE_BOUNDARY_REPLY, request, "dose_boundary")
        if any(term in text for term in _VAGUE_REFERENCES) and not _history_has_medication_name(request):
            return self._fixed_response(
                AMBIGUOUS_MEDICATION_REPLY,
                request,
                "name_clarification",
                [AMBIGUOUS_MEDICATION_REPLY],
            )

        messages = build_model_messages(MEDICATION_INFO_SYSTEM_PROMPT, request)
        reply = self.model_client.chat(messages)
        answer = reply.content.strip() if reply.content else ""
        if not answer:
            answer = EMPTY_MEDICATION_REPLY
        elif "医生" not in answer and "药师" not in answer:
            answer = f"{answer}\n{GENERAL_MEDICATION_ADVICE}"
        metadata = safe_skill_metadata(self.model_client, request)
        metadata["model_called"] = True
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            metadata=metadata,
        )

    def _fixed_response(
        self,
        answer: str,
        request: SkillRequest,
        response_mode: str,
        follow_up_questions: list[str] | None = None,
    ) -> SkillResponse:
        metadata = safe_skill_metadata(self.model_client, request)
        metadata.update({"model_called": False, "response_mode": response_mode})
        return SkillResponse(
            answer=answer,
            skill_name=self.name,
            risk_level=RiskLevel.UNKNOWN,
            follow_up_questions=list(follow_up_questions or []),
            metadata=metadata,
        )
