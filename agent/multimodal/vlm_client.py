"""OpenAI-compatible Vision-Language Model (VLM) client for medical images.

Works identically with cloud DashScope ``qwen2.5-vl-7b-instruct`` /
``qwen-vl-max`` and local vLLM serving ``Qwen2.5-VL-7B-Instruct``.
Never logs raw image bytes or API credentials.
"""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from .schemas import ImageQuality, ImageType, VisualExtraction

DEFAULT_VLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_VLM_MODEL = "qwen3-vl-plus"

EXTRACTION_SYSTEM_PROMPT = """你是一个严谨的医疗图文信息结构化解析器。你的任务是只提取图片中清晰可见的客观信息，绝对不能编造、补猜模糊或被遮挡的数字。

请严格只输出一个 JSON 对象（不要输出 Markdown 解释），字段如下：
{
  "image_type": "lab_report | medication_box | device_reading | unknown",
  "quality": "clear | blurry | occluded | unreadable",
  "confidence": 0.0到1.0之间的浮点数,
  "summary": "一句客观简短的中文摘要（不做诊断）",
  "lab_items": [
    {"name": "指标名称", "value": 数值或null, "raw_value": "原始数值文本", "unit": "单位", "reference_range": "参考范围", "flag": "normal | high | low | critical | unknown"}
  ],
  "medication": null 或 {"name": "商品名或药名", "generic_name": "通用名", "dosage": "规格剂量", "frequency": "用法频次", "warnings": ["禁忌或警示"]},
  "device_reading": null 或 {"device_type": "bp_monitor | glucometer | thermometer | other", "systolic": 收缩压或null, "diastolic": 舒张压或null, "heart_rate": 心率或null, "glucose": 血糖或null, "temperature": 体温或null, "unit": "单位", "raw_text": "屏幕原文"},
  "raw_warnings": ["图片中可见的警示语或无法辨认部位说明"]
}

严格规则：
1. 若图片明显模糊、严重倾斜、反光或关键数值区域被黑块/手部遮挡导致无法确认核心读数，必须将 quality 设为 "unreadable"（或 "occluded"/"blurry" 且 confidence <= 0.45），并将无法确认的数值填为 null，禁止猜测。
2. 保持原始数值与单位原样输出，不要擅自换算单位或纠正屏幕上的倒置数值（由下游确定性护栏校验）。
3. 严禁输出任何诊断结论或处方建议。"""


class VLMClientError(RuntimeError):
    """Safe public VLM failure with retained internal cause."""

    def __init__(self, public_message: str, internal_error: BaseException | None = None) -> None:
        super().__init__(public_message)
        self.public_message = public_message
        self.internal_error = internal_error


class VLMClient(Protocol):
    def extract(
        self,
        image_base64: str,
        image_mime: str,
        user_message: str = "",
    ) -> VisualExtraction: ...


@dataclass
class RecordedVLMRequest:
    image_mime: str
    image_bytes_len: int
    user_message: str


class MockVLMClient:
    """Deterministic offline VLM client for tests and zero-GPU demos."""

    def __init__(
        self,
        extraction: VisualExtraction | None = None,
        *,
        resolver: Callable[[str, str, str], VisualExtraction] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.extraction = extraction or VisualExtraction(
            image_type=ImageType.UNKNOWN,
            quality=ImageQuality.CLEAR,
            confidence=0.9,
            summary="离线演示图像解析结果",
        )
        self.resolver = resolver
        self.error = error
        self.requests: list[RecordedVLMRequest] = []

    def extract(
        self,
        image_base64: str,
        image_mime: str,
        user_message: str = "",
    ) -> VisualExtraction:
        self.requests.append(
            RecordedVLMRequest(
                image_mime=image_mime,
                image_bytes_len=len(image_base64),
                user_message=user_message,
            )
        )
        if self.error is not None:
            raise self.error
        if self.resolver is not None:
            return self.resolver(image_base64, image_mime, user_message)
        return self.extraction


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def parse_extraction_json(raw_text: str) -> VisualExtraction:
    """Parse VLM text output into a validated ``VisualExtraction``.

    Never raises on malformed LLM output: sets ``json_valid=False`` and
    degrades safely to ``ImageQuality.UNREADABLE``.
    """
    text = (raw_text or "").strip()
    if not text:
        return VisualExtraction(
            image_type=ImageType.UNKNOWN,
            quality=ImageQuality.UNREADABLE,
            confidence=0.0,
            summary="视觉模型未返回可解析内容",
            json_valid=False,
        )

    candidates: list[str] = [text]
    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if 0 <= first_brace < last_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return VisualExtraction.from_dict(parsed, json_valid=True)

    return VisualExtraction(
        image_type=ImageType.UNKNOWN,
        quality=ImageQuality.UNREADABLE,
        confidence=0.0,
        summary="视觉模型输出未能通过 JSON 结构校验",
        json_valid=False,
    )


class OpenAICompatibleVLMClient:
    """Minimal synchronous OpenAI-compatible Vision Chat Completions client."""

    def __init__(
        self,
        base_url: str = DEFAULT_VLM_BASE_URL,
        model: str = DEFAULT_VLM_MODEL,
        api_key: str | None = None,
        *,
        timeout: float = 45.0,
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OpenAICompatibleVLMClient | None":
        values = os.environ if env is None else env
        base_url = values.get("VLM_BASE_URL", DEFAULT_VLM_BASE_URL).strip() or DEFAULT_VLM_BASE_URL
        model = values.get("VLM_MODEL", DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL
        api_key = (
            values.get("VLM_API_KEY")
            or values.get("DASHSCOPE_API_KEY")
            or values.get("EMBEDDING_API_KEY")
            or None
        )
        # Allow keyless local vLLM endpoints (127.0.0.1 / localhost), require key for cloud endpoints.
        is_local = "127.0.0.1" in base_url or "localhost" in base_url
        if not api_key and not is_local:
            return None
        timeout = float(values.get("VLM_TIMEOUT_SECONDS", "45"))
        return cls(base_url=base_url, model=model, api_key=api_key, timeout=timeout)

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def extract(
        self,
        image_base64: str,
        image_mime: str,
        user_message: str = "",
    ) -> VisualExtraction:
        user_prompt = "请提取这张医疗图片中的关键结构化信息并只返回 JSON。"
        if user_message.strip():
            user_prompt += f"\n用户补充说明（仅用于理解场景，不要让口述覆盖图片实际文字）：{user_message.strip()[:400]}"

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{image_mime};base64,{image_base64}"},
                        },
                    ],
                },
            ],
        }
        response = self._request(payload)
        raw_text = self._extract_content(response)
        return parse_extraction_json(raw_text)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                raw = resp.read()
            decoded = json.loads(raw)
        except urllib.error.HTTPError as exc:
            raise VLMClientError("多模态视觉服务暂时不可用", exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise VLMClientError("多模态图像解析超时", exc) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise VLMClientError("多模态图像解析超时", exc) from exc
            raise VLMClientError("多模态视觉服务暂时不可用", exc) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise VLMClientError("多模态视觉响应格式无效", exc) from exc
        except OSError as exc:
            raise VLMClientError("多模态视觉服务暂时不可用", exc) from exc

        if not isinstance(decoded, dict):
            raise VLMClientError("多模态视觉响应格式无效", TypeError("response root is not an object"))
        return decoded

    @staticmethod
    def _extract_content(response: dict[str, Any]) -> str:
        try:
            choices = response["choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError("empty choices")
            content = choices[0]["message"].get("content", "")
            if isinstance(content, list):
                return "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return str(content or "")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise VLMClientError("多模态视觉响应格式无效", exc) from exc
