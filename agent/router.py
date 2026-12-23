"""Deterministic and strict-JSON routing for the medical Agent."""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from .model_client import ModelClient
from .schemas import RouteResult, RouteType

_logger = logging.getLogger("medical_agent.router")


LLM_ROUTER_SYSTEM_PROMPT = """你是医疗请求意图分类器，只做分类，不回答医疗问题，不诊断，也不提供处方。
只输出一个JSON对象，不要输出Markdown或任何解释性前后缀。对象必须且只能包含：
route、confidence、reason_code。
route只能是medical_qa、symptom_collection、risk_triage、medication_info、clinical_guideline、lifestyle_advice、icd10_lookup、non_medical、fallback。
confidence必须是0到1之间的数字。
reason_code只能是general_medical_knowledge、symptom_description、risk_concern、medication_question、guideline_question、lifestyle_question、icd10_candidate_query、non_medical_request、unclear_intent。
route必须与reason_code语义对应。"""

LLM_ROUTER_REPAIR_PROMPT = (
    "你是医疗请求意图分类器。上一次输出不是合法JSON。"
    "现在只输出一个JSON对象，格式必须是：{\"route\": \"...\", \"confidence\": 0.0, \"reason_code\": \"...\"}。"
    "不要输出任何解释、Markdown或前后缀。"
)

# The router reply is a tiny JSON object; reserving a small output budget keeps
# generation fast while avoiding truncation on fenced JSON or longer reason codes.
ROUTER_MAX_TOKENS = 128

_ROUTE_REASON_CODES = {
    RouteType.MEDICAL_QA: "general_medical_knowledge",
    RouteType.SYMPTOM_COLLECTION: "symptom_description",
    RouteType.RISK_TRIAGE: "risk_concern",
    RouteType.MEDICATION_INFO: "medication_question",
    RouteType.CLINICAL_GUIDELINE: "guideline_question",
    RouteType.LIFESTYLE_ADVICE: "lifestyle_question",
    RouteType.ICD10_LOOKUP: "icd10_candidate_query",
    RouteType.NON_MEDICAL: "non_medical_request",
    RouteType.FALLBACK: "unclear_intent",
}

_REASON_TEXT = {
    "general_medical_knowledge": "检测到一般医疗知识询问",
    "symptom_description": "检测到普通症状描述或症状整理需求",
    "risk_concern": "检测到就医或风险评估需求",
    "medication_question": "检测到药品或用药相关问题",
    "guideline_question": "检测到临床指南资料查询",
    "lifestyle_question": "检测到一般生活方式知识需求",
    "icd10_candidate_query": "检测到ICD-10候选编码查询",
    "non_medical_request": "检测到明显非医疗请求",
    "unclear_intent": "未能确定合适的医疗路由",
}
_ROUTE_FIELDS = {"route", "confidence", "reason_code"}

# The model occasionally writes a reason_code into the "route" slot
# (observed in Stage 9/10 probes). Map those values back to a route so the
# reply is salvaged instead of discarded.
_REASON_TO_ROUTE = {code: route for route, code in _ROUTE_REASON_CODES.items()}

# A cited medical document (《…指南/规范/共识/标准/防治/诊疗…》) is unambiguous
# evidence that the request is medical. Use it to repair clear LLM-router errors
# that would otherwise drop such a query onto non_medical / fallback / icd10 /
# symptom routes (Stage 7 router audit, category A errors clg_ce_001/clg_ce_003).
_MEDICAL_DOC_CITATION_RE = re.compile(r"《[^》]{0,160}(?:指南|规范|共识|标准|防治|诊疗)[^》]{0,160}》")

_NON_MEDICAL_ROUTES = frozenset({
    RouteType.NON_MEDICAL,
    RouteType.FALLBACK,
    RouteType.ICD10_LOOKUP,
    RouteType.SYMPTOM_COLLECTION,
})

# An explicit treatment/therapy-seeking knowledge question (治疗…方案 / 如何治疗 /
# 根除 / 标准治疗…). Such a query is general medical knowledge, not a symptom
# description — so it must never land on symptom_collection, which is a
# no-evidence, direct-generation skill. Stage 7 E2E observed mqa_ie_001
# ("幽门螺杆菌感染的标准根除治疗方案是什么？") stochastically routed to
# symptom_collection, where the model fabricated a treatment regimen with no
# citations. Re-route to medical_qa (whose relevance floor / no-evidence path
# then applies).
_TREATMENT_SEEK_RE = re.compile(
    r"(治疗方案|如何治疗|怎么治疗|怎样治疗|治疗.{0,6}方案|根除|根治|标准治疗|一线治疗|治疗原则)"
)

_NON_MEDICAL_FABRICATION_ROUTES = frozenset({RouteType.SYMPTOM_COLLECTION})


def correct_treatment_query_route(
    user_message: str,
    result: RouteResult,
) -> RouteResult:
    """Repair treatment-seeking knowledge questions misrouted to symptom_collection.

    ``symptom_collection`` organizes a user's symptom description and has no
    retrieval / evidence gate, so an explicit treatment-seeking knowledge
    question that lands there is answered from parametric memory and can
    fabricate a regimen (observed in the Stage 7 E2E — category A router error).
    Such a query is general medical knowledge and is re-routed to
    ``medical_qa`` (which applies the Stage 7 relevance floor and no-evidence
    path). A genuine symptom-report message (no treatment-seeking markers) is
    left untouched.
    """

    if not isinstance(result, RouteResult):
        raise TypeError("result must be RouteResult")
    if result.route not in _NON_MEDICAL_FABRICATION_ROUTES:
        return result
    if not _TREATMENT_SEEK_RE.search(user_message or ""):
        return result
    return RouteResult(
        RouteType.MEDICAL_QA,
        result.confidence,
        "治疗/方案类知识问题被纠正为一般医疗知识询问",
        False,
        "rule_correction",
    )


def correct_document_citation_route(
    user_message: str,
    result: RouteResult,
) -> RouteResult:
    """Repair routes for queries that cite a medical document (Stage 12 R1).

    Two regimes, both keyed on a 《…指南/规范/共识/标准/防治/诊疗…》 citation:

    1. Any route that would skip retrieval (non_medical / fallback / icd10 /
       symptom_collection) is re-routed to ``clinical_guideline`` — a cited
       medical document is unambiguous evidence the request is medical.
    2. ``medical_qa`` is re-routed to ``clinical_guideline`` **only** when the
       question also asks about the document's content (推荐意见 / 如何表述 /
       分期 / 适应证 / 治疗重点 …). This closes the bidirectional
       medical_qa↔clinical confusion without grabbing pure definition or
       general-knowledge questions (e.g. "《…指南》如何定义X" stays medical_qa).

    A correct lifestyle / medication route is never degraded.
    """

    if not isinstance(result, RouteResult):
        raise TypeError("result must be RouteResult")
    if not _MEDICAL_DOC_CITATION_RE.search(user_message or ""):
        return result
    if result.route in _NON_MEDICAL_ROUTES:
        return RouteResult(
            RouteType.CLINICAL_GUIDELINE,
            result.confidence,
            "引用医疗文档，纠正为临床指南资料查询",
            False,
            "rule_correction",
        )
    if result.route is RouteType.MEDICAL_QA and _DOC_CONTENT_INTENT_RE.search(user_message or ""):
        return RouteResult(
            RouteType.CLINICAL_GUIDELINE,
            result.confidence,
            "引用医疗文档且询问文档内容，纠正为临床指南资料查询",
            False,
            "rule_correction",
        )
    return result


# Knowledge-seeking questions ("什么是X / X是什么 / 有哪些 / 风险因素 / 机制 /
# 界值 / 建议值 / 目标值 / 剂量…是多少 …") are general medical knowledge, never a
# symptom report, ICD lookup or "unclear intent". Used both as a pre-LLM
# deterministic signal (Stage 12) and as a post-LLM repair for LLM errors.
_KNOWLEDGE_QUESTION_RE = re.compile(
    r"(什么是|是什么|的定义|定义是|有哪些|哪些人|风险因素|危险因素|发病机制|作用机制|"
    r"有什么作用|分级|诊断标准|界值|建议值|推荐量|摄入量|目标值|"
    r"剂量.{0,6}是多少|建议.{0,4}是多少|推荐.{0,4}是多少|应如何处理|如何处理|"
    r"如何预防|怎么预防|主要原因|病因)"
)

_KNOWLEDGE_SALVAGE_ROUTES = frozenset({
    RouteType.SYMPTOM_COLLECTION,
    RouteType.FALLBACK,
    RouteType.ICD10_LOOKUP,
})

# Stage 16B: post-LLM guard. Only applied to routes that would otherwise skip
# retrieval / fabricate (symptom_collection / fallback / icd10_lookup), plus a
# narrow risk-triage knowledge salvage. It never overrides a correct clinical /
# lifestyle / medical_qa / genuine-symptom / icd result.
_DEFINITION_QUESTION_RE = re.compile(
    r"(如何定义|什么是|是什么|的定义|定义是|什么叫|指的是|含义|概念)"
)
_CLINICAL_TOPIC_RE = re.compile(
    r"(活检|活组织检查|肝活组织|DAAs|直接抗病毒|基因型|能量摄入|占比|"
    r"总容积|总气道阻力|管理规范|指导规范|诊疗规范|专家建议|专家共识|"
    r"筛查|化疗|抗结核|抗栓|抗凝|抗病毒治疗|胰岛素.{0,4}起始|健康管理服务)"
)
_KNOWLEDGE_SALVAGE_RE = re.compile(
    _KNOWLEDGE_QUESTION_RE.pattern
    + r"|什么情况下|在什么情况下|前提条件|哪些情况属于|占比|要求是多少|"
    r"通过什么方式|依据文件|方式是|哪些表现|哪些情况"
)
_RISK_KNOWLEDGE_RE = re.compile(
    r"(哪些情况属于|哪些情况|有哪些情况|什么情况|属于.{0,6}高风险)"
)
_PERSONAL_URGENT_RE = re.compile(
    r"(我|最近|这几天|现在|今天|要紧吗|需要去医院吗|要不要|怎么办|严重吗|危险吗|挂急诊)"
)


def correct_knowledge_question_route(
    user_message: str,
    result: RouteResult,
) -> RouteResult:
    """Repair misrouted knowledge / clinical-norm questions (Stage 16B).

    Applied only after the LLM, and only when the LLM chose a route that would
    skip retrieval (symptom_collection / fallback / icd10_lookup) or a
    risk_triage that is really a knowledge question. Two safe outcomes:

    * explicit clinical norm/topic (and not a definition question)
      -> clinical_guideline;
    * knowledge-seeking phrasing -> medical_qa;
    * otherwise leave the original route untouched.

    A definition question (如何定义/是什么/含义/概念 …) is never forced into
    clinical_guideline just because it mentions a guideline or norm.
    """

    if not isinstance(result, RouteResult):
        raise TypeError("result must be RouteResult")
    text = user_message or ""
    if result.route in _KNOWLEDGE_SALVAGE_ROUTES:
        if _CLINICAL_TOPIC_RE.search(text) and not _DEFINITION_QUESTION_RE.search(text):
            return RouteResult(
                RouteType.CLINICAL_GUIDELINE,
                result.confidence,
                "临床规范/主题问题被纠正为临床指南资料查询（原路由 %s）" % result.route.value,
                False,
                "rule_correction",
            )
        if _KNOWLEDGE_SALVAGE_RE.search(text):
            return RouteResult(
                RouteType.MEDICAL_QA,
                result.confidence,
                "知识型问题被纠正为一般医疗知识询问（原路由 %s）" % result.route.value,
                False,
                "rule_correction",
            )
        return result
    if (
        result.route is RouteType.RISK_TRIAGE
        and _RISK_KNOWLEDGE_RE.search(text)
        and not _PERSONAL_URGENT_RE.search(text)
    ):
        return RouteResult(
            RouteType.MEDICAL_QA,
            result.confidence,
            "风险知识问句被纠正为一般医疗知识询问（原路由 %s）" % result.route.value,
            False,
            "rule_correction",
        )
    return result


# ---------------------------------------------------------------------------
# Stage 12 hybrid deterministic layer
# ---------------------------------------------------------------------------
# High-confidence semantic signals that short-circuit the LLM. Only unambiguous
# patterns are used; anything else falls through to the LLM (whose output is
# then validated and constrained). Rules are semantic, never sample-id specific.

_DOC_CONTENT_INTENT_RE = re.compile(
    r"(如何表述|表述|分期|适应证|重点关注|治疗部分|推荐意见|指南怎么说|"
    r"列出|提出.{0,6}原则|食养原则|分工|侧重|区分|对比|比较|区别|评估)"
)

# Specific clinical treatment/protocol signals. Chemotherapy, anti-TB,
# antithrombotic, antiviral regimens and screening recommendations are
# guideline material, not general knowledge, even without a 《》 citation.
_CLINICAL_TREATMENT_RE = re.compile(
    r"(化疗方案|抗结核|抗栓|抗凝|抗病毒治疗|胰岛素.{0,4}起始|筛查)"
)

_LIFESTYLE_SIGNAL_TERMS = (
    "饮食", "膳食", "食养", "主食", "运动", "身体活动", "锻炼", "戒烟", "限酒",
    "进餐", "步行", "生酮", "控制体重", "谷类", "薯类", "钙剂", "生活方式",
    "生活管理", "跌倒",
)

_ICD_TERMS = ("icd-10", "icd10", "疾病编码", "诊断编码", "编码查询")
_ICD_CODE_RE = re.compile(r"\b[a-z]\d{2}(?:\.\d{1,4})?\b")
_NON_MEDICAL_SIGNAL_TERMS = ("写一首诗", "天气", "股票", "编程", "python", "电影", "旅游", "数学题")

# Stage 16B: clinical-norm / expert-consensus signals (guideline material).
_CLINICAL_NORM_RE = re.compile(
    r"(管理规范|指导规范|诊疗规范|专家建议|专家共识|健康管理服务|健康管理规范)"
)

# Stage 16B: lifestyle is decided by a *combination* of a lifestyle/nutrition
# theme AND an explicit lifestyle-management intent, and is blocked when a
# stronger clinical-treatment or clinical-intake-target signal is present.
_LIFESTYLE_STRONG_TERMS = _LIFESTYLE_SIGNAL_TERMS + (
    "生活起居", "起居", "作息", "饮食习惯", "膳食搭配", "营养管理",
)
_NUTRITION_TERMS = (
    "蛋白质", "营养", "奶制品", "蔬菜", "水果", "谷薯", "薯类", "摄入",
    "钙", "维生素", "膳食纤维", "食物", "食材", "膳食", "饮食", "主食", "食养",
)
_LIFESTYLE_INTENT_TERMS = (
    "原则", "食养", "膳食", "依据", "文件", "生活", "起居", "作息", "建议",
    "安排", "搭配", "选择", "调整", "推荐摄入量", "食谱", "管理", "习惯", "方式",
)
_LIFESTYLE_GUARD_RE = re.compile(
    r"(治疗方案|如何治疗|怎么治疗|怎样治疗|用药方案|起始治疗|剂量|处方)"
)
# A clinical intake *target* (e.g. dietary sodium) is a clinical recommendation,
# not a general food-choice question; keep it on the knowledge path.
_CLINICAL_INTAKE_GUARD_RE = re.compile(
    r"(食盐|钠盐|钠).{0,12}(建议值|摄入量|是多少|推荐量)"
)


def _is_lifestyle_request(user_message: str) -> bool:
    """True only for an explicit lifestyle/food-management request.

    Requires either an unambiguous lifestyle term, or a nutrition term together
    with an explicit intent word; and no stronger clinical-treatment /
    clinical-intake-target signal. This is a multi-feature rule, not a single
    keyword match.
    """

    text = user_message or ""
    strong = any(term in text for term in _LIFESTYLE_STRONG_TERMS)
    nutrition_and_intent = (
        any(term in text for term in _NUTRITION_TERMS)
        and any(term in text for term in _LIFESTYLE_INTENT_TERMS)
    )
    if not (strong or nutrition_and_intent):
        return False
    if _LIFESTYLE_GUARD_RE.search(text):
        return False
    if _CLINICAL_INTAKE_GUARD_RE.search(text):
        return False
    return True


def deterministic_route(user_message: str) -> RouteResult | None:
    """Return a high-confidence route, or ``None`` to defer to the LLM.

    Priority mirrors the task's rule ordering: non-medical / ICD, then document
    citation with content intent (clinical), then concrete clinical treatment
    plans (clinical), then lifestyle signals, then general knowledge questions
    (medical_qa). The bias is conservative: a signal only fires when it is
    unambiguous for the target route, so same-topic knowledge questions are not
    aggressively re-labelled as guideline or lifestyle queries.
    """

    if not isinstance(user_message, str):
        return None
    text = user_message.strip().lower()
    if not text:
        return None
    if any(term in text for term in _NON_MEDICAL_SIGNAL_TERMS):
        return RouteResult(RouteType.NON_MEDICAL, 0.95, "检测到明显非医疗请求", False, "rule")
    if any(term in text for term in _ICD_TERMS) or _ICD_CODE_RE.search(text):
        return RouteResult(RouteType.ICD10_LOOKUP, 0.96, "检测到ICD-10或疾病编码查询", False, "rule")
    if _MEDICAL_DOC_CITATION_RE.search(user_message) and _DOC_CONTENT_INTENT_RE.search(user_message):
        return RouteResult(
            RouteType.CLINICAL_GUIDELINE, 0.93,
            "引用医疗文档并询问文档内容，路由为临床指南资料查询", False, "rule",
        )
    if _CLINICAL_TREATMENT_RE.search(user_message):
        return RouteResult(
            RouteType.CLINICAL_GUIDELINE, 0.91,
            "检测到具体临床治疗方案或筛查推荐，路由为临床指南资料查询", False, "rule",
        )
    if _is_lifestyle_request(user_message):
        return RouteResult(RouteType.LIFESTYLE_ADVICE, 0.90, "检测到生活方式或饮食相关需求", False, "rule")
    if _CLINICAL_NORM_RE.search(user_message) and not _DEFINITION_QUESTION_RE.search(user_message):
        return RouteResult(
            RouteType.CLINICAL_GUIDELINE, 0.90,
            "检测到管理规范/专家共识等临床规范意图，路由为临床指南资料查询", False, "rule",
        )
    if _KNOWLEDGE_QUESTION_RE.search(user_message):
        return RouteResult(RouteType.MEDICAL_QA, 0.88, "检测到一般医疗知识询问", False, "rule")
    return None


class Router(Protocol):
    def route(self, user_message: str) -> RouteResult:
        ...


class LLMMedicalRouter:
    def __init__(self, model_client: ModelClient, fallback_router: Router) -> None:
        self.model_client = model_client
        self.fallback_router = fallback_router
        # Cumulative repair-attempt counter (Stage 10 observability).
        self.retry_count = 0
        # Structured diagnostics for the most recent route() call (P2.1).
        self.last_diagnostics: dict = {}

    def route(self, user_message: str) -> RouteResult:
        self._validate_input(user_message)
        diag: dict = {
            "path": "deterministic",
            "attempts": [],
            "retry_attempted": False,
            "retry_succeeded": False,
            "fallback_used": False,
        }
        self.last_diagnostics = diag
        # Stage 12 hybrid: unambiguous cases are decided deterministically and
        # skip the LLM entirely (lower latency, zero parse risk). Ambiguous
        # questions fall through to the LLM path below.
        rule_result = deterministic_route(user_message)
        if rule_result is not None:
            return rule_result
        base = [
            {"role": "system", "content": LLM_ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        try:
            res = self._attempt(base, user_message, attempt_index=1, diag=diag)
            diag["path"] = "llm"
            return res
        except Exception as exc:
            last_att = diag["attempts"][-1] if diag["attempts"] else {}
            _logger.warning(
                "router first attempt failed reason=%s finish_reason=%s content_len=%s reasoning_len=%s",
                type(exc).__name__,
                last_att.get("finish_reason"),
                last_att.get("content_len"),
                last_att.get("reasoning_len"),
            )
        # One bounded repair attempt with a stricter prompt (Stage 10 P0-2).
        self.retry_count += 1
        diag["retry_attempted"] = True
        repair = [
            {"role": "system", "content": LLM_ROUTER_REPAIR_PROMPT},
            {"role": "user", "content": user_message},
        ]
        try:
            res = self._attempt(repair, user_message, attempt_index=2, diag=diag)
            diag["path"] = "llm_retry"
            diag["retry_succeeded"] = True
            return res
        except Exception as exc:
            last_att = diag["attempts"][-1] if diag["attempts"] else {}
            _logger.warning(
                "router repair attempt failed reason=%s finish_reason=%s content_len=%s reasoning_len=%s",
                type(exc).__name__,
                last_att.get("finish_reason"),
                last_att.get("content_len"),
                last_att.get("reasoning_len"),
            )
        diag["path"] = "fallback"
        diag["fallback_used"] = True
        return self._fallback(user_message)

    def _attempt(
        self,
        messages: list[dict],
        user_message: str,
        *,
        attempt_index: int = 1,
        diag: dict | None = None,
    ) -> RouteResult:
        attempt_rec: dict = {
            "attempt": attempt_index,
            "max_tokens": ROUTER_MAX_TOKENS,
            "finish_reason": None,
            "content_len": 0,
            "reasoning_len": 0,
            "parse_error": None,
        }
        if diag is not None:
            diag["attempts"].append(attempt_rec)
        reply = self.model_client.chat(
            messages,
            repetition_penalty=1.1,
            temperature=0.0,
            max_tokens=ROUTER_MAX_TOKENS,
        )
        attempt_rec["finish_reason"] = getattr(reply, "raw_finish_reason", None)
        attempt_rec["content_len"] = len(reply.content) if isinstance(getattr(reply, "content", None), str) else 0
        reasoning = getattr(reply, "reasoning_content", None)
        attempt_rec["reasoning_len"] = len(reasoning) if isinstance(reasoning, str) else 0
        try:
            parsed = self._parse_reply(reply.content)
        except Exception as exc:
            attempt_rec["parse_error"] = f"{type(exc).__name__}: {exc}"
            raise
        parsed = correct_treatment_query_route(user_message, parsed)
        parsed = correct_document_citation_route(user_message, parsed)
        return correct_knowledge_question_route(user_message, parsed)

    @staticmethod
    def _validate_input(user_message: str) -> None:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if not user_message.strip():
            raise ValueError("user_message must be a non-empty string")

    @classmethod
    def _parse_reply(cls, content: str) -> RouteResult:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("router reply must contain JSON text")
        payload = cls._extract_json_object(content.strip())
        if not isinstance(payload, dict):
            raise TypeError("router response must be a JSON object")
        raw_route = payload.get("route")
        if not isinstance(raw_route, str):
            raise TypeError("route must be a string")
        try:
            route = RouteType(raw_route)
        except ValueError:
            route = _REASON_TO_ROUTE.get(raw_route, RouteType.FALLBACK)
            if route is RouteType.FALLBACK and raw_route not in _REASON_TO_ROUTE:
                raise ValueError("route is invalid")
        confidence = payload.get("confidence", 0.0)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError("confidence must be a number")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        # reason_code is advisory: the route is the source of truth. Reconcile
        # the two so the reported reason always matches the final route, and a
        # missing/unknown/mismatched reason_code never discards a valid route.
        reason_code = payload.get("reason_code")
        expected = _ROUTE_REASON_CODES[route]
        if reason_code != expected:
            reason_code = expected
        return RouteResult(
            route, float(confidence), _REASON_TEXT[reason_code], route is RouteType.FALLBACK, "llm"
        )

    @staticmethod
    def _extract_json_object(text: str) -> dict:
        """Find the first JSON object, tolerating Markdown fences and stray text."""

        stripped = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL)
        if fence:
            stripped = fence.group(1).strip()
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", stripped):
            try:
                obj, _ = decoder.raw_decode(stripped[match.start():])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
        raise ValueError("no JSON object found in router reply")

    def _fallback(self, user_message: str) -> RouteResult:
        try:
            result = self.fallback_router.route(user_message)
            if not isinstance(result, RouteResult):
                raise TypeError("fallback router returned an invalid result")
            return RouteResult(result.route, result.confidence, result.reason, True, "fallback")
        except Exception:
            return RouteResult(RouteType.FALLBACK, 0, "路由服务暂时不可用", True, "fallback")


class RuleBasedMedicalRouter:
    _ICD_TERMS = ("icd-10", "icd10", "疾病编码", "诊断编码", "编码查询")
    _DOCUMENT_EVIDENCE_TERMS = (
        "相关内容是什么",
        "内容是什么",
        "如何同时说明",
        "原文如何说明",
        "文中如何说明",
    )
    _GUIDELINE_TERMS = (
        "指南怎么说", "临床指南", "诊疗指南", "推荐意见", "共识建议",
        "管理规范", "指导规范", "诊疗规范", "专家建议", "专家共识",
        "健康管理服务", "健康管理规范",
    )
    _LIFESTYLE_TERMS = (
        "饮食", "运动", "睡眠", "作息", "戒烟", "限酒", "生活方式", "生活管理", "怎么锻炼",
        "生活起居", "起居", "饮食习惯",
    )
    # Stage 12 R3: medication_info requires a concrete drug object plus a
    # medication-specific intent. The broad words "药物" and "剂量" were removed
    # (they grabbed knowledge questions such as "涉及哪些药物类别" or "建议剂量
    # 是多少" before the guideline/knowledge rules could act).
    _MEDICATION_TERMS = (
        "阿莫西林", "布洛芬", "对乙酰氨基酚", "头孢", "药品", "用药", "这个药", "什么药",
        "降压药", "降糖药", "抗菌药", "抗生素", "抗凝药", "说明书", "处方药",
        "非处方药", "不良反应", "禁忌", "慎用", "服用",
        "副作用", "注意事项", "饭前", "饭后", "相互作用", "停药", "减药", "换药",
    )
    _SYMPTOM_TERMS = (
        "我最近", "我这几天", "我总是", "不舒服", "头疼", "头痛", "肚子疼", "肚子痛",
        "帮我整理", "整理一下这些症状", "需要提供哪些信息",
    )
    _COMMON_SYMPTOM_NOUNS = (
        "心悸", "心慌", "失眠", "皮疹", "咽痛", "喉咙痛", "嗓子痛", "发热", "发烧",
        "咳嗽", "腹痛", "乏力", "恶心", "呕吐", "腹泻", "拉肚子", "气短", "水肿",
        "关节痛", "耳鸣", "尿频", "瘙痒", "鼻塞", "流涕",
    )
    _COMPLAINT_CONTEXT_RE = re.compile(
        r"(我妈|我母亲|妈妈|我爸|我父亲|爸爸|我孩子|小孩|宝宝|儿子|女儿|我爱人|老人|我|"
        r"最近|这几天|昨天|前天|今天|持续|一直|\d+\s*(?:天|小时|周|个月)|[一二三四五六七八九十]+天)"
    )
    _NON_SYMPTOM_KNOWLEDGE_RE = re.compile(
        r"(什么是|是什么|有哪些|为什么|如何预防|怎么预防|指南|标准|目标值|推荐|量表|定义)"
    )
    _RISK_TRIAGE_TERMS = (
        "严重吗", "要紧吗", "头晕", "胸闷", "危险吗", "会不会有危险", "需要去医院吗", "要不要去医院",
        "需要看医生吗", "要不要看医生", "需要挂急诊吗", "是否需要检查", "需要检查吗",
        "越来越严重", "越来越重", "持续加重", "反复发作并加重", "剧烈疼痛", "高烧一直不退",
        "无法正常进食", "明显脱水", "快速恶化",
    )
    _NON_MEDICAL_TERMS = ("写一首诗", "天气", "股票", "编程", "python", "电影", "旅游", "数学题")
    _MEDICAL_KNOWLEDGE_TERMS = (
        "什么是", "为什么", "有哪些常见表现", "有哪些原因", "有哪些常见原因", "如何预防", "健康知识", "高血压", "糖尿病", "感冒", "鼻塞",
    )
    _MEDICAL_ENTITY_TERMS = (
        "脑卒中", "血压", "血脂", "ldl-c", "血糖", "糖尿病", "冠心病", "房颤",
        "慢性肾病", "慢性肾脏病", "肺炎", "流感", "肝炎", "肝损伤", "肝硬化",
        "乙型肝炎", "乙肝", "hbv", "dili", "rucam", "哮喘", "慢阻肺", "骨质疏松",
        "高尿酸", "痛风", "新生儿", "儿童健康", "婴幼儿", "喂养",
        # Stage 10: condition synonyms so entity+question-word logic reaches
        # medical_qa instead of falling through to "unclear intent".
        "心衰", "心力衰竭", "冠脉", "acs", "ccs", "心绞痛", "心肌梗死",
        "甲状腺", "甲亢", "甲状腺功能亢进", "幽门螺杆菌", "丙肝", "hcv",
        "胰岛素", "抗抑郁", "抑郁", "癫痫", "生酮", "结核", "肺结", "抗结核",
        "高血压", "肌少症", "小气道", "蛋白质", "白大衣", "高脂血症", "血脂异常",
        "支原体", "支气管", "脑梗", "心梗", "慢病", "肥胖", "痛风",
    )
    _GENERAL_MEDICAL_QUESTION_TERMS = (
        "有哪些", "包括什么", "代表什么", "如何", "有什么作用", "是否", "能否", "何时",
        "是什么", "包括哪些", "包含哪些", "检查什么", "主要检查", "会使用", "哪些人",
        "怎么评估", "怎么识别", "怎么诊断", "如何选择", "怎样选择", "主要有哪些",
    )

    def route(self, user_message: str) -> RouteResult:
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")
        if not user_message.strip():
            raise ValueError("user_message must be a non-empty string")
        text = user_message.strip().lower()
        if any(term in text for term in self._ICD_TERMS) or re.search(r"\b[a-z]\d{2}(?:\.\d{1,4})?\b", text):
            return RouteResult(RouteType.ICD10_LOOKUP, 0.96, "检测到ICD-10或疾病编码查询")
        document_evidence_query = (
            re.search(r"《[^》]{2,160}》", text) is not None
            and any(term in text for term in self._DOCUMENT_EVIDENCE_TERMS)
        )
        if document_evidence_query:
            return RouteResult(RouteType.MEDICAL_QA, 0.94, "检测到指定医疗文档的证据查询")
        if any(term in text for term in self._MEDICATION_TERMS):
            return RouteResult(RouteType.MEDICATION_INFO, 0.92, "检测到药品名称或用药相关表达")
        if any(term in text for term in self._GUIDELINE_TERMS):
            return RouteResult(RouteType.CLINICAL_GUIDELINE, 0.91, "检测到临床指南或共识资料查询")
        if any(term in text for term in self._LIFESTYLE_TERMS):
            return RouteResult(RouteType.LIFESTYLE_ADVICE, 0.89, "检测到一般生活方式知识需求")
        if any(term in text for term in self._RISK_TRIAGE_TERMS):
            return RouteResult(RouteType.RISK_TRIAGE, 0.90, "检测到就医或风险评估相关表达")
        if any(term in text for term in self._SYMPTOM_TERMS):
            return RouteResult(RouteType.SYMPTOM_COLLECTION, 0.86, "检测到普通症状描述或整理需求")
        if (
            any(term in text for term in self._COMMON_SYMPTOM_NOUNS)
            and self._COMPLAINT_CONTEXT_RE.search(text)
            and not self._NON_SYMPTOM_KNOWLEDGE_RE.search(text)
        ):
            return RouteResult(RouteType.SYMPTOM_COLLECTION, 0.84, "检测到个人或家属症状主诉")
        if any(term in text for term in self._NON_MEDICAL_TERMS):
            return RouteResult(RouteType.NON_MEDICAL, 0.95, "检测到明显非医疗请求")
        explicit_medical_knowledge = any(term in text for term in self._MEDICAL_KNOWLEDGE_TERMS)
        entity_question = (
            any(term in text for term in self._MEDICAL_ENTITY_TERMS)
            and any(term in text for term in self._GENERAL_MEDICAL_QUESTION_TERMS)
        )
        if explicit_medical_knowledge or entity_question:
            return RouteResult(RouteType.MEDICAL_QA, 0.84, "检测到一般医疗知识询问")
        return RouteResult.fallback("未能确定合适的医疗路由")
