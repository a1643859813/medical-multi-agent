import type { ChatResponse, Mode } from "./api";

const routes = new Map(Object.entries({
  medical_qa: "医疗问答",
  risk_triage: "风险分诊",
  medication_info: "用药咨询",
  symptom_collection: "症状采集",
  clinical_guideline: "临床指南",
  lifestyle_advice: "生活方式",
  icd10_lookup: "疾病编码查询",
  non_medical: "非医疗问题",
  fallback: "兜底回复",
}));

export const routeName = (code: string) => routes.get(code) ?? "其他路由";
export const risks = new Map(Object.entries({
  emergency: "急诊", high: "高风险", medium: "中风险", low: "低风险", unknown: "风险未知",
}));

export function analyze(answer: string) {
  const parts = answer.replaceAll("\r\n", "\n").split(
    /(?:^|\n)[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?参考资料(?:\*\*)?[ \t]*[：:]?(?:\*\*)?[ \t]*(?:\n|(?=\[)|$)/,
  );
  const body = parts[0].trim();
  const sources = parts.slice(1).join("\n").trim();
  const codes = [...new Set(body.match(/\b[A-Z]\d{2}(?:\.[0-9A-Z]{1,4})?\b/g) ?? [])];
  const markers = (text: string) => Array.from(text.matchAll(/\[(\d{1,4})\](?!\()/g), m => m[1]);
  const citations = new Set([...markers(body), ...markers(sources)]);
  return { body, sources, codes, count: citations.size };
}

export const layers = ["前置安全闸", "会话", "混合路由", "复杂度门 / 并行编排", "技能", "出口护栏"];

export function pipeline(mode: Mode, response: ChatResponse) {
  if (mode === "live") {
    return layers.map((_, i) => i === 2 ? "路由已返回" : "未公开");
  }
  if (response.risk_level === "emergency")
    return ["急诊拦截", "跳过", "跳过", "跳过", "跳过", "跳过"];
  const multi = response.answer.includes("**ICD-10 编码**");
  return ["通过", "已加载", "已分派", multi ? "多域并行" : "单域直达",
    multi ? "3 个技能" : response.route === "fallback" ? "兜底" : "已完成", "通过"];
}
