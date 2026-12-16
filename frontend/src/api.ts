export type Mode = "live" | "mock";

export interface ChatRequest {
  message: string;
  user_id: string;
  session_id: string;
}

export interface ChatResponse {
  request_id: string;
  answer: string;
  route: string;
  risk_level: string;
  disclaimer: string;
  follow_up_questions: string[];
}

export interface Failure {
  code: string;
  message: string;
  request_id: string;
}

export type Status = { online: boolean; ready: boolean; rag: boolean | null };

export const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

export function isChat(value: unknown): value is ChatResponse {
  return isObject(value) && ["request_id", "answer", "route", "risk_level", "disclaimer"]
    .every(key => typeof value[key] === "string") &&
    Array.isArray(value.follow_up_questions) &&
    value.follow_up_questions.every(q => typeof q === "string");
}

export const lengthOf = (v: string) => Array.from(v).length;

export function payload({ message, user_id, session_id }: ChatRequest): ChatRequest {
  const body = { message: message.trim(), user_id: user_id.trim(), session_id: session_id.trim() };
  if (!body.message || !body.user_id || !body.session_id || lengthOf(body.message) > 8000 ||
    lengthOf(body.user_id) > 128 || lengthOf(body.session_id) > 128) {
    throw new ChatError("VALIDATION_ERROR", "消息需为 1–8000 个字符，用户与会话 ID 需为 1–128 个字符。");
  }
  return body;
}

export class ChatError extends Error implements Failure {
  constructor(readonly code: string, message: string, readonly request_id = "") {
    super(message);
  }
}

function apiError(status: number, data: unknown, headerID: string | null) {
  const err = isObject(data) && isObject(data.error) ? data.error : {};
  const id = isObject(data) && typeof data.request_id === "string" ? data.request_id : headerID || "";
  const code = typeof err.code === "string" ? err.code : "HTTP_" + status;
  const message = typeof err.message === "string" ? err.message : "";
  if (status === 422) return new ChatError(code, "请求格式有误，请检查消息和用户 ID 的长度及内容。", id);
  if (status === 503) return new ChatError(code, code === "SERVICE_BUSY"
    ? "服务繁忙，请稍后重试。" : code === "SERVICE_NOT_READY"
    ? "服务尚未就绪，请稍后重试或检查后端状态。" : "服务暂不可用，请稍后重试。", id);
  if (status === 504) return new ChatError(code, "请求处理超时，请缩短问题或稍后重试。", id);
  return new ChatError(code, message || "请求失败，请检查本地服务与代理配置。", id);
}

export async function postChat(input: ChatRequest, signal: AbortSignal): Promise<ChatResponse> {
  const resp = await fetch("/v1/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload(input)),
    signal: AbortSignal.any([signal, AbortSignal.timeout(120_000)]),
  });
  const id = resp.headers.get("X-Request-ID");
  const data: unknown = await resp.json().catch(() => null);
  if (!resp.ok) throw apiError(resp.status, data, id);
  if (!isChat(data)) throw new ChatError("INVALID_RESPONSE", "响应格式不符合医疗问答接口契约。", id || "");
  return data;
}

export function failureOf(reason: unknown): Failure {
  if (reason instanceof ChatError)
    return { code: reason.code, message: reason.message, request_id: reason.request_id };
  if (reason instanceof Error && reason.name === "TimeoutError")
    return { code: "CLIENT_TIMEOUT", message: "等待响应超时，请确认服务状态。", request_id: "" };
  return { code: "NETWORK_ERROR", message: "无法连接后端，请检查 8080 端口或切换至离线演示。", request_id: "" };
}

export async function probe(signal: AbortSignal): Promise<Status> {
  async function get(path: string) {
    try {
      const r = await fetch(path, { signal: AbortSignal.any([signal, AbortSignal.timeout(5000)]), cache: "no-store" });
      const body: unknown = r.ok ? await r.json() : null;
      return isObject(body) ? body : null;
    } catch { return null; }
  }
  const [health, readiness] = await Promise.all([get("/health"), get("/ready")]);
  return {
    online: health?.status === "ok",
    ready: readiness?.ready === true,
    rag: typeof readiness?.rag_initialized === "boolean" ? readiness.rag_initialized : null,
  };
}
