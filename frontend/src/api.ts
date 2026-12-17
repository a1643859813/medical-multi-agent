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

export type AllowedImageMime = "image/png" | "image/jpeg" | "image/webp";

export interface ImageAttachment {
  mime: AllowedImageMime;
  base64: string;
  name: string;
  previewUrl?: string;
  demoId?: string;
}

export interface VisualConflict {
  code: string;
  severity: string;
  title: string;
  detail: string;
  field?: string;
}

export interface VisitCardPrefill {
  summary: string;
  checklist: [string, string][];
  note: string;
}

export interface VisualExtraction {
  image_type: string;
  quality: string;
  confidence: number;
  summary: string;
  conflicts: VisualConflict[];
  visit_card_prefill?: VisitCardPrefill;
}

export interface MultimodalChatRequest extends ChatRequest {
  image_base64: string;
  image_mime: AllowedImageMime;
}

export interface MultimodalChatResponse extends ChatResponse {
  visual_extraction: VisualExtraction;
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

export function isVisualExtraction(value: unknown): value is VisualExtraction {
  return isObject(value) && typeof value.image_type === "string" &&
    typeof value.quality === "string" && typeof value.summary === "string" &&
    Array.isArray(value.conflicts);
}

export function isMultimodalChat(value: unknown): value is MultimodalChatResponse {
  return isChat(value) && isObject(value) && isVisualExtraction(value.visual_extraction);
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
    ? "服务尚未就绪，请稍后重试或检查后端状态。" : code === "VLM_NOT_CONFIGURED"
    ? "多模态视觉模型尚未配置，请在后端设置 VLM_API_KEY 或切回本地示例体验。"
    : code === "VLM_UNAVAILABLE" ? (message || "多模态视觉服务暂时不可用，请稍后重试。")
    : "服务暂不可用，请稍后重试。", id);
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

export interface StreamHandlers {
  onStage?: (stage: string, label: string) => void;
  onDelta?: (text: string) => void;
}

export async function postChatStream(
  input: ChatRequest,
  signal: AbortSignal,
  handlers: StreamHandlers = {},
): Promise<ChatResponse> {
  const resp = await fetch("/v1/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload(input)),
    signal: AbortSignal.any([signal, AbortSignal.timeout(120_000)]),
  });
  const headerId = resp.headers.get("X-Request-ID");
  if (!resp.ok) {
    const errData: unknown = await resp.json().catch(() => null);
    throw apiError(resp.status, errData, headerId);
  }
  if (!resp.body) {
    return postChat(input, signal);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResponse: ChatResponse | null = null;

  function processBlock(block: string) {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    let parsed: unknown;
    try { parsed = JSON.parse(dataLines.join("\n")); }
    catch { return; }
    if (eventName === "stage" && isObject(parsed)) {
      handlers.onStage?.(String(parsed.stage ?? ""), String(parsed.label ?? ""));
    } else if (eventName === "delta" && isObject(parsed) && typeof parsed.text === "string") {
      handlers.onDelta?.(parsed.text);
    } else if (eventName === "done" && isChat(parsed)) {
      finalResponse = parsed;
    } else if (eventName === "error" && isObject(parsed)) {
      throw new ChatError(
        String(parsed.code ?? "STREAM_ERROR"),
        String(parsed.message ?? "流式响应中断，请稍后重试。"),
        String(parsed.request_id ?? headerId ?? ""),
      );
    }
  }

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (part.trim()) processBlock(part);
    }
  }
  if (buffer.trim()) processBlock(buffer);
  if (!finalResponse) {
    throw new ChatError("INVALID_RESPONSE", "流式响应未返回完整结果，请重试。", headerId || "");
  }
  return finalResponse;
}

export async function postMultimodalChat(
  input: MultimodalChatRequest,
  signal: AbortSignal,
): Promise<MultimodalChatResponse> {
  const base = payload(input);
  const image_base64 = input.image_base64.trim();
  if (!image_base64) {
    throw new ChatError("VALIDATION_ERROR", "图片内容不能为空。");
  }
  const resp = await fetch("/v1/chat/multimodal", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...base,
      image_base64,
      image_mime: input.image_mime,
    }),
    signal: AbortSignal.any([signal, AbortSignal.timeout(120_000)]),
  });
  const id = resp.headers.get("X-Request-ID");
  const data: unknown = await resp.json().catch(() => null);
  if (!resp.ok) throw apiError(resp.status, data, id);
  if (!isMultimodalChat(data)) {
    throw new ChatError("INVALID_RESPONSE", "多模态响应格式不符合接口契约。", id || "");
  }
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
