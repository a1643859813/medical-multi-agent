import { afterEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { analyze, pipeline, routeName } from "./analysis";
import { Answer } from "./Answer";
import { failureOf, isChat, payload, postChat, postChatStream, probe } from "./api";
import { simulate, scenarios } from "./mock";
import { createSession, restore } from "./store";

const signal = () => new AbortController().signal;
const input = { message: "  测试  ", user_id: " uid ", session_id: " sid " };
afterEach(() => { vi.unstubAllGlobals(); });

describe("minimal API", () => {
  it("serializes only the three trimmed strings and preserves all six response fields", async () => {
    const out = simulate(scenarios[5][1]);
    const fetchMock = vi.fn().mockResolvedValue(Response.json(out));
    vi.stubGlobal("fetch", fetchMock);
    const extended = { ...input, ui: true, route: "extra" };
    expect(await postChat(extended, signal())).toEqual(out);
    const [path, init] = fetchMock.mock.calls[0];
    expect(path).toBe("/v1/chat");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ message: "测试", user_id: "uid", session_id: "sid" });
    expect(isChat({ ...out, follow_up_questions: [5] })).toBe(false);
  });
  it("enforces Python-style Unicode lengths and non-empty values", () => {
    expect(() => payload({ ...input, message: "𠮷".repeat(8000) })).not.toThrow();
    expect(() => payload({ ...input, message: "x".repeat(8001) })).toThrow();
    expect(() => payload({ ...input, user_id: " " })).toThrow();
    expect(() => payload({ ...input, session_id: "a".repeat(129) })).toThrow();
  });
  it.each([
    [422, "VALIDATION_ERROR", "格式"],
    [503, "SERVICE_BUSY", "繁忙"],
    [503, "SERVICE_NOT_READY", "就绪"],
    [504, "REQUEST_TIMEOUT", "超时"],
    [500, "OTHER", "服务异常"],
  ] as const)("renders %s %s and request ID", async (status, code, hint) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({
      request_id: "err-1", error: { code, message: "服务异常" },
    }, { status })));
    const error = await postChat(input, signal()).then(() => null, failureOf);
    expect(error).toEqual({ code, message: expect.stringContaining(hint), request_id: "err-1" });
  });
  it("rejects malformed successful responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ answer: "incomplete" })));
    await expect(postChat(input, signal())).rejects.toMatchObject({ code: "INVALID_RESPONSE" });
  });
  it("parses SSE stage, delta, and done events from /v1/chat/stream", async () => {
    const out = simulate("什么是高血压？");
    const sseBody = [
      `event: stage\ndata: ${JSON.stringify({ stage: "safety", label: "前置安全闸检查中" })}\n\n`,
      `event: delta\ndata: ${JSON.stringify({ text: "高血压是指" })}\n\n`,
      `event: delta\ndata: ${JSON.stringify({ text: "动脉血压偏高。" })}\n\n`,
      `event: done\ndata: ${JSON.stringify(out)}\n\n`,
    ].join("");
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(sseBody));
        controller.close();
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(stream, {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    })));
    const stages: string[] = [];
    const deltas: string[] = [];
    const result = await postChatStream(input, signal(), {
      onStage: (_s, label) => stages.push(label),
      onDelta: chunk => deltas.push(chunk),
    });
    expect(stages).toEqual(["前置安全闸检查中"]);
    expect(deltas.join("")).toBe("高血压是指动脉血压偏高。");
    expect(result).toEqual(out);
  });
  it.each([[true, false], [true, true], [false, null]] as const)(
    "distinguishes readiness %s from RAG %s", async (ready, rag) => {
      vi.stubGlobal("fetch", vi.fn(async (path: string) => {
        if (path === "/health") return Response.json({ status: "ok" });
        if (path !== "/ready") throw new Error("Unexpected probe URL");
        return ready ? Response.json({ ready, rag_initialized: rag }) : new Response("", { status: 503 });
      }));
      expect(await probe(signal())).toEqual({ online: true, ready, rag });
    });
});

describe("six offline scenarios", () => {
  it.each([
    [0, "risk_triage", "emergency"], [1, "risk_triage", "emergency"],
    [2, "symptom_collection", "low"], [3, "medical_qa", "low"],
    [4, "medication_info", "medium"], [5, "risk_triage", "medium"],
  ] as const)("scenario %i", (i, route, risk) => {
    const r = simulate(scenarios[i][1]);
    expect(isChat(r)).toBe(true);
    expect(r).toMatchObject({ route, risk_level: risk });
    const stages = pipeline("mock", r);
    expect(stages).toHaveLength(6);
    if (risk === "emergency") {
      expect(stages.slice(1)).toEqual(Array(5).fill("跳过"));
      expect(renderToStaticMarkup(<Answer response={r}/>)).toContain("紧急就医警示");
    }
    if (i === 5) {
      expect(analyze(r.answer)).toMatchObject({ codes: ["I10"], count: 2 });
      expect(stages[3]).toBe("多域并行");
      expect(renderToStaticMarkup(<Answer response={r}/>)).toContain("世界卫生组织");
    }
    for (const q of r.follow_up_questions) expect(simulate(q).route).not.toBe("fallback");
  });
  it("does not infer execution steps from live answers", () => {
    expect(pipeline("live", simulate(scenarios[5][1])).filter(step => step === "未公开")).toHaveLength(5);
    expect(routeName("unrecognized")).toBe("其他路由");
  });
  it("handles negated emergency mentions without breaking progressive-word interception", () => {
    expect(simulate("我没有胸口剧痛，只是喉咙痒").risk_level).not.toBe("emergency");
    expect(simulate("未曾有过呼吸困难，最近有点失眠").risk_level).not.toBe("emergency");
    expect(simulate("我不但胸口剧痛还出冷汗").risk_level).toBe("emergency");
    expect(simulate("本来没有胸痛，但现在突然喘不上气").risk_level).toBe("emergency");
  });
});

describe("safe presentation and session recovery", () => {
  it("renders adjacent superscript markers and blocks executable markup / tracking images", () => {
    const response = { ...simulate(""), answer:
      "**资料**[1][2]\n\n- A\n- B\n\n<script>alert(1)</script>\n\n[x](javascript:alert(1)) ![t](https://example.org)\n参考资料：\n[1] 来源甲\n[2] 来源乙" };
    const html = renderToStaticMarkup(<Answer response={response}/>);
    expect(html.match(/<sup>/g)).toHaveLength(2);
    expect(html).toContain("<strong>资料</strong>");
    expect(html).toContain("<li>A</li>");
    expect(html).not.toMatch(/<script|javascript:|<img/);
    expect(analyze(response.answer).count).toBe(2);
  });
  it("deduplicates codes and ignores reference-list codes", () => {
    expect(analyze("I10、I10、E11.9\n**参考资料：**\n[1] J00")).toMatchObject({ codes: ["I10", "E11.9"], count: 1 });
  });
  it("does not replay interrupted requests after a reload", () => {
    const s = createSession("anonymous");
    s.turns.push({ id: "t", message: "测试", at: Date.now(), mode: "mock" });
    const raw = JSON.stringify({ mode: "mock", sessions: [s], active: s.id });
    expect(restore(raw)?.sessions[0].turns[0].error?.code).toBe("INTERRUPTED");
    expect(restore("{}")).toBeNull();
  });
});
