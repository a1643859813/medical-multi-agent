// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Patient } from "./Patient";
import { checklistFor, foodQuestion, formatVisitCard, keyFor, loadLibrary, prepQuestion, recordQuestion } from "./data";
import { simulate } from "../mock";

let root: Root;
const host = document.createElement("div");
const fetchMock = vi.fn();

function render(mode: "live" | "mock" = "mock") {
  act(() => root.render(<Patient key={mode} mode={mode} switchMode={() => {}}/>));
}
function find<T extends HTMLElement = HTMLButtonElement>(selector: string) {
  const el = host.querySelector<T>(selector);
  if (!el) throw new Error("Missing: " + selector);
  return el;
}
function tap(label: string) {
  const button = [...host.querySelectorAll("button")].find(el =>
    (el.getAttribute("aria-label") ?? el.textContent)?.trim() === label);
  if (!button) throw new Error("Button not found: " + label);
  act(() => { button.click(); });
}
function input(el: HTMLTextAreaElement | HTMLInputElement, value: string) {
  act(() => {
    Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), "value")!.set!.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  HTMLDialogElement.prototype.showModal = function() { this.open = true; };
  HTMLDialogElement.prototype.close = function() { this.open = false; };
  localStorage.clear();
  document.body.append(host);
  root = createRoot(host);
});

afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  fetchMock.mockReset();
});

describe("focused patient experience", () => {
  it("starts without an inspector or a visible checklist; saves a family card only on demand", () => {
    render();
    expect(host.textContent).toContain(prepQuestion);
    expect(host.textContent).not.toMatch(/安全流水线|实时后端|单轮观测|快捷测试|请求 ID/);
    expect(host.querySelector("dialog")).toBeNull();
    expect(loadLibrary("mock").data.visits).toEqual([]);
    tap("整理成就诊卡");
    expect(find<HTMLInputElement>("dialog input").value).toBe("妈妈");
    act(() => find<HTMLInputElement>('input[type="checkbox"]').click());
    input(find<HTMLTextAreaElement>("dialog textarea"), "带上记录本");
    tap("保存就诊卡");
    const state = loadLibrary("mock").data;
    expect(state.visits[0]).toMatchObject({ checked: ["血压记录"], who: "妈妈", note: "带上记录本" });
    expect(fetchMock).not.toHaveBeenCalled();
    act(() => root.unmount());
    root = createRoot(host);
    render();
    tap("查看就诊卡");
    expect(find<HTMLTextAreaElement>("dialog textarea").value).toBe("带上记录本");
    expect(find<HTMLInputElement>('input[type="checkbox"]').checked).toBe(true);
    tap("删除卡片");
    tap("确认删除");
    expect(loadLibrary("mock").data.visits).toEqual([]);
    expect(host.textContent).toContain(prepQuestion);
  });

  it("finds a conversation by keyboard and deletes its bookmarks and cards with it", () => {
    render();
    tap("收藏回答");
    tap("收藏对话");
    tap("整理成就诊卡");
    tap("保存就诊卡");
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true })); });
    const search = find<HTMLInputElement>('input[type="search"]');
    input(search, "控盐");
    act(() => { search.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true })); });
    expect(find(".ask").textContent).toBe(foodQuestion);
    tap("删除对话：妈妈的复诊准备");
    tap("确认删除");
    const state = loadLibrary("mock").data;
    expect(state.saved).toEqual([]);
    expect(state.visits).toEqual([]);
    expect(state.sessions).toHaveLength(2);
  });

  it("supports a one-tap follow-up, mobile sidebar and unsent drafts", async () => {
    vi.useFakeTimers();
    render();
    tap(recordQuestion);
    await act(async () => { await vi.advanceTimersByTimeAsync(350); });
    expect(host.textContent).toContain("每次单独记一行");
    input(find<HTMLTextAreaElement>(".write-box textarea"), "未发送的问题");
    tap("打开侧栏");
    act(() => find("dialog .new").click());
    expect(find<HTMLTextAreaElement>(".write-box textarea").value).toBe("");
    tap("妈妈的复诊准备");
    expect(find<HTMLTextAreaElement>(".write-box textarea").value).toBe("未发送的问题");
    expect(fetchMock).not.toHaveBeenCalled();
  });
  it("keeps local cards separate from live chats; sends only the contracted payload and preserves emergency alerts", async () => {
    render();
    tap("整理成就诊卡");
    tap("保存就诊卡");
    render("live");
    const state = loadLibrary("live").data;
    expect(state.sessions[0].turns).toHaveLength(0);
    expect(state.visits).toHaveLength(0);
    const message = "胸口剧痛，喘不上气";
    input(find<HTMLTextAreaElement>(".write-box textarea"), message);
    fetchMock.mockResolvedValue(Response.json(simulate(message)));
    await act(async () => { find('[aria-label="发送问题"]').click(); });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/v1/chat");
    expect(JSON.parse(init.body)).toEqual({ message, user_id: state.sessions[0].user, session_id: state.active });
    expect(find('[role="alert"]').textContent).toContain("紧急就医警示");
    expect(host.querySelector(".open-visit")).toBeNull();
    expect(loadLibrary("mock").data.visits).toHaveLength(1);
  });

  it("preserves corrupt storage instead of silently overwriting it", () => {
    localStorage.setItem(keyFor("mock"), "not json");
    render();
    expect(find('[role="alert"]').textContent).toContain("存储不可用");
    expect(localStorage.getItem(keyFor("mock"))).toBe("not json");
  });

  it("tailors visit checklists for non-prep turns and copies formatted card text", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    render();
    tap("日常饮食怎么控盐");
    tap("整理成就诊卡");
    expect(host.textContent).toContain("近期生活记录");
    expect(find("progress").getAttribute("aria-valuemax")).toBe("3");
    act(() => find<HTMLInputElement>('input[type="checkbox"]').click());
    expect(find("progress").getAttribute("aria-valuenow")).toBe("1");
    await act(async () => { tap("复制清单"); });
    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = writeText.mock.calls[0][0] as string;
    expect(copied).toContain("【就诊准备卡】");
    expect(copied).toContain("[x] 近期生活记录");
    expect(copied).toContain("不能替代医生诊断");
    const medTurn = { id: "m1", at: 1, mode: "live" as const, message: "能停药吗", response: simulate("降压药可以自己停用吗？") };
    expect(checklistFor(medTurn)[0][0]).toBe("当前用药清单");
    expect(formatVisitCard({ who: "妈妈", question: "q", items: [["A", "B"]], checked: ["A"], note: "n" })).toContain("备注：n");
  });

  it("probes live backend health inside settings and reveals /workbench on explicit search", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      if (url === "/health") return Response.json({ status: "ok" });
      if (url === "/ready") return Response.json({ ready: true, rag_initialized: true });
      return new Response("", { status: 404 });
    });
    render("live");
    await act(async () => { tap("个人设置"); });
    expect(find('[role="status"]').textContent).toContain("服务在线 · 已就绪");
    expect(host.textContent).toContain("RAG 已就绪");
    expect(find<HTMLAnchorElement>('a[href="/workbench"]').textContent).toContain("/workbench");
    tap("关闭");
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true })); });
    expect(host.textContent).not.toContain("/workbench");
    input(find<HTMLInputElement>('input[type="search"]'), "工作台");
    expect(host.textContent).toContain("打开工程工作台 (/workbench)");
  });

  it("renders multimodal conflict banner and auto-prefills VisitCard from visual extraction", async () => {
    vi.useFakeTimers();
    render("mock");
    tap("上传化验单或药盒图片");
    const bpBtn = [...host.querySelectorAll('[role="menuitem"]')].find(el =>
      el.textContent?.includes("血压计图文矛盾")) as HTMLButtonElement | undefined;
    expect(bpBtn).toBeDefined();
    act(() => { bpBtn!.click(); });
    expect(host.querySelector(".attach-preview")).not.toBeNull();
    await act(async () => {
      find('[aria-label="发送问题"]').click();
      await vi.advanceTimersByTimeAsync(400);
    });
    expect(host.textContent).toContain("图文不一致提醒");
    expect(host.textContent).toContain("164/102 mmHg");
    const openVisitButtons = [...host.querySelectorAll("button")].filter(el =>
      el.textContent?.includes("整理成就诊卡"));
    act(() => { openVisitButtons.at(-1)!.click(); });
    expect(host.textContent).toContain("已根据图片解析结果自动预填清单与备注");
    expect(find<HTMLTextAreaElement>("dialog textarea").value).toContain("164/102 mmHg");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
