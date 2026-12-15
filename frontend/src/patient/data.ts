import { isObject, type ChatResponse, type Mode } from "../api";
import { simulate } from "../mock";
import { createSession, restore, type Session, type Turn } from "../store";

export const prepQuestion = "明天陪妈妈去复诊，要提前整理些什么？";
export const recordQuestion = "怎么记录血压？";
export const listQuestion = "帮我列个问题清单";
export const foodQuestion = "日常饮食怎么控盐？";
export const restQuestion = "复诊时怎么描述最近的睡眠？";
export const checklist = [
  ["血压记录", "按日期整理血压读数和测量时间。"],
  ["用药清单", "记下药名、剂量和服用时间。"],
  ["想问的问题", "把近期的不适和疑问写下来。"],
];
export const lead = "可以先整理这三样。";
export const prepAnswer = [lead, ...checklist.map(([title, body]) =>
  "**" + title + "**\n" + body)].join("\n\n");

const examples = new Map<string, [string, string, string[]]>([
  [prepQuestion, ["妈妈的复诊准备", prepAnswer, [recordQuestion, listQuestion]]],
  [recordQuestion, ["整理血压记录",
    "**每次单独记一行，复诊时更好查找。**\n\n日期和时间 ｜ 收缩压 / 舒张压（mmHg） ｜ 备注\n\n按血压计上的实际读数填写。备注可以写当时在做什么、有没有不舒服。没有记录的地方留空即可。",
    [listQuestion, foodQuestion]]],
  [listQuestion, ["复诊想问的问题",
    "**可以选几条带到诊室里问。**\n\n- 这些记录里，有哪些变化需要注意？\n- 在家怎么观察，哪些情况要及时就诊？\n- 下次复诊前，还需要准备哪些资料？",
    [recordQuestion, restQuestion]]],
  [restQuestion, ["睡眠习惯调整",
    "**先从最近一周的作息说起。**\n\n试着记下上床和起床时间、夜里醒来的次数，以及白天的精神状态。不确定的部分可以写“大约”，不用补猜具体时间。",
    [listQuestion]]],
]);

export function conversationTitle(question: string) {
  if (question === foodQuestion) return "日常饮食怎么控盐";
  return examples.get(question)?.[0] ?? Array.from(question.replace(/\s+/g, " ")).slice(0, 28).join("");
}

export function exampleReply(question: string): ChatResponse {
  const original = simulate(question);
  if (original.risk_level === "emergency") return original;
  const example = examples.get(question);
  if (example) return { ...original, answer: example[1], route: "medical_qa", risk_level: "unknown",
    disclaimer: "AI 回答仅供参考，不能替代医生诊断。", follow_up_questions: example[2] };
  if (original.route === "fallback") return { ...original,
    answer: "当前是本地预览，暂时无法回答这个问题。可以试试下面的问题，或在个人设置中连接问答服务。\n\n如有紧急情况，请立即联系当地急救服务。",
    follow_up_questions: [prepQuestion, recordQuestion] };
  return original;
}

export function previewReply(question: string, signal: AbortSignal) {
  return new Promise<ChatResponse>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => resolve(exampleReply(question)), 320);
    signal.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
}

export function isPrep(turn: Turn) {
  return turn.mode === "mock" && turn.message === prepQuestion && turn.response?.answer === prepAnswer &&
    turn.response.risk_level === "unknown";
}

export function emptyChat(user: string): Session {
  return { ...createSession(user), title: "新对话" };
}

export type Visit = { turnId: string; who: string; note: string; checked: string[] };
export type Library = {
  sessions: Session[];
  active: string;
  saved: string[];
  visits: Visit[];
};

// Isolate the dev viewport: a second tab must not overwrite the primary library.
const viewport = import.meta.env.DEV && typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).get("phone") === "content" ? ".phone" : "";
export const sourceKey = "zhimai.patient.source" + viewport;
export const keyFor = (mode: Mode) => "zhimai.patient.v1." + mode + viewport;

export function freshLibrary(mode: Mode): Library {
  const user = crypto.randomUUID();
  const sessions = mode === "live" ? [emptyChat(user)] :
    [prepQuestion, foodQuestion, restQuestion].map(message => ({
      ...emptyChat(user), title: conversationTitle(message),
      turns: [{ id: crypto.randomUUID(), at: Date.now(), message, mode, response: exampleReply(message) }],
    }));
  return { sessions, active: sessions[0].id, visits: [], saved: [] };
}

export function loadLibrary(mode: Mode) {
  try {
    const value = localStorage.getItem(keyFor(mode));
    if (!value) return { data: freshLibrary(mode), writable: true };
    const ws = restore(value);
    const raw: unknown = JSON.parse(value);
    if (!ws || ws.mode !== mode || !isObject(raw) || !Array.isArray(raw.saved) || !Array.isArray(raw.visits))
      throw Error("invalid storage");
    const turns = ws.sessions.flatMap(s => s.turns);
    if (turns.some(t => t.mode !== mode)) throw Error("wrong data source");
    const existing = new Set(turns.map(t => t.id));
    const visits: Visit[] = raw.visits.filter(v => isObject(v) && typeof v.turnId === "string" &&
      existing.has(v.turnId) && typeof v.who === "string" && typeof v.note === "string" &&
      Array.isArray(v.checked) && v.checked.every(x => typeof x === "string"));
    const saved: string[] = raw.saved.filter(id => existing.has(id) || ws.sessions.some(s => s.id === id));
    return { data: { sessions: ws.sessions, active: ws.active, saved, visits }, writable: true };
  } catch { return { data: freshLibrary(mode), writable: false }; }
}

export function removeChat(data: Library, id: string): Library {
  const old = data.sessions.find(s => s.id === id);
  if (!old) return data;
  const sessions = data.sessions.filter(s => s.id !== id);
  if (!sessions.length) sessions.push(emptyChat(old.user));
  const removed = new Set(old.turns.map(t => t.id));
  removed.add(id);
  return { sessions, active: id === data.active ? sessions[0].id : data.active,
    saved: data.saved.filter(key => !removed.has(key)),
    visits: data.visits.filter(v => !removed.has(v.turnId)) };
}
