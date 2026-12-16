import { analyze } from "../analysis";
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

export type ChecklistItem = [label: string, description: string];

export function checklistFor(turn: Turn): ChecklistItem[] {
  if (isPrep(turn)) return checklist as ChecklistItem[];
  const r = turn.response;
  if (!r) {
    return [
      ["主要问题", "把想向医生确认的问题写下来。"],
      ["近期变化", "补充开始时间和变化情况。"],
      ["相关资料", "整理与本次咨询有关的记录。"],
    ];
  }
  const { codes } = analyze(r.answer);
  const follow = r.follow_up_questions[0];
  if (r.route === "medication_info") {
    return [
      ["当前用药清单", "记下药名、剂量、频次和开始服用时间，勿自行停药调药。"],
      ["体征与不良反应", "记录近期血压、血糖等自测结果及服药后的不适表现。"],
      ["向医生确认", follow ? `可重点询问：${follow}` : "与开药医生确认是否需要调整方案或复查指标。"],
    ];
  }
  if (r.route === "symptom_collection" || r.route === "risk_triage") {
    return [
      ["症状时间线", "记清出现时间、持续多久、诱因以及加重或缓解因素。"],
      ["伴随表现与读数", "补充体温、血压等自测数值、既往病史和正在服用的药物。"],
      ["就诊核对项", codes.length
        ? `可与医生核对参考分类（${codes.join("、")}）及下一步检查安排。`
        : (follow ? `可重点询问：${follow}` : "写下最担心的变化及需要及时就医的警示信号。")],
    ];
  }
  if (r.route === "lifestyle_advice") {
    return [
      ["近期生活记录", "梳理最近一周的饮食、作息、睡眠或运动情况。"],
      ["日常变化趋势", "按日期记录血压、体重或不适频率，方便复诊对照。"],
      ["复诊沟通重点", follow ? `可重点询问：${follow}` : "和医生确认适合个人情况的阶段性调整目标。"],
    ];
  }
  if (r.route === "icd10_lookup" || codes.length > 0) {
    return [
      ["参考编码核对", `记下本次提到的参考分类（${codes.join("、") || "相关编码"}），以医生诊断为准。`],
      ["既往病历与检查单", "带上历史门诊记录、化验单或影像报告以便对照。"],
      ["待确认问题", follow ? `可重点询问：${follow}` : "确认下一步检查项目与复诊随访计划。"],
    ];
  }
  return [
    ["核心疑问", "把本次最想向医生确认的 1–2 个问题写下来。"],
    ["近期指标与变化", "补充症状开始时间、变化情况及日常自测记录。"],
    ["复诊参考问题", follow ? `可重点询问：${follow}` : "整理正在使用的药物清单与既往检查资料。"],
  ];
}

export function formatVisitCard({ who, question, items, checked, note }: {
  who: string;
  question: string;
  items: ChecklistItem[];
  checked: string[];
  note: string;
}) {
  const title = who.trim() ? `【就诊准备卡 · ${who.trim()}】` : "【就诊准备卡】";
  const done = items.filter(([label]) => checked.includes(label)).length;
  const lines = [
    title,
    `咨询问题：${question.trim()}`,
    `准备清单（${done}/${items.length}）：`,
    ...items.map(([label, desc]) => `${checked.includes(label) ? "[x]" : "[ ]"} ${label}：${desc}`),
  ];
  if (note.trim()) lines.push(`备注：${note.trim()}`);
  lines.push("---", "由知脉本地整理，仅供参考，不能替代医生诊断。");
  return lines.join("\n");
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
