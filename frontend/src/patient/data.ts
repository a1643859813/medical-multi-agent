import { analyze } from "../analysis";
import { isObject, type ChatResponse, type ImageAttachment, type Mode, type MultimodalChatResponse } from "../api";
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

export type MultimodalDemo = {
  id: string;
  label: string;
  tag: string;
  fileName: string;
  defaultMessage: string;
  svg: string;
};

const demoSvg = (title: string, line1: string, line2: string, accent: string) =>
  "data:image/svg+xml;charset=utf-8," + encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="190" viewBox="0 0 320 190">` +
    `<rect width="320" height="190" rx="14" fill="#f7faf8" stroke="${accent}" stroke-width="2"/>` +
    `<rect width="320" height="40" rx="14" fill="${accent}"/>` +
    `<text x="16" y="26" fill="#fff" font-size="14" font-family="sans-serif" font-weight="bold">${title}</text>` +
    `<text x="18" y="92" fill="#182220" font-size="24" font-family="monospace" font-weight="bold">${line1}</text>` +
    `<text x="18" y="132" fill="#4f5d57" font-size="14" font-family="sans-serif">${line2}</text>` +
    `<text x="18" y="168" fill="#7a8882" font-size="11" font-family="sans-serif">离线演示合成图 · 非真实患者资料</text></svg>`
  );

export const multimodalDemos: MultimodalDemo[] = [
  {
    id: "bp_conflict",
    label: "血压计图文矛盾",
    tag: "口述正常 · 图示 164/102",
    fileName: "演示_电子血压计_164_102.png",
    defaultMessage: "刚在家测了一下血压，感觉挺正常的，帮我看看要不要紧？",
    svg: demoSvg("电子血压计屏幕", "SYS 164 / DIA 102", "单位: mmHg · 脉搏 84 次/分", "#005e52"),
  },
  {
    id: "med_allergy",
    label: "药盒过敏禁忌冲突",
    tag: "青霉素过敏 · 实拍阿莫西林",
    fileName: "演示_阿莫西林胶囊药盒.png",
    defaultMessage: "我对青霉素过敏，家里翻出这盒消炎药，喉咙痛能吃吗？",
    svg: demoSvg("药品包装盒", "阿莫西林胶囊 0.5g", "通用名: 阿莫西林 · 青霉素过敏者禁用", "#9a5b13"),
  },
  {
    id: "lab_critical",
    label: "化验单血钾危急值",
    tag: "血钾 6.4 mmol/L · 急诊拦截",
    fileName: "演示_电解质化验单_血钾6.4.png",
    defaultMessage: "体检电解质报告出来了，我平时没啥不舒服，帮我整理一下。",
    svg: demoSvg("急诊/检验报告单", "血钾 K+  6.4 mmol/L ↑↑", "参考范围: 3.5 - 5.3 mmol/L (危急值)", "#b42935"),
  },
];

// 1x1 transparent PNG payload for strict schema compatibility in offline demos.
const DEMO_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

export function demoAttachment(demo: MultimodalDemo): ImageAttachment {
  return {
    mime: "image/png",
    base64: DEMO_PNG_BASE64,
    name: demo.fileName,
    previewUrl: demo.svg,
    demoId: demo.id,
  };
}

export function exampleMultimodalReply(
  question: string,
  attachment: ImageAttachment,
): MultimodalChatResponse {
  const id = crypto.randomUUID().replaceAll("-", "");
  const disclaimer = "图像识别与本回答仅供健康整理参考，不能替代医生阅片、诊断和治疗建议。请以原始化验单、药盒说明及医生意见为准。";
  const key = attachment.demoId || "";
  const combined = `${attachment.name} ${question}`;
  if (key === "lab_critical" || /血钾|危急/.test(combined)) {
    return {
      request_id: id,
      route: "risk_triage",
      risk_level: "emergency",
      disclaimer,
      follow_up_questions: [],
      answer: "**图片检测到疑似临床危急值，请立即前往急诊就医或拨打 120！**\n\n系统从您上传的图片中识别到以下高危异常：\n- **化验单提示血钾危急值（血钾 6.4 mmol/L，危及心律安全）**\n\n**图文不一致警示**：您文字中认为目前没有不适，但图片显示血钾已达到临床危急值，请务必以原始检验报告为准，立即前往医院急诊复查处理。",
      visual_extraction: {
        image_type: "lab_report",
        quality: "clear",
        confidence: 0.96,
        summary: "电解质化验单显示血钾 6.4 mmol/L（显著高于参考范围 3.5–5.3 mmol/L）",
        conflicts: [
          {
            code: "CRITICAL_VALUE_ALERT",
            severity: "emergency",
            title: "图片检出临床危急值",
            detail: "血钾 6.4 mmol/L 属于高钾血症危急值，存在心律失常风险，请立即急诊就医或拨打 120。",
          },
          {
            code: "TEXT_IMAGE_NORMAL_CONFLICT",
            severity: "warning",
            title: "图文不一致提醒：图片指标并非正常",
            detail: "您在文字中提到没有明显不适，但化验单显示血钾异常升高，切勿凭感觉延误就医。",
          },
        ],
        visit_card_prefill: {
          summary: "血钾 6.4 mmol/L（危急值）",
          checklist: [
            ["立即核对原件化验单", "携带检验原件立即前往急诊，切勿等待常规门诊。"],
            ["整理正在服用的药物", "告知医生是否正在服用保钾利尿剂、沙坦/普利类或补钾药物。"],
            ["说明既往肾病史", "主动告知既往慢性肾病史及近期饮食情况。"],
          ],
          note: "化验指标：血钾 6.4 mmol/L（危急值）\n需核对提醒：图片检出临床危急值；图文不一致提醒",
        },
      },
    };
  }
  if (key === "med_allergy" || /阿莫西林|药盒|青霉素/.test(combined)) {
    return {
      request_id: id,
      route: "medication_info",
      risk_level: "high",
      disclaimer,
      follow_up_questions: ["青霉素过敏有哪些需要医生评估的替代思路？", "就医时怎么完整描述药物过敏史？"],
      answer: "**请切勿自行服用这盒阿莫西林胶囊！**\n\n图片识别该药盒为 **阿莫西林胶囊（0.5g）**，属于青霉素类 β-内酰胺抗生素。您提到自己存在 **青霉素过敏**，服用阿莫西林存在严重过敏反应风险。\n\n- 请立即停用并将药盒收起，不要尝试减量服用；\n- 如喉咙痛或发热持续，请前往门诊或咨询药师，由医生结合过敏史开具不含青霉素类的安全替代方案。",
      visual_extraction: {
        image_type: "medication_box",
        quality: "clear",
        confidence: 0.95,
        summary: "药盒识别为阿莫西林胶囊 0.5g（青霉素类，青霉素过敏者禁用）",
        conflicts: [
          {
            code: "ALLERGY_CONTRAINDICATION",
            severity: "warning",
            title: "过敏禁忌冲突警告",
            detail: "您提到存在「青霉素类药物过敏」，但拍摄药盒为「阿莫西林胶囊」，属于同类别禁用药物。请切勿自行服用，立即联系医生或药师核对替代方案。",
          },
        ],
        visit_card_prefill: {
          summary: "药盒识别：阿莫西林胶囊 0.5g（触发青霉素过敏冲突）",
          checklist: [
            ["核对药盒与处方", "带上原药盒和过敏记录，向医生或药师确认安全替代药物。"],
            ["确认过敏与禁忌", "主动告知青霉素过敏史及既往发生过的过敏表现（皮疹/呼吸困难等）。"],
            ["记录当前症状", "写明咽痛开始时间、有无发热以及近期测得体温。"],
          ],
          note: "拍摄药品：阿莫西林胶囊 0.5g\n需核对提醒：过敏禁忌冲突警告（青霉素过敏）",
        },
      },
    };
  }
  return {
    request_id: id,
    route: "risk_triage",
    risk_level: "medium",
    disclaimer,
    follow_up_questions: [recordQuestion, listQuestion],
    answer: "**图片中的血压读数并非正常，属于明显偏高水平（164/102 mmHg）。**\n\n1. **先安静复测**：静坐休息 5–10 分钟后，确保袖带与心脏齐平、双脚平放，重新测量 1–2 次记录数值。\n2. **警惕伴随症状**：如果同时出现剧烈头痛、胸痛、视物模糊、呼吸困难或肢体麻木，请立即前往急诊或拨打 **120**。\n3. **尽快安排门诊评估**：若复测仍持续高于 140/90 mmHg，请携带近期血压记录与当前用药清单到内科/心内科评估，切勿自行加减降压药。",
    visual_extraction: {
      image_type: "device_reading",
      quality: "clear",
      confidence: 0.94,
      summary: "电子血压计读数：收缩压 164 mmHg / 舒张压 102 mmHg，脉搏 84 次/分",
      conflicts: [
        {
          code: "TEXT_IMAGE_NORMAL_CONFLICT",
          severity: "warning",
          title: "图文不一致提醒：图片指标并非正常",
          detail: "您在文字中提到血压挺正常，但图片显示为 164/102 mmHg（已达 2 级高血压范围）。请以复测客观读数为准，建议记录并及时咨询医生。",
        },
      ],
      visit_card_prefill: {
        summary: "血压计读数 164/102 mmHg（图文不一致提醒）",
        checklist: [
          ["核对仪器原始读数", "安静休息 5 分钟后复测早晚血压，连续记录日期、时间和读数。"],
          ["补充伴随症状", "记录测量时有无头晕、头胀、胸闷或视物模糊等不适。"],
          ["复诊确认控制目标", "带上当前降压药盒与血压本，请医生评估是否需要调整方案。"],
        ],
        note: "仪器读数：血压 164/102 mmHg，心率 84 次/分\n需核对提醒：图文不一致提醒：图片指标并非正常",
      },
    },
  };
}

export function previewMultimodalReply(
  question: string,
  attachment: ImageAttachment,
  signal: AbortSignal,
) {
  return new Promise<MultimodalChatResponse>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => resolve(exampleMultimodalReply(question, attachment)), 360);
    signal.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
}

export function isPrep(turn: Turn) {
  return turn.mode === "mock" && turn.message === prepQuestion && turn.response?.answer === prepAnswer &&
    turn.response.risk_level === "unknown";
}

export type ChecklistItem = [label: string, description: string];

export function checklistFor(turn: Turn): ChecklistItem[] {
  const prefill = turn.visual?.visit_card_prefill?.checklist;
  if (prefill && prefill.length > 0) {
    return prefill as ChecklistItem[];
  }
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
