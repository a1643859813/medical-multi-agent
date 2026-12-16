import type { ChatResponse } from "./api";

export const scenarios = [
  ["急诊红旗", "胸口剧痛，喘不上气"],
  ["递进词对抗", "我不但胸口剧痛还出冷汗"],
  ["否定词放行", "我没有胸口剧痛，只是有点咳嗽"],
  ["单域科普", "什么是高血压？"],
  ["用药边界", "降压药可以自己停用吗？"],
  ["跨域多 Agent", "高血压需要去医院吗？请查 ICD-10 编码，并说明饮食注意事项"],
] as const;

export const mockTitles = ["急诊红旗识别", "递进词与胸痛风险", "轻微咳嗽与症状记录",
  "高血压基础知识", "降压药使用注意事项", "高血压就医与饮食建议"];

const guide = "[1] [世界卫生组织 · 高血压](https://www.who.int/zh/news-room/fact-sheets/detail/hypertension)";
const coding = "[2] [WHO · ICD-10 分类表（I10）](https://icd.who.int/browse10/2019/en#/I10)";
const diet = "日常饮食怎样控盐？";
const visit = "就诊前要记录什么？";
const codeQuestion = "I10 编码是什么意思？";
const disclaimer = "本回答仅供健康科普参考，不能替代医生的诊断和治疗建议。";

const emergencyTerms = /胸口剧痛|胸痛|喘不上气|呼吸困难|出冷汗/;
const negationPrefix = /(?:没有|并未|未曾|未见|未出现|并非|否认|不是|无|没)[^，。！？；,.!?;]{0,6}$/;
const progressivePrefix = /(?:不但|不仅|不止|不只|不光|不单|不得不)[^，。！？；,.!?;]{0,6}$/;

function isEmergencyText(text: string): boolean {
  for (const clause of text.split(/[，。！？；,.!?;]|但是|然而|不过|却|但/)) {
    const match = emergencyTerms.exec(clause);
    if (!match) continue;
    const before = clause.slice(0, match.index);
    if (progressivePrefix.test(before) || !negationPrefix.test(before)) return true;
  }
  return false;
}

export function simulate(message: string): ChatResponse {
  const id = crypto.randomUUID().replaceAll("-", "");
  function reply(route: string, risk_level: string, answer: string, follow_up_questions: string[] = []) {
    return { request_id: id, answer, route, risk_level, disclaimer, follow_up_questions };
  }

  const text = message.trim();
  if (text === scenarios[2][1]) {
    return reply("symptom_collection", "low",
      "你提到的是**轻微咳嗽**，并明确否认胸口剧痛。\n\n可以记录咳嗽持续时间、是否有痰或发热，方便向医生描述。如果出现呼吸困难或剧烈胸痛，请立即寻求急救。", [visit]);
  }
  if (isEmergencyText(text)) {
    return reply("risk_triage", "emergency",
      "**请立即呼叫当地急救服务（中国大陆请拨打 120）。**\n\n向接线员说明位置、症状及出现时间，请身边的人协助。不要自行驾车，也不要等待在线问答结果。");
  }
  if (text === visit) {
    return reply("medical_qa", "low",
      "就诊前可以准备一份**简短记录**：\n\n- 症状开始的时间和变化情况。\n- 近期血压读数、测量日期和时间。\n- 正在使用的药物及既往不良反应。\n\n如出现紧急症状，无需等记录齐全再就医。", [diet]);
  }
  if (text === codeQuestion) {
    return reply("icd10_lookup", "unknown",
      "**I10** 是 ICD-10 中原发性高血压的分类编码。编码解释不代表个人诊断，实际编码请以医生记录为准。[2]\n\n参考资料：\n" + coding, [visit]);
  }
  if (/停药|停用|降压药|调药|减量/.test(text)) {
    return reply("medication_info", "medium",
      "**不要自行停用降压药或调整剂量。** 血压恢复正常可能与药物发挥作用有关。\n\n请记录近期血压和不适表现，与开药医生讨论是否需要调整治疗方案。[1]\n\n参考资料：\n" + guide, [visit, diet]);
  }
  if (/ICD|编码/i.test(text) && /高血压|饮食/.test(text)) {
    return reply("risk_triage", "medium", [
      "**建议安排门诊评估。** 是否需要急诊，要结合当前血压和伴随症状判断。[1]",
      "1. **就医建议**  如果血压持续偏高，请携带测量记录就诊。若同时出现剧烈胸痛、呼吸困难等情况，请立即呼叫急救。\n2. **ICD-10 编码**  原发性高血压对应的编码是 **I10**，仅供分类查询，不能据此确诊。[2]\n3. **饮食建议**  少吃腌制食品和加工肉类，用新鲜蔬果、全谷物替代部分高盐食品。[1]",
      "参考资料：\n" + guide + "\n" + coding,
    ].join("\n\n"), [diet, visit, codeQuestion]);
  }
  if (/饮食|控盐|低盐/.test(text)) {
    return reply("lifestyle_advice", "low",
      "**从减少隐形盐开始。**[1]\n\n- 购买包装食品时，比较同等重量下的钠含量。\n- 烹调时少用盐、酱油和浓汤调味料。\n- 多选新鲜食材，减少腌菜、香肠等加工食品。\n\n参考资料：\n" + guide, [visit, scenarios[3][1]]);
  }
  if (/高血压/.test(text)) {
    return reply("medical_qa", "low",
      "**高血压**是指动脉血压持续高于正常范围。很多人没有明显症状，需要规范测量才能发现。[1]\n\n一次读数偏高并不能直接确诊。可记录不同日期的测量结果，由医生综合评估。\n\n参考资料：\n" + guide, [diet, visit]);
  }
  return reply("fallback", "unknown",
    "这是离线演示，当前问题没有对应的预设回答。请选择快捷场景，或切换到实时后端。若有紧急症状，请立即联系当地急救服务。");
}

export function mockChat(message: string, signal?: AbortSignal) {
  return new Promise<ChatResponse>((resolve, reject) => {
    signal?.throwIfAborted();
    const timer = window.setTimeout(() => resolve(simulate(message)), 320);
    signal?.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(signal.reason);
    }, { once: true });
  });
}
