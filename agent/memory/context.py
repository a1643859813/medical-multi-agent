from __future__ import annotations
CONTEXT_NOTICE="以下是用户过去明确授权保存的历史自述或偏好，仅作为上下文参考，不代表医学验证或诊断依据。"
def build_context(records,max_memories=5,max_context_chars=1200):
    records=list(records)[:max_memories]
    lines=[CONTEXT_NOTICE]
    for r in records:
        text=f"- {r.memory_type.value}（来源：{r.source_type.value}）：{r.value}"
        if sum(len(x)+1 for x in lines)+len(text)>max_context_chars: break
        lines.append(text)
    return "\n".join(lines) if len(lines)>1 else ""
