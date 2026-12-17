import { useEffect, useState } from "react";
import { Check, CheckCheck, Copy, FileText, Trash2 } from "lucide-react";
import type { Turn } from "../store";
import { checklistFor, formatVisitCard, isPrep, type Visit } from "./data";
import { Dialog } from "./Dialog";

export function VisitCard({ turn, previous, close, change, temporary }: {
  turn: Turn; previous?: Visit; close: () => void; temporary: boolean;
  change: (turnId: string, card?: Visit) => void;
}) {
  const prep = isPrep(turn);
  const prefill = turn.visual?.visit_card_prefill;
  const items = checklistFor(turn);
  const [who, setWho] = useState(previous?.who ?? (prep ? "妈妈" : ""));
  const [note, setNote] = useState(previous?.note ?? prefill?.note ?? "");
  const [checked, setChecked] = useState(previous?.checked ?? []);
  const [confirm, setConfirm] = useState(false);
  const [copied, setCopied] = useState<"" | "ok" | "fail">("");
  const selected = items.filter(([label]) => checked.includes(label));

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(""), 1800);
    return () => window.clearTimeout(timer);
  }, [copied]);

  function toggle(label: string) {
    setChecked(old => old.includes(label) ? old.filter(t => t !== label) : [...old, label]);
  }

  async function copyCard() {
    const text = formatVisitCard({ who, question: turn.message, items, checked, note });
    try {
      await navigator.clipboard.writeText(text);
      setCopied("ok");
    } catch {
      setCopied("fail");
    }
  }

  return <Dialog label="就诊卡" variant="visit" onClose={close}>
    {confirm ? <div className="dialog-body">
      <h3>删除这张就诊卡？</h3>
      <p className="explainer">会移除这张卡的勾选记录和备注，原对话仍会保留。</p>
      <div className="dialog-actions">
        <button onClick={() => setConfirm(false)}>取消</button>
        <button className="negative" onClick={() => { change(turn.id); close(); }}>确认删除</button>
      </div>
    </div> : <>
      <div className="dialog-body">
        <div className="quote"><FileText size={18}/><span>{turn.message}</span></div>
        {prefill?.note && !previous && <div className="prefill-badge">已根据图片解析结果自动预填清单与备注</div>}
        <label className="labeled">为谁准备
          <input maxLength={20} value={who} placeholder="例如：自己、妈妈（请用称呼）"
            onChange={e => setWho(e.target.value)}/>
        </label>
        <div className="check-title"><h3>就诊前准备</h3><span>已准备 {selected.length} / {items.length}</span></div>
        <progress max={items.length} value={selected.length} aria-label="准备进度"
          aria-valuemin={0} aria-valuemax={items.length} aria-valuenow={selected.length}
          aria-valuetext={`已准备 ${selected.length} / ${items.length}`}/>
        {items.map(([label, desc]) => <label key={label} className="checkline">
          <input type="checkbox" checked={checked.includes(label)} onChange={() => toggle(label)}/>
          <span className="checkmark"><Check size={15}/></span>
          <span><strong>{label}</strong><small>{desc}</small></span>
        </label>)}
        <label className="labeled">给自己的备注
          <textarea rows={3} maxLength={1000} value={note} placeholder="有什么想问医生的？"
            onChange={e => setNote(e.target.value)}/>
        </label>
        <p className="explainer">{temporary ? "浏览器存储不可用，刷新后可能丢失。" :
          "仅保存在当前浏览器。称呼、勾选和备注不会发送给模型。请勿填写真实身份信息。"}</p>
      </div>
      <div className="dialog-actions">
        {previous && <button className="delete-card" onClick={() => setConfirm(true)}><Trash2 size={16}/>删除卡片</button>}
        <button className="ghost" type="button" onClick={copyCard}>
          {copied === "ok" ? <Check size={16}/> : <Copy size={16}/>}
          <span>{copied === "ok" ? "已复制" : copied === "fail" ? "复制失败" : "复制清单"}</span>
        </button>
        <button className="solid" onClick={() => {
          change(turn.id, { turnId: turn.id, who: who.trim(), note: note.trim(), checked });
          close();
        }}><CheckCheck size={18}/>{previous ? "保存修改" : "保存就诊卡"}</button>
      </div>
    </>}
  </Dialog>;
}
