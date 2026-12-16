import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { Activity, ArrowUp, ArrowUpRight, Bookmark, Check, ChevronRight, Copy, FileText,
  LoaderCircle, MessageCircle, Pill, RotateCcw, Square, TriangleAlert } from "lucide-react";
import { Answer } from "../Answer";
import { lengthOf } from "../api";
import type { Turn } from "../store";
import type { Conversations } from "./useConversations";
import { checklist, foodQuestion, isPrep, lead, prepQuestion, restQuestion } from "./data";

const details = [Activity, Pill, MessageCircle];

function Preparation() {
  return <div className="prep">
    <h2>{lead}</h2>
    {checklist.map(([title, body], index) => {
      const Icon = details[index];
      return <div className="prep-item" key={title}>
        <Icon size={25} strokeWidth={1.65}/>
        <div><h3>{title}</h3><p>{body}</p></div>
      </div>;
    })}
  </div>;
}

function CopyAnswer({ value }: { value: string }) {
  const [message, setMessage] = useState("");
  useEffect(() => {
    if (!message) return;
    const timer = window.setTimeout(() => setMessage(""), 1800);
    return () => window.clearTimeout(timer);
  }, [message]);
  return <button title="复制回答" aria-label="复制回答" className="icon copy-text" onClick={async () => {
    try {
      await navigator.clipboard.writeText(value);
      setMessage("已复制");
    } catch { setMessage("请选中文字复制"); }
  }}>
    {message === "已复制" ? <Check size={18}/> : <Copy size={18}/>}
    {message && <span role="status">{message}</span>}
  </button>;
}

function Exchange({ turn, chat, openVisit }: {
  turn: Turn; chat: Conversations; openVisit: (t: Turn) => void;
}) {
  const { response: r, error } = turn;
  const saved = chat.library.saved.includes(turn.id);
  const card = chat.library.visits.find(c => c.turnId === turn.id);
  const urgent = r?.risk_level === "emergency";
  return <article className="exchange" id={"turn-" + turn.id}>
    <div className="ask">{turn.message}</div>
    <div className="from-ai"><img width="29" height="29" src="/mark.svg" alt=""/>知脉 AI</div>
    <div className="reply">
      {r ? <>
        {isPrep(turn) ? <Preparation/> : <Answer response={r} showDisclaimer={false}/>}
        <div className="reply-tools">
          {!urgent && r.route !== "fallback" && r.route !== "non_medical" &&
            <button className="open-visit" onClick={() => openVisit(turn)}>
              <FileText size={17}/>{card ? "查看就诊卡" : "整理成就诊卡"}<ChevronRight size={15}/>
            </button>}
          <CopyAnswer value={r.answer}/>
          <button className="icon" aria-pressed={saved} aria-label={saved ? "取消收藏回答" : "收藏回答"}
            title={saved ? "取消收藏回答" : "收藏回答"} onClick={() => chat.toggle(turn.id)}>
            <Bookmark size={19} fill={saved ? "currentColor" : "none"}/>
          </button>
        </div>
        <p className="care-note">{r.disclaimer || "AI 回答仅供参考，不能替代医生诊断。"}</p>
        {!urgent && r.follow_up_questions.length > 0 && <div className="follow">
          {r.follow_up_questions.map((q, i) => <button key={i} onClick={() => chat.send(q)}
            disabled={chat.busy}>{q}<ArrowUpRight size={15}/></button>)}
        </div>}
      </> : error ? <div className="fail" role="alert">
        <TriangleAlert size={18}/>
        <span>{error.code === "NETWORK_ERROR" ? "问答服务暂时无法连接，请稍后再试。" : error.message}</span>
        <button disabled={chat.busy} onClick={() => chat.send(turn.message)}><RotateCcw size={15}/>重试</button>
      </div> : <div className="pending" role="status"><LoaderCircle size={17}/>正在整理回答…</div>}
    </div>
  </article>;
}

function Welcome({ chat }: { chat: Conversations }) {
  return <div className="welcome">
    <img width="44" height="44" src="/mark.svg" alt=""/>
    <h2>今天，想聊聊什么？</h2>
    <p>可以说说你的困惑，或从下面的问题开始。</p>
    {[prepQuestion, foodQuestion, restQuestion].map(q =>
      <button key={q} onClick={() => chat.send(q)}>{q}<ArrowUpRight size={17}/></button>)}
  </div>;
}

function Composer({ chat }: { chat: Conversations }) {
  const { draft, busy, write } = chat;
  const input = useRef<HTMLTextAreaElement>(null);
  const count = lengthOf(draft.trim());
  const tooLong = count > 8000;
  useEffect(() => {
    const box = input.current!;
    if (!draft) {
      box.style.height = "";
      return;
    }
    box.style.height = "0px";
    box.style.height = Math.min(Math.max(box.scrollHeight, 40), 152) + "px";
  }, [draft, chat.current.id]);
  function submit() {
    if (busy || !count || tooLong) return;
    void chat.send(draft);
    write("");
    input.current?.focus();
  }
  function key(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault(); submit();
    }
  }
  return <div className="write-area measure">
    {tooLong && <p role="alert">请将问题缩短到 8000 个字以内。</p>}
    <div className="write-box">
      <textarea ref={input} rows={1} aria-label="输入问题" placeholder={chat.current.turns.length ? "继续提问…" : "输入你的问题…"}
        value={draft} onChange={e => write(e.target.value)} onKeyDown={key}/>
      <button className="submit" aria-label={busy ? "停止等待" : "发送问题"}
        disabled={!busy && (!count || tooLong)} onClick={busy ? chat.stop : submit}>
        {busy ? <Square fill="currentColor" size={15}/> : <ArrowUp size={22}/>}
      </button>
    </div>
    <div className="local-note">{chat.mode === "mock" ? "本地示例 · 仅供体验，请勿输入真实个人信息" : "在线问答 · 记录保存在本浏览器，请勿输入真实个人信息"}</div>
  </div>;
}

export function Thread({ chat, openVisit, jump }: {
  chat: Conversations; openVisit: (t: Turn) => void; jump?: { id: string };
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const last = chat.current.turns.at(-1);
  useEffect(() => {
    const box = scroller.current!;
    if (!last) { box.scrollTop = 0; return; }
    const latest = document.getElementById("turn-" + last.id);
    if (!latest) return;
    const answer = latest.querySelector<HTMLElement>(".from-ai");
    const start = latest.offsetTop;
    const answerTop = answer ? answer.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop : start;
    box.scrollTop = answerTop - start > box.clientHeight / 2 ? answerTop - 12 : start;
  }, [chat.current.id, last]);
  useEffect(() => {
    if (jump) document.getElementById("turn-" + jump.id)?.scrollIntoView?.({ block: "start" });
  }, [jump]);
  return <>
    <section className="thread" ref={scroller} aria-label="对话内容">
      <div className="measure">
        {!last && <Welcome chat={chat}/>}
        {chat.current.turns.map(turn => <Exchange key={turn.id} turn={turn} chat={chat} openVisit={openVisit}/>)}
      </div>
    </section>
    <Composer chat={chat}/>
  </>;
}
