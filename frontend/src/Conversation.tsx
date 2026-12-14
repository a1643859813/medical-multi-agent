import { useEffect, useRef, type KeyboardEvent } from "react";
import { Activity, ArrowUp, ArrowUpRight, ChevronRight, CircleAlert, LoaderCircle,
  MessageSquarePlus, RotateCcw, ShieldCheck, Square, Stethoscope, UserRound } from "lucide-react";
import { lengthOf, type Mode } from "./api";
import { Answer } from "./Answer";
import { CopyButton } from "./controls";
import { Risk } from "./Inspector";
import { scenarios } from "./mock";
import type { Session, Turn } from "./store";

interface Props {
  session: Session;
  mode: Mode;
  selected?: Turn;
  inspect: (turn: Turn, reveal?: boolean) => void;
  send: (message: string) => void;
  cancel: () => void;
  busy: boolean;
  draft: string;
  write: (text: string) => void;
}

function Time({ at }: { at: number }) {
  return <time>{new Date(at).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false })}</time>;
}

function Assistant({ turn, active, busy, inspect, send }: {
  turn: Turn; active: boolean;
} & Pick<Props, "inspect" | "busy" | "send">) {
  const r = turn.response;
  return <article className={"answer " + (active ? "selected" : "")} onClick={() => inspect(turn)}
    aria-label="助手回复">
    <div className="msg-header">
      <span className="avatar"><Activity size={18} strokeWidth={2.3}/></span>
      <strong>知脉助手</strong>
      <span className="mode-tag">{turn.mode === "mock" ? "Mock" : "Live"}</span>
      {r && <Risk value={r.risk_level}/>}
      <Time at={turn.at + (turn.ms ?? 0)} />
      <div className="msg-tools">
        {r && <CopyButton label="复制回答" value={r.answer}/>}
        <button type="button" className="inspect-btn" aria-pressed={active} title="查看本轮观测"
          onClick={e => { e.stopPropagation(); inspect(turn, true); }}>
          <Activity size={15}/><span>观测</span><ChevronRight size={12}/>
        </button>
      </div>
    </div>
    <div className="answer-content">
      {r ? <>
        <Answer response={r} />
        {r.follow_up_questions.length > 0 && <div className="followups">
          {r.follow_up_questions.map((question, i) => <button key={i} type="button" disabled={busy}
            onClick={e => { e.stopPropagation(); send(question); }}>
            {question}<ArrowUpRight size={14}/></button>)}
        </div>}
      </> : turn.error ?
        <div className="error-box" role="alert">
          <CircleAlert size={17}/><div><p>{turn.error.message}</p>
            <code>{turn.error.code}</code></div>
          <button type="button" disabled={busy} onClick={e => { e.stopPropagation(); send(turn.message); }}>
            <RotateCcw size={14}/>重试</button>
        </div> :
        <div role="status" className="waiting"><LoaderCircle size={17} className="animate-spin"/>正在处理问题…</div>}
    </div>
  </article>;
}

export function Conversation({ session, mode, selected, inspect, busy, send, cancel, draft, write }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const editor = useRef<HTMLTextAreaElement>(null);
  const end = session.turns.at(-1);
  const count = lengthOf(draft.trim());
  const exceeds = count > 8000;

  useEffect(() => {
    const box = scroller.current;
    const latest = box?.lastElementChild;
    if (!box || !latest || !end) return;
    box.scrollTop = Math.min(box.scrollHeight - box.clientHeight, (latest as HTMLElement).offsetTop);
  }, [end, session.id]);
  useEffect(() => {
    const input = editor.current!;
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 136) + "px";
  }, [draft]);
  function submit() {
    if (!count || busy || exceeds) return;
    send(draft.trim());
    write("");
    editor.current?.focus();
  }
  function keyboard(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      submit();
    }
  }
  return <main className="conversation">
    <div className="chat-heading">
      <h2 className="truncate" title={session.title}>{session.title}</h2>
      <span>{session.turns.length} 轮对话</span>
    </div>
    <div className="history-scroll" ref={scroller} aria-label="问答记录">
      {!end && <div className="empty">
        <div className="empty-mark"><Stethoscope size={31}/></div>
        <h2>有什么想了解的健康问题？</h2>
        <p>{mode === "mock" ? "离线演示使用预设回答，可从以下场景开始。" : "请用匿名信息提问，不要输入姓名、证件或联系方式。"}</p>
        {[3, 4, 5].map(i => <button key={i} onClick={() => send(scenarios[i][1])}>
          <MessageSquarePlus size={16}/>{scenarios[i][1]}<ArrowUpRight size={15}/></button>)}
      </div>}
      {session.turns.map(turn => <div className="round" key={turn.id}>
        <div className="question">
          <div className="user-heading"><Time at={turn.at} /><b>我</b><span><UserRound size={15}/></span></div>
          <p>{turn.message}</p>
        </div>
        <Assistant turn={turn} active={turn === selected} inspect={inspect} busy={busy} send={send} />
      </div>)}
    </div>
    <div className="compose-wrap">
      <div className={"composer " + (exceeds ? "invalid" : "")}>
        <textarea rows={2} ref={editor} aria-label="输入医疗问题" value={draft}
          placeholder={mode === "mock" ? "输入问题，或选择左侧快捷测试场景…" : "输入医疗问题，请勿填写个人身份信息…"}
          onChange={e => write(e.target.value)} onKeyDown={keyboard} />
        <div className="compose-bottom"><span className="compose-mode"><i/>{mode === "mock" ? "离线演示" : "实时后端"}</span>
          <span className="keys">Enter 发送 · Shift + Enter 换行</span>
          <span className="counter">{count} / 8000</span>
          <button className="send primary" aria-label={busy ? "停止等待" : "发送问题"} title={busy ? "停止等待" : "发送问题"}
            type="button" onClick={busy ? cancel : submit} disabled={!busy && (!count || exceeds)}>
            {busy ? <Square size={15} fill="currentColor" /> : <ArrowUp size={20} strokeWidth={2.4}/>}
          </button>
        </div>
      </div>
      <div className="privacy"><ShieldCheck size={13}/>对话保存在当前浏览器，请勿输入真实身份信息。</div>
    </div>
  </main>;
}
