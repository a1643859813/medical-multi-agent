import { useEffect, useRef, useState, type ChangeEvent, type KeyboardEvent } from "react";
import { Activity, ArrowUp, ArrowUpRight, Bookmark, Check, ChevronRight, Copy, FileText,
  Image as ImageIcon, ImagePlus, LoaderCircle, MessageCircle, Pill, RotateCcw, ShieldAlert, Square, TriangleAlert, X } from "lucide-react";
import { Answer } from "../Answer";
import { lengthOf, type AllowedImageMime, type ImageAttachment } from "../api";
import type { Turn } from "../store";
import type { Conversations } from "./useConversations";
import { checklist, demoAttachment, foodQuestion, isPrep, lead, multimodalDemos, prepQuestion, restQuestion } from "./data";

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
  const visual = turn.visual;
  const conflicts = visual?.conflicts ?? [];
  return <article className="exchange" id={"turn-" + turn.id}>
    <div className="ask">
      {turn.attachmentLabel && <div className="ask-attach"><ImageIcon size={14}/><span>{turn.attachmentLabel}</span></div>}
      {turn.message}
    </div>
    <div className="from-ai"><img width="29" height="29" src="/mark.svg" alt=""/>知脉 AI</div>
    <div className="reply">
      {r ? <>
        {visual && visual.summary && <div className="visual-chip">
          <ImageIcon size={15}/><span><strong>图像解析</strong>：{visual.summary}</span>
        </div>}
        {!urgent && conflicts.length > 0 && <div className="conflict-banner" role="alert">
          <ShieldAlert size={18}/>
          <div>
            {conflicts.map((c, idx) => <div key={idx} className="conflict-item">
              <strong>{c.title}</strong>
              <p>{c.detail}</p>
            </div>)}
          </div>
        </div>}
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
      </div> : <div className="pending-wrap">
        {chat.streamPreview[turn.id] && <div className="prose-answer">{chat.streamPreview[turn.id]}</div>}
        <div className="pending" role="status"><LoaderCircle size={17}/>{chat.streamStage[turn.id] || "正在整理回答…"}</div>
      </div>}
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

const ALLOWED_MIMES: readonly AllowedImageMime[] = ["image/png", "image/jpeg", "image/webp"];
const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

function Composer({ chat }: { chat: Conversations }) {
  const { draft, busy, write } = chat;
  const input = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [attachment, setAttachment] = useState<ImageAttachment | null>(null);
  const [attachError, setAttachError] = useState("");
  const [demoMenuOpen, setDemoMenuOpen] = useState(false);
  const count = lengthOf(draft.trim());
  const tooLong = count > 8000;
  const canSend = (count > 0 || attachment !== null) && !tooLong;

  useEffect(() => {
    const box = input.current!;
    if (!draft) {
      box.style.height = "";
      return;
    }
    box.style.height = "0px";
    box.style.height = Math.min(Math.max(box.scrollHeight, 40), 152) + "px";
  }, [draft, chat.current.id]);

  useEffect(() => {
    setAttachment(null);
    setAttachError("");
    setDemoMenuOpen(false);
  }, [chat.current.id, chat.mode]);

  function onFilePicked(e: ChangeEvent<HTMLInputElement>) {
    setDemoMenuOpen(false);
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!ALLOWED_MIMES.includes(file.type as AllowedImageMime)) {
      setAttachError("仅支持 PNG、JPEG 或 WebP 格式的图片。");
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setAttachError("图片大小不能超过 4MB，请压缩或裁剪后重试。");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === "string" ? reader.result : "";
      const comma = dataUrl.indexOf(",");
      if (comma < 0) {
        setAttachError("读取图片失败，请重新选择。");
        return;
      }
      setAttachError("");
      setAttachment({
        mime: file.type as AllowedImageMime,
        base64: dataUrl.slice(comma + 1),
        name: file.name,
        previewUrl: dataUrl,
      });
      input.current?.focus();
    };
    reader.onerror = () => setAttachError("读取图片失败，请重新选择。");
    reader.readAsDataURL(file);
  }

  function pickDemo(demoIndex: number) {
    const demo = multimodalDemos[demoIndex];
    if (!demo) return;
    setDemoMenuOpen(false);
    setAttachError("");
    setAttachment(demoAttachment(demo));
    if (!draft.trim()) write(demo.defaultMessage);
    input.current?.focus();
  }

  function submit() {
    if (busy || !canSend) return;
    const currentAttachment = attachment ?? undefined;
    void chat.send(draft, currentAttachment);
    write("");
    setAttachment(null);
    setAttachError("");
    setDemoMenuOpen(false);
    input.current?.focus();
  }
  function key(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.keyCode !== 229) {
      e.preventDefault(); submit();
    }
  }
  return <div className="write-area measure">
    {tooLong && <p role="alert">请将问题缩短到 8000 个字以内。</p>}
    {attachError && <p role="alert">{attachError}</p>}
    {demoMenuOpen && <div className="attach-menu" role="menu" aria-label="选择上传方式或离线示例图">
      <button type="button" role="menuitem" onClick={() => fileInput.current?.click()}>
        <ImagePlus size={16}/><span>从本机上传化验单 / 药盒 / 血压计照片</span>
      </button>
      <div className="attach-menu-label">离线多模态演示场景（一键测试跨模态护栏）</div>
      {multimodalDemos.map((d, i) => <button key={d.id} type="button" role="menuitem" onClick={() => pickDemo(i)}>
        <ImageIcon size={15}/><span><strong>{d.label}</strong><small>{d.tag}</small></span>
      </button>)}
    </div>}
    {attachment && <div className="attach-preview">
      {attachment.previewUrl && <img src={attachment.previewUrl} alt="已选图片预览"/>}
      <div className="attach-meta">
        <strong className="truncate">{attachment.name}</strong>
        <span>化验单 / 药盒 / 仪器图 · 仅本次解析，不落盘存储</span>
      </div>
      <button type="button" className="icon" aria-label="移除图片" onClick={() => setAttachment(null)}><X size={16}/></button>
    </div>}
    <input ref={fileInput} type="file" accept="image/png,image/jpeg,image/webp" hidden onChange={onFilePicked}/>
    <div className="write-box">
      <button type="button" className="attach-btn" aria-label="上传化验单或药盒图片"
        title="上传化验单 / 药盒 / 血压计照片" disabled={busy}
        onClick={() => chat.mode === "mock" ? setDemoMenuOpen(v => !v) : fileInput.current?.click()}>
        <ImagePlus size={20}/>
      </button>
      <textarea ref={input} rows={1} aria-label="输入问题" placeholder={attachment ? "补充说明你的情况（可直接发送）…" : (chat.current.turns.length ? "继续提问…" : "输入你的问题…")}
        value={draft} onChange={e => write(e.target.value)} onKeyDown={key}/>
      <button className="submit" aria-label={busy ? "停止等待" : "发送问题"}
        disabled={!busy && !canSend} onClick={busy ? chat.stop : submit}>
        {busy ? <Square fill="currentColor" size={15}/> : <ArrowUp size={22}/>}
      </button>
    </div>
    <div className="local-note">{chat.mode === "mock" ? "本地示例 · 支持体验化验单/药盒图片识别，请勿输入真实个人信息" : "在线问答 · 图片仅用于本次解析不落盘，请勿上传含身份证/姓名原件"}</div>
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
