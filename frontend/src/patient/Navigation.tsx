import { useEffect, useState, type KeyboardEvent } from "react";
import { Activity, ArrowUpRight, Bookmark, CalendarDays, ChevronRight, ChevronsLeft, CircleUserRound, FileText, Menu,
  MessageCircle, Moon, MoreHorizontal, PanelLeftOpen, Plus, RefreshCw, Search, Soup, SquarePen, Trash2 } from "lucide-react";
import type { Session, Turn } from "../store";
import { probe, type Mode, type Status } from "../api";
import type { Conversations } from "./useConversations";
import { Dialog } from "./Dialog";

export type Overlay = "nav" | "search" | "settings" | "saved" | "more" |
  { remove: Session } | { card: Turn } | null;

export type Actions = {
  chat: Conversations;
  open: (v: Overlay) => void;
  start: () => void;
  go: (id: string, turnId?: string) => void;
};

function Topic({ title }: { title: string }) {
  const Icon = /复诊|就诊/.test(title) ? CalendarDays : /睡眠/.test(title) ? Moon :
    /饮食/.test(title) ? Soup : MessageCircle;
  return <Icon size={18}/>;
}

export function Sidebar({ chat, open, start, go, collapse }: Actions & { collapse?: () => void }) {
  const { sessions, saved, visits } = chat.library;
  return <nav className="rail" aria-label="侧边栏">
    {collapse && <div className="rail-heading">
      <img width="34" height="34" src="/mark.svg" alt=""/><strong>知脉</strong>
      <button className="icon" aria-label="收起侧栏" onClick={collapse}><ChevronsLeft size={18}/></button>
    </div>}
    <button className="new" onClick={start}><Plus size={20}/>新对话</button>
    <button className="nav-item" onClick={() => open("search")}><Search size={19}/>搜索对话</button>
    {(saved.length > 0 || visits.length > 0) &&
      <button className="nav-item" onClick={() => open("saved")}><Bookmark size={18}/>收藏与就诊卡</button>}
    <h2>最近对话</h2>
    <div className="chat-list">
      {sessions.map(s => <div key={s.id} className={"chat-row " + (s.id === chat.current.id ? "active" : "")}>
        <button className="row-name" title={s.title} aria-current={s.id === chat.current.id}
          onClick={() => go(s.id)}>
          <Topic title={s.title}/><span className="truncate">{s.title}</span>
        </button>
        <button className="icon row-delete" aria-label={"删除对话：" + s.title}
          onClick={() => open({ remove: s })}><Trash2 size={15}/></button>
      </div>)}
    </div>
    <button className="nav-item settings" onClick={() => open("settings")}><CircleUserRound size={21}/>个人设置</button>
  </nav>;
}

export function Top({ chat, open, start, expand }: Actions & { expand?: () => void }) {
  const { id, title } = chat.current;
  const saved = chat.library.saved.includes(id);
  return <header className="focus-head">
    <div className="desk">
      {expand && <button className="icon" aria-label="展开侧栏" onClick={expand}><PanelLeftOpen size={19}/></button>}
      <h1 className="truncate">{title}</h1>
      <button className="icon" aria-pressed={saved} title={saved ? "取消收藏对话" : "收藏对话"}
        aria-label={saved ? "取消收藏对话" : "收藏对话"} onClick={() => chat.toggle(id)}>
        <Bookmark size={20} fill={saved ? "currentColor" : "none"}/>
      </button>
      <button className="icon" aria-label="更多操作" onClick={() => open("more")}><MoreHorizontal size={21}/></button>
      <button className="hotkey" aria-label="搜索对话和操作" onClick={() => open("search")}>
        <Search size={15}/><kbd>{/Mac|iPhone|iPad/.test(navigator.platform) ? "⌘ K" : "Ctrl K"}</kbd>
      </button>
    </div>
    <div className="handheld">
      <button className="icon" aria-label="打开侧栏" onClick={() => open("nav")}><Menu size={23}/></button>
      <button className="mobile-brand" aria-label="当前对话选项" onClick={() => open("more")}>
        <img width="28" height="28" src="/mark.svg" alt=""/>知脉</button>
      <button className="icon" aria-label="新对话" onClick={start}><SquarePen size={21}/></button>
    </div>
  </header>;
}

export function Finder({ chat, start, open, go }: Actions) {
  const [text, setText] = useState("");
  const [idx, setIdx] = useState(0);
  const query = text.trim().toLocaleLowerCase();
  const matches = (value: string) => value.toLocaleLowerCase().includes(query);
  const rows = chat.library.sessions.flatMap(s => {
    const hit = s.turns.find(t => matches(t.message) || matches(t.response?.answer ?? ""));
    const byTitle = matches(s.title);
    if (!byTitle && !hit) return [];
    return [{ title: s.title, icon: <Topic title={s.title}/>, onChoose: () => go(s.id, byTitle ? undefined : hit?.id) }];
  });
  const workbenchAction = query && ["工作台", "workbench", "工程", "观测"].some(k => k.includes(query) || query.includes(k))
    ? [{ title: "打开工程工作台 (/workbench)", icon: <Activity size={18}/>, onChoose: () => { window.location.assign("/workbench"); } }]
    : [];
  const all = [...rows, ...[
    { title: "新对话", icon: <Plus size={18}/>, onChoose: start },
    { title: "收藏与就诊卡", icon: <Bookmark size={18}/>, onChoose: () => open("saved") },
    { title: "个人设置", icon: <CircleUserRound size={18}/>, onChoose: () => open("settings") },
  ].filter(item => matches(item.title)), ...workbenchAction];
  function keys(e: KeyboardEvent<HTMLInputElement>) {
    if (e.nativeEvent.isComposing || !all.length) return;
    if (e.key === "Enter") { e.preventDefault(); all[idx]?.onChoose(); }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const next = (idx + (e.key === "ArrowDown" ? 1 : -1) + all.length) % all.length;
    setIdx(next);
    document.getElementById("result-" + next)?.scrollIntoView({ block: "nearest" });
  }
  return <Dialog label="搜索对话和操作" onClose={() => open(null)}>
    <div className="dialog-body">
      <input data-focus type="search" aria-label="输入关键词" placeholder="输入关键词，查找对话或操作"
        onKeyDown={keys} value={text} onChange={e => { setIdx(0); setText(e.target.value); }}/>
      <div className="options">{all.map(({ title, icon, onChoose }, i) =>
        <button key={i} id={"result-" + i} className={idx === i ? "highlight" : ""}
          onMouseMove={() => setIdx(i)} onClick={onChoose}>{icon}<span className="truncate">{title}</span></button>)}
        {!all.length && <p className="explainer">没找到匹配项，试试其他关键词。</p>}
      </div>
    </div>
  </Dialog>;
}

export function Saved({ chat, go, open }: Actions) {
  const { sessions, saved, visits } = chat.library;
  return <Dialog label="收藏与就诊卡" onClose={() => open(null)}>
    <div className="dialog-body options">
      {!visits.length && !saved.length && <p className="explainer">保存的就诊卡、对话和回答会出现在这里。</p>}
      {sessions.map(s => <div key={s.id}>
        {s.turns.map(t => {
          const card = visits.find(c => c.turnId === t.id);
          return card && <button key={t.id} onClick={() => open({ card: t })}>
            <FileText size={18}/><span className="truncate">{card.who ? card.who + "的就诊卡" : "就诊卡"} · {t.message}</span>
          </button>;
        })}
        {saved.includes(s.id) && <button onClick={() => go(s.id)}><MessageCircle size={18}/>{s.title}</button>}
        {s.turns.filter(t => saved.includes(t.id)).map(t =>
          <button key={t.id} onClick={() => go(s.id, t.id)}><Bookmark size={18}/><span className="truncate">{t.message}</span></button>)}
      </div>)}
    </div>
  </Dialog>;
}

export function More({ chat, open }: Actions) {
  const { current } = chat;
  return <Dialog label={current.title} onClose={() => open(null)}>
    <div className="dialog-body options">
      <button onClick={() => { chat.toggle(current.id); open(null); }}><Bookmark size={18}/>
        {chat.library.saved.includes(current.id) ? "取消收藏对话" : "收藏对话"}</button>
      <button onClick={() => open("saved")}><FileText size={18}/>收藏与就诊卡</button>
      <button onClick={() => open("settings")}><CircleUserRound size={18}/>个人设置</button>
      <button className="delete-card" onClick={() => open({ remove: current })}><Trash2 size={18}/>删除对话</button>
    </div>
  </Dialog>;
}

export function Settings({ mode, switchMode, close }: { mode: Mode; switchMode: () => void; close: () => void }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [checking, setChecking] = useState(false);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (mode !== "live") {
      setStatus(null);
      setChecking(false);
      return;
    }
    const controller = new AbortController();
    setChecking(true);
    void probe(controller.signal).then(result => {
      if (controller.signal.aborted) return;
      setStatus(result);
      setChecking(false);
    });
    return () => { controller.abort(); };
  }, [mode, tick]);

  const statusTone = !status ? "" : !status.online ? "err" : status.ready ? "ok" : "warn";
  const statusText = checking && !status ? "正在检测本地服务…" :
    !status ? "待检测" :
    !status.online ? "服务未连接（请确认 8080 端口后端已启动）" :
    status.ready ? "服务在线 · 已就绪" : "服务在线 · 尚未就绪";

  return <Dialog label="个人设置" onClose={close}>
    <div className="dialog-body">
      <h3>当前使用：{mode === "mock" ? "本地示例" : "在线问答"}</h3>
      {mode === "live" && <div className="service-status" role="status">
        <span className={"dot " + statusTone}/>
        <span className="truncate">{statusText}</span>
        {status?.online && status.rag !== null && <span className="rag-pill">{status.rag ? "RAG 已就绪" : "RAG 未初始化"}</span>}
        <button type="button" className="recheck" aria-label="重新检测服务状态" title="重新检测服务状态"
          disabled={checking} onClick={() => setTick(v => v + 1)}>
          <RefreshCw size={15} className={checking ? "spin" : ""}/>
        </button>
      </div>}
      <p className="explainer">{mode === "mock" ?
        "目前只展示预设回答。切换到在线问答后，你发送的新问题才会发往配置的服务，示例对话不会上传。" :
        "新问题将发送到配置的问答服务。切回本地示例后，在线对话仍会单独保留。"} 切换会停止等待当前回复。</p>
      <div className="options"><button onClick={switchMode}>
        {mode === "mock" ? "切换到在线问答" : "切换到本地示例"}<ChevronRight size={17}/>
      </button></div>
      <h3>关于记录</h3>
      <p className="explainer">对话、收藏及就诊卡明文保存在本浏览器。删除本地对话会移除对应的收藏和卡片，不会删除服务端记录。请勿在共享设备上记录隐私信息。</p>
      <h3>工程视图</h3>
      <a className="dev-link" href="/workbench">
        <span>打开工程观测工作台（/workbench）</span>
        <ArrowUpRight size={16}/>
      </a>
    </div>
  </Dialog>;
}
