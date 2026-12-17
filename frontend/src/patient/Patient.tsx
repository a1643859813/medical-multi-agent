import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { Mode } from "../api";
import { Dialog } from "./Dialog";
import { sourceKey } from "./data";
import { Finder, More, Saved, Settings, Sidebar, Top, type Actions, type Overlay } from "./Navigation";
import { Thread } from "./Thread";
import { VisitCard } from "./VisitCard";
import { useConversations } from "./useConversations";
import "./patient.css";

export function Patient({ mode, switchMode, initialOverlay = null, stream = false }: {
  mode: Mode; switchMode: () => void; initialOverlay?: Overlay; stream?: boolean;
}) {
  const chat = useConversations(mode, { stream });
  const [overlay, open] = useState<Overlay>(initialOverlay);
  const [compact, collapse] = useState(false);
  const [jump, setJump] = useState<{ id: string }>();
  const close = () => open(null);
  useEffect(() => {
    function hotkey(event: KeyboardEvent) {
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k") return;
      event.preventDefault();
      open(active => active === "search" ? null : active ?? "search");
    }
    const small = window.matchMedia("(max-width: 760px)");
    function resize() { if (!small.matches) open(v => v === "nav" ? null : v); }
    small.addEventListener("change", resize);
    window.addEventListener("keydown", hotkey);
    return () => {
      small.removeEventListener("change", resize);
      window.removeEventListener("keydown", hotkey);
    };
  }, []);
  const actions: Actions = {
    chat, open, start: () => { chat.start(); close(); },
    go: (id, turnId) => { chat.select(id); setJump(turnId ? { id: turnId } : undefined); close(); },
  };
  return <div className="focus-ui">
    {!compact && <aside className="persistent"><Sidebar {...actions} collapse={() => collapse(true)}/></aside>}
    <main className="patient-main">
      <Top {...actions} expand={compact ? () => collapse(false) : undefined}/>
      {chat.notSaved && <div className="storage-error" role="alert">浏览器存储不可用，刷新后更改可能丢失。</div>}
      <Thread chat={chat} jump={jump} openVisit={turn => open({ card: turn })}/>
    </main>
    {overlay === "nav" && <Dialog label="知脉" variant="mobile-nav" onClose={close}><Sidebar {...actions}/></Dialog>}
    {overlay === "search" && <Finder {...actions}/>}
    {overlay === "settings" && <Settings mode={mode} close={close} switchMode={switchMode}/>}
    {overlay === "saved" && <Saved {...actions}/>}
    {overlay === "more" && <More {...actions}/>}
    {overlay && typeof overlay === "object" && ("card" in overlay ?
      <VisitCard turn={overlay.card} previous={chat.library.visits.find(c => c.turnId === overlay.card.id)}
        change={chat.changeCard} close={close} temporary={chat.notSaved}/> :
      <Dialog label="删除这段对话？" onClose={close}>
        <div className="dialog-body">
          <p className="explainer">「{overlay.remove.title}」及其收藏和就诊卡会从本浏览器移除，无法恢复。不会删除服务端记录。</p>
          <div className="dialog-actions"><button onClick={close}>取消</button>
            <button className="negative" onClick={() => { chat.remove(overlay.remove.id); close(); }}>确认删除</button>
          </div>
        </div>
      </Dialog>)}
  </div>;
}

function App() {
  const [mode, setMode] = useState<Mode>(() => {
    try { return localStorage.getItem(sourceKey) === "live" ? "live" : "mock"; }
    catch { return "mock"; }
  });
  const [keepSettings, setKeepSettings] = useState(false);
  return <Patient key={mode} mode={mode} stream={true} initialOverlay={keepSettings ? "settings" : null} switchMode={() => {
    const next = mode === "live" ? "mock" : "live";
    try { localStorage.setItem(sourceKey, next); } catch { /* usable without storage */ }
    setKeepSettings(true);
    setMode(next);
  }}/>;
}

export function mount() {
  document.title = "知脉 · 健康问答";
  createRoot(document.getElementById("root")!).render(<StrictMode><App/></StrictMode>);
}
