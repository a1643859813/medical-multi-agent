import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { failureOf, payload, postChat, type Mode } from "./api";
import { Header } from "./controls";
import { Conversation } from "./Conversation";
import { Inspector } from "./Inspector";
import { Sidebar } from "./Sidebar";
import { mockChat } from "./mock";
import { createSession, initialWorkspace, interrupted, storageKey, titleOf, type Turn, type Workspace } from "./store";
import "./style.css";

type Panel = "left" | "right";

function App({ initial, writable }: { initial: Workspace; writable: boolean }) {
  const [workspace, setWorkspace] = useState(initial);
  const { mode, sessions, active } = workspace;
  const current = sessions.find(s => s.id === active)!;
  const [picks, setPicks] = useState<Record<string, string>>({});
  const selected = current.turns.find(t => t.id === picks[active]) ?? current.turns.at(-1);
  const [panel, setPanel] = useState<Panel | null>(null);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [saveError, setSaveError] = useState(!writable);
  const running = useRef(new Map<string, AbortController>());
  const busy = current.turns.some(t => !t.response && !t.error);
  const Left = useRef<HTMLElement>(null);
  const Right = useRef<HTMLElement>(null);
  const close = () => setPanel(null);

  useEffect(() => {
    if (!writable) return;
    try { localStorage.setItem(storageKey, JSON.stringify(workspace)); setSaveError(false); }
    catch { setSaveError(true); }
  }, [workspace, writable]);

  useEffect(() => {
    if (!panel) return;
    const root = panel === "left" ? Left.current : Right.current;
    const returnTo = document.activeElement;
    root?.querySelector<HTMLButtonElement>(".close")?.focus();
    function keyboard(e: KeyboardEvent) {
      if (document.querySelector("dialog[open]")) return;
      if (e.key === "Escape") setPanel(null);
      if (e.key === "Tab" && root) {
        const items = [...root.querySelectorAll<HTMLElement>("button:not(:disabled), input, a[href]")]
          .filter(el => el.getClientRects().length > 0);
        const edge = e.shiftKey ? items[0] : items.at(-1);
        if (edge && document.activeElement === edge) {
          e.preventDefault();
          (e.shiftKey ? items.at(-1) : items[0])?.focus();
        }
      }
    }
    // Opening a virtual keyboard can change viewport height without changing the layout.
    const narrow = matchMedia(panel === "left" ? "(max-width: 820px)" : "(max-width: 1100px)");
    function resize() { if (!narrow.matches) setPanel(null); }
    window.addEventListener("keydown", keyboard);
    narrow.addEventListener("change", resize);
    return () => {
      window.removeEventListener("keydown", keyboard);
      narrow.removeEventListener("change", resize);
      if (returnTo instanceof HTMLElement) returnTo.focus();
    };
  }, [panel]);

  function start(user = current.user) {
    const session = createSession(user);
    setWorkspace(prev => ({ ...prev, sessions: [session, ...prev.sessions], active: session.id }));
    close();
  }
  function changeUser(user: string) {
    if (current.user === user) return;
    if (current.turns.length) { start(user); return; }
    setWorkspace(w => ({ ...w, sessions: w.sessions.map(s => s.id === active ? { ...s, user } : s) }));
  }
  function remove(id: string) {
    running.current.get(id)?.abort();
    running.current.delete(id);
    setDrafts(d => { const v = { ...d }; delete v[id]; return v; });
    setPicks(p => { const v = { ...p }; delete v[id]; return v; });
    setWorkspace(w => {
      const remaining = w.sessions.filter(s => s.id !== id);
      if (!remaining.length) remaining.push(createSession(current.user));
      return { ...w, sessions: remaining, active: w.active === id ? remaining[0].id : w.active };
    });
  }
  function changeMode(next: Mode) {
    if (mode === next) return;
    running.current.forEach(c => c.abort());
    setWorkspace(w => ({ ...w, mode: next }));
  }
  function inspect(turn: Turn, reveal = false) {
    setPicks(p => ({ ...p, [active]: turn.id }));
    if (reveal && matchMedia("(max-width: 1100px)").matches) setPanel("right");
  }
  async function send(message: string) {
    if (running.current.has(active) || !message.trim()) return;
    close();
    const controller = new AbortController();
    running.current.set(active, controller);
    const turn: Turn = { id: crypto.randomUUID(), mode, message, at: Date.now() };
    setWorkspace(w => ({ ...w, sessions: [
      { ...current, title: current.turns.length ? current.title : titleOf(message),
        turns: [...current.turns, turn] },
      ...w.sessions.filter(s => s.id !== active),
    ] }));
    inspect(turn);
    const before = performance.now();
    let result: Partial<Turn>;
    try {
      const body = payload({ user_id: current.user, session_id: active, message });
      const response = mode === "mock" ? await mockChat(body.message, controller.signal) :
        await postChat(body, controller.signal);
      result = { response };
    } catch (error) {
      result = { error: controller.signal.aborted ? interrupted() : failureOf(error) };
    }
    const ms = Math.round(performance.now() - before);
    if (running.current.get(active) !== controller) return;
    running.current.delete(active);
    setWorkspace(w => ({ ...w, sessions: w.sessions.map(s => s.id !== active ? s : {
      ...s, turns: s.turns.map(t => t.id === turn.id ? { ...t, ...result, ms } : t),
    }) }));
  }

  return <div className="workspace">
    <Header mode={mode} change={changeMode} open={setPanel} />
    {saveError && <p className="storage-warning" role="alert">本地记录不可读或存储空间不足，当前更改可能无法保存。</p>}
    <div className="columns">
      {panel && <button className="shade" aria-label="关闭面板" tabIndex={-1} onClick={close}/>}
      <aside ref={Left} aria-label="会话与快捷测试" className={"sidebar " + (panel === "left" ? "open" : "")}>
        <Sidebar sessions={sessions} current={current} busy={busy} start={start} changeUser={changeUser}
          remove={remove} select={id => { setWorkspace(w => ({ ...w, active: id })); close(); }}
          send={send} close={close} />
      </aside>
      <Conversation mode={mode} session={current} selected={selected} inspect={inspect}
        busy={busy} send={send} cancel={() => running.current.get(active)?.abort()}
        draft={drafts[active] ?? ""} write={value => setDrafts(d => ({ ...d, [active]: value }))}/>
      <aside ref={Right} aria-label="单轮观测" className={"inspector " + (panel === "right" ? "open" : "")}>
        <Inspector turn={selected} number={selected ? current.turns.indexOf(selected) + 1 : 0} close={close}/>
      </aside>
    </div>
  </div>;
}

const root = createRoot(document.getElementById("root")!);
void initialWorkspace().then(({ workspace, writable }) => {
  root.render(<StrictMode><App initial={workspace} writable={writable}/></StrictMode>);
});
