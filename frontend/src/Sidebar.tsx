import { useState } from "react";
import { HeartPulse, ChevronsUp, ShieldCheck, BookOpenText, Pill, Network, Plus,
  MessageSquareText, Trash2, PencilLine, UserRound, ArrowUpRight, Zap, Clock3 } from "lucide-react";
import { CloseButton, CopyButton, Modal } from "./controls";
import { lengthOf } from "./api";
import { scenarios } from "./mock";
import type { Session } from "./store";

const testIcons = [HeartPulse, ChevronsUp, ShieldCheck, BookOpenText, Pill, Network];

type Props = {
  sessions: Session[]; current: Session; busy: boolean;
  start: (user?: string) => void; select: (id: string) => void;
  remove: (id: string) => void; changeUser: (user: string) => void;
  send: (message: string) => void; close: () => void;
};

export function Sidebar({ sessions, current, start, select, remove, changeUser, send, close, busy }: Props) {
  const [deleting, setDeleting] = useState<Session | null>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const invalid = !draft.trim() || lengthOf(draft.trim()) > 128;
  return <>
    <div className="side-scroll">
      <div className="flex items-center gap-2">
        <button className="primary new-session" onClick={() => start()}><Plus size={18} />新建会话</button>
        <CloseButton close={close} />
      </div>
      <section className="history">
        <h2 className="side-label"><Clock3 size={15}/>最近会话<span>{sessions.length}</span></h2>
        <div className="session-list">
          {sessions.map(s => <div key={s.id} className={"session-row " + (s.id === current.id ? "current" : "")}>
            <button className="session-btn" aria-current={s.id === current.id} title={s.title} onClick={() => select(s.id)}>
              <MessageSquareText size={16}/><span className="truncate">{s.title}</span>
            </button>
            <button className="icon-btn delete-session" aria-label={"删除会话：" + s.title} onClick={() => setDeleting(s)}>
              <Trash2 size={14}/>
            </button>
          </div>)}
        </div>
      </section>
      <section className="scenarios">
        <h2 className="side-label"><Zap size={16}/>快捷测试<span>6</span></h2>
        <div className="scenario-grid">
          {scenarios.map(([label, query], i) => {
            const Icon = testIcons[i];
            return <button type="button" className={"scenario scenario-" + i} key={label} disabled={busy}
              onClick={() => send(query)} title={query} aria-label={label + "：" + query}>
              <Icon size={16}/><span>{label}</span><ArrowUpRight className="shortcut-arrow" size={14}/>
            </button>;
          })}
        </div>
      </section>
    </div>
    <div className="identity">
      <button className="profile" aria-label="编辑 user_id" title="编辑用户 ID"
        onClick={() => { setDraft(current.user); setEditing(true); }}>
        <span className="user-icon"><UserRound size={18}/></span>
        <span className="min-w-0 flex-1"><small>用户 ID</small><strong className="truncate">{current.user}</strong></span>
        <PencilLine size={15}/>
      </button>
      <div className="session-id">会话 ID <span title={current.id}>{current.id.slice(0, 8)}…</span>
        <CopyButton label="复制会话 ID" value={current.id}/></div>
    </div>
    {deleting && <Modal title="删除会话？" close={() => setDeleting(null)}>
      <p>将从此浏览器移除「{deleting.title}」及其全部消息，无法恢复。此操作不会删除后端记录。</p>
      <div className="actions"><button onClick={() => setDeleting(null)}>取消</button>
        <button className="danger" onClick={() => { remove(deleting.id); setDeleting(null); }}>确认删除</button></div>
    </Modal>}
    {editing && <Modal title="编辑用户 ID" close={() => setEditing(false)}>
      <form onSubmit={e => {
        e.preventDefault();
        if (invalid) return;
        changeUser(draft.trim()); setEditing(false);
      }}>
        <label htmlFor="user-id">user_id · 1–128 个字符</label>
        <input autoFocus id="user-id" value={draft} onChange={e => setDraft(e.target.value)} />
        <p>请使用匿名标识。已有对话时，更换用户会新建会话，原会话仍然保留。</p>
        <div className="actions"><button type="button" onClick={() => setEditing(false)}>取消</button>
          <button type="submit" className="primary" disabled={invalid}>保存</button></div>
      </form>
    </Modal>}
  </>;
}
