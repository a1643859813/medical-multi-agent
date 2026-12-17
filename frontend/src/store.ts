import { isChat, isObject, isVisualExtraction, type ChatResponse, type Failure, type Mode, type VisualExtraction } from "./api";
import { mockChat, mockTitles, scenarios } from "./mock";

export type Turn = {
  id: string;
  message: string;
  at: number;
  mode: Mode;
  ms?: number;
  response?: ChatResponse;
  error?: Failure;
  attachmentLabel?: string;
  visual?: VisualExtraction;
};
export type Session = { id: string; user: string; turns: Turn[]; title: string };
export type Workspace = { mode: Mode; active: string; sessions: Session[] };
export const storageKey = "zhimai.workbench.v1";

export function createSession(user: string): Session {
  return { id: crypto.randomUUID(), user, title: "新会话", turns: [] };
}

function blank(): Workspace {
  const session = createSession("demo_user");
  return { mode: "mock", active: session.id, sessions: [session] };
}

export function titleOf(message: string) {
  const index = scenarios.findIndex(s => s[1] === message);
  return mockTitles[index] ?? Array.from(message.replace(/\s+/g, " ")).slice(0, 34).join("");
}

const validMode = (m: unknown): m is Mode => m === "live" || m === "mock";

function validTurn(t: unknown): t is Turn {
  return isObject(t) && typeof t.id === "string" && typeof t.message === "string" &&
    validMode(t.mode) && typeof t.at === "number" && Number.isFinite(t.at) &&
    (t.ms === undefined || typeof t.ms === "number") &&
    (t.attachmentLabel === undefined || typeof t.attachmentLabel === "string") &&
    (t.visual === undefined || isVisualExtraction(t.visual)) &&
    (t.response === undefined || isChat(t.response)) &&
    (t.error === undefined || (isObject(t.error) && typeof t.error.message === "string" &&
      typeof t.error.code === "string" && typeof t.error.request_id === "string"));
}

export function restore(raw: string): Workspace | null {
  const w: unknown = JSON.parse(raw);
  if (!isObject(w) || !validMode(w.mode) || !Array.isArray(w.sessions) || !w.sessions.length)
    return null;
  const sessions: Session[] = [];
  for (const s of w.sessions) {
    if (!isObject(s) || typeof s.id !== "string" || !s.id.trim() || s.id.length > 128 ||
        typeof s.user !== "string" || !s.user.trim() || Array.from(s.user).length > 128 ||
        typeof s.title !== "string" || !Array.isArray(s.turns) || !s.turns.every(validTurn))
      return null;
    const turns: Turn[] = s.turns;
    sessions.push({ id: s.id, title: s.title, user: s.user, turns: turns.map(t =>
      t.response || t.error ? t : { ...t, error: interrupted() }) });
  }
  return {
    sessions, mode: w.mode,
    active: sessions.find(s => s.id === w.active)?.id ?? sessions[0].id,
  };
}

export function interrupted(): Failure {
  return { code: "INTERRUPTED", message: "本次请求已中断，可手动重试。", request_id: "" };
}

// Real measured mock round trips, never sent to the API. No samples after a user clears history.
export async function initialWorkspace() {
  try {
    const raw = localStorage.getItem(storageKey);
    if (raw !== null) {
      const saved = restore(raw);
      if (saved) return { workspace: saved, writable: true };
      return { workspace: blank(), writable: false };
    }
  } catch { return { workspace: blank(), writable: false }; }

  const sessions = await Promise.all([5, 4, 2].map(async index => {
    const s = createSession("demo_user");
    const message = scenarios[index][1];
    const start = performance.now();
    const response = await mockChat(message);
    s.title = titleOf(message);
    s.turns.push({ id: crypto.randomUUID(), mode: "mock", message, at: Date.now(),
      response, ms: Math.round(performance.now() - start) });
    return s;
  }));
  const workspace: Workspace = { mode: "mock", sessions, active: sessions[0].id };
  return { workspace, writable: true };
}
