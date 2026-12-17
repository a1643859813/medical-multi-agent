import { useEffect, useRef, useState } from "react";
import { failureOf, payload, postChat, postChatStream, postMultimodalChat, type ImageAttachment, type Mode } from "../api";
import { interrupted, type Turn } from "../store";
import { conversationTitle, emptyChat, keyFor, loadLibrary, previewMultimodalReply, previewReply, removeChat, type Visit } from "./data";

// Each source has its own library, conversation IDs, controller set and draft buffer.
export function useConversations(mode: Mode, options: { stream?: boolean } = {}) {
  const useStream = Boolean(options.stream);
  const [{ data, writable }] = useState(() => loadLibrary(mode));
  const [library, setLibrary] = useState(data);
  const { active, sessions } = library;
  const current = sessions.find(s => s.id === active)!;
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [streamStage, setStreamStage] = useState<Record<string, string>>({});
  const [streamPreview, setStreamPreview] = useState<Record<string, string>>({});
  const [notSaved, setNotSaved] = useState(!writable);
  const running = useRef(new Map<string, AbortController>());
  const busy = current.turns.some(t => !t.response && !t.error);

  useEffect(() => {
    if (!writable) return;
    try {
      localStorage.setItem(keyFor(mode), JSON.stringify({ ...library, mode }));
      setNotSaved(false);
    } catch { setNotSaved(true); }
  }, [library, writable, mode]);

  useEffect(() => {
    const controllers = running.current;
    return () => {
      controllers.forEach(c => c.abort());
      controllers.clear();
    };
  }, []);

  function select(id: string) {
    setLibrary(l => l.sessions.some(s => s.id === id) ? { ...l, active: id } : l);
  }

  function start() {
    if (!current.turns.length && !drafts[active]) return;
    const session = emptyChat(current.user);
    setLibrary(l => ({ ...l, active: session.id, sessions: [session, ...l.sessions] }));
  }

  function remove(id: string) {
    running.current.get(id)?.abort();
    running.current.delete(id);
    setDrafts(d => { const next = { ...d }; delete next[id]; return next; });
    setLibrary(l => removeChat(l, id));
  }

  function toggle(id: string) {
    setLibrary(l => ({ ...l, saved: l.saved.includes(id) ?
      l.saved.filter(v => v !== id) : [id, ...l.saved] }));
  }

  function changeCard(turnId: string, card?: Visit) {
    setLibrary(l => ({ ...l, visits: [
      ...(card ? [card] : []), ...l.visits.filter(c => c.turnId !== turnId),
    ] }));
  }

  async function send(value: string, attachment?: ImageAttachment) {
    const message = value.trim() || (attachment ? "请帮我整理并核对这张图片中的医疗信息。" : "");
    if (!message || running.current.has(active)) return;
    const controller = new AbortController();
    running.current.set(active, controller);
    const turn: Turn = {
      id: crypto.randomUUID(),
      mode,
      message,
      at: Date.now(),
      ...(attachment ? { attachmentLabel: attachment.name } : {}),
    };
    setLibrary(l => {
      const s = l.sessions.find(v => v.id === active)!;
      const updated = { ...s, title: s.turns.length ? s.title : conversationTitle(message),
        turns: [...s.turns, turn] };
      return { ...l, sessions: [updated, ...l.sessions.filter(v => v.id !== active)] };
    });
    let result: Partial<Turn>;
    try {
      const input = payload({ message, user_id: current.user, session_id: active });
      if (attachment) {
        const mmResp = mode === "live"
          ? await postMultimodalChat(
              { ...input, image_base64: attachment.base64, image_mime: attachment.mime },
              controller.signal,
            )
          : await previewMultimodalReply(input.message, attachment, controller.signal);
        const { visual_extraction, ...chatResp } = mmResp;
        result = { response: chatResp, visual: visual_extraction };
      } else if (mode === "live" && useStream) {
        let acc = "";
        const response = await postChatStream(input, controller.signal, {
          onStage: (_stage, label) => {
            if (label) setStreamStage(prev => ({ ...prev, [turn.id]: label }));
          },
          onDelta: chunk => {
            acc += chunk;
            setStreamPreview(prev => ({ ...prev, [turn.id]: acc }));
          },
        });
        result = { response };
      } else {
        const response = mode === "live" ? await postChat(input, controller.signal) :
          await previewReply(input.message, controller.signal);
        result = { response };
      }
    } catch (reason) {
      result = { error: controller.signal.aborted ? interrupted() : failureOf(reason) };
    }
    if (running.current.get(active) !== controller) return;
    running.current.delete(active);
    setStreamStage(prev => { const n = { ...prev }; delete n[turn.id]; return n; });
    setStreamPreview(prev => { const n = { ...prev }; delete n[turn.id]; return n; });
    setLibrary(l => ({ ...l, sessions: l.sessions.map(s => s.id !== active ? s : {
      ...s, turns: s.turns.map(t => t.id === turn.id ? { ...turn, ...result } : t),
    }) }));
  }

  return { library, current, mode, busy, notSaved, streamStage, streamPreview, select, start, remove, toggle, changeCard, send,
    stop: () => running.current.get(active)?.abort(),
    draft: drafts[active] ?? "",
    write: (value: string) => setDrafts(d => ({ ...d, [active]: value })),
  };
}

export type Conversations = ReturnType<typeof useConversations>;
