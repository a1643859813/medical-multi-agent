import { useEffect, useRef, useState } from "react";
import {
  Check, Clipboard, Copy, FlaskConical, Radio, RefreshCw, Menu, PanelRight, X,
} from "lucide-react";
import { probe, type Mode, type Status } from "./api";

export function CopyButton({ value, label }: { value: string; label: string }) {
  const [state, setState] = useState<"ok" | "error" | null>(null);
  useEffect(() => {
    if (!state) return;
    const timer = setTimeout(() => setState(null), 1800);
    return () => clearTimeout(timer);
  }, [state]);
  return <button type="button" title={label} aria-label={label} className="icon-btn copy"
    onClick={async () => {
      try { await navigator.clipboard.writeText(value); setState("ok"); }
      catch { setState("error"); }
    }}>
    {state === "ok" ? <Check size={16} /> : label.includes("ID") ? <Copy size={14} /> : <Clipboard size={16} />}
    {state && <span role="status">{state === "ok" ? "已复制" : "请手动复制"}</span>}
  </button>;
}

function Health({ mode }: { mode: Mode }) {
  const mock = mode === "mock";
  const [status, setStatus] = useState<Status | null>(mock ? { online: true, ready: true, rag: true } : null);
  const [loading, setLoading] = useState(false);
  const [tick, setTick] = useState(0);
  const [checked, setChecked] = useState("");
  useEffect(() => {
    let pending: AbortController | undefined;
    let timer: number | undefined;
    async function refresh() {
      pending?.abort();
      const controller = new AbortController();
      pending = controller;
      setLoading(true);
      if (mock) {
        timer = window.setTimeout(() => {
          setStatus({ online: true, ready: true, rag: true });
          setLoading(false);
          setChecked(new Date().toLocaleTimeString("zh-CN", { hour12: false }));
        }, 350);
      } else {
        const result = await probe(controller.signal);
        if (controller.signal.aborted) return;
        setStatus(result);
        setLoading(false);
        setChecked(new Date().toLocaleTimeString("zh-CN", { hour12: false }));
      }
    }
    void refresh();
    const interval = mock ? undefined : window.setInterval(refresh, 30000);
    return () => { clearInterval(interval); clearTimeout(timer); pending?.abort(); };
  }, [mock, tick]);
  const online = status?.online;
  return <div className="health flex items-center" role="status" title={(mock ? "模拟状态" : "实时探测") + " · " + checked}>
    <span className="health-item"><i className={online ? (status?.ready ? "green" : "amber") : status ? "red" : ""} />
      {!status ? "探测中" : mock ? "模拟在线" : !online ? "后端离线" : status.ready ? "后端在线" : "在线 · 未就绪"}</span>
    <span className="health-item"><i className={status?.rag ? "green" : status?.rag === false ? "amber" : ""} />
      RAG {status?.rag == null ? "未知" : status.rag ? "已就绪" : "未初始化"}</span>
    <button type="button" className="icon-btn" aria-label="刷新服务状态" title={"刷新服务状态 · " + checked}
      disabled={loading} onClick={() => setTick(v => v + 1)}>
      <RefreshCw size={15} className={loading ? "animate-spin" : ""} />
    </button>
  </div>;
}

export function Header({ mode, change, open }: {
  mode: Mode; change: (m: Mode) => void; open: (p: "left" | "right") => void;
}) {
  return <header className="topbar">
    <button type="button" aria-label="打开会话与测试" className="icon-btn open-left" onClick={() => open("left")}><Menu size={20}/></button>
    <div className="brand flex items-center"><img src="/mark.svg" alt="" width="34" height="34"/>
      <h1>知脉</h1><span className="brand-divider" /><span className="brand-sub">医疗问答工作台</span>
      <a href="/" className="home-link" title="切换到患者专注问答版">患者版</a>
    </div>
    <Health key={mode} mode={mode} />
    <div className="switch flex" role="group" aria-label="数据来源">
      <button type="button" aria-pressed={mode === "live"} title="实时后端 (Live)" onClick={() => change("live")}>
        <Radio size={15} />实时后端</button>
      <button type="button" aria-pressed={mode === "mock"} title="离线演示 (Mock)" onClick={() => change("mock")}>
        <FlaskConical size={15} />离线演示</button>
    </div>
    <button type="button" aria-label="打开单轮观测" className="icon-btn open-right" onClick={() => open("right")}><PanelRight size={19}/></button>
  </header>;
}

export function CloseButton({ close }: { close: () => void }) {
  return <button type="button" className="icon-btn close" onClick={close} aria-label="关闭侧栏"><X size={19}/></button>;
}

export function Modal({ children, title, close }: { children: React.ReactNode; title: string; close: () => void }) {
  const el = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = el.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog className="modal" ref={el} onCancel={close} aria-label={title}
    onClick={e => { if (e.target === el.current) close(); }}>
    <div><div className="flex items-center justify-between gap-4"><h2>{title}</h2>
      <button className="icon-btn" onClick={close} aria-label="关闭窗口"><X size={18}/></button></div>
      {children}
    </div>
  </dialog>;
}
