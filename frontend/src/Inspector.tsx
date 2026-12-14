import { Activity, AlertTriangle, ChevronRight, CircleCheck, CircleDashed, CircleMinus,
  ClipboardList, GitBranch, BookOpen, Timer, Fingerprint, HelpCircle, ScanLine } from "lucide-react";
import { analyze, layers, pipeline, risks, routeName } from "./analysis";
import { CloseButton, CopyButton } from "./controls";
import type { Turn } from "./store";

export function Risk({ value }: { value: string }) {
  return <span title={"risk_level: " + value} className={"risk " + (risks.has(value) ? value : "unknown")}>
    <i/>{risks.get(value) ?? "风险未知"}</span>;
}

function Layer({ label, status }: { label: string; status: string }) {
  const state = status === "急诊拦截" ? "blocked" : status === "跳过" || status === "未公开" ? "muted" : "ok";
  const Icon = state === "blocked" ? AlertTriangle : status === "跳过" ? CircleMinus :
    state === "muted" ? CircleDashed : CircleCheck;
  return <li className={"layer " + state}>
    <Icon size={17}/><span>{label}</span><small>{status}</small>
  </li>;
}

export function Inspector({ turn, number, close }: { turn?: Turn; number: number; close: () => void }) {
  const data = turn?.response;
  const { codes, count } = analyze(data?.answer ?? "");
  const states = turn && data ? pipeline(turn.mode, data) : [];
  const demo = turn?.mode === "mock";
  const id = data?.request_id || turn?.error?.request_id;
  return <>
    <div className="panel-title">
      <Activity size={19}/><h2>单轮观测</h2>
      {number > 0 && <span className="round-no">第 {number} 轮</span>}
      <CloseButton close={close}/>
    </div>
    <div className="inspector-body">
      {!turn ? <div className="quiet"><ScanLine size={30}/>发送问题后，在这里查看该轮的路由、风险和引用。</div> :
      <>
        <section className="observation">
          <h3>请求详情<span className="microtag">{demo ? "MOCK" : "LIVE"}</span></h3>
          <div className="field-block"><label><Fingerprint size={15}/>请求 ID</label>
            <div className="request-line">
              <code title={id}>{id || "—"}</code>{id && <CopyButton value={id} label="复制请求 ID"/>}
            </div>
          </div>
          <div className="field"><label><GitBranch size={15}/>路由</label>
            <div className="route">{data ? <>{routeName(data.route)}<code>{data.route}</code></> : "—"}</div>
          </div>
          <div className="field"><label><AlertTriangle size={15}/>风险等级</label>
            {data ? <Risk value={data.risk_level} /> : "—"}</div>
          <div className="field"><label title="浏览器发起请求到解析完成的总时间"><Timer size={15}/>端到端耗时</label>
            <b className="latency">{turn.ms == null ? "—" : <>{turn.ms.toLocaleString("en-US")} <small>ms</small></>}</b>
          </div>
          {turn.error && <p className="error-code">{turn.error.code}</p>}
        </section>
        <section className="observation">
          <h3>回答解析</h3>
          <div className="field"><label><ClipboardList size={15}/>ICD-10 编码</label>
            <div className="code-tags">{codes.length ? codes.map(c => <code key={c}>{c}</code>) : "—"}</div>
          </div>
          <div className="field"><label><BookOpen size={15}/>参考引用</label><b>{data ? count + " 条" : "—"}</b></div>
        </section>
        <section className="observation pipeline">
          <h3>安全流水线<span className="microtag">{demo ? "模拟" : "流程示意"}</span></h3>
          <ol>{layers.map((layer, i) => <Layer key={layer} label={layer} status={states[i] ?? "未公开"}/>)}</ol>
          <p className="hint"><HelpCircle size={14}/>{demo
            ? "离线演示展示模拟步骤，耗时由浏览器实测。"
            : "接口不返回内部执行轨迹。路由来自响应，其余步骤不可观测。"}</p>
        </section>
      </>}
      <button type="button" className="return-chat" onClick={close}>返回对话<ChevronRight size={15}/></button>
    </div>
  </>;
}
