import { useRef } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkBreaks from "remark-breaks";
import { visit } from "unist-util-visit";
import type { Root, PhrasingContent } from "mdast";
import { BookOpen, ChevronDown, CircleAlert, Info, TriangleAlert } from "lucide-react";
import { analyze } from "./analysis";
import type { ChatResponse } from "./api";

// Replace citation markers in plain Markdown text nodes, never HTML, code or link URLs.
function citations() {
  return (tree: Root) => {
    visit(tree, "text", (node, index, parent) => {
      if (index == null || !parent || parent.type === "link" || parent.type === "linkReference") return;
      const parts: PhrasingContent[] = [];
      let offset = 0;
      for (const m of node.value.matchAll(/\[(\d{1,4})\]/g)) {
        if (m.index > offset) parts.push({ type: "text", value: node.value.slice(offset, m.index) });
        parts.push({ type: "emphasis", data: { hName: "sup" }, children: [{ type: "text", value: m[1] }] });
        offset = m.index + m[0].length;
      }
      if (!parts.length) return;
      if (offset < node.value.length) parts.push({ type: "text", value: node.value.slice(offset) });
      parent.children.splice(index, 1, ...parts);
      return index + parts.length;
    });
  };
}

const components: Components = {
  a: ({ href, children }) => href && /^https?:\/\//i.test(href)
    ? <a href={href} target="_blank" rel="noreferrer noopener">{children}</a> : <>{children}</>,
  img: () => null,
};

export function Answer({ response, showDisclaimer = true }: { response: ChatResponse; showDisclaimer?: boolean }) {
  const ref = useRef<HTMLDetailsElement>(null);
  const { body, sources, count } = analyze(response.answer);
  function openReferences() {
    if (!ref.current) return;
    ref.current.open = true;
    ref.current.scrollIntoView({ block: "nearest" });
  }
  return <>
    {response.risk_level === "emergency" &&
      <div className="emergency" role="alert"><TriangleAlert size={20} />
        <div><strong>紧急就医警示</strong><p>如症状正在发生，请立即联系当地急救服务。中国大陆请拨打 120。</p></div>
      </div>}
    <div className="prose-answer">
      <Markdown skipHtml remarkPlugins={[remarkBreaks, citations]} components={{
        ...components,
        sup: ({ children }) => <sup>{sources
          ? <button type="button" aria-label={"查看参考资料 " + children} onClick={openReferences}>{children}</button>
          : <span>{children}</span>}</sup>,
      }}>{body}</Markdown>
    </div>
    {sources && <details className="references" ref={ref}>
      <summary><BookOpen size={16} />参考资料{count > 0 && <span className="reference-count">{count}</span>}
        <ChevronDown className="ml-auto" size={16} /></summary>
      <div className="sources">
        <Markdown skipHtml remarkPlugins={[remarkBreaks]} components={components}>{sources}</Markdown>
      </div>
    </details>}
    {showDisclaimer && response.disclaimer && <div className="disclaimer">
      {response.risk_level === "emergency" ? <CircleAlert size={14} /> : <Info size={14} />}
      <span>{response.disclaimer}</span>
    </div>}
  </>;
}
