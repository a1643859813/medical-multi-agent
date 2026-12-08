"""Build deterministic traceable coverage cases; not expert medical labels."""
from __future__ import annotations
import json, re
from pathlib import Path
from .chunking_benchmark import load_benchmark_cases, load_chunk_set, normalize_evidence_text

def _terms(text: str):
    value=normalize_evidence_text(text)
    chinese="".join(re.findall(r"[\u3400-\u9fff]+",value))
    if len(chinese)<24 or "参考文献" in chinese: return None
    first=chinese[4:12]; second=chinese[len(chinese)//2:len(chinese)//2+8]
    return (first,second) if first!=second else None

def build(root: Path) -> list[dict]:
    existing=[{"case_id":x.case_id,"query":x.query,"expected_doc_id":x.expected_doc_id,"evidence_terms":list(x.evidence_terms)} for x in load_benchmark_cases(root/"evaluation/datasets/chunking_pilot_cases.jsonl")]
    covered={x["expected_doc_id"] for x in existing}
    baseline=load_chunk_set(root/"data/rag/chunks/baseline/core39_default/baseline_chunks.jsonl")
    semantic=load_chunk_set(root/"data/rag/chunks/semantic/embedding_v4_core39/semantic_chunks.jsonl")
    by_base={}; by_sem={}
    for x in baseline: by_base.setdefault(x.doc_id,[]).append(x)
    for x in semantic: by_sem.setdefault(x.doc_id,[]).append(x)
    rows=list(existing); serial=1
    for doc_id in sorted(set(by_sem)-covered):
        candidates=[]
        for sem in by_sem[doc_id]:
            for base in by_base[doc_id]:
                start=max(sem.char_start,base.char_start); end=min(sem.char_end,base.char_end)
                if end-start<80: continue
                fragment=sem.text[start-sem.char_start:end-sem.char_start]
                terms=_terms(fragment)
                if terms and all(normalize_evidence_text(t) in normalize_evidence_text(base.text) for t in terms):
                    candidates.append((sem.chunk_index,sem.title,terms)); break
        chosen=[]
        for candidate in candidates:
            if candidate[2] not in {x[2] for x in chosen}: chosen.append(candidate)
            if len(chosen)==2: break
        if len(chosen)==1: chosen.append(chosen[0])
        if len(chosen)<2: raise RuntimeError(f"not enough traceable coverage candidates: {doc_id}")
        for local_index,(_,title,terms) in enumerate(chosen):
            question = f"《{title}》中“{terms[0]}”与“{terms[1]}”相关内容是什么？" if local_index == 0 else f"《{title}》如何同时说明“{terms[0]}”和“{terms[1]}”？"
            rows.append({"case_id":f"core_cov_{serial:03d}","query":question,"expected_doc_id":doc_id,"evidence_terms":list(terms)})
            serial+=1
    return rows

def main():
    root=Path.cwd().resolve(); rows=build(root); target=root/"evaluation/datasets/chunking_core39_cases.jsonl"
    target.write_text("".join(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n" for x in rows),encoding="utf-8")
    print(f"[done] cases={len(rows)} documents={len({x['expected_doc_id'] for x in rows})}")
if __name__=="__main__": main()
