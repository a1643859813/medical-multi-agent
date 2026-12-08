"""Run a cached real-API retrieval A/B for baseline and semantic chunks."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Sequence
from rag.api_embeddings import OpenAICompatibleEmbedder
from rag.run_semantic_chunking import load_env_file
from rag.semantic_chunker import SemanticChunkingConfig
from .chunking_benchmark import load_benchmark_cases, load_chunk_set, run_ab_benchmark
from .run_chunking_benchmark import _atomic_write, _resolve_input, _resolve_output

def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","semantic","cases","api-config","cache","output"): p.add_argument(f"--{name}",required=True)
    p.add_argument("--env-file",default=".env"); p.add_argument("--top-k",type=int,default=5)
    return p

def main(argv:Sequence[str]|None=None,*,project_root:str|Path|None=None)->int:
    args=build_parser().parse_args(argv); root=Path(project_root or Path.cwd()).resolve()
    baseline=_resolve_input(root,args.baseline,"baseline"); semantic=_resolve_input(root,args.semantic,"semantic")
    cases=_resolve_input(root,args.cases,"cases"); config_path=_resolve_input(root,args.api_config,"api_config")
    cache=_resolve_output(root,args.cache); output=_resolve_output(root,args.output)
    config=SemanticChunkingConfig.from_json(config_path); load_env_file(root/args.env_file,config.api_key_env)
    embedder=OpenAICompatibleEmbedder(base_url=config.base_url,model=config.model,api_key_env=config.api_key_env,
        dimensions=config.embedding_dimensions,batch_size=config.embedding_batch_size,
        timeout_seconds=config.timeout_seconds,max_retries=config.max_retries,cache_path=cache)
    report=run_ab_benchmark(baseline_chunks=load_chunk_set(baseline),hybrid_chunks=load_chunk_set(semantic),
        cases=load_benchmark_cases(cases),embedder=embedder,top_k=args.top_k)
    report["evidence_label"]=embedder.evidence_label; report["systems"]["semantic"]=report["systems"].pop("hybrid")
    report["systems"]["semantic"]["name"]="semantic"
    report.update({"api_calls":embedder.api_calls,"cache_hits":embedder.cache_hits,"cache_writes":embedder.cache_writes,"medical_quality_claim":False})
    _atomic_write(output,report); print(f"[done] baseline={report['systems']['baseline']['chunk_count']} semantic={report['systems']['semantic']['chunk_count']} api_calls={embedder.api_calls}",flush=True)
    return 0

if __name__=="__main__": raise SystemExit(main())
