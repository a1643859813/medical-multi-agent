"""CLI smoke test for a persisted local RAG index and MedicalQASkill."""

from __future__ import annotations

import argparse
import json

import agent.model_client as model_api
import agent.schemas as agent_schemas
import agent.skills.medical_qa as medical_qa_api

from .runtime import create_retriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="离线验证持久化RAG工程链路，不评价医学质量")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        first = create_retriever(args.index_dir, args.embedding_model, args.device, args.batch_size)
        first_hits = first.retrieve(args.query, top_k=args.top_k)
        second = create_retriever(args.index_dir, args.embedding_model, args.device, args.batch_size)
        second_hits = second.retrieve(args.query, top_k=args.top_k)
        if [hit.chunk.chunk_id for hit in first_hits] != [hit.chunk.chunk_id for hit in second_hits]:
            raise RuntimeError("reloaded retrieval results are inconsistent")
        client = model_api.MockModelClient(
            model_api.ModelReply(content="已根据本地测试证据生成工程链路演示回答。")
        )
        response = medical_qa_api.MedicalQASkill(
            client, retriever=second, rag_top_k=args.top_k
        ).run(agent_schemas.SkillRequest(
            user_message=args.query,
            user_id="rag-smoke-user",
            session_id="rag-smoke-session",
            route_result=agent_schemas.RouteResult(
                agent_schemas.RouteType.MEDICAL_QA, 1.0, "本地RAG冒烟"
            ),
            safety_result=agent_schemas.SafetyResult(
                True, agent_schemas.RiskLevel.UNKNOWN
            ),
        ))
    except Exception as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__}, ensure_ascii=False))
        return 1
    print(json.dumps({
        "ok": True,
        "retrieved_count": len(first_hits),
        "reload_consistent": True,
        "citation_count": response.metadata.get("citation_count", 0),
        "answer": response.answer,
        "scope": "工程链路验证，不是医学检索效果评测",
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
