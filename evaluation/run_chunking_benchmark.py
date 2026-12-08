"""Run a local-only A/B retrieval benchmark for baseline and hybrid chunks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from rag.embeddings import DeterministicHashEmbedder, SentenceTransformerEmbedder

from .chunking_benchmark import load_benchmark_cases, load_chunk_set, run_ab_benchmark


def _resolve_input(root: Path, raw: str, label: str) -> Path:
    path = Path(raw)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved.name}")
    return resolved


def _resolve_output(root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("output must be a safe project-relative path")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError("output must be a safe project-relative path") from None
    return resolved


def _atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--hybrid", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("hash", "sentence-transformer"), required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--hash-dimension", type=int, default=256)
    return parser


def main(argv: Sequence[str] | None = None, *, project_root: str | Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(project_root or Path.cwd()).resolve()
    baseline_path = _resolve_input(root, args.baseline, "baseline chunk set")
    hybrid_path = _resolve_input(root, args.hybrid, "hybrid chunk set")
    cases_path = _resolve_input(root, args.cases, "benchmark cases")
    output_path = _resolve_output(root, args.output)

    if args.backend == "hash":
        if args.model_path is not None:
            raise ValueError("model-path is not accepted for hash backend")
        embedder = DeterministicHashEmbedder(dimension=args.hash_dimension)
    else:
        if not args.model_path:
            raise ValueError("model-path is required for sentence-transformer backend")
        model_path = Path(args.model_path)
        resolved_model = (
            model_path if model_path.is_absolute() else root / model_path
        ).resolve()
        if not resolved_model.is_dir():
            raise ValueError("model-path must reference an existing local model directory")
        embedder = SentenceTransformerEmbedder(
            str(resolved_model),
            device=args.device,
            batch_size=args.batch_size,
            normalize_embeddings=True,
        )

    report = run_ab_benchmark(
        baseline_chunks=load_chunk_set(baseline_path),
        hybrid_chunks=load_chunk_set(hybrid_path),
        cases=load_benchmark_cases(cases_path),
        embedder=embedder,
        top_k=args.top_k,
    )
    _atomic_write(output_path, report)
    print(
        f"[done] label={report['evidence_label']} "
        f"baseline_chunks={report['systems']['baseline']['chunk_count']} "
        f"hybrid_chunks={report['systems']['hybrid']['chunk_count']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
