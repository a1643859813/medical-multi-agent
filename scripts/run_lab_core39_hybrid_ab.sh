#!/usr/bin/env bash
# Lab Reproduction Script: Real core39 (2,605-chunk text-embedding-v4 FAISS)
# Dense vs BM25 vs Hybrid (RRF k=60) A/B/C Evaluation.
#
# Usage (from repository root on lab server):
#   bash scripts/run_lab_core39_hybrid_ab.sh
#
# Optional environment overrides:
#   INDEX_DIR=data/rag/index/embedding_v4_core39_faiss
#   CACHE_PATH=data/rag/cache/text_embedding_v4_1024.sqlite3
#   EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
#   EMBEDDING_MODEL=text-embedding-v4
#   EMBEDDING_API_KEY_ENV=DASHSCOPE_API_KEY
#   RRF_K=60
#   RUN_LIVE_COLLOQUIAL=1   # Set to 0 to run colloquial set in cache-only mode

set -euo pipefail

INDEX_DIR="${INDEX_DIR:-data/rag/index/embedding_v4_core39_faiss}"
CACHE_PATH="${CACHE_PATH:-data/rag/cache/text_embedding_v4_1024.sqlite3}"
EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-text-embedding-v4}"
EMBEDDING_API_KEY_ENV="${EMBEDDING_API_KEY_ENV:-DASHSCOPE_API_KEY}"
EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"
RRF_K="${RRF_K:-60}"
RUN_LIVE_COLLOQUIAL="${RUN_LIVE_COLLOQUIAL:-1}"

if [[ ! -d "${INDEX_DIR}" ]]; then
  echo "[ERROR] Persisted core39 FAISS index not found at: ${INDEX_DIR}" >&2
  exit 1
fi

if [[ ! -f "${CACHE_PATH}" ]]; then
  echo "[WARN] Embedding SQLite cache not found at: ${CACHE_PATH}" >&2
fi

echo "=== [1/2] Core39 Formal 88 Cases (cache-only, zero API cost) ==="
python -m evaluation.hybrid_retrieval_eval \
  --mode external \
  --index-dir "${INDEX_DIR}" \
  --cases evaluation/datasets/chunking_core39_cases.jsonl \
  --embedding-base-url "${EMBEDDING_BASE_URL}" \
  --embedding-model "${EMBEDDING_MODEL}" \
  --embedding-api-key-env "${EMBEDDING_API_KEY_ENV}" \
  --embedding-cache-path "${CACHE_PATH}" \
  --embedding-dimensions "${EMBEDDING_DIM}" \
  --rrf-k "${RRF_K}" \
  --output-dir evaluation/results/agent_upgrade_v1/core39_formal88

echo ""
echo "=== [2/2] Core39 Colloquial / Synonym / Paraphrase 30 Cases ==="
LIVE_FLAG=""
if [[ "${RUN_LIVE_COLLOQUIAL}" == "1" ]]; then
  LIVE_FLAG="--live-embedding"
fi

python -m evaluation.hybrid_retrieval_eval \
  --mode external \
  --index-dir "${INDEX_DIR}" \
  --cases evaluation/datasets/core39_colloquial_eval.jsonl \
  --embedding-base-url "${EMBEDDING_BASE_URL}" \
  --embedding-model "${EMBEDDING_MODEL}" \
  --embedding-api-key-env "${EMBEDDING_API_KEY_ENV}" \
  --embedding-cache-path "${CACHE_PATH}" \
  --embedding-dimensions "${EMBEDDING_DIM}" \
  ${LIVE_FLAG} \
  --rrf-k "${RRF_K}" \
  --output-dir evaluation/results/agent_upgrade_v1/core39_colloquial30

echo ""
echo "[DONE] Reports written to:"
echo "  - evaluation/results/agent_upgrade_v1/core39_formal88/hybrid_retrieval_external.{json,md}"
echo "  - evaluation/results/agent_upgrade_v1/core39_colloquial30/hybrid_retrieval_external.{json,md}"
