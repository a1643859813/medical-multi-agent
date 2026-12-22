#!/usr/bin/env bash
# Lab Reproduction Script: Refusal Gate V1 (legacy) vs Gate V2 (scale-invariant)
# side-by-side comparison on real core39 (2,605-chunk text-embedding-v4 FAISS).
# RRF k=60 is untouched; results go to a NEW directory without overwriting history.
#
# Usage:
#   bash scripts/run_lab_core39_gate_v2_ab.sh

set -euo pipefail

INDEX_DIR="${INDEX_DIR:-/home/lab1523-1-1/chatglm-med-full/data/rag/index/embedding_v4_core39_faiss}"
CACHE_PATH="${CACHE_PATH:-/home/lab1523-1-1/chatglm-med-full/data/rag/cache/text_embedding_v4_1024.sqlite3}"
EMBEDDING_BASE_URL="${EMBEDDING_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-text-embedding-v4}"
EMBEDDING_API_KEY_ENV="${EMBEDDING_API_KEY_ENV:-DASHSCOPE_API_KEY}"
EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"
RRF_K="${RRF_K:-60}"
RUN_LIVE_UNSEEN="${RUN_LIVE_UNSEEN:-1}"

echo "=== [1/2] Core39 Colloquial 30 (cache-only, 0 API calls) — Gate V1 vs V2 ==="
python -m evaluation.hybrid_retrieval_eval \
  --mode external \
  --index-dir "${INDEX_DIR}" \
  --cases evaluation/datasets/core39_colloquial_eval.jsonl \
  --embedding-base-url "${EMBEDDING_BASE_URL}" \
  --embedding-model "${EMBEDDING_MODEL}" \
  --embedding-api-key-env "${EMBEDDING_API_KEY_ENV}" \
  --embedding-cache-path "${CACHE_PATH}" \
  --embedding-dimensions "${EMBEDDING_DIM}" \
  --rrf-k "${RRF_K}" \
  --gate-version both \
  --output-dir evaluation/results/agent_upgrade_v1/gate_v2_ab/core39_colloquial30

echo ""
echo "=== [2/2] Core39 Unseen Refusal Test 24 (16 answerable + 8 unanswerable) — Gate V1 vs V2 ==="
LIVE_FLAG=""
if [[ "${RUN_LIVE_UNSEEN}" == "1" ]]; then
  LIVE_FLAG="--live-embedding"
fi

python -m evaluation.hybrid_retrieval_eval \
  --mode external \
  --index-dir "${INDEX_DIR}" \
  --cases evaluation/datasets/core39_refusal_unseen_test.jsonl \
  --embedding-base-url "${EMBEDDING_BASE_URL}" \
  --embedding-model "${EMBEDDING_MODEL}" \
  --embedding-api-key-env "${EMBEDDING_API_KEY_ENV}" \
  --embedding-cache-path "${CACHE_PATH}" \
  --embedding-dimensions "${EMBEDDING_DIM}" \
  ${LIVE_FLAG} \
  --rrf-k "${RRF_K}" \
  --gate-version both \
  --output-dir evaluation/results/agent_upgrade_v1/gate_v2_ab/core39_unseen24

echo ""
echo "[DONE] Gate V1 vs V2 reports written to:"
echo "  - evaluation/results/agent_upgrade_v1/gate_v2_ab/core39_colloquial30/hybrid_retrieval_external_gate_both.md"
echo "  - evaluation/results/agent_upgrade_v1/gate_v2_ab/core39_unseen24/hybrid_retrieval_external_gate_both.md"
