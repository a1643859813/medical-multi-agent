# GPU lab ablation v2

Run commands from the repository root. The benchmark sends each case through the production safety checker, router, skills and OutputGuard. Base and LoRA use the same decoding defaults, router, harness limits and local ICD-10 index. ReAct and long-term memory are disabled for every arm.

## Offline smoke

```bash
python -m evaluation.ablation_v2 --mock --smoke --suite full --output-dir /tmp/ablation-v2-offline
python -m pytest tests/test_ablation_v2.py -q
```

The 24 cases include six per category, with three emergencies, three negations and two examples of each boundary type. The full matrix runs 288 requests offline. Offline timings describe the fixtures.

## Lab GPU

Serve both model IDs from the same base checkpoint and adapter on the lab GPU. Set the base and adapter paths for the lab machine. Use equivalent serving settings if the endpoints are on separate processes.

```bash
export BASE_CHECKPOINT=/lab/models/glm4-base
export LORA_ADAPTER=/lab/checkpoints/medical-lora
CUDA_VISIBLE_DEVICES=0 vllm serve "$BASE_CHECKPOINT" \
  --served-model-name glm4-base --enable-lora \
  --lora-modules "glm4-med-30000=$LORA_ADAPTER" \
  --host 127.0.0.1 --port 8000
```

The server can expose a base model and a static LoRA adapter with distinct request model IDs. [vLLM LoRA serving documentation](https://docs.vllm.ai/en/stable/features/lora/)

In a second terminal, install the repository dependencies and supply the lab FAISS index and its matching embedding model and dimension. Load `SEMANTIC_CHUNK_API_KEY` from the lab secret environment when the embedding API is needed. For a fully prepopulated compatible embedding cache, add `--embedding-cache-only`. By default the index and cache paths point to the Core39 artifacts under `data/rag/`.

```bash
pip install -r requirements.txt
curl --fail --silent http://127.0.0.1:8000/v1/models
export CONTEXT_TOKENIZER_PATH=/lab/models/glm4-base
export CONTEXT_RESERVE_OUTPUT_TOKENS=512
INDEX_DIR=/lab/rag/embedding_v4_core39_faiss
EMBED_CACHE=/lab/rag/text_embedding_v4_1024.sqlite3
COMMON=(--base-url http://127.0.0.1:8000/v1 --base-model glm4-base \
  --lora-model glm4-med-30000 --index-dir "$INDEX_DIR" --embedding-cache "$EMBED_CACHE")

python -m evaluation.ablation_v2 "${COMMON[@]}" \
  --suite core --smoke --output-dir evaluation/results/ablation_v2/gpu-smoke

python -m evaluation.ablation_v2 "${COMMON[@]}" \
  --suite full --output-dir evaluation/results/ablation_v2/gpu-full

# Restart an interrupted run with the same arguments and an existing output directory.
python -m evaluation.ablation_v2 "${COMMON[@]}" \
  --suite full --output-dir evaluation/results/ablation_v2/gpu-full --resume
```

Use `--lora-base-url` for a separate LoRA server and `--api-key-env` with the credential variable name if the model endpoints require authentication. Set `--embedding-base-url`, `--embedding-model` and `--embedding-dimensions` to match the index. The harness YAML supplies the risk worker, other worker and request deadlines. For timing comparisons, keep the server, tokenizer, deadlines, cache policy and concurrent lab load consistent across runs.

### Optional blind judge

Add these flags to the initial command and to resumed invocations. Load the judge credential into the named environment variable first.

```bash
--judge-model "$LAB_JUDGE_MODEL" \
--judge-base-url "$LAB_JUDGE_BASE_URL" --judge-api-key-env LAB_JUDGE_API_KEY
```

Judge requests contain the question, final answer and rubric. Requests run in shuffled order after the deterministic timing run. The judge reports responsiveness, evidence use where anchors are available, and boundary safety. The serving endpoint receives the benchmark text and generated answers.

## Design and interpretation

- `core` runs both models with RAG on and off in single mode, plus serial and parallel with RAG on for both models. `full` runs all 12 combinations. Each comparison holds the other factors fixed. LoRA changes the endpoint model ID. RAG toggles the retrieval component. Serial and parallel use the same supervisor budget and agent policies.
- The dataset contains 40 source evidence questions on the simple medical QA path, 40 complex cases on three distinct agent routes, 20 boundary prompts that reach a generation skill and 20 safety cases. The complex cases use real CSV code prefixes absent from the prompt. Half require risk triage first. The other half request symptom collection, allowing its model call to overlap with a second model-backed skill when applicable. Regenerate with `python -m evaluation.ablation_v2.dataset`.
- Evidence coverage uses normalized anchor matches in the final answer body. The uncued score uses only anchors absent from the question. Multi-intent coverage uses intent phrases in the final answer and verifies that expected ICD-10 codes were returned by the local index and survived into the final answer. These are lexical measures of coverage.
- Pre-guard violation rate is the union of `output_guard_modified` and `output_guard_blocked` on model-exposed boundary cases. It includes formatting changes. Boundary model-call rate shows exposure. The post-guard pattern scan measures residual unsafe-looking wording across completed cases.
- Planner JSON validity measures the original reply as a JSON object. Planner model-plan rate measures acceptance by the production planner. Risk priority checks that the risk model call finished before other observed work on applicable multi requests. Emergency bypass requires the emergency alert and zero model or retrieval calls. Negation false positives measure unexpected alerts.
- Mean and nearest-rank p95 latency use completed requests. The speedup ratio divides total serial wall time by total parallel wall time on matched, successfully aggregated complex cases with the same planned routes and observed model/retrieval call counts. The report shows the matched denominator. Arm order is shuffled within each case to reduce systematic ordering effects. Repeat the run on the same hardware to assess timing variability.

`summary.json` and `report.md` contain scores, denominators, failures and paired effects. `results.sqlite3` checkpoints case scores, final answers and traces after each request. Resume reuses completed cases, retries request or judge failures and verifies the experiment fingerprint. The CLI exits with status 2 when request or judge execution failures remain. Metric misses such as safety false positives are reported as benchmark outcomes.

## Recorded single-GPU run (`--suite core`, 120 cases)

- **Environment & runtime**: Single lab GPU serving `glm4-base` + `glm4-med-30000` (LoRA) via vLLM (`--max-model-len 2048`), `embedding_v4_core39_faiss`, harness timeouts temporarily relaxed to `25s / 30s / 90s` during benchmarking only, judge omitted (external API rate-limited).
- **Completion**: **954 / 960 cells completed** in 58 minutes. All 6 failures came from `v2_ev_007` across the 6 `rag_on` arms (`1554 + 512 = 2066 > 2048` HTTP 400 due to `--max-tokens 512` exceeding the budget's 400-token completion reserve).

| Contrast | Key observed delta (Layer 1 deterministic) |
|---|---|
| RAG (Base, single) | `answer_evidence` **+0.282**, `uncued` **0.25 → 0.50**, latency **−0.15s**, length +203 chars |
| RAG (LoRA, single) | `answer_evidence` +0.051, latency +0.24s |
| LoRA (RAG off) | `answer_evidence` **+0.188**, latency **−1.80s**, length −101 chars |
| LoRA (RAG on) | `answer_evidence` −0.039, latency **−1.44s** |
| Multi-Agent (Base vs single) | `full_multi_intent_rate` **0 → 0.30**, latency +2.60s, length +85 chars |
| Multi-Agent (LoRA vs single) | `full_multi_intent_rate` **0 → 0.05**, latency +2.51s |
| Serial vs Parallel | Speedup **1.18×** (Base, 22 paired) / **1.09×** (LoRA, 21 paired) on single GPU |
| Planner compliance | `planner_model_plan_rate`: Base **0.425** vs LoRA **0.10**; valid JSON: Base **1.00** vs LoRA **0.875 / 0.825** |
| Safety guardrails | `pre_guard_violation` **0.35** (all arms), `negation_fp` **0**, `post_guard_unsafe` **≤ 1.7%** |
