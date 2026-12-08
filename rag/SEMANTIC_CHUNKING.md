# 受约束 API 语义切片

该模块不会让模型生成或改写医学正文。程序先在本地生成全部合法分组，API 只返回：

```json
{"option_id": 1}
```

程序随后按原始字符位置切取正文，并保留 `document_id`、字符区间、来源 URL 和基线 chunk ID。API 超时、返回非 JSON、返回额外字段或选择越界时，仅失败 block 回退到现有 `SectionAwareChunker`，其他成功 block 保留语义切片；只有文档预处理或最终组装异常才整篇回退。

## 需要配置的内容

复制配置模板：

```bash
cp config/semantic_chunking.example.json config/semantic_chunking.json
```

只修改：

- `base_url`：OpenAI-compatible API 的 `/v1` 地址；
- `model`：API 实际模型名；
- 如供应商不支持 `response_format`，将 `use_json_response_format` 改为 `false`。

密钥不写进 JSON，通过环境变量传入：

```bash
export SEMANTIC_CHUNK_API_KEY='你的密钥'
```

## 实验室运行命令

先仅处理 1 份文档：

```bash
python -m rag.run_semantic_chunking \
  --config config/semantic_chunking.json \
  --documents-manifest data/rag/raw/documents.jsonl \
  --selection-manifest data/rag/core_document_manifest.jsonl \
  --output-dir data/rag/chunks/semantic/pilot_api \
  --limit 1
```

确认输出正常后，将 `--limit 1` 改为 `--limit 10`。不要直接覆盖基线目录。

输出包括：

- `semantic_chunks.jsonl`：切片正文和 provenance；
- `semantic_reports.jsonl`：记录 semantic、局部 block fallback 或整篇 baseline fallback；
- `semantic_summary.json`：文档数、切片数、P50/P90、运行时间等统计。

此模块只负责切片，不执行 embedding、FAISS 或 reranker。

## 推荐基线：离线规则优先混合切片

远程模型逐 block 决策仅保留为实验对照。默认先运行完全离线的规则优先管线：

```text
SectionAwareChunker
→ 安全合并同章节短尾
→ 本地质量评分
→ 标记可疑 chunk（不自动改写正文）
→ 逐文档原子落盘和校验式断点续跑
```

复制离线配置模板后运行：

```bash
cp config/hybrid_chunking.example.json config/hybrid_chunking.json

python -m rag.run_hybrid_chunking \
  --config config/hybrid_chunking.json \
  --documents-manifest data/rag/raw/documents.jsonl \
  --selection-manifest data/rag/hybrid_pilot_10_manifest.jsonl \
  --output-dir data/rag/chunks/hybrid/m1_pilot_10 \
  --resume
```

该命令没有 API、模型或网络配置。输出按文档拆分为 `*.chunks.jsonl` 和
`*.report.json`，并生成 `run_manifest.json` 与 `summary.json`。`--resume`
只有在 chunk 文件、报告、数量和 SHA-256 校验全部一致时才跳过文档；损坏或缺失
的单个文档会被重新处理。

当前 M1 只建立可复现 baseline。后续 Embedding 边界判断和 LLM 局部窗口修复必须
通过同一检索 Benchmark 证明收益后才启用，且不得改写医学原文。
## Chunking Retrieval A/B Benchmark

同一批 10 份文档使用 30 条人工可追溯案例比较默认 baseline 与 hybrid。案例同时标注
目标文档和必须在同一个 chunk 中出现的证据词，因此能区分“命中文档”与“命中完整
证据片段”。

离线 Hash 只验证工程链路：

```bash
python -m evaluation.run_chunking_benchmark \
  --baseline data/rag/chunks/baseline/pilot_10_default \
  --hybrid data/rag/chunks/hybrid/m1_pilot_10_v3 \
  --cases evaluation/datasets/chunking_pilot_cases.jsonl \
  --output evaluation/results/chunking_pilot_hash.json \
  --backend hash
```

该报告固定标记为 `DETERMINISTIC TEST`，不能用于宣称真实语义检索或医学质量提升。
只有本地模型目录真实存在时才运行：

```bash
python -m evaluation.run_chunking_benchmark \
  --baseline data/rag/chunks/baseline/pilot_10_default \
  --hybrid data/rag/chunks/hybrid/m1_pilot_10_v3 \
  --cases evaluation/datasets/chunking_pilot_cases.jsonl \
  --output evaluation/results/chunking_pilot_bge_m3.json \
  --backend sentence-transformer \
  --model-path /absolute/local/path/to/bge-m3 \
  --device cuda
```

程序禁止自动下载模型；不存在的本地路径会在加载前失败。只有该命令生成的报告才标记
为 `REAL`，并且仍只是检索工程评测，不是临床准确率。