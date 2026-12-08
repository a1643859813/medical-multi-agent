# rag/ 模块 —— 本地接通与复现说明

本模块是**独立的检索增强核心**，不依赖 Agent 运行时。负责：切片、嵌入、向量存储（FAISS）、检索、重排（BGE CrossEncoder）、运行时装配。

## 1. 现状（本地实测，2026-11-05）

| 资产 | 位置 | 状态 |
|---|---|---|
| FAISS 三件套 | `tmp/lab_index/` | ✅ 2605 chunks / 1024 维 / IndexFlatIP |
| Embedding 缓存 | `evaluation/cache/text_embedding_v4_core39.sqlite3` | ✅ legacy-journal，88/88 覆盖 |
| formal88 基线 | `evaluation/results/chunking_core39_embedding_v4_formal88.json` | ✅ 可逐字节复现 |
| faiss / numpy / torch / transformers | conda base | ✅ 已装 |
| sentence-transformers | — | ❌ 未装（Reranker 硬依赖） |
| BGE 权重（bge-reranker-v2-m3） | `data/models/` | ❌ 本地无 |

## 2. 两条运行路径

### 2.1 向量检索（本地已可完整运行，零 API）

```bash
# 只读完整性体检：索引 + 缓存 + formal88 复现 + 检索链路
python -m evaluation.local_rag_verify --skip-reranker

# 只看 readiness（不跑实验）
python -m evaluation.reranker_ab --preflight-only --cache-only --index-dir tmp/lab_index
```

cache-only 模式下：零 API 调用、零缓存写入，query 向量全部命中缓存。

### 2.2 真实 Reranker 重排（本地暂缺两样东西）

需要补：① `sentence-transformers`；② BGE 权重目录。补全后：

```bash
# 安装依赖（requirements-reranker.txt 已声明，仅新增 sentence-transformers）
pip install "sentence-transformers>=3.0,<6.0"

# 权重目录结构（bge-reranker-v2-m3，需 config.json + model.safetensors + tokenizer）
#   data/models/bge-reranker-v2-m3/

# 跑正式 A/B（真实 CrossEncoder，非 Mock）
python -m evaluation.reranker_ab \
  --cache-only \
  --index-dir tmp/lab_index \
  --reranker-model-path data/models/bge-reranker-v2-m3 \
  --device cpu   # 或 cuda
```

> 缺权重时，`evaluation/reranker_ab.py` 会 ABORT 且不写任何结果；`local_rag_verify.py`
> 会如实标注 `reranker_applied=false`。**两者都不会用 Mock 冒充真实重排。**

## 3. 与 app/runtime.py 的接口契约

`app/runtime.py`（主控统一集成，本模块不修改）通过以下两个入口调用本模块：

- `rag.runtime.create_openai_compatible_retriever(index_dir, base_url, model, api_key_env, cache_path, dimensions, ..., reranker, reranker_candidate_k, cache_only)` —— 加载 FAISS 索引 + OpenAI 兼容 Embedder + 可选 Reranker。
- `rag.reranker.LocalCrossEncoderReranker(model_path, device="cpu", batch_size=16, max_length=None, torch_threads=None)` —— 懒加载本地 BGE CrossEncoder；候选池、batch、截断上限与 CPU 线程均可配。

主控集成需确保：`RAG_INDEX_PATH` 指向 `tmp/lab_index`、embedding 缓存路径指向
`evaluation/cache/text_embedding_v4_core39.sqlite3`、`RERANKER_ENABLED` + `RERANKER_MODEL_PATH`
在补全 BGE 权重后开启。

### 3.1 可配置参数（Stage 4 起）

以下参数由 `app/runtime.py` 从环境变量注入本模块，默认值保持与历史行为一致：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `RERANKER_ENABLED` | `false` | 是否启用本地重排；默认关闭，缺模型时安全降级为向量检索 |
| `RERANKER_MODEL_PATH` | 空 | BGE 权重目录（`config.json` + `model.safetensors` + tokenizer） |
| `RERANKER_CANDIDATE_K` | `20` | 送入重排器的候选池大小（>= 检索 top-k） |
| `RERANKER_BATCH_SIZE` | `16` | CrossEncoder `predict` 批大小 |
| `RERANKER_MAX_LENGTH` | 空 | 每对 query/文档的截断上限；空则沿用模型自身长度 |
| `RERANKER_DEVICE` | `cpu` | 仅允许 `cpu`（本部署不启用 GPU 重排） |
| `RERANKER_TORCH_THREADS` | 空 | 显式设置时才调用 `torch.set_num_threads`（进程级，须谨慎） |

注意事项：

- `torch.set_num_threads` 仅在显式配置时调用，且 **不** 调用 `torch.set_num_interop_threads`；该调用是进程全局的，会影响同进程内其他 torch 计算。
- 截断检测会在重排输入超过有效 `max_length` 时记录一条**不含任何 query/证据正文**的 WARNING。
- 模型加载失败保持原有失败回退行为（向量排序兜底），但会记录安全 WARNING。

## 4. 禁止事项（与本模块相关）

- 不重建索引、不重切语料、不重算 embedding。
- 不产生真实 API 调用（cache-only 下自动满足）。
- 不覆盖 formal88 基线、不重复运行实验室已完成的 Reranker A/B。
- 不改 `app/config.py`、`app/runtime.py`、`agent/orchestrator.py`、`agent/harness/factory.py`、`config/agent_harness.yaml`（主控统一集成）。
