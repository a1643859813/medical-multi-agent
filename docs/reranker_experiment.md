# Reranker A/B 实验规范

本文规定"Vector Top20 → Top5"与"Vector Top20 → Reranker Top5"这次对比**怎么做、怎么算、怎么判定有效**。
它描述的是**已实现的行为**，对应源码：

| 关注点 | 源码位置 |
|---|---|
| 候选池与重排状态 | `rag/retriever.py`（`vector_candidates` / `rerank_candidates` / `retrieve_with_status`） |
| 重排器与异常分类 | `rag/reranker.py` |
| 前置检查 | `evaluation/preflight.py` |
| 实验流程、指标、产物 | `evaluation/reranker_ab.py` |
| 行为锁定 | `tests/test_reranker_status.py` |

配套的环境与依赖说明见 `docs/environment.md` 与 `requirements-reranker.txt`。

---

## 1. 目的与非目标

**目的**：在**同一份** 88 条 query、同一 gold、同一 FAISS 索引、同一 embedding、同一 Vector Top20 候选池上，量化"加一个本地 Cross-Encoder 重排器"对检索质量的影响，并留下可复现、可审计的证据。

**非目标**（做了就算越界）：

- 不评估生成质量、不评估端到端回答正确性——这里只有检索排序。
- 不训练、不微调、不合并 LoRA。
- 不重建索引，不改 chunk 切分，不改 embedding 模型。
- 不修改 gold（`expected_doc_id` + `evidence_terms`），也不允许为凑指标改评测数据。
- 不做"多 Agent 让回答更好"的论证——那是另一条线，与本实验无关。

---

## 2. 跑之前：Preflight 与阻断语义

`evaluation.preflight.run_preflight()` 是**只读**检查：不联网、不安装、不下载、不写任何文件。它把结果分成两级：

| 级别 | 含义 | 组成 |
|---|---|---|
| `vector_ready` | A 组（Vector baseline）可跑 | Python 版本、`numpy`、`faiss`、索引三件套、88 条数据可解析、Embedding 凭证（若需要） |
| `reranker_ready` | B 组可跑 | 上列全部 + `torch` / `transformers` / `sentence_transformers` + 本地 reranker 模型目录 + CUDA（仅当 `device=cuda*`） |

任何一项缺失都记成固定状态码，而不是异常文本：

| 状态码 | 触发条件 |
|---|---|
| `MISSING_DEPENDENCY` | `numpy` / `faiss` / `torch` / `transformers` / `sentence_transformers` 无法 `find_spec` |
| `MISSING_INDEX_DIR` | 索引目录不存在 |
| `MISSING_INDEX_FILE` | 目录存在但缺 `manifest.json` / `chunks.jsonl` / `index.faiss` |
| `INVALID_INDEX_MANIFEST` | `manifest.json` 不是 JSON 对象或缺 `chunk_count` |
| `MISSING_DATASET` / `INVALID_DATASET` | 88 条数据缺失 / 无法解析 |
| `MISSING_EMBEDDING_CREDENTIAL` | 指定的环境变量名为空（**只检查存在性，不读取值**） |
| `MISSING_RERANKER_MODEL` / `INVALID_RERANKER_MODEL` | 未传模型路径或目录不存在 / 目录里没有 `config.json`、`modules.json`、`model.safetensors`、`pytorch_model.bin` 任一 |
| `CUDA_UNAVAILABLE` | `device=cuda*` 但 `torch.cuda.is_available()` 为假 |
| `PYTHON_VERSION_TOO_OLD` | 低于 3.10 |

**阻断语义**（关键）：Preflight 未通过时，正式入口**先打印报告再终止**，退出码 `2`，**不创建输出目录、不写任何结果文件**。因此不可能出现"看起来成功的正式实验"。缺模型时返回 `MISSING` 状态，**绝不自动下载**（`rag/reranker.py` 构造模型时固定 `local_files_only=True`）。

```bash
# 只看检查结果，不跑实验
python -m evaluation.reranker_ab --preflight-only
```

### 2.1 Cache-only 只读模式（`--cache-only`）

用途：在**不联网、不写缓存、不建索引**的前提下，证明一次 A/B 的 query 向量可以完全由本地缓存复现。它回答的是"离线可复现吗"，不是"reranker 有效吗"。

```bash
# 只读预检（不会跑实验，退出码恒为 0）
python -m evaluation.reranker_ab --cache-only --preflight-only

# 只读正式 A/B（缺任何向量都会当场失败，不落任何结果文件）
python -m evaluation.reranker_ab --cache-only --reranker-model-path <本地BGE目录>
```

**硬性语义**（`rag/api_embeddings.py`）：

1. 不创建缓存文件、不创建其父目录、不执行 `CREATE TABLE`；缓存不存在直接 `CacheNotFoundError`。
2. 连接前先读文件头 100 字节：magic 必须是 `SQLite format 3\0`，偏移 18/19 的读写版本字节必须**都是 1**（legacy rollback journal）。任一为 `2`（WAL）即 `CacheUnsupportedJournalError`——**即使 `-wal`/`-shm` 已被删除、文件看起来干净，也照样拒绝**。
3. 存在 `-wal` / `-shm` sidecar 立即拒绝；存在 `-journal` 视为"可能有并发写"，抛 `CacheReadOnlyViolation`。
4. 只有以上都通过，才用 `Path.resolve().as_uri() + "?mode=ro"` 建立连接（中文/空格路径已实测），随后 `PRAGMA journal_mode` 必须是 `delete`，再设 `PRAGMA query_only = ON` 作为第二层写保护。
5. 缓存未命中立即 `CacheMissError`，**不调用 API、不写缓存**；`_write` / `_request` 在 cache-only 下是硬守卫，被调用即抛异常。
6. 缓存中的坏行（非法 JSON、维度不符、NaN/Inf、全零向量）不会被删除或修复，而是 `CacheCorruptError`；同一 `cache_key` 存了多行则 `CacheDuplicateKeyError`，绝不任选一行。
7. 运行期间**不允许其他进程写该缓存文件**：SQLite 只保证单语句一致性，并发写可能在"校验后、读取前"改变日志模式或内容，因此所有异常分支都是 fail-closed。

新增状态码：

| 状态码 | 触发条件 | 是否阻断 |
|---|---|---|
| `CACHE_COVERAGE_OK` | 所有需要的文本都已缓存且向量合法 | 否 |
| `CACHE_MISS` | 有唯一 cache_key 不在缓存中 | 仅 cache-only |
| `CACHE_INVALID_VECTOR` | 向量非法（JSON/维度/数值/有限性/零范数），附分类计数 | 仅 cache-only |
| `CACHE_DUPLICATE_KEY` | 同一 cache_key 存在多行 | 仅 cache-only |
| `CACHE_WAL_NOT_ALLOWED` | 缓存是 WAL 数据库 | 仅 cache-only（普通模式记 `CACHE_WAL_ALLOWED_IN_WRITE_MODE`） |
| `CACHE_UNREADABLE` | 文件不是 SQLite / 缺 `embeddings` 表 / 缺必需列 | 是 |
| `MISSING_CACHE_PATH` | cache-only 但未指定缓存路径 | 是 |
| `EMBEDDING_CREDENTIAL_UNUSED_IN_CACHE_ONLY` | cache-only 下不做凭证要求 | 否 |
| `EMBEDDING_IDENTITY_MISMATCH` | CLI 的 model/dimension 与 `config/semantic_chunking.json` 不一致 | 是 |
| `EMBEDDING_IDENTITY_UNRESOLVED` | 两处都没给出身份，无法计算 cache key | 视场景 |

**身份一致性**：cache key 是 `sha256([model, dimension, text])`，因此 CLI、`config/semantic_chunking.json`、实际 Embedder、Index Builder 四处必须完全一致。CLI 新增 `--embedding-dimension`（默认 1024），与 preflight、`OpenAICompatibleEmbedder(dimensions=...)`、`build_precomputed_index --dimensions` 同源；运行前还会用 `_resolve_embedding_identity()` 复核实际 Embedder 与 CLI 是否一致，不一致退出码 `4`，不写任何结果。

**Index Builder**：`python -m rag.build_precomputed_index --cache-only ...` 会在写任何东西之前，先用同一个 `inspect_cache()` 扫描全部 chunk 文本。缓存不完整时输出 `{"status": "CACHE_INCOMPLETE", ...}`、返回 `1`，索引目录不会被创建（`build_precomputed_index` 本身也仍保持"目标目录已存在即拒绝覆盖"）。

**默认缓存路径**：`--embedding-cache` 默认值已从不存在于本机的 `data/rag/cache/text_embedding_v4_1024.sqlite3` 改为文档中记录的本机缓存 `evaluation/cache/text_embedding_v4_core39.sqlite3`（7053 行、`journal_mode=delete`、无 sidecar）。

---

## 3. 实验设计：固定 Top20 → Top5，两组共用同一候选池

每条 query **只做一次** Vector 检索，得到 Top20 候选池 `P`（`Retriever.vector_candidates(query, 20)`）：

```
P = [c1, c2, ..., c20]          # 单次 Vector 检索，顺序即向量相似度顺序
A 组（Vector）   = P[:5]
B 组（Reranker） = rerank(query, P, 5)   # 传给重排器的就是同一个 P，同一个顺序
```

由此得到的公平性不是"参数对齐"，而是**同一份数据**：

1. 同一批 88 条 query（单次 `load_benchmark_cases`，两组共用同一个 case 列表）；
2. 同一 FAISS 索引（同一个进程、同一个 `VectorStore` 实例）；
3. 同一 embedding（同一个 `Embedder` 实例，同一模型与维度）；
4. 同一 Vector Top20 候选池（`P` 只算一次，A 组切片、B 组原样传入）；
5. 同一 gold（两组的 `gold_doc_id` / `gold_evidence_terms` 与 case 逐条相等，并各自落进产物做可核对副本）；
6. 同一 Hit/MRR 计算函数（`_first_rank` + `_rate` / `_mrr`，两组只换字段前缀）。

A 组不触发重排器；B 组不重新检索。若某条 query 的 `P` 为空（例如过滤条件把候选全部排除），两组结果都为空，这是候选池问题，不是重排问题。

> **不要用 `compare_vector_and_reranker()` 出正式结论。** 它是旧接口，对两组**各自独立**发起一次检索，且拿不到执行状态，只保留用于历史兼容与老测试。

---

## 4. 指标口径

排名一律在**最终 5 条**上计算（`final_top_k=5`），rank 从 1 开始。

| 指标 | 定义 |
|---|---|
| **Evidence Hit@k** | 存在一条命中 hit，满足：`hit.chunk.doc_id == case.expected_doc_id` **且** 规范化后的 `hit.chunk.text` **包含该 case 的全部** `evidence_terms`，并且该 hit 的名次 `<= k`。文本规范化用 `normalize_evidence_text`（全半角、空白归一），与 chunking 评测共用同一实现 |
| **Evidence MRR** | 该 case 中第一条满足上述 evidence 条件的 hit 的名次 `r` 的倒数 `1/r`；未命中计 `0`。对所有 case 取算术平均，保留 6 位小数 |
| **Document Hit@k** | 只看 doc_id 是否在前 k 名，不检查证据词。用于观察"文档对了但证据位置没对"的情况 |
| **Document MRR** | doc_id 首次出现的名次倒数，未命中计 0，再取平均 |

统计口径注意：

- 最终列表只有 5 条，所以 **Hit@1 ⊂ Hit@3 ⊂ Hit@5**，且 `Hit@5` 等价于"证据是否进入最终 5 条"。MRR 的分母是全部 case，未命中按 0 计入，**不允许只对命中样本求平均**。
- 另有一组"重排执行情况"指标，**分母刻意不同**，不能互相替代：

  | 字段 | 定义 | 分母 |
  |---|---|---|
  | `reranker_success_count` | `reranker_applied=true` 的 case 数 | — |
  | `reranker_success_rate` | 成功重排数 / **有效候选池数** | 候选池非空的 case 数（`valid_pool_count`） |
  | `reranker_coverage` | 成功重排数 / **总查询数** | `case_count` |
  | `empty_pool_count` | Vector 一条候选都没返回的 case 数 | — |
  | `fallback_count` | 已配置重排器、候选池非空，但本次未成功重排（安全回退）的 case 数 | — |

  为什么分两个比率：**空候选池不是重排失败**。它来自检索侧（过滤条件把候选全排掉、或索引里确实没有相关内容），重排器根本没机会运行。若把空池算进 `success_rate` 的分母，一次"检索查空"就会让成功率凭空下降，看起来像模型有问题。所以：

  - `success_rate` 只回答"有机会重排的查询里，重排成功了多少"；
  - `coverage` 回答"全部查询里，有多少条真正走到了重排"，空池会计入它的缺口；
  - **`valid_pool_count == 0` 时 `reranker_success_rate = null`**，不伪造成 `0`（会被读成"全挂了"）也不伪造成 `1`（会被读成"全成功"）。
  - 空池**不新增 fallback 错误码**（它不是模型异常），也不触发 `degraded`。
  - `average_rerank_latency_ms` = **仅统计重排真正成功**的 case 的平均重排耗时（不含 Vector 检索），逐 case 的 `rerank_latency_ms` 也落盘。
- **排序变化**（`rank_movement`）：只统计"Vector 下证据位于 rank 2–5"的 case（rank 1 与未命中无法体现"重排提升"），逐条判定为 `promoted_to_rank1` / `promoted_to_rank2_3` / `improved_other` / `unchanged` / `decreased` / `dropped_out_of_top5`。这正是"Vector 的 Hit@1 为什么纹丝不动"这类问题的解释来源——只看总体百分比会漏掉这部分位移。

---

## 5. 三个状态字段：`reranker_applied` / `fallback_code` / `degraded`

### `reranker_applied`

**只在本次重排真正成功时为 `true`**，即同时满足：

1. 该 retriever 配置了 reranker；
2. 候选池非空；
3. `reranker.rerank()` 正常返回，且返回值是 `list[SearchHit]`。

它是**本次调用**的返回值，装在不可变的 `RetrievalResult` 里，**不写进 retriever / reranker 的任何共享属性**，因此并发请求各自独立、不会互相覆盖（`tests/test_reranker_status.py` 里有 16 并发交叉成功/失败的用例）。

四种"没应用"必须区分清楚：

| 情况 | `reranker_applied` | `fallback_code` | `degraded` |
|---|---|---|---|
| 没配置重排器（纯 Vector） | `false` | `null` | 不适用 |
| 候选池为空（无可重排内容） | `false` | `null` | `false` |
| 重排成功 | `true` | `null` | `false` |
| 配置了但失败，安全回退到 Vector | `false` | 固定错误码 | `true` |

### `fallback_code`

只保存**固定错误码**，从不复制异常原文（避免把 `/home/lab/...` 这类路径写进实验产物）：

| 码 | 含义 |
|---|---|
| `RERANKER_MODEL_LOAD_FAILED` | 模型目录/权重加载失败 |
| `RERANKER_DEPENDENCY_MISSING` | 缺 `sentence-transformers` 等依赖 |
| `RERANKER_INFERENCE_FAILED` | 模型加载成功但打分抛错 |
| `RERANKER_CUDA_OOM` | 按异常类型名判定的显存不足 |
| `RERANKER_INVALID_RESULT` | 返回结构非法（不是 `list[SearchHit]`） |

回退时 B 组返回**与 A 组完全相同的 Vector 前 5 条**。这是服务层的正确行为（重排器不该让检索不可用），但**对评测是致命的**：如果没有 `fallback_code`，一次 OOM 就会让 B 组数字等于 A 组，然后被记成"重排器无提升"，结论方向可能完全相反。

### `degraded`

`degraded = (fallback_count > 0)`，写在结果与 `manifest.json` 里，同时列出 `failed_case_ids`。**只有实际发生 reranker fallback 才会为 `true`**：空候选池、纯 Vector 模式都不会触发它。

**规则**：`degraded=true` 的实验**不得**用来论证"重排器有/无提升"。它不是"质量差的数据"，而是"B 组根本没跑起来"的证据。正确处置是修掉失败原因（显存、依赖、模型路径）后整轮重跑，而不是剔除失败 case 重算。

反过来，`degraded=false` **也不等于**"每条都重排了"——覆盖率由 `reranker_coverage` 单独回答，两者要一起看。

### 空候选池怎么读

`empty_pool_count > 0` 时，那些 case 的 `vector_pool_ids` 为空、`reranker_applied=false`、`fallback_code=null`，两组的 Top5 都为空、evidence 一律记为未命中。这说明**检索侧**没给出任何候选，而不是重排器失灵：

- 先查 `vector_pool_ids`，再判断是不是重排问题；
- 空池会同时压低 `vector` 与 `reranker` 两组的 Hit/MRR（两组口径一致，比较仍然公平）；
- 若空池比例偏高，应先排查过滤参数（`score_threshold` / `max_chunks_per_document`）、索引版本与 embedding 凭证，而不是去调重排器。

---

## 6. 产物：四个文件

默认写到 `evaluation/results/reranker_ab/`（`--output-dir` 可改）：

| 文件 | 组 | 用途 |
|---|---|---|
| `vector_cases.jsonl` | A | 逐 query 一行：`query_id`、gold、`vector_pool_ids`（Top20 全量）、`top5`、`document_rank`、`evidence_rank`、`hit_at_1/3/5`、`reciprocal_rank`、`latency_ms`。用于**独立复核 A 组指标**，不必重跑 |
| `reranker_cases.jsonl` | B | 同上，外加 `reranker_applied`、`fallback_code`、`provenance_preserved`、`rerank_latency_ms`。用于确认"这条到底重排了没有" |
| `comparison.csv` | A vs B | 逐 query 并排：两侧 evidence rank、两侧 Hit@1/3/5、两侧 RR、`rank_delta`、`reranker_applied`、`fallback_code`、`latency_ms`；最后一行 `row_type=summary` 给出两组汇总。给人看、给表格工具看 |
| `manifest.json` | 实验元数据 | 实验时间、数据集路径+SHA-256、索引路径+`manifest.json`/`index.faiss` 的 SHA-256 与 `chunk_count`/`embedding_dimension`/`index_version`、reranker 模型路径与身份（`config.json` 的 `model_type`/`architectures`/`config_sha256`）、embedding 模型、全部配置参数、样本数 `case_count`、成功数 `reranker_success_count`、`reranker_success_rate`（可能为 `null`）、`reranker_coverage`、`valid_pool_count`、`empty_pool_count`、`fallback_count`、`degraded`、`failed_case_ids`、指标定义。**没有它，数字就只是数字** |

另有 `comparison.md`：同一份结果的 Markdown 摘要（含 `DEGRADED` 警示块），方便直接贴进汇报；它不是证据文件，改它不影响结论。

运行：

```bash
# 前置检查（只读）
python -m evaluation.reranker_ab --preflight-only --device cuda --reranker-model-path /path/to/bge-reranker-v2-m3

# 正式 A/B（Preflight 不通过会直接退出 2，不写文件）
python -m evaluation.reranker_ab \
  --dataset evaluation/datasets/chunking_core39_cases.jsonl \
  --index-dir data/rag/index/embedding_v4_core39_faiss \
  --reranker-model-path /path/to/bge-reranker-v2-m3 \
  --device cuda --candidate-pool 20 --top-k 5 \
  --output-dir evaluation/results/reranker_ab
```

**Fake 结果禁止写入正式目录**：正式入口只会构造真实的 `LocalCrossEncoderReranker`，写入前还会再做一次类型校验——只要拿到的不是该类实例，直接退出码 `3`、不写任何文件。**没有任何命令行开关可以放宽这条检查**（早先的 `--allow-test-double` 因在实际路径上永远不生效，已删除）。测试里的 Fake 一律只写 `tmp_path`。

---

## 7. 结果怎么读（写进简历/汇报前的自检）

可以说：

- "在 88 条固定 query 上，A/B 各组 Top5，evidence Hit@k / MRR 如下"，并附 `manifest.json` 的 SHA-256 与 `degraded` 状态；
- "本次 `reranker_coverage=1.0`、`reranker_success_rate=1.0`、`fallback_count=0`、`degraded=false`"——这是**实验有效性**的证据，比指标本身更值得写；
- "Vector 下位于 rank 2–5 的证据中，X% 被提升到 rank 1"——`rank_movement` 支持的细分结论。

不可以说：

- 在 `degraded=true` 时说"重排无提升"；
- 把 `document_hit` 与 `evidence_hit` 混用，或把 Hit@5 说成 Hit@1；
- 用本实验的检索指标去推断"回答质量提升"；
- 把一次 CPU 运行与一次 GPU 运行直接对比（重排分数不跨设备可比）；
- 声称"已在生产验证"——本实验是离线、固定语料、88 条。

---

## 8. Fake 测试 ≠ 真实模型实验

`tests/test_reranker_status.py` 覆盖 31 项行为（默认 Vector-only、正常重排、加载失败、推理异常、CUDA OOM 模拟、fallback 记录、并发隔离、Top20→Top5、provenance、空候选池与覆盖率口径、Preflight 缺依赖/缺模型、两组 query+gold 一致、degraded 标记、manifest/CSV 输出、CLI 不再暴露无效开关、`retrieve()` 兼容）。它们证明的是：

> **代码路径与状态记录是对的。**

它们**不能**证明：

> **BGE 模型在真实语料上的效果。**

差别在于：测试里的"重排器"是一个把候选列表 `reversed()` 的假对象，分数是编的；真实实验要加载 CrossEncoder 权重、跑真实 embedding、读真实 FAISS 索引。所以：

- 测试全绿时，`evaluation/results/reranker_ab/` 仍然应该是**空的**；
- 反过来，真实实验失败也不代表测试有问题——两者验证的是不同层。

任何"Fake reranker 在 2 条用例上 Hit@1 提升"的数字，**都不构成 reranker 有效性证据**，也不得写进正式结果目录。

---

## 9. 当前本机的真实状态（2026-11-02 实测）

```
python        : 3.13.5 (recommended 3.11)
device        : cuda
vector ready  : False
reranker ready: False

vector baseline blockers:
  MISSING_DEPENDENCY:faiss
  MISSING_INDEX_DIR:data/rag/index/embedding_v4_core39_faiss
  MISSING_EMBEDDING_CREDENTIAL:SEMANTIC_CHUNK_API_KEY
reranker group blockers:
  MISSING_DEPENDENCY:sentence_transformers
  MISSING_RERANKER_MODEL:not configured
```

数据集检查通过：**88 cases**，SHA-256 可读，`case_id` 唯一，gold 与 query 同文件。

本机实测具备：`torch 2.8.0+cu129`、`transformers 4.51.3`、`CUDA available=True`、`NVIDIA GeForce RTX 3070 Laptop GPU`（8 GiB，实测空闲约 6.96 GiB）。
本机缺少：`faiss`、`sentence-transformers`、持久化索引三件套、BGE 权重、Embedding API Key。

加上 `--cache-only` 后，同样的检查只读地补上了缓存侧结论（2026-11-02 实测）：

```
cache-only    : True
embedding_identity (text-embedding-v4/1024)
embedding_cache (delete journal)
CACHE_COVERAGE_OK embedding_cache:coverage (88/88 keys)
[OK] EMBEDDING_CREDENTIAL_UNUSED_IN_CACHE_ONLY (cache-only)

vector baseline blockers: MISSING_DEPENDENCY:faiss, MISSING_INDEX_DIR:...
reranker group blockers : MISSING_DEPENDENCY:sentence_transformers, MISSING_RERANKER_MODEL:not configured
```

也就是说：**query 侧 88/88 全部命中缓存**，`api_calls=0`、`cache_writes=0`，缓存文件 SHA-256、mtime、大小与 sidecar 集合在操作前后完全一致。仍缺的是 `faiss` 与索引三件套——这两项属于实验室环节，本轮不下载、不重建。

**因此本机当前跑不了真实 A/B**，也不应该"为了跑通"临时下载模型或重建索引——那是实验室环节。

---

## 10. 已知限制与未验证项

1. **本地从未跑过真实 A/B**：`evaluation/results/reranker_ab/` 不存在，这是刻意保持的状态，不是遗漏。
2. **持久化 FAISS 后端未在本地验证**：`faiss` 缺失，相关测试走替身；真实索引只在实验室构建过，索引与 chunk 版本的一致性需要在实验现场用 `manifest.json` 的哈希确认。
3. **空候选池已被单独记账**：`empty_pool_count > 0` 时它不计入 `reranker_success_rate` 分母、不计 fallback、不触发 `degraded`，由 `reranker_coverage` 反映其影响；`valid_pool_count == 0` 时 `reranker_success_rate` 为 `null`。读表时要三个字段一起看，不能只看成功率。
4. **命中判定的粒度**：evidence 判定要求 chunk 文本包含**全部** `evidence_terms`，是偏严格的字面匹配，不做同义/语义等价。换语料时该口径需同步评估。
5. **模型身份**：`manifest.json` 记录模型目录与 `config.json` 的哈希，但**不校验权重内容哈希**；换权重不换目录名时，只能靠实验时间与来源记录区分。
6. **设备不可比**：CPU 与 GPU 的重排分数不可跨实验比较，同一次实验内必须固定 `device`。
7. **cache-only 的证明范围**：它证明的是"这些文本的向量已在缓存里且合法"，不证明 chunk 文本、`manifest.json`、`index.faiss` 三者互相一致。索引缺失时，chunk 侧覆盖率无法在本地验证，只能等实验室索引到位后补跑 `--cache-only` 的完整链路。
8. **WAL 拒绝的信心边界**：判定依据是 SQLite 文件头（偏移 18/19）与 sidecar 存在性，属于"连接前"的静态检查；它不能替代文件锁，因此仍要求运行期间无人并发写同一缓存（已写进模块 docstring 的并发契约）。
