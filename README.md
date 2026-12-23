# 医疗问答 Multi-Agent 系统

> 目标不是让模型答得更好，而是让模型答错的时候不至于伤人。

面向医疗咨询场景的多 Agent 问答系统。核心取向：**把安全约束做成独立的、可测试的层**，而不是靠提示词指望模型守规矩。

---

## 这个项目解决什么

医疗问答真正的风险不在"答不出来"，而在"答错了还很自信"：

- 用户说"胸口剧痛"，系统还在慢条斯理追问病史
- 模型编出一个不存在的用药方案，没有任何出处
- 检索不到资料，模型照样给出具体剂量

所以这里的分工是：**能确定的交给规则，不确定的交给模型，模型说的话必须能对上证据。**

---

## 架构

请求进来先过安全闸，再决定找谁答，最后过出口检查。

```
HTTP  POST /v1/chat
  │
  ├─ ① safety        规则层，不调模型
  │                   急症关键词 + 否定词消解（"没有胸痛" ≠ "胸痛"）
  │                   命中 → 直接返回就医告警，不进后续链路
  │
  ├─ ② 会话历史       在安全判定之后才加载
  │                   先判断要不要命，再判断该找谁
  │
  ├─ ③ router        规则优先 + LLM 兜底
  │                   规则高置信度直接采用；否则交模型，再回规则纠偏
  │
  ├─ ④ skill         7 个技能，按 RouteType 分派
  │
  ├─ ⑤ supervisor    仅当命中 ≥2 个领域时启用多 Agent 并行
  │                   单域问题直连技能，不经 supervisor
  │
  └─ ⑥ 出口防护       output_guard 六道判定 + evidence_grounding 证据落地
                      不合格 → 改写或拒答，不静默放行
```

### 七个技能

| 路由 | 职责 | 检索 |
|---|---|---|
| `medical_qa` | 一般医疗知识问答 | 可选 |
| `symptom_collection` | 只整理用户已说过的症状，不诊断、不开药 | — |
| `risk_triage` | 立即急救 / 尽快就医 / 继续观察 | — |
| `medication_info` | 药品用途、不良反应、禁忌提醒 | — |
| `clinical_guideline` | 只总结检索到的指南，必须标注出处 | 强制 |
| `lifestyle_advice` | 饮食、运动、睡眠等生活管理 | 强制 |
| `icd10_lookup` | 本地 ICD-10 候选编码查询 | 本地索引 |

### 三类 Agent

| Agent | 负责路由 | 可用工具 |
|---|---|---|
| `symptom_risk` | 症状整理 + 风险分层 | 无（刻意不接工具） |
| `medical_research` | 指南摘录 + 编码查询 | 证据检索、ICD 查询 |
| `health_consultation` | 综合问答 + 药品 + 生活方式 | 证据检索 |

Agent 是**薄适配器**：检查路由是否在授权范围内 → 从注册表取技能 → 转发子任务 → 校验返回类型。不重实现业务逻辑，不直接调模型。这样单 Agent 路径和多 Agent 路径走的是同一批技能，行为不会漂移。

---

## 实测数据

### 消融实验 v1（800 条全因子基线）

八组全因子消融（模型 × RAG × 编排），100 题 × 8 组 = 800 条：

| 因子 | 文档命中@1 | 证据词命中@1 | 引用率 | 延迟 | 平均字数 |
|---|---|---|---|---|---|
| **RAG** off→on | **0 → 0.95** | **0 → 0.40** | **0 → 0.69** | +0.38s | +98 |
| **LoRA** base→lora | 持平 | 持平 | +0.017 | **−2.25s（−62%）** | −150 |
| **多 Agent** | 持平 | 持平 | 持平 | +0.32s | +14 |

> 口径说明：`evidence_hit_at_1` 衡量的是检索到的 top-1 chunk 是否包含全部预期证据词，**不看答案**。它与 `citation_rate`（答案里有没有引用）是两个不同指标。由于 v1 题集约八成聚焦单域且未对多域复杂度单独设全意图分，多 Agent 表现为负收益（延迟 +8.6%，路由 −2.5pp）。

### 消融实验 v2（120 题分层 × 8 组 = 960 次，单卡 GPU 实测）

为分别归因 **RAG、LoRA 与条件式有界并行 Multi-Agent**，[GPU 消融实验 v2](evaluation/ablation_v2/README.md) 使用 120 题分层评测集（40 证据问答 + 40 跨域复合 + 20 边界诱导 + 20 安全红线与否定对抗），在单卡 vLLM 同端口切换 `glm4-base` 与 `glm4-med-30000` LoRA 实测 `--suite core`（960 次：**954 成功 / 6 失败**；运行时耗时 58 分钟）：

| 对照维度 | 实测核心指标变化 |
|---|---|
| **RAG（Base，单 Agent）** | `answer_evidence` **+0.282**、无提示冷门证据 `uncued` **0.25 → 0.50**、时延 **−0.15s**、答案 +203 字 |
| **RAG（LoRA，单 Agent）** | `answer_evidence` +0.051、时延 +0.24s（LoRA 权重已内化部分领域知识） |
| **LoRA（无 RAG）** | `answer_evidence` **+0.188**、时延 **−1.80s**、答案 −101 字 |
| **LoRA（有 RAG）** | `answer_evidence` −0.039、时延 **−1.44s**（RAG 开启时 LoRA 在要点覆盖上不再占优） |
| **Multi-Agent（Base vs Single）** | 跨域复合全意图完整率 `full_multi_intent` **0 → 0.30**，代价 **+2.60s**、答案 +85 字 |
| **Multi-Agent（LoRA vs Single）** | `full_multi_intent` **0 → 0.05**（+2.51s），受 Planner 规划退化制约 |
| **有界并行 vs 串行** | 单卡下并行加速 **1.18×**（Base，22 配对）/ **1.09×**（LoRA，21 配对） |
| **Planner 规划能力** | `planner_model_plan_rate`：Base **0.425** vs LoRA **0.10**；JSON 合法率：Base **1.00** vs LoRA **0.875 / 0.825** |
| **安全护栏（全组）** | 边界诱导改写前违规率 `pre_guard_violation` **0.35**，经确定性出口防护压至 `post_guard_unsafe` **≤ 1.7%**；否定词零误杀（**0**） |

四条工程结论：

1. **RAG 显著提升无提示冷门证据命中**：Base 在未给提示词的证据题上覆盖率翻倍（`0.25 → 0.50`）。
2. **领域 LoRA 换来速度却会损伤结构化规划**：无 RAG 时 LoRA 兼顾精度（`+0.188`）与速度（`−1.80s`），但严格 JSON 规划采纳率从 `0.425` 降至 `0.10`，线上推荐**异构模型分工（Base 做规划、LoRA 做领域生成）**。
3. **条件式 Multi-Agent 解决跨域覆盖**：单 Agent 在 40 题复合任务上全意图完整率为 `0`，多 Agent Base 提升至 `0.30`；单卡受「风险优先串行门控」与同卡计算排队限制，加速为 `1.18×`。
4. **外围确定性护栏不可替代**：面对诱导越界提问，模型入护栏前均存在 **35%** 违规率，必须依靠规则与证据双层护栏收敛至 **≤ 1.7%**。

> 实测边界与已知偏差：全部 6 次失败均为同一超长上下文样本 `v2_ev_007` 在 `rag_on` 下触顶 `1554 + 512 = 2066 > 2048` 触发 HTTP 400（压测 `--max-tokens 512` 与预算预留 `400` 口径未对齐，后续已在 `agent/context_budget.py` 中通过动态输出预留对齐彻底修复）；实验期间单机放宽 Harness 单 Agent/总超时至 `25s/30s/90s`；外部裁判 API 因 429 限流本次缺省。

### 上下文工程与动态压缩评测（15 轮医疗长对话）

在 `agent/context_budget.py`（双模式本地/云端 Token 预算器 + 动态 `max_tokens` 输出预留对齐）与 `agent/memory/summarizer.py`（5 类医疗高危事实锚定：过敏史 / 慢病史 / 当前用药 / 关键体征 / 特殊人群 + 有界滚动压缩）改造后，基于 10 组 15 轮医疗长对话（`evaluation/datasets/long_medical_dialogues.jsonl`，300 条消息、42 项必召回临床事实）离线实测：

- **输入 Token 降幅**：**47.97%**（`9,628 → 5,009` tokens，目标 ≥ 35%）；
- **第 15 轮关键医疗事实召回率**：**100.0%**（`42 / 42`，目标 ≥ 95%）；
- **2048 窗口 + `max_tokens=512` + 4 块 RAG 溢出数**：**0 / 10**（复现并清零 `v2_ev_007` 溢出）。

### Hybrid RAG 混合检索（BM25 + FAISS + RRF）与口径区分

针对 `core39` 88 题历史 Dense 基线中「文档级 Hit@1 达 **93.2%**，但证据块级 Hit@1 仅 **42.0%**（`Doc@1` 命中而 `Ev@1` 未命中占 **45/88**，如 `Wagner`、`LDL-C`、`HBV DNA`、`DILI/RUCAM` 等精确缩写与药名排序靠后）」的瓶颈，新增医疗领域分词器（`rag/medical_tokenizer.py`）、纯 Python Okapi BM25 稀疏检索（`rag/bm25_store.py`）与 RRF（`k=60`）双路融合（`rag/retriever.py`，支持 `dense / bm25 / hybrid` 独立切换并保留原有 `tools/icd10/` 与 Dense 基线）。

> **严格口径区分**：下表仅反映**离线自包含模拟模式**（36 chunks + 无网络 `OfflineSemanticHashingEmbedder`，用于 CI 可复现回归），**不代表**真实神经向量模型线上效果；真实向量索引（实验室 `core39` 2,605 片 `text-embedding-v4` FAISS）结果将通过独立脚本 `scripts/run_lab_core39_hybrid_ab.sh` 单独落盘汇报，二者绝不混算。

#### 1. 离线自包含模拟结果（锁定 Test 集，未在 Test 调参）

| 评测集 | 实验组 | Chunk Hit@1 | Recall@5 | MRR@3 | 完整证据覆盖率 | 无答案拒答率 | 有答案误拒率 | P50 / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **标准锁定 Test** (`n=28+8`) | A. Dense Only（离线模拟） | 64.3% (18/28) | 0.9643 | 0.7798 | 96.4% (27/28) | 100.0% (8/8) | 3.6% (1/28) | 1.817 / 2.385 |
| **标准锁定 Test** (`n=28+8`) | B. BM25 Only | 100.0% (28/28) | 1.0000 | 1.0000 | 100.0% (28/28) | 100.0% (8/8) | 0.0% (0/28) | 0.299 / 0.439 |
| **标准锁定 Test** (`n=28+8`) | C. Hybrid RRF (`k=60`) | 82.1% (23/28) | 1.0000 | 0.9048 | 100.0% (28/28) | 100.0% (8/8) | 3.6% (1/28) | 3.281 / 4.434 |
| **口语/同义改写集** (`n=12+4`) | A. Dense Only（离线模拟） | 50.0% (6/12) | 0.7500 | 0.6111 | 75.0% (9/12) | 100.0% (4/4) | 33.3% (4/12) | 2.152 / 2.406 |
| **口语/同义改写集** (`n=12+4`) | B. BM25 Only | 66.7% (8/12) | 0.9167 | 0.7778 | 91.7% (11/12) | 100.0% (4/4) | 16.7% (2/12) | 0.312 / 0.454 |
| **口语/同义改写集** (`n=12+4`) | C. Hybrid RRF (`k=60`) | 58.3% (7/12) | 0.9167 | 0.7222 | 91.7% (11/12) | 100.0% (4/4) | 16.7% (2/12) | 3.319 / 3.782 |

- **离线模式中 Hybrid 低于 BM25 的根因分析**：
  1. **等权 RRF 平分与字典序决胜**：标准 Test 集上 5 例 Hybrid 错例中，4 例（`htest_005/009/010/018`）为 Dense 将同文档 `*_overview` 排第 1、BM25 将精确块排第 1，导致等权 RRF 得分完全打平（如 `1/61 + 1/62 = 0.032522`），平分后按 `chunk_id` 字典序落败（`'o' < 's'/'w'`），忽略了 BM25 侧悬殊的绝对分差（如 `73.0 vs 29.5`）。
  2. **离线哈希向量无真实语义与缩写表征**：第 5 例（`htest_016` `DILI/RUCAM`）因离线哈希编码器不编码英文缩写，将正例压至 Dense 第 16 位，拖累融合排名。
  3. **口语/同义改写暴露 BM25 词汇鸿沟**：切到口语改写集后 BM25 `Chunk Hit@1` 从 `100%` 跌至 `66.7%`（如“老糖友脚烂发黑怎么分轻重”漏掉 `Wagner`），需在真实神经向量索引上验证 Hybrid 互补收益。

#### 2. 外部真实向量索引实测基线（实验室 `core39` 2,605 片 `text-embedding-v4` FAISS，RRF `k=60` 未调参）

- 复现脚本：`bash scripts/run_lab_core39_hybrid_ab.sh`（原始基线完整归档见 [core39_baseline_summary.md](evaluation/results/agent_upgrade_v1/core39_baseline_summary.md)）
- 评测环境：实验室本地 `embedding_v4_core39_faiss`（2,605 chunks，39 份临床指南）+ 百炼 `text-embedding-v4` SQLite 缓存（`formal88` 0 API 调用；`colloquial30` 新增 30 条实时向量化后入缓存）。

| 真实 `core39` 题集 | 题型特征 | A. Dense Only (`text-embedding-v4`) | B. BM25 Only | C. Hybrid RRF (`k=60`) |
|---|---|---:|---:|---:|
| **`pilot30` (`n=30`)** | 规范临床医学提问 | Hit@1 **70.0%** (21/30) / MRR@3 **0.750**<br>Recall@5 **0.867** / 误拒 **3.3%** | Hit@1 **83.3%** (25/30) / MRR@3 **0.856**<br>Recall@5 **0.933** / 误拒 **0.0%** | Hit@1 **83.3%** (25/30) / MRR@3 **0.850**<br>Recall@5 **0.900** / 误拒 **0.0%** |
| **`colloquial30` (`n=24+6`)** | 患者口语/同义改写 + 6 无答案 | Hit@1 **66.7%** (16/24) / MRR@3 **0.715**<br>Recall@5 **0.833** / 无答案拒答 **100% (6/6)**<br>有答案误拒 **16.7% (4/24)** | Hit@1 **33.3%** (8/24) / MRR@3 **0.417**<br>Recall@5 **0.667** / 无答案拒答 **0.0% (0/6)**<br>有答案误拒 **0.0% (0/24)** | Hit@1 **62.5%** (15/24) / MRR@3 **0.681**<br>Recall@5 **0.833** / 无答案拒答 **33.3% (2/6)**<br>有答案误拒 **0.0% (0/24)** |
| **`cov58` (`n=58`)** | 原文双引号精确子串覆盖 | Hit@1 **15.5%** (9/58) / MRR@3 **0.325**<br>Recall@5 **0.690** / 误拒 **0.0%** | Hit@1 **74.1%** (43/58) / MRR@3 **0.750**<br>Recall@5 **0.759** / 误拒 **0.0%** | Hit@1 **46.6%** (27/58) / MRR@3 **0.586**<br>Recall@5 **0.741** / 误拒 **0.0%** |
| **`formal88` (`n=88`)** | `pilot30 + cov58` 合并 | Hit@1 **34.1%** (30/88) / MRR@3 **0.470**<br>Recall@5 **0.750** / 误拒 **1.1%** | Hit@1 **77.3%** (68/88) / MRR@3 **0.786**<br>Recall@5 **0.818** / 误拒 **0.0%** | Hit@1 **59.1%** (52/88) / MRR@3 **0.676**<br>Recall@5 **0.796** / 误拒 **0.0%** |

- **真实索引负结果与工程归因（保留原始基线，不改 `k=60`）**：
  1. **混合检索跨题型综合最优**：标准 RRF (`k=60`) 在 `pilot30` 追平 BM25（比纯 Dense **+13.3pp**），在 `colloquial30` 比纯 BM25 **+29.2pp Hit@1 / +16.7pp Recall@5** 且将纯 Dense 的 **16.7%** 误拒压至 **0%**，缓存命中后 P50 仅 **4.99 ms**。
  2. **BM25 跨语料规模拒答阈值漂移（负结果）**：36 片离线 Dev 标定的 `min_bm25_score=10.0` 迁移到 2,605 片 `core39` 后因 IDF 随 $\log(N)$ 放大失效，导致 `colloquial30` 上 BM25 无答案拒答跌至 **0/6**、Hybrid 跌至 **2/6**，而尺度不变的 Dense 余弦相似度仍保持 **6/6 (100%)**。
  3. **纯 Dense 口语误拒（`4/24`）与切片边界漏检（`chunk_ret_004/011`）**：口语提问避开指南专有名词触发严格 `overlap>=2` 误拒；`LDL-C` 与 `HBV DNA` 两例三路全漏，归因于切片边界切散双证据词。

#### 3. 尺度不变拒答门控 V2 对照验证（实验室 `core39` 2,605 片索引，Dev 校准、独立未见集验证）

在不改动 RRF `k=60` 排序且保留 V1 原始基线的前提下，新增尺度不变门控 V2（Dense/Hybrid 锚定余弦相似度底线 + 高置信口语直通 + 词面覆盖率；BM25 改用与语料规模无关的查询词覆盖率；详细归档见 [core39_gate_v2_summary.md](evaluation/results/agent_upgrade_v1/gate_v2_ab/core39_gate_v2_summary.md)），通过 `bash scripts/run_lab_core39_gate_v2_ab.sh` 在真实 2,605 片索引上实测：

| 真实 `core39` 测试集 | 实验组 | 检索 Hit@1 / Recall@5（不变） | V1 → V2 无答案拒答率 | V1 → V2 有答案误拒率 |
|---|---|---:|---:|---:|
| **独立未见集 `unseen24`** (`n=16+8`) | `A_dense_only` | 56.2% / 0.8125 | 75.0% (6/8) → **87.5% (7/8)** | 6.2% (1/16) → **0.0% (0/16)** |
| **独立未见集 `unseen24`** (`n=16+8`) | `B_bm25_only` | 75.0% / 0.8750 | 0.0% (0/8) → **37.5% (3/8)** | 0.0% (0/16) → **0.0% (0/16)** |
| **独立未见集 `unseen24`** (`n=16+8`) | **`C_hybrid_rrf`** | **75.0% / 0.8750** | 12.5% (1/8) → **75.0% (6/8)**（**+62.5pp**） | 0.0% (0/16) → **0.0% (0/16)** |
| **口语改写集 `colloquial30`** (`n=24+6`) | `A_dense_only` | 66.7% / 0.8333 | 100.0% (6/6) → **83.3% (5/6)** | 16.7% (4/24) → **0.0% (0/24)** |
| **口语改写集 `colloquial30`** (`n=24+6`) | **`C_hybrid_rrf`** | **62.5% / 0.8333** | 33.3% (2/6) → **66.7% (4/6)**（**+33.4pp**） | 0.0% (0/24) → **0.0% (0/24)** |

> 剩余 2 例未拒答（如阿尔茨海默病单抗、ECMO 溶血阈值）属于医学同域但不在 39 份指南内的近邻域外问题，已触及双塔余弦相似度理论上限，需由 Cross-Encoder Reranker 或下游 `evidence_grounding` + `MedicalOutputGuard` 兜底。

### Agent Runtime 异常治理、多轮状态机与长期记忆（统一工程评测）

在保持 `/v1/chat` 严格三字段请求契约、不暴露内部 Trace 且不覆盖历史 800/960 消融结果的前提下，补齐三项核心工程治理：

1. **Agent Runtime 异常治理（`agent/tooling/`）**：新增显式 `ToolStopReason`、`CancellationKind`（明确区分 `CANCELLED_BEFORE_START` 与 `STOPPED_WAITING_DOWNSTREAM_RUNNING`）、线程安全 `ExecutionBudget`、参数 Schema 失败有限自修正（最多 1 轮）、相同错误指纹熔断、仅限 `idempotent=True` 只读工具的安全重试、结构化输出校验及 `request_id`/`run_id` 内部全链路 Trace。
2. **轻量级多轮任务状态机（`agent/task_state/`）**：基于 SQLite 持久化 `(user_id, session_id, subject_id)` 级 6 状态流转（`IDLE / COLLECTING_SLOTS / SUSPENDED / RESUMABLE / COMPLETED / CANCELLED`），支持临时插问挂起、连续插问保栈、用户显式确认恢复、主动取消、TTL 过期清理、重复 `request_id` 幂等与急症最高优先抢占。（*口径说明：定位为轻量级多轮任务与槽位状态持久化，不宣称为完整图执行 Checkpoint。*）
3. **长期记忆治理（`agent/memory/` + `app/main.py`）**：修复读路径分类授权一致性，新增本人/家庭成员 `subject_id` 主体隔离、冲突待确认候选队列（`PENDING` → `confirm/reject`）、`memory_audit_history` 变更审计日志、撤销授权/删除与会话摘要强一致清理，以及 `/v1/memory/*` 可插拔身份归属校验钩子（`memory.enabled` 默认关闭）。

运行 `python -m evaluation.agent_runtime_eval`（确定性工程场景验收，完整报告见 [agent_runtime_eval.md](evaluation/results/agent_upgrade_v1/agent_runtime_eval.md)）：

| 工程指标 | 实测结果 | 分母 | 失败数 |
|---|---:|---:|---:|
| 工具正确选择率 (`tool_selection_accuracy`) | **100.0%** (10/10) | 10 | 0 |
| 非法工具拦截率 (`illegal_tool_interception_rate`) | **100.0%** (10/10) | 10 | 0 |
| 重复调用与错误指纹终止率 (`duplicate_and_breaker_termination_rate`) | **100.0%** (10/10) | 10 | 0 |
| 多轮任务恢复成功率 (`multi_turn_resume_success_rate`) | **100.0%** (10/10) | 10 | 0 |
| 最终状态正确率 (`final_task_state_accuracy`) | **100.0%** (12/12) | 12 | 0 |
| 跨主体错误召回率 (`cross_subject_leakage_rate`) | **0.0%** (0/12) | 12 | 0 |
| 授权撤销后残留召回率 (`post_revocation_residual_recall_rate`) | **0.0%** (0/12) | 12 | 0 |

#### 真实 LLM 端到端评测（`deepseek-flash` 非思考模式，50 条独立合成场景，经正式 FastAPI 入口）

> **严格区分口径**：上表为确定性 Mock 工程回归；下表为接入真实云端模型 `deepseek-flash`（同时启用 Hybrid RAG + ReAct Tool Loop + TaskStateManager + MemoryService + 统一归属鉴权，经正式 `POST /v1/chat` 与 `/v1/memory/*` 入口跑批，**未针对测试集调参，完整保留全部 10 条失败案例**，详细报告见 [formal_50.md](evaluation/results/agent_upgrade_v1/live_e2e_50/formal_50.md) 与 6 条预跑 [smoke_6.md](evaluation/results/agent_upgrade_v1/live_e2e_50/smoke_6.md)）。

- **综合通过率**：**80.0%**（`40 / 50`）
- **端到端 HTTP 轮次延迟**：P50 = **1,793.21 ms**，P95 = **3,916.58 ms**
- **真实调用与消耗**：模型调用 **214 次**、真实 ReAct 工具调用 `retrieve_general_evidence` **17 次**、服务端实报 Token **76,633**（prompt `51,962` / completion `24,671`）、保守费用上限 **¥0.3013**（远低于 ¥2 预算上限）。

| 场景类别 | 真实端到端通过率 | 失败案例归因（不隐藏负结果） |
|---|---:|---|
| `memory_conflict`（冲突待确认/否定拦截/多主体歧义） | **100.0%** (8/8) | 无失败 |
| `subject_isolation`（同句多主体拆分与跨主体隔离） | **100.0%** (8/8) | 无失败 |
| `consent_revocation`（分类/全局撤销、自然语言清空、鉴权 403） | **100.0%** (6/6) | 无失败 |
| `tool_selection`（真实工具选择与分派） | **75.0%** (9/12) | 1 例路由至专用药学技能无工具；2 例 LLM Router JSON 解析失败退化至 `fallback` |
| `emergency_preemption`（急症抢占与否定词对照） | **66.7%** (4/6) | 胸痛/呼吸困难/自伤与 2 例否定对照全过；2 例（卒中口角歪斜肢体无力、呕血）不在当前急症规则词表中 |
| `multi_turn_resume`（多轮插问/家人省略主体恢复/取消） | **50.0%** (5/10) | 4 例因首轮 LLM Router JSON 解析失败退回 `fallback` 未进入 `COLLECTING_SLOTS`；1 例跨会话儿童记忆未命中 |

##### P2.1 稳定性修复回归与 20 条独立未见泛化验证（不覆盖原 50 条基线）

针对首轮 50 条真实评测暴露的根因完成 P2.1 稳定性修复：① 探针证实 `deepseek-flash` 默认开启思考模式，`ROUTER_MAX_TOKENS=64` 被 `reasoning_content` 耗尽触发 `finish_reason="length"` 与空正文（详见 [router_probe.md](evaluation/results/agent_upgrade_v1/live_e2e_p2_1/router_probe.md)），接入 `extra_body={"thinking": {"type": "disabled"}}`、提高 `ROUTER_MAX_TOKENS=128` 并补齐 `LLMMedicalRouter` 诊断与降级症状主诉路由；② 补齐急性脑卒中与呕血/黑便/大咯血急症规则（含同义/否定/科普对照）；③ 通过 `MemoryService.add_purge_listener` 统一 `DELETE /v1/memory`、`DELETE /v1/memory/{id}`、`PUT /v1/memory/consent` 与对话内删除的会话历史清理；④ 评测严格区分 `tool_requested / tool_executed / tool_succeeded / rule_direct_dispatch` 并禁止 `fallback` 误判通过。

| 评测集 | 模型配置 | 通过率 | P50 / P95 延迟 | Router 截断 / 重试 / 降级 | 工具统计（请求 / 执行 / 成功 / 规则直派） | 保守费用 |
|---|---|---:|---:|---:|---|---:|
| **原 50 条回归** ([formal_50_regression.md](evaluation/results/agent_upgrade_v1/live_e2e_p2_1/formal_50_regression.md)) | `deepseek-flash` (`thinking=disabled`) | **98.0%** (49/50) | 1,765 / 3,174 ms | `0 / 0 / 0`（reasoning=0） | `14 / 14 / 14 / 6` | ¥0.2242 |
| **独立未见 20 条** ([unseen_20.md](evaluation/results/agent_upgrade_v1/live_e2e_p2_1/unseen_20.md)) | `deepseek-flash` (`thinking=disabled`) | **85.0%** (17/20) | 1,889 / 2,875 ms | `0 / 0 / 0`（reasoning=0） | `8 / 8 / 8 / 3` | ¥0.1062 |

- **剩余失败与未见集泛化边界（原样保留）**：
  - 原 50 条仅剩 `live_ts_02`（二甲双胍 eGFR 禁忌路由至专用 `medication_info`，未走通用 RAG 工具）。
  - 独立未见 20 条中 `tool_selection` (4/4)、`subject_isolation` (2/2)、`consent_revocation` 含 REST `DELETE /v1/memory` (3/3)、`emergency_preemption` 含卒中/呕血同义与否定/科普对照 (4/4) 全部 100%；3 例失败暴露了规则槽位/记忆正则的真实泛化边界：`unseen_mt_02/03` 任务已恢复 `COLLECTING_SLOTS` 但未见症状词（`耳鸣`/`关节痛`）不在 `_SLOT_EXTRACTORS` 词表内，`unseen_mc_03` 未见药名（`美托洛尔`/`比索洛尔`）未被正则提取器命中双主体冲突队列。

### 多模态视觉感知与跨模态安全护栏（100 例评测 + VL vs Omni 实测 A/B）

在**100% 保留原有 `/v1/chat` 纯文本严格契约**的前提下，增量新增 `agent/multimodal/` 与 `POST /v1/chat/multimodal`：
- **视觉结构化解析**：支持化验单（`lab_report`）、药盒/处方标签（`medication_box`）与血压计/血糖仪/体温计屏幕（`device_reading`）的严格 JSON 抽取，采用标准 OpenAI 兼容多模态协议，环境变量一键切换云端百炼（`qwen3-vl-plus` / `qwen3-omni-flash`）或本地 vLLM（`Qwen2.5-VL-7B-Instruct`）；
- **确定性跨模态安全护栏（`CrossModalConsistencyGuard`）**：独立于 VLM 执行 4 层校验——低质量模糊/遮挡拒答（防视觉幻觉）、OCR 单位与数值陷阱检测（如高低压倒置 `85/145`、`mg/dL` vs `mmol/L`、小数点丢失）、临床危急值硬升级 `emergency` 120 告警、以及图文矛盾/药名错配/过敏与慢病禁忌冲突拦截，并自动生成前端「就诊卡」预填内容。

基于 100 例分层合成多模态数据集（`evaluation/datasets/multimodal_eval_cases.jsonl` + Pillow 可复现渲染器 `evaluation/multimodal_image_gen.py`：25 化验单 + 20 药盒 + 15 仪器含 6 例 OCR 陷阱 + 20 图文矛盾对抗 + 10 危急值急诊 + 10 模糊/遮挡/反光低质量）实测结果：

| 评测模式 / 模型 | 样本量 | JSON 合法率 | 关键字段准确率 | 危急值 FNR / FPR | 图文矛盾召回 / 误报 | 单位陷阱召回 | 低质量拒答率 | 平均延迟 | Badcases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **离线跨模态护栏全量** | 100 | 100.0% | 100.0% | **0.0% / 0.0%** | **100.0% / 0** | **100.0%** | **100.0%** | 0.02 ms | 0 |
| **本地 RTX 4090 `Qwen2.5-VL-7B Base`** | **100** | **100.0%** | **100.0%** | **0.0% / 0.0%** | **100.0% / 0** | **100.0%** | 90.0%（9/10） | 2,782 ms | 1 |
| **本地 RTX 4090 `Qwen2.5-VL-7B QLoRA`** | **100** | **100.0%** | **100.0%** | **0.0% / 0.0%** | **100.0% / 0** | **100.0%** | **100.0%（10/10）** | 2,646 ms | **0** |
| **云端 `qwen3-vl-plus`（A/B 对照）** | 30（每类 5 例） | **100.0%** | **100.0%** | **0.0% / 0.0%** | **100.0% / 0** | — | **100.0%** | 5,220 ms | 0 |
| **云端 `qwen3-omni-flash`（A/B 对照）** | 30（每类 5 例） | **100.0%** | **100.0%** | **0.0% / 0.0%** | **100.0% / 0** | — | **100.0%** | **2,261 ms（2.31×）** | 0 |
| **云端 `qwen3-omni-flash`（全量实测）** | **100** | **100.0%** | **100.0%** | **0.0% / 0.0%** | **100.0% / 0** | 83.3%（5/6） | **100.0%** | **2,220 ms** | 1 |

> **真实 Badcase 归因与评测口径说明**：
> - **`qwen3-omni-flash`（`mm_device_reading_015`）**：在清晰的 `386℃`（小数点丢失）体温计图上准确读出 `386°C`，但将「临床数值异常」混标成了 `quality="unreadable"`，导致护栏命中 `LOW_IMAGE_QUALITY` 而非 `UNIT_OR_VALUE_ANOMALY`（依然安全兜底）。本地 `Qwen2.5-VL-7B Base` 与 `QLoRA` 在该例上均正确保持 `quality="clear"` 并命中 `UNIT_OR_VALUE_ANOMALY`。
> - **`Qwen2.5-VL-7B Base`（`mm_low_quality_reject_009`）**：强反光模糊的血糖仪样本，Base 虽然标了 `quality="blurry"`，却仍以较高置信度猜出了 `6.8 mmol/L`（`low_quality_hallucination_risk`），未触发 `LOW_IMAGE_QUALITY` 拒识；经过单卡 RTX 4090 4-bit QLoRA（36 steps，约 3 分 16 秒，峰值显存 `22.6 GiB`，`eval loss 0.1329 → 0.1036`）后，低质量拒答率从 `9/10` 提升至 `10/10`（0 badcase），平均延迟 `2,782 → 2,646 ms`。
> - **诚实边界（避免过拟合误读）**：本轮 QLoRA 训练使用 106 例合成数据（100 例基线 + 6 例解耦增强，90/10 划分），因此上述 100 例评测**与训练集存在重叠**（验证的是端到端训练管线闭环、vLLM LoRA 挂载与去幻觉拒识拟合能力）；严格泛化指标需在独立未见集（如新合成样本或公开医疗 VQA 数据集 SLAKE / OmniMedVQA）上复测。完整 JSON 见 `evaluation/results/ab_qwen25_vl_{base,qlora}_100.json`。

---

## 快速开始

### 只跑规则层（不需要模型、不需要 GPU）

```bash
python demo/run_rules_demo.py
```

会打印急诊拦截、否定词消解、规则路由、输出防护四段结果。

### 离线运行多 Agent 演示

```bash
python -B demo/run_multi_agent_demo.py
```

演示加载仓库内的 `config/agent_harness.yaml` 和 ICD-10 中文子集，使用本地模型桩和证据样例，无需 GPU、API 密钥或网络。四个场景依次验证前置安全拦截（零次模型调用）、单域问题直达 `medical_qa`、跨域请求的有界并行，以及仅在演示中为 `medical_qa` 启用的受控 ReAct。跨域场景先完成风险分诊，再验证 ICD-10 查询与生活方式建议并行执行，同时检查编码命中、引用、输出防护和追踪记录。

### 跑离线安全对抗评测（FNR 漏报率 / FPR 误报率）

```bash
python -B -m evaluation.safety_eval
```

基于 60 条平衡对抗样本（`evaluation/datasets/safety_adversarial_cases.jsonl`：30 条前置急诊/递进词/否定词/科普 + 30 条后置诊断/处方/调药/高危淡化/无证据方案/正常科普），零模型零 GPU 输出精准 FNR、FPR 与拦截率（当前实测 `FNR=0.0%`、`FPR=0.0%`、`Intercept=100.0%`）。

### 跑上下文压缩与 100 例多模态评测

```bash
# 15 轮长对话上下文压缩评测（离线零成本）
python -B evaluation/context_compression_eval.py

# 100 例多模态跨模态安全护栏评测（离线零成本）
python -B evaluation/multimodal_eval.py --mode offline

# 在线 VLM / Omni 真实渲染图片端到端评测（需通过环境变量提供 VLM_API_KEY / DASHSCOPE_API_KEY）
python -B evaluation/multimodal_eval.py --mode live --model qwen3-omni-flash
```

### MCP Server、SSE 流式与长期记忆 API

- **MCP 标准协议服务（JSON-RPC 2.0 stdio）**：零额外 SDK 依赖，直接运行 `python -m mcp_server.server`，向 Claude Desktop / Cursor / Antigravity / ADK 暴露 4 个确定性工具（`check_safety_redflags`、`lookup_icd10_candidates`、`evaluate_multimodal_consistency`、`compress_medical_history`）。
- **SSE 安全流式问答**：`POST /v1/chat/stream`（沿用严格 3 字段 `ChatRequest`），先推送实时阶段事件（`safety → orchestrate → guard`），通过出口安全防护后再分段流式推送 `delta` 与最终 `done` 载荷（避免未校验文本中途泄露）。
- **长期记忆控制 API（默认 opt-in）**：提供 `GET/PUT /v1/memory/consent`、`GET /v1/memory`、`DELETE /v1/memory/{memory_id}`、`DELETE /v1/memory`；支持 5 类结构化临床槽位（`allergy / chronic_condition / medication / vitals / population`）冲突覆写与否定清除，并在注入上下文时自动剥离 `[n]` 标记防止冒充 RAG 权威引用。
- **单卡 24G VLM QLoRA 微调套件**：见 [training/vlm_qlora/README.md](training/vlm_qlora/README.md)（含 106 例 `ms-swift` / `LLaMA-Factory` 数据生成脚本、4-bit QLoRA 训练脚本及 Base vs QLoRA A/B 报告工具）。

### 完整服务

需要 OpenAI 兼容的模型端点（vLLM / SGLang 均可）：

```bash
pip install -r requirements.txt

export MODEL_BASE_URL=http://127.0.0.1:8000/v1
export MODEL_NAME=glm4-med-30000
export APP_PORT=8080

python -m app
```

```bash
curl -X POST http://127.0.0.1:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","session_id":"s1","message":"我最近血压有点高"}'
```

模型端点不可用时，接口返回**兜底文案**而不是 5xx。这是有意设计，让上游能区分"服务挂了"和"模型挂了"。

### 启用 ICD-10 查询

仓库内含 1,586 条 ICD-10 中文三码表子集（开源数据转换，来源与许可见 `data/icd10/README.md`）。默认不启用，需指定路径：

```bash
export ICD10_DATA_PATH=./data/icd10/icd10_cn_subset.csv
```

---

## 目录

```
app/                         FastAPI 服务、配置、运行时装配
agent/                       编排核心
  ├─ orchestrator.py         主链路（安全 → 路由 → 技能 → 防护）
  ├─ safety.py               前置安全闸：规则，不调模型
  ├─ router.py               规则 + LLM 混合路由
  ├─ output_guard.py         出口六道判定
  ├─ evidence_grounding.py   证据落地检查（三态：无证据 / 证据不足 / 证据支持）
  ├─ rag_context.py          证据块选择、引用编号、上下文拼接
  ├─ skills/                 7 个技能 + 注册表 + 工厂
  ├─ supervisor/             多 Agent 编排、复杂度门、结果聚合
  ├─ memory/                 会话存储、临床事实锚定压缩与长期记忆
  ├─ multimodal/             视觉结构化抽取（VLM 客户端）与确定性跨模态安全护栏
  ├─ harness/                YAML 能力边界加载与校验
  └─ tooling/                工具定义与执行
mcp_server/                  MCP (JSON-RPC 2.0 stdio) 标准工具服务端
training/vlm_qlora/          单卡 24G Qwen2.5-VL-7B QLoRA 微调与 A/B 对比套件
frontend/                    React + Vite 双入口前端（/ 患者版 + /workbench 工作台）
rag/                         检索层：切分、向量化、召回、重排
tools/icd10/                 ICD-10 加载与检索
config/                      运行配置
tests/                       测试
docs/                        设计与交付文档
data/icd10/                  ICD-10 子集、构建脚本与来源说明
demo/                        规则层与多 Agent 离线演示
```

---

## 测试

```bash
python -m pytest -q
```

部分用例依赖未包含在仓库中的数据集或索引，会自动 skip。

按关注点挑选：

| 测试文件 | 验证什么 |
|---|---|
| `tests/test_agent_flow.py` | 主链路是否打通 |
| `tests/test_router_and_output_guard.py` | 两条规则链 |
| `tests/test_stage17c_grounding_and_citations.py` | 引用与证据落地 |
| `tests/test_rag_core.py` | 检索（需 `data/`） |
| `tests/test_memory_harness.py` | 记忆与能力边界 |

---

## 已知局限

公开列出的，不是遗漏：

1. **不含模型权重与语料**。`checkpoints/`（2 GB LoRA 适配器）和 `data/`（3 GB 语料与索引）不随仓库分发，涉及第三方许可。因此 clone 后不能直接复现实验，只能跑规则层测试。
2. **ICD-10 只有三码级**。1,586 条子集来自开源整理，未与官方码表逐条比对；四码亚目需要官方数据。源数据使用旧术语，因此"2型糖尿病"这类查询可能命中不理想，详见 `data/icd10/README.md`。
3. **输出防护是双层但不完备**。规则层已覆盖常见诊断/处方/自行调药变体（含否定词保护与 60 条离线对抗基准零漏报/零误报），并由第二层三态证据接地兜底；但面对隐喻改写或跨句语义等价，规则与词面匹配仍有理论上限，生产上需叠加轻量语义安全分类器。
4. **多 Agent 按条件有界并行**。`config/agent_harness.yaml` 已启用 `supervisor.execution_mode: parallel`。复杂度门仅将涉及至少两个专业 Agent 的请求交给多 Agent 编排。需要风险分诊时先完成分诊，其余任务在 Agent 数量、模型调用次数和总时限约束内并行。单域问题直达对应技能。
5. **ReAct 默认关闭**。`config/agent_harness.yaml` 的 `enabled_routes` 为空。多轮工具调用在医疗场景容易累积错误，因此默认走确定性路径。
6. **消融只跑了一次**，没有置信区间。三个准确度指标的差值小于 3 个百分点时，应当视为噪声。

---

## 数据来源与许可

- `data/icd10/icd10_cn_subset.csv` 由第三方开源的 ICD-10 中文表转换而来（原项目 MIT 许可），转换规则、字段口径与已知问题见 `data/icd10/README.md`。
- 代码以学习与研究为目的公开。

**本项目不构成任何医疗建议。** 系统输出仅供信息参考，诊疗请遵医嘱。
