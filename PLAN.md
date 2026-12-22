# `medical-multi-agent` AI Agent 研发专项升级方案 (`PLAN.md`)

> **基准提交**：`main @ 1c9e3ca`  
> **目标岗位**：AI Agent 开发 / 大模型应用开发 / RAG 工程师 / 智能体平台研发 / AI 后端开发  
> **红线约束**：
> - 不推倒重构，不迁移至 LangGraph；不新增模型微调实验（多模态训练归属 `MedVision-Align`）。
> - 严守 `/v1/chat` 严格三字段请求契约（`message` / `user_id` / `session_id`，`extra="forbid"`）与 6 字段公开响应契约；不随意将内部 Trace 对外暴露。
> - 保留原有 800 次、960 次消融实验及历史结果目录，**绝不覆盖旧数据**。
> - 按 **P0 → P1 → P2** 分阶段独立提交与验证，本轮仅审计与定案，待确认后逐阶段执行。

---

## 一、第一阶段：现有架构审计（基于源码逐项核查）

| 审计模块 | 核心文件 | 已有能力（直接复用，不重复造轮子） | 缺失能力 / 潜在风险 |
| :--- | :--- | :--- | :--- |
| **1. Orchestrator 与调用链** | `agent/orchestrator.py` | 完整链路：`Safety precheck → Session → Rolling Summary → Memory write → Router → Memory read → Supervisor / SkillRegistry → OutputGuard → Save`；内置 `StageTraceCollector` 计时。 | ① `_save_exchange` 分两次调用 `append_message`，并发同会话下非原子；② 缺少任务状态机挂钩点（位于 Safety 之后、Router 之前）；③ `trace.request_id` 未透传到 `ControlledToolExecutor`。 |
| **2. Supervisor 并行执行** | `agent/supervisor/parallel_executor.py`<br>`agent/supervisor/request_budget.py` | `AgentGroup` 按 `AgentName` 分桶；`SymptomRiskAgent + RISK_TRIAGE` 优先执行，超时即 `CONSERVATIVE_RISK_FALLBACK`；`_AgentFactory` 每组独立实例化 Skill 防并发污染；`RequestBudget` 用 `RLock` 原子预留槽位与模型调用成本；显式 `pool.shutdown(wait=False, cancel_futures=True)` 丢弃迟到结果。 | ① Python 同步线程无法硬杀阻塞中的下游调用，`shutdown(wait=False, cancel_futures=True)` 仅代表**停止等待**（未启动任务被取消，已运行任务继续跑完但结果被丢弃），当前状态码未显式区分 `STOPPED_WAITING` 与 `CANCELLED_BEFORE_START`；② `RequestBudget` 按静态 `declared_model_call_cost` 计费，尚不支持动态工具预算联动。 |
| **3. Skills 注册与工具权限** | `agent/skills/*`<br>`agent/tooling/registry.py`<br>`agent/harness/factory.py` | 7 个业务 Skill 映射 7 类路由；`ToolRegistry` 封闭白名单 + 禁止敏感入参键（`url`/`path`/`top_k`/`exec`/`shell` 等）+ 强制 `additionalProperties: false` 与非空 `required`；`HarnessFactory` 按 YAML 白名单过滤 Skill 与 Tool。 | ① 仅 2 个工具（`retrieve_general_evidence`, `lookup_icd10_candidates`）；② `MedicalTool` 缺少 `idempotent` / `side_effect_level` 声明；③ 工具返回 `ToolResult.data` 缺少统一结构化输出校验契约（仅靠执行器硬编码裁剪 `chunks`/`candidates`）。 |
| **4. RAG 检索与证据校验** | `rag/retriever.py`<br>`rag/vector_store.py`<br>`rag/runtime.py`<br>`agent/skills/evidence_rag.py` | `FaissVectorStore`（L2 归一化 `IndexFlatIP`）+ `InMemoryVectorStore`；`retrieve_with_status()` 支持 fail-closed `LocalCrossEncoderReranker` 降级码；`EvidenceRAGSkill` 已有来源/文档类型白名单、Stage 10 高危词面重叠闸门、`ContextBudget` 与 `evidence_grounding`。 | ① **纯 Dense 单路召回**：无 BM25 稀疏检索、无医疗术语/药名/英文缩写/数字单位分词器、无 RRF 融合、无 `dense/bm25/hybrid` 模式开关；② **历史失败根因明确**（见下节）：`core39` 88 题上 Doc Hit@1 高达 93.18%，但 Evidence Hit@1 仅 **42.05%**（58 题覆盖子集仅 **24.14%**），大量失败落在 `LDL-C`、`HBV DNA`、`DILI`、`RUCAM`、`奥司他韦` 等精确术语/缩写排序靠后；③ `evaluation/retrieval_metrics.py` 只有文档级指标，缺少 Chunk 级 `Chunk Hit@1`、`Recall@5`、`MRR@3`、完整证据覆盖率、无答案拒答/有答案误拒及 P50/P95 延迟独立统计。 |
| **5. Memory 与会话状态** | `agent/memory/*`<br>`agent/sqlite_session_store.py`<br>`app/main.py` | `SQLiteMemoryStore` + `ConsentManager` + 5 类临床槽位（`allergy`/`chronic_condition`/`medication`/`vitals`/`population`）+ 写路径 `FORBIDDEN_SOURCES` 拦截（防模型/RAG/工具污染）+ REST API + YAML 默认 `memory.enabled: false`。 | ① **高危漏洞（读写授权不一致）**：`MemoryPolicy.validate()` 写时检查分类授权，但 `MemoryService.retrieve_for_agent()`（`service.py:36`）与 `GET /v1/memory`（`main.py:431`）**读时只查全局 `memory_enabled`，漏查分类开关**（撤销 `allow_health_context` 后旧记录仍会泄露进 Prompt）；② **无健康主体隔离**：无 `subject_id` / `subject_relation`（本人 vs 父母/子女），代问家人会污染本人画像；③ 无待确认候选表（`pending_candidates`）与独立变更历史表；④ `disable_memory()` / 撤销授权不会清理 `orchestrator._session_summaries` 与 `conversation_summaries`；⑤ `/v1/memory/*` 尚无身份认证与 `user_id` 归属校验钩子。 |
| **6. ReAct 实际启用状态** | `config/agent_harness.yaml`<br>`agent/skills/tool_assisted_qa.py` | `ToolAssistedMedicalQASkill` 与 `ControlledToolExecutor` 已完整接入，具备三阶段定长循环与无证据声明剥离。 | 默认配置中 `react.enabled_routes: []` 且 `allow_in_multi_agent: false`，**线上默认关闭**；仅在显式配置 `medical_qa` 路由时启用。 |
| **7. 工具预算、超时与异常** | `agent/tooling/executor.py`<br>`agent/tooling/contracts.py` | 已有 `max_tool_calls`、`NOT_REGISTERED`、`DUPLICATE_CALL`（精确 `(name, sorted_args)`）、`_validate_arguments`、协作式总墙钟 `TIMEOUT`、`LOOP_OVERRIDE`。 | ① `ToolExecutionContext.request_id` 在 `executor.py:241` 硬编码为 `""`，未串联 `request_id`/`run_id`；② 缺少**相同错误指纹熔断**；③ 参数校验失败直接丢弃并降级，无结构化错误反馈与有限自修正（最多 1 次）；④ 缺少显式 `stop_reason` 枚举；⑤ 无幂等标志控制重试策略，无单工具超时与“停止等待 vs 真正取消”区分。 |
| **8. API 契约与现有测试** | `app/schemas.py`<br>`app/main.py`<br>`tests/`（1,567 测例） | `/v1/chat` 严格 3 字段入参 / 6 字段出参；`/v1/chat/stream` 门控 SSE；`/v1/chat/multimodal` 多模态；`AdmissionGate` 并发准入；1,567 后端单测 + 31 前端单测全绿。 | 新增能力需严格向后兼容，不能破坏任何现有 1,567 条单测，也不能向公开 `/v1/chat` 响应泄露内部 `TraceInfo`。 |

---

## 二、分阶段最小改动实施计划（P0 → P1 → P2）

### 阶段 P0（最高优先级）：RAG 混合检索 + 失败归因 + 独立 Dev/Test 评测

> **目标**：在不破坏现有 `Retriever`、FAISS 索引和 `ICD10SearchIndex` 的前提下，补齐工业级中文医疗 Hybrid RAG，并用**严格切分且零泄露的 Dev/Test 数据集**证明增益。

1. **前置失败归因分析（先诊断再写代码）**
   - 核查现有 `evaluation/datasets/chunking_core39_cases.jsonl`（88 题）及 `evaluation/results/chunking_core39_embedding_v4_formal88.json` / `retrieval_cases.jsonl` 中的失败样本，分类归因：`语义召回不足` vs `关键词/缩写/单位精确匹配缺失` vs `切片边界质量` vs `语料缺失`，输出简明诊断结论。
2. **医疗领域中文分词器（`rag/medical_tokenizer.py`）**
   - 零重依赖纯 Python 实现（兼容离线 CI 与无额外二进制环境）：
     - 保留完整英文缩写与连字符术语（如 `LDL-C`、`HbA1c`、`HBV`、`DNA`、`DILI`、`RUCAM`、`ACEI`、`ARB`、`eGFR`、`ICD-10`）；
     - 保留数值 + 单位复合词（如 `140/90mmHg`、`6.1mmol/L`、`5mg/d`、`75g`）；
     - 内置高频医疗术语/药名词典优先切分 + 中文 2-gram / 词干回退，避免把药名（如“奥司他韦”“阿司匹林”“二甲双胍”）切碎。
3. **BM25 稀疏检索与持久化索引（`rag/bm25_store.py`）**
   - 实现标准 Okapi BM25（`k1=1.5, b=0.75` 可配置），直接基于现有 `DocumentChunk` 列表构建内存/JSON 持久化稀疏索引，无需重新调 Embedding API。
   - **完全保留现有 `tools/icd10/` 专用检索与 `FaissVectorStore` 原始 Dense 基线**。
4. **多模式检索器与 RRF 融合（扩展 `rag/retriever.py` 与 `rag/runtime.py`）**
   - 新增独立可配置模式：`retrieval_mode: Literal["dense", "bm25", "hybrid"]`（默认 `"dense"` 保持 100% 向后兼容；评测和显式配置切 `"hybrid"`）。
   - 双路召回：Dense Top-N + BM25 Top-N → **RRF 融合**（`score = sum(1 / (k + rank))`，初始 `k=60`）→ `chunk_id` 去重 → `score_threshold` / `max_chunks_per_document` 过滤 → 保留 `retrieval_source`（`dense` / `bm25` / `both`）与各路原始排名用于证据来源追踪；保留现有可选 `Reranker` 接在 RRF 之后。
   - `RetrievalResult` 扩展非破坏性字段（默认兼容旧构造）：`retrieval_mode`、`dense_count`、`bm25_count`、`fused_count`。
5. **独立 Dev / Test 检索评测体系（`evaluation/hybrid_retrieval_eval.py`）**
   - 构建独立分层数据集（**Dev / Test 严格隔离，绝不使用 Test 调参**）：
     - `evaluation/datasets/hybrid_retrieval_dev.jsonl`（开发/调参集）
     - `evaluation/datasets/hybrid_retrieval_test.jsonl`（最终锁定测试集，包含：常规医疗问答、英文缩写/药名/数字单位精确检索、多证据片段覆盖、**无答案问题**、**有答案易混淆问题**）
   - 统一运行 4 组对照：`A. Dense Only` / `B. BM25 Only` / `C. Dense + BM25 + RRF (k=60)` / `D. Hybrid + Reranker（可选，未配模型时诚实标明 skipped）`。
   - **严格分离「检索层指标」与「最终回答层指标」**，全部输出分母与失败案例清单：
     - `Chunk Hit@1`、`Recall@5`、`MRR@3`、`完整证据覆盖率`
     - `无答案问题拒答率`、`有答案问题误拒率`
     - `检索 P50 / P95 延迟 (ms)`
   - 新增单测：`tests/test_hybrid_retrieval.py`。

---

### 阶段 P1：Agent Runtime 工程增强

> **目标**：在现有 `ControlledToolExecutor`、`ToolRegistry`、`ParallelExecutor` 上精准补缺，不破坏既有单测与对外 API。

1. **Tool 契约与结构化校验增强（`agent/tooling/contracts.py`, `registry.py`）**
   - `MedicalTool` 增加只读安全属性：`idempotent: bool = True`、`side_effect: Literal["read_only", "stateful"] = "read_only"`、`output_schema` 校验钩子（`validate_output(data)`）。
   - 对非幂等/有副作用工具禁止自动重试。
2. **ControlledToolExecutor 异常治理升级（`agent/tooling/executor.py`）**
   - **显式 `ToolStopReason` 枚举**：`COMPLETED` / `NO_TOOL_CALL` / `MAX_TOOL_CALLS` / `DUPLICATE_CALL_BLOCKED` / `ERROR_FINGERPRINT_BREAKER` / `BUDGET_EXHAUSTED` / `TIMEOUT_STOP_WAITING` / `LOOP_OVERRIDE` / `UNREGISTERED_TOOL` / `MODEL_ERROR`。
   - **参数异常反馈 + 有限自修正（最多 1 轮，计入全局模型/工具预算）**：参数 Schema 校验失败时，返回结构化错误原因给模型修正一次；若仍失败或超预算则安全终止。
   - **相同错误指纹熔断**：记录 `(tool_name, error_code, normalized_reason)` 指纹，连续命中阈值（默认 2 次）立即熔断并标记 `ERROR_FINGERPRINT_BREAKER`。
   - **单工具超时与“停止等待 vs 真正取消”明确区分**：
     - 区分 `CANCELLED_BEFORE_START`（尚未提交/进入执行即取消）与 `STOPPED_WAITING_DOWNSTREAM_RUNNING`（同步工具/线程超时后主线程停止等待并丢弃迟到结果，不伪称已强杀底层调用）；同步补齐 `ParallelExecutor` 的同类状态标注。
   - **仅对 `idempotent=True` 的可恢复瞬态异常做有限重试（最多 1 次）**，超预算不重试。
   - **`request_id` / `run_id` 全链路内部 Trace**：`Orchestrator` → `ToolAssistedMedicalQASkill` → `ControlledToolExecutor` → `ToolExecutionContext` 透传 `request_id` 与生成的 `run_id`，记录结构化事件（仅内部日志/Trace，不暴露到 `/v1/chat` 响应）。
   - **并发安全全局执行预算**：抽离/复用线程安全 `ExecutionBudget`（`RLock`），支持在并行路径下安全共享预算计数。
3. **测试验证**：新增 `tests/test_runtime_hardening.py`（覆盖非法工具拦截、Schema 校验与有限修正、重复调用拦截、相同错误指纹熔断、非幂等禁止重试、停止等待 vs 取消区分、并发预算安全、Trace 关联）。

---

### 阶段 P2：多轮任务状态管理（第四阶段）+ 长期记忆完善（第五阶段）

#### P2-A：轻量级多轮 Task State Machine（`agent/task_state/`）
- **状态枚举**：`IDLE` / `COLLECTING_SLOTS` / `SUSPENDED` / `RESUMABLE` / `COMPLETED` / `CANCELLED`。
- **核心设计与隔离约束**：
  - 持久化至 SQLite（支持 `:memory:` 测试与独立表 `task_states`），主键隔离 `(user_id, session_id, subject_id)`，含 `version`（乐观锁版本）、`state`、`task_type`、`slots_json`、`pending_stack_json`、`expires_at`、`last_request_id`（用于**重复请求幂等处理**）。
  - **严格诚实口径**：明确定义为「轻量级多轮任务状态与槽位持久化」，**绝不描述为完整图执行 Checkpoint**。
  - **紧急风险永远最高优先**：`SafetyChecker.check_pre()` 仍在最前面；触发高危/自伤告警时直接输出紧急指引，不因状态机拦截或误恢复。
  - **完整流转**：
    1. 症状采集/分诊追问中进入 `COLLECTING_SLOTS`；
    2. 用户临时插问（如药品/科普/指南）→ 原任务压入挂起状态 `SUSPENDED` → 正常回答插问 → 状态置为 `RESUMABLE` 并在回复/追问中询问是否继续原任务；
    3. 用户明确确认恢复 → 恢复原槽位继续；
    4. 用户明确放弃/取消（“不用了/取消/算了”）→ 置 `CANCELLED`，永不自动恢复；
    5. 超过 TTL（如默认 30 分钟）→ 自动过期清理，不自动恢复失效任务。
  - **可开关**：默认通过配置/参数显式开启，不影响无状态单轮旧单测。
- **回放测试**：`tests/test_task_state_machine.py`（覆盖正常恢复、单次插问、连续插问、跨主体隔离、超时过期、用户取消、重复请求幂等、紧急风险抢占）。

#### P2-B：长期记忆完善（`agent/memory/` + `app/main.py`）
- **先修高危缺陷，再补全治理能力**：
  1. **修复读写分类授权一致性**：`MemoryService.retrieve_for_agent()` 与 `GET /v1/memory` 必须同时校验全局 `memory_enabled` 和 4 个分类开关（`allow_profile` / `allow_health_context` / `allow_goals` / `allow_episodes`），确保撤销任意分类授权后**残留召回率 = 0%**。
  2. **健康主体隔离（`subject_id` / `subject_relation`）**：在 `memories` 表与 `MemoryCandidate` 增加 `subject_id`（默认 `"self"`，支持 `"family:mother"` / `"family:father"` / `"family:child"` 等）；提取器识别“我妈/我爸/家里老人/孩子”等代问主语，自动隔离，防止家人病史污染本人 `self` 画像。
  3. **待确认记忆候选（`pending_candidates`）与冲突检测**：对新旧事实冲突或高敏感健康声明支持写入待确认候选态（`PENDING`），提供显式确认/拒绝流转；记录 `memory_audit_history`（来源、有效时间 `valid_from`/`expires_at`、修改前/后值、操作类型）。
  4. **删除、撤销授权与会话摘要强一致**：`disable_memory()`、`update_consent(memory_enabled=False)`、`delete_all()` 同步清理 `conversation_summaries` 与 `orchestrator._session_summaries`，防止已撤销记忆通过摘要回流。
  5. **防污染与最小权限**：保留并加固 `FORBIDDEN_SOURCES`（外部 RAG 文档与模型推断严禁写入长期记忆）；审查并保持 Agent 最小权限视图（`supervisor: ()`、`medical_research: (HEALTH_CONTEXT,)` 等）。
  6. **安全默认与鉴权前置核查**：YAML 维持 `memory.enabled: false`；为 `/v1/memory/*` 预留可插拔身份鉴权/归属校验依赖（`verify_memory_owner`），并在文档与代码注释中明确生产启用前置条件。
- **测试验证**：`tests/test_memory_p2_hardening.py`。

---

### 第六阶段：统一评测体系收口（`evaluation/agent_runtime_eval.py`）

- **不覆盖旧目录**：所有新增评测结果写入独立目录 `evaluation/results/agent_upgrade_v1/`。
- **统一输出 7 项新增工程指标（全部带分母、失败案例、运行命令与实际结果）**：
  1. 工具正确选择率（Tool Selection Accuracy）
  2. 非法工具拦截率（Unregistered / Policy-Denied Interception Rate）
  3. 重复调用终止率（Duplicate Call / Error-Fingerprint Termination Rate）
  4. 多轮任务恢复成功率（Multi-Turn Task Resume Success Rate）
  5. 最终状态正确率（Final Task State Accuracy）
  6. 跨主体错误召回率（Cross-Subject Leakage Rate，目标 0%）
  7. 授权撤销后残留召回率（Post-Revocation Residual Recall Rate，目标 0%）

---

## 三、待你确认事项（确认后立即按阶段开工）

1. **阶段确认**：你是否同意先启动 **P0（RAG 混合检索 + 失败归因 + 独立 Dev/Test 评测）**，做完、跑通全量测试并提交验收后，再逐阶段推进 **P1 → P2 → 第六阶段**？
2. **本地仓库路径**：当前本地已同步的最新 `medical-multi-agent`（`main @ 1c9e3ca`）位于之前的 scratch 目录；是否需要我把它干净地 clone/同步到一个固定项目路径（例如 `d:\作业\暑期开始学\项目\medical-multi-agent`）下进行开发与提交？
3. **P0 评测语料确认**：当前本机仓库中 `data/rag/` 未存放 `core39` 原始 39 份 PDF/FAISS 索引（在实验室或本地其他目录），本机有完整的 `tests/fixtures/` 与 `evaluation/datasets/chunking_core39_cases.jsonl`（88 题）及历史结果 JSON。P0 的离线/可复现 Dev/Test 评测集我计划基于仓库内可自包含运行的医疗语料构建（保证任何机器 `pytest` 与评测脚本 0 门槛一键复现），同时脚本也支持 `--index-dir` 直接接入实验室的 `core39` 2,605 片索引跑真实对照——你看这样安排可以吗？
