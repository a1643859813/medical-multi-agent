# Phase 2 交付报告：主控集成与端到端验收

> 生成时间：2026-11-05
> 范围：四个模块 A/B/C/D 第一轮开发成果的主控集成、阻断项修复、公共 Runtime 装配与端到端验收。
> 原则：不重构稳定核心模块、不删除历史实验结果、不覆盖其他对话修改、不 Mock 冒充真实测试、不削弱医疗安全策略。

---

## 1. 公共文件修改清单

### 1.1 主控统一修改的 5 个文件（已备份 + SHA-256 记录）

| 文件 | 修改内容 | 备份 SHA-256 |
|---|---|---|
| `app/config.py` | 新增 `RAG_CACHE_PATH`/`RAG_CACHE_ONLY`/`ICD10_DATA_PATH`/`SESSION_STORE_BACKEND`/`SESSION_DB_PATH`/`SUMMARY_THRESHOLD_TURNS` 环境变量解析；新增 `RAGSettings`/`ICD10Settings`/`SessionSettings` 数据类；新增 `_safe_session_db_path` 校验 | `689afd77…` |
| `app/runtime.py` | RAG 缓存路径可配置（默认指向 core39 缓存）+ `cache_only` 透传；新增 `_build_optional_icd10_index`（降级/报错/加载）；新增 `_build_session_store`（memory/sqlite 选择）；摘要默认关闭、显式配置才启用 | `83cc595a…` |
| `agent/harness/factory.py` | 把 `write_requires_explicit_opt_in` 传入 MemoryService（死配置转活） | `bd49f030…` |
| `agent/orchestrator.py` | 新增 `summarizer`/`summary_threshold_turns` 参数；`_summarize_history` 接入 conversation_summaries 读写（受 opt-in 门控） | `b00486ce…` |
| `config/agent_harness.yaml` | **未改动**（保持 `memory.enabled: false`、`react.enabled_routes: []`、supervisor 串行） | `25ca7ea5…` |

### 1.2 Memory 模块补充修复（第二阶段 + 补充验收）

| 文件 | 修改内容 |
|---|---|
| `agent/memory/contracts.py` | `ConsentProfile` 默认改为 opt-in（`memory_enabled=False` + 全部 `allow_*=False`） |
| `agent/memory/service.py` | 强制 `write_requires_explicit_opt_in`（非 True 抛 ValueError）；`retrieve_for_agent`/`get_summary`/`upsert_summary` 加 opt-in 门控 |
| `agent/memory/policy.py` | 未改动（`validate` 已通过 `consent.get_consent` 检查 `memory_enabled`） |
| `agent/harness/factory.py` | 见上 |

### 1.3 未改动的关键文件（严格遵守约束）

- **`agent/model_client.py`**：SHA-256 `4fc12812…` 与备份完全一致，历史修改完整保留（`max_tokens` 参数）。
- 归档目录、历史实验结果 ZIP、评测 gold、训练配置均未改动。

---

## 2. 模块接口集成图

```
                         ┌──────────────────────────────────────────────┐
                         │           app/runtime.py (主控装配)          │
                         └──────────────────────────────────────────────┘
        Settings(env) ──► 读取 RAG_INDEX_PATH / RAG_CACHE_PATH / RAG_CACHE_ONLY
                          │          ICD10_DATA_PATH / SESSION_STORE_BACKEND
                          │          SUMMARY_THRESHOLD_TURNS / MEMORY_DB_PATH
                          ▼
   ┌───────────────┐  ┌───────────────┐  ┌────────────────────┐  ┌──────────────┐
   │  RAG (A)      │  │  ICD-10 (B)   │  │  Memory (D)        │  │  Agent (C)   │
   │ retriever     │  │ ICD10Search   │  │ InMemory / SQLite  │  │ Router       │
   │  + reranker*  │  │  Index        │  │ MemoryService      │  │ Supervisor   │
   └──────┬────────┘  └──────┬────────┘  │  + Summarizer      │  │ Executor     │
          │                  │           └───────┬────────────┘  └──────┬───────┘
          │   retriever=     │ icd10_index=       │  memory_service=      │
          └──────────────┬───┴───────────────────┴───────────────────────┘
                         ▼
              HarnessFactory(model_client, retriever, icd10_index).build(config)
                         │
                         ▼
              MedicalAgentOrchestrator(...)
                         │  handle(user, session, message)
                         ▼
   Safety ──► Session(get_messages) ──► Summarize*(阈值触发) ──► Memory(写意图/读上下文)
                         │
                         ▼
              Router.route ──► Supervisor(串行) 或 Skill
                         │
                         ▼
              OutputGuard ──► AgentResponse
   (* reranker 可选，缺权重/依赖时自动退回纯向量检索；* 摘要默认关闭)
```

**关键数据流**：用户输入 → 安全前置检查 → 短期记忆读取 →（可选）历史摘要压缩 → 长期记忆读写（opt-in 门控）→ 路由 → Supervisor 多角色串行 / 单 Skill →（可选）RAG 检索 + 可选 Reranker → 证据整合 → 输出守卫 → 白名单响应。

---

## 3. 实际运行测试结果

| 阶段 | 命令 | 结果 |
|---|---|---|
| 全量测试 | `pytest -q -p no:cacheprovider` | **1163 passed, 2 skipped, 0 failed** |
| RAG 相关 | `test_api_runtime`/`test_rag_core`/`test_cache_only`/`test_local_rag_verify` 等 | 148 passed, 1 skipped |
| ICD-10 相关 | `test_icd10_module`/`test_stage13_icd_sentence`/`test_tool_registry` | 95 passed |
| Agent/Harness | `test_agent_flow`/`test_supervisor_*`/`test_harness_*`/`test_router_and_output_guard` 等 | 368 passed |
| Memory/Session | `test_memory_*`/`test_stagef_runtime`/`test_memory_summary_integration` | 通过 |
| 真实 RAG 只读验证 | `python -m evaluation.local_rag_verify --skip-reranker` | exit 0，8 项指标 delta 全 0 |

> 2 skipped 均为既有的 `reportlab`（PDF 用例）与 `test_local_rag_verify` 中 reranker 缺失的诚实跳过，非本轮引入。

---

## 4. 真实功能可用情况

| 能力 | 状态 | 说明 |
|---|---|---|
| RAG 向量检索 | ✅ 真实可用 | `tmp/lab_index`（2605 chunks/1024 维）+ cache-only 命中 formal88 真实 query 返回 3 chunk |
| cache-only 严格只读 | ✅ 真实可用 | 未命中 query 正确抛 `CacheMissError`，不 fallback API |
| Reranker | ⚠️ 降级可用 | 缺 `sentence-transformers` + BGE 权重，自动退回纯向量检索（如实标注，不冒充） |
| ICD-10 查询 | ⚠️ 降级可用 | 无真实数据，`ICD10_DATA_PATH` 未配置时安全降级为"未配置"；显式配置错误则明确报错 |
| Memory 长期记忆 | ✅ 代码可用 | opt-in 默认关闭，显式授权后启用；授权门控覆盖写/读/summary/consolidate |
| Session 持久化 | ✅ 代码可用 | 默认 InMemory；`SESSION_STORE_BACKEND=sqlite` 时启用 SQLiteSessionStore |
| 会话摘要 | ✅ 代码可用（默认关闭） | `SUMMARY_THRESHOLD_TURNS` 显式配置后启用，零 LLM 提取式 |
| Supervisor 多角色 | ✅ 可用 | 串行执行，复用 7 个 Skill |
| 安全前置/输出守卫 | ✅ 可用 | 高风险关键词拦截 + 输出守卫 |

---

## 5. 仍然被阻断的功能

| 项 | 状态 | 阻断原因 |
|---|---|---|
| 真实 GLM-4 HTTP 集成 | ⛔ 未验证 | 本地无真实模型端点，测试均以 Mock/Stub 覆盖 |
| Tool Calling / ReAct 真实端点 | ⛔ 待探测 | `react.enabled_routes: []` 保持关闭；需运行 `evaluation/tool_calling_probe.py` 探测真实端点后再决定 |
| 真实 BGE Reranker | ⛔ 未验证 | 本地无 BGE 权重 + `sentence-transformers` 未装 |
| 真实 ICD-10 数据 | ⛔ 未获取 | 数据来源授权未落地，禁止用 fixture 冒充 |
| Docker 生产部署/压测 | ⛔ 未验证 | 仅有静态配置，无真实 build/up |

---

## 6. 简历功能完成度评估

| 模块 | 完成度 | 可对外宣称（附口径） |
|---|---|---|
| A / RAG | 90% | 真实 Embedding API + FAISS 检索已复现（cache-only 严格只读）；Reranker 降级为向量检索 |
| B / ICD-10 | 80% | 编码查询工具完备 + 数据加载/校验；缺真实数据（降级路径正确） |
| C / Agent 执行链 | 85% | Router/Supervisor/Executor/7 Skill 完整；ReAct/Tool Calling 待真实端点探测 |
| D / Memory | 85% | opt-in 授权门控全覆盖（写/读/summary/consolidate）；SQLite 持久化 + 摘要可用 |

**诚实边界（必须随简历一起说）**：
- 测试全绿 ≠ 真实 GLM HTTP 集成已验证；API 测试以 Fake/Stub 为主。
- RAG 的 Hit@1 未见提升（语义切分提升的是长证据 Hit@3/5），不夸大。
- 不宣称"症状诊断能力""自主 Swarm""99.8% 可用性"。

---

## 7. 三个端到端演示运行说明

### 演示 1：默认运行时装配 + 完整问答流程（零网络）

```bash
cd "chatglm-med-full"
# 需先以 Mock 替换模型客户端（无真实端点），走完整 handle 流程
# 验证：7 个 skill route、Supervisor 串行、InMemorySessionStore、安全拦截
```

### 演示 2：RAG 检索增强（真实索引 + cache-only 严格只读）

```bash
export SEMANTIC_CHUNK_API_KEY="<占位，cache-only 下不真实调用>"
python -m evaluation.local_rag_verify --skip-reranker
# 输出：exit_code 0，8 项指标 delta 全 0，88/88 chunk_id 一致
# 或运行时装配：RAG_INDEX_PATH=tmp/lab_index RAG_CACHE_ONLY=true
```

### 演示 3：Memory opt-in 授权 + 会话摘要（零 LLM）

```bash
# 通过测试验证：
python -m pytest tests/test_memory_module_d.py::OptInIndirectPathTests -v
python -m pytest tests/test_memory_summary_integration.py -v
# 验证：未授权拒绝写/读/summary/consolidate；授权后恢复；撤销后阻断
```

---

## 8. 约束遵守情况

- ✅ 未重构稳定核心模块（只做最小接线与授权门控补齐）
- ✅ 未删除历史实验结果（归档目录、ZIP、评测 gold 原样保留）
- ✅ 未覆盖其他对话修改（5 个公共文件在集成前备份 + SHA 校验，`model_client.py` 零改动）
- ✅ 未将 Mock 冒充真实测试（真实 RAG 用真实索引+缓存复现；缺 reranker/数据如实标注）
- ✅ 未将未授权数据用于正式数据集（ICD-10 无真实数据，只用降级路径）
- ✅ 未削弱医疗安全策略（反而把 opt-out 修正为真正的 opt-in，并补齐 summary/retrieve 旁路门控）
