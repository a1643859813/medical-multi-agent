# 模块 D：Memory + 上下文管理 —— 审查与增强设计

> 状态：只读审查，未修改任何源码 / Schema / 数据库。
> 目标：在复用现有实现的基础上，完善短期记忆、长期记忆、上下文管理与记忆更新机制。

---

## 0. 结论速览（TL;DR）

当前项目**已经有一个结构完整、且明显做过安全加固的 Memory 模块**（`agent/memory/` 共 10 个文件），并非空白。它已经覆盖了本任务列出的**绝大部分长期记忆能力**。真正缺失、需要增强的是三块：

1. **短期记忆持久化** —— 当前 `InMemorySessionStore` 是纯内存、进程重启即丢，且无跨进程一致性。
2. **上下文压缩 / 长对话摘要** —— 目前只有“按条数截断”（20 条消息），没有摘要、没有 token 预算、没有“近期优先 + 压缩历史”机制。
3. **consolidation（记忆固化/摘要）是空壳** —— 有接口和开关，但 `Consolidator.generate()` 只是玩具实现，且链路里根本没人调用。

其余（存储、检索、更新、去重、过期、隔离、授权、安全策略、降级）**已经实现且通过单测**。

---

## 1. 当前 Memory 架构

### 1.1 模块文件清单（`agent/memory/`）

| 文件 | 职责 | 状态 |
|---|---|---|
| `contracts.py` | 全部数据类与枚举（MemoryRecord / Candidate / ConsentProfile / MemoryType / SourceType / Sensitivity / RequestedAction） | 完整 |
| `store.py` | `SQLiteMemoryStore`：SQLite 持久化，线程安全（RLock），CRUD + upsert + supersede + 过期 | 完整 |
| `consent.py` | `ConsentManager`：按用户 + 按类型粒度的授权开关 | 完整 |
| `policy.py` | `MemoryPolicy`：写入校验（授权、禁用来源、健康信息必须 user_reported、值长度上限 500） | 完整 |
| `manager.py` | `MemoryManager`：写入口，串联 policy 校验 → store 落库 | 完整 |
| `extractor.py` | `CandidateExtractor`：仅“显式指令”触发记忆提取（关键词匹配，非 LLM） | 基础（规则式） |
| `ranking.py` | 记忆打分（关键词命中 + 类型优先级 + 重要性 + 时间衰减） | 基础（非向量） |
| `retriever.py` | `MemoryRetriever`：按用户 + 类型过滤 + 打分排序取 TopK | 完整 |
| `context.py` | `build_context`：把记忆拼成受预算限制的注入文本 | 完整（但有编码坑，见 6） |
| `service.py` | `MemoryService`：对外统一门面（写意图 / 检索 / 建上下文 / 授权 / 删除 / 过期 / consolidate） | 完整 |
| `consolidation.py` | `Consolidator`：长对话固化摘要 | **空壳** |

### 1.2 与 Router / Supervisor / LLM 的关系

完整调用链已打通（`orchestrator.py`）：

```
handle()
 ├─ Safety 预检
 ├─ session_store.get_messages()        → 短期记忆（历史）
 ├─ memory_service.process_write_intent() → 长期记忆写入（仅在显式 opt-in 时）
 ├─ Router.route()
 ├─ memory_service.build_context()      → 长期记忆注入（仅在非 fallback 时）
 ├─ Supervisor.run(...) 或 skill.run()
 │     └─ build_model_messages() 把 [system, memory, history, user] 拼成 LLM 输入
 └─ session_store.append_message(USER + ASSISTANT) → 回写短期记忆
```

- **Router**：不依赖 memory，先路由后查记忆（`agent_name` 由路由结果映射）。
- **Supervisor**：通过 `base_request.memory_context` 透传记忆文本给专业 Agent，最终由 `skills/base.py::build_model_messages` 作为**第二条 system 消息**注入。
- **LLM**：记忆以 `MEMORY_SYSTEM_NOTICE`（明确标注“仅为历史自述，不代表医学验证”）开头注入，安全边界清晰。

### 1.3 数据存储方式（现状）

| 层 | 存储 | 说明 |
|---|---|---|
| 短期记忆 | `InMemorySessionStore`（`agent/session_store.py`） | **纯内存 dict**，`(user_id, session_id) → [ChatMessage]`，每会话最多 20 条消息，线程安全（RLock） |
| 长期记忆 | SQLite（`SQLiteMemoryStore`） | 两张表 `memories` + `consent`，路径 `data/memory/long_term_memory.db`，默认 `:memory:` |
| 配置 | `config/agent_harness.yaml` 的 `memory:` 段 | 默认 `enabled: false` |

---

## 2. 已有功能 vs 缺失功能（逐条对照任务要求）

### 2.1 短期记忆

| 要求 | 现状 | 结论 |
|---|---|---|
| 当前会话历史 | `append_message` / `get_messages` | ✅ 已实现 |
| 最近对话上下文 | 有界队列，保留最近 20 条 | ✅ 已实现 |
| 多轮对话状态 | 靠历史消息隐式承载，无显式“状态机” | ⚠️ 基本可用，无显式 slot/状态 |
| 上下文长度控制 | 仅“条数截断”，无 token 预算 | ❌ **缺失**（见增强 3） |
| 持久化 | 纯内存，进程重启即丢 | ❌ **缺失**（见增强 1） |

### 2.2 长期记忆

| 要求 | 现状 | 结论 |
|---|---|---|
| 重要信息提取 | `CandidateExtractor`（关键词规则，仅显式触发） | ⚠️ 已实现但“保守/规则式”，不支持隐性信息 |
| 持久化存储 | SQLite | ✅ 已实现 |
| 记忆检索 | 关键词打分 + 类型过滤 | ✅ 已实现（非向量，但满足最小架构） |
| 记忆更新 | `upsert`（supersede 旧值 + version） | ✅ 已实现 |
| 重复信息处理 | `upsert` 同 key 同 value 去重（返回旧 id） | ✅ 已实现 |
| 过期处理 | `expires_at` + `expire_memories()` | ✅ 已实现（但 TTL 未在写入链路默认赋值） |

### 2.3 上下文压缩

| 要求 | 现状 | 结论 |
|---|---|---|
| 长对话摘要 | `consolidation.py` 存在但**空壳**，无人调用 | ❌ **缺失** |
| 重要信息保留 | 无（截断直接丢尾部） | ❌ **缺失** |
| 历史信息压缩 | 无 | ❌ **缺失** |
| 近期对话优先 | 有界队列天然“只留最近” | ✅ 部分满足 |
| 避免超出上下文窗口 | 无 token 预算，只限条数 | ❌ **缺失** |

### 2.4 记忆管理

| 要求 | 现状 | 结论 |
|---|---|---|
| 新增 / 查询 / 更新 / 删除 | create / get / upsert / delete / delete_by_key / delete_all | ✅ 已实现 |
| 过期处理 | 已实现 | ✅ |
| 用户与会话隔离 | 长期记忆按 `user_id` 隔离；短期记忆按 `(user_id, session_id)` 隔离 | ✅ 已实现 |

### 2.5 医疗场景安全

| 要求 | 现状 | 结论 |
|---|---|---|
| 默认不持久化患者敏感健康信息 | `policy.py` 强制 `write_requires_explicit_opt_in`（validator 里不可改）；`enabled` 默认 false | ✅ **强实现** |
| 不把模型推测当作用户事实 | `FORBIDDEN_SOURCES = {model_inferred, agent_diagnosed, rag_derived, tool_derived}` 直接拒绝 | ✅ 已实现 |
| 记忆可追溯来源和时间 | `source_type` + `created_at` + `updated_at` + `version` 均落库 | ✅ 已实现 |
| 不同用户数据隔离 | `user_id` 主键级隔离，`create`/`get` 均强制 user 过滤 | ✅ 已实现 |
| 记忆内容不覆盖系统安全规则 | 记忆作为**独立 system 消息**注入，且带“不代表医学验证”声明；不参与 Safety/OutputGuard 逻辑 | ✅ 已实现（设计上安全） |

> 结论：**安全这块是做得最扎实的**，明显是面试重点，也符合医疗 Agent 的合规要求。

---

## 3. 需要增强的“最小可用”方案

原则：**不引入向量数据库、不新增 Agent**。复用现有 SQLite + 现有打分检索。

### 增强点 1：短期记忆持久化（最小改动）

**问题**：`InMemorySessionStore` 进程重启即丢，多 worker 不共享。

**方案（推荐最小改动）**：给 `session_store.py` 增加一个**可插拔持久化后端**，默认仍为内存（向后兼容），新增 SQLite 后端复用同一个 DB 文件，新增一张表：

```sql
CREATE TABLE IF NOT EXISTS sessions (
  user_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (user_id, session_id, seq)
);
```

- 保持 `InMemorySessionStore` 接口不变（append / get / clear），内部在 append 时异步/同步落库，`get_messages` 时若内存为空则回源。
- 好处：不动 orchestrator、不动 skill，改动面极小。
- 备选：直接新增 `SQLiteSessionStore` 实现同一 Protocol，由 factory 按配置选择。

### 增强点 2：上下文压缩 + token 预算（核心增强）

**问题**：长对话会无限膨胀，且无 token 意识。

**方案**：新增 `agent/memory/summarizer.py`，提供两级压缩：

1. **近期窗口优先**：保留最近 N 轮（可配，如 6 轮）原始消息。
2. **历史压缩**：超过 N 轮的历史，用 LLM 生成滚动摘要（`ConversationSummary`），作为 system 消息放在 history 之前。
3. **token 预算**：`build_model_messages` 前估算总 token，超预算时优先压缩更久远的历史，再截断当前轮次超长单条。
4. **摘要持久化**：摘要存 SQLite（复用 `memories` 表，`memory_type = "conversation_summary"`，`source_type = "user_confirmed_episode"` 或新增专用 type），跨进程可恢复。

> 摘要内容同样必须遵守“不持久化敏感健康信息”策略，或用 `MemoryType.EPISODIC` + 授权控制。

### 增强点 3：Consolidator 落地（把空壳做实）

**问题**：`Consolidator.generate()` 是玩具，且链路无人调用。

**方案**：
- 用真实 LLM 把多条 episodic 记忆固化为一条 `GOAL`/`PROFILE` 级别的稳定记忆。
- 在 `MemoryService` 增加 `maybe_consolidate(user_id)`，在会话结束或定时触发（复用现有 `automation` 思路，但本阶段仅设计）。
- 固化结果写回时仍走 `MemoryPolicy.validate`，保证安全约束不失效。

### 增强点 4：过期策略默认值落地

**问题**：config 里 `default_health_ttl_days: 365`、`default_episode_ttl_days: 180` 已定义，但 `store.create()` 并未按类型默认填 `expires_at`。

**方案**：在 `SQLiteMemoryStore.create` / `MemoryService` 写链路中，当 candidate 未显式给 `expires_at` 时，按类型套用 TTL（HEALTH_CONTEXT→365d，EPISODIC→180d，其余 None）。这能真正激活 `expire_memories()`。

---

## 4. 数据结构设计（含建议新增）

### 4.1 现状数据结构（复用，不修改）

- `MemoryRecord`：`memory_id, user_id, memory_type, key, value, status, source_type, sensitivity, importance, created_at, updated_at, expires_at, supersedes_id, confirmed, version`
- `MemoryCandidate`：写入候选
- `ConsentProfile`：授权开关

### 4.2 建议新增（仅设计，不实施）

```python
# contracts.py 新增
class MemoryType(str, Enum):
    ...  # 已有 PROFILE / HEALTH_CONTEXT / GOAL / EPISODIC
    CONVERSATION_SUMMARY = "conversation_summary"   # 新增：会话摘要

@dataclass(frozen=True)
class ConversationSummary:
    user_id: str
    session_id: str
    summary: str
    compressed_turn_count: int   # 被压缩的轮数
    created_at: str
    updated_at: str
```

SQLite 新增表（不改现有两张表）：

```sql
CREATE TABLE IF NOT EXISTS conversation_summaries (
  user_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  summary TEXT NOT NULL,
  compressed_turn_count INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (user_id, session_id)
);
```

> 关键决策：**摘要单独建表，而不是塞进 `memories`**，因为摘要与“记忆”语义不同（前者是对话压缩，后者是稳定事实），混用会破坏 `retrieve_for_agent` 的类型过滤与安全策略。这也呼应任务“三者不要混为一谈”的要求。

---

## 5. 需要修改的文件（实施阶段清单）

| 文件 | 改动 |
|---|---|
| `agent/session_store.py` | 增加持久化后端（新增 `SQLiteSessionStore` 或给现有类加后端注入） |
| `agent/memory/contracts.py` | 新增 `MemoryType.CONVERSATION_SUMMARY`、`ConversationSummary` |
| `agent/memory/summarizer.py`（**新增**） | 滚动摘要 + token 预算估算 |
| `agent/memory/consolidation.py` | 把 `Consolidator.generate` 用真实 LLM 做实 |
| `agent/memory/store.py` | 新增 `conversation_summaries` 表读写；`create` 套用 TTL 默认值 |
| `agent/memory/service.py` | 暴露 `summarize` / `maybe_consolidate` / 摘要读写接口 |
| `agent/skills/base.py` | `build_model_messages` 支持注入摘要 + 预算截断 |
| `agent/orchestrator.py` | 读摘要、写摘要的接线（会话结束/超长触发） |
| `agent/harness/factory.py` + `contracts.py` + `validator.py` | 新增配置项（如 `max_history_turns`、`summary_threshold_turns`、`token_budget`） |
| `config/agent_harness.yaml` | 增加相应配置 |

> 本轮**不改任何上述文件**，仅登记。

---

## 6. 与 Supervisor / Runtime 的接口（建议）

保持“门面不破、内部增强”原则：

```python
# MemoryService 建议新增/强化的对外接口（供 orchestrator / supervisor 调用）
class MemoryService:
    # 已有
    build_context(user_id, agent_name, query="") -> str
    process_write_intent(user_id, text) -> dict
    retrieve_for_agent(user_id, agent_name, query="") -> list

    # 建议新增
    get_summary(user_id, session_id) -> str | None
    update_summary(user_id, session_id, messages) -> None
    maybe_consolidate(user_id) -> None
```

- **Supervisor** 消费点不变：`base_request.memory_context` 已透传到专业 Agent；摘要可作为 `memory_context` 的一部分或单独的 system 消息注入。
- **Runtime**（`HarnessRuntime`）已经持有 `memory_service`，无需改接口，只需在 `factory` 里把新配置透传进去（现有 `config=dict(...)` 已具备扩展位）。

---

## 7. Mock 与真实测试计划

### 7.1 Mock 测试（`tests/`，可沿用现有 `SQLiteMemoryStore(":memory:")` 模式）

| 场景 | 断言要点 |
|---|---|
| 新记忆写入 | `create` 后 `list_memories` 含 1 条、字段完整 |
| 记忆读取 | `get` 返回正确 record；不存在返回 None |
| 记忆更新 | `upsert` 后旧 record `status=SUPERSEDED`、`supersedes_id` 正确、`version` 递增 |
| 重复记忆 | 同 key 同 value 二次 upsert 返回**同一** memory_id |
| 记忆删除 | `delete` / `delete_by_key` / `delete_all` 后 active 列表清空 |
| 不同用户隔离 | 用户 A 写入，用户 B `list_memories` 为空 |
| 不同 Session 隔离 | session A 消息不影响 session B；`clear_session` 只清目标 |
| 长对话压缩 | 超阈值轮数后生成摘要、历史被压缩、近期轮保留 |
| 上下文预算限制 | `build_context` 输出 ≤ `max_context_chars`（已有一条单测，补 token 预算版） |
| 未授权敏感信息不持久化 | `memory_enabled=False` / `forbidden_source` / 健康信息非 user_reported → 写入被拒 |
| 存储异常降级 | DB 关闭/写失败时，`process_write_intent` / `append_message` 不抛异常（orchestrator 已 try/except），走降级分支 |

### 7.2 真实关键路径（真实验证）

| 场景 | 验证方式 |
|---|---|
| 本地存储读写 | 用真实 `db_path`（非 `:memory:`），写→关连接→重开→读，验证持久化 |
| 多轮对话记忆恢复 | 同一 `(user, session)` 连续 `handle()`，验证历史与长期记忆在下一轮被注入 |
| 上下文摘要后继续对话 | 构造超长会话 → 触发摘要 → 新问题验证摘要被作为上下文使用，且回答连贯 |

---

## 8. 记忆安全风险（面试重点）

1. **健康信息泄漏风险**：即使有 `forbidden_source` + opt-in，`HEALTH_CONTEXT` 仍是敏感数据。需确认 DB 文件权限、日志不落敏感 value（当前 `value` 是用户原文，未脱敏）。
2. **摘要外泄风险**：`ConversationSummary` 若含敏感健康信息，同样要受授权与隔离约束；建议摘要也用 `ConsentProfile.allow_health_context` 管控，或摘要时脱敏。
3. **模型推测混入事实**：已通过 `FORBIDDEN_SOURCES` 拦截，但**规则是白名单反推**（只允许 `SourceType` 枚举里的 4 个用户来源），需确保未来新增来源时同步更新 `FORBIDDEN_SOURCES`。
4. **提示注入覆盖安全规则**：记忆作为 system 消息注入，理论上 user 可通过“请记住……”诱导写入恶意指令。缓解：`extractor` 仅做关键词规则提取（不用 LLM 生成），且 value 上限 500 字、注入带“不代表医学验证”声明。仍建议对 value 做敏感指令过滤。
5. **过期未默认生效**：TTL 配置存在但 `create` 未套用，长期记忆可能永久留存（合规风险）。
6. **编码隐患**：`context.py` 的 `CONTEXT_NOTICE` 与拼接模板当前是 `??????`（乱码/占位符，见源码第 2、7 行），说明该文件曾有编码问题，需在增强时修复为正常中文文案，否则注入给 LLM 的是乱码。

---

## 9. 面试必须理解的核心代码

按重要度排序（建议逐行能讲清）：

1. **`agent/memory/policy.py`** —— 安全核心：
   - `FORBIDDEN_SOURCES`（禁止模型/工具/RAG 推导来源写入）。
   - `health_context_requires_user_reported`（健康信息只能来自用户自述）。
   - `validate()` 的完整拒绝链：类型禁用 → 来源禁止 → 记忆关闭 → 类型关闭 → 健康来源校验 → 值校验。

2. **`agent/memory/store.py`** —— 持久化与并发：
   - `upsert` 的 supersede 语义（旧值置 SUPERSEDED，新值记 `supersedes_id`）与同值去重。
   - `expire_memories` 的批量过期。
   - 线程安全（`threading.RLock` + `check_same_thread=False`）。

3. **`agent/orchestrator.py::_handle_request`** —— 集成主链路：
   - 记忆写入时机（每次请求开头 `process_write_intent`）。
   - 记忆检索时机（路由后、非 fallback 时 `build_context`）。
   - `_save_exchange` 回写短期记忆。

4. **`agent/skills/base.py::build_model_messages`** —— 上下文注入：
   - `[system, memory, history, user]` 四段式，记忆作为独立 system 消息 + 安全声明。

5. **`agent/session_store.py::InMemorySessionStore`** —— 短期记忆：
   - `(user_id, session_id)` 复合 key 隔离、有界队列（20 条）、深拷贝防外部篡改。

6. **`agent/memory/ranking.py` + `retriever.py`** —— 检索打分：
   - `score = 关键词命中*2 + importance + 类型优先级 - 时间衰减`，非向量、无外部依赖，满足最小架构。

---

## 10. 给主控的决策点（等待批准）

1. 短期记忆是否**必须持久化**？（涉及多进程/重启恢复；若单进程演示可暂缓，仅做设计）
2. 上下文压缩是否**本轮就接 LLM 摘要**，还是先做**纯 token 截断**（零 LLM 依赖，更稳）？
3. `ConversationSummary` 是**独立建表**（推荐）还是复用 `memories`？
4. TTL 默认值是否**本轮落地**（改动极小、合规收益大，建议一并做）？
5. `context.py` 的乱码占位文案是否本轮一并修复？

> 本报告全程未创建数据库、未改 Schema、未改任何源码，等待主控批准后再进入实施。
