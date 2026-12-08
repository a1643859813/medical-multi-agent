# 模块 C 技术说明：ReAct + Supervisor + Tool Calling 执行链

> 本轮目标：保留现有架构，验证真实执行能力，补齐关键集成测试。
> 原则：优先验证现有功能，不重写架构；涉及禁止文件的改动只给 diff 建议。

---

## 1. 当前执行架构图

```
用户请求
  │
  ▼
[SafetyChecker.check_pre]            agent/safety.py
  │  拦截：自伤 / 急诊 → 立即返回安全告警
  ▼
[Router.route]                       agent/router.py
  │  LLMMedicalRouter（模型分类 + 严格 JSON）
  │    └─ 失败 → RuleBasedMedicalRouter（关键词规则）
  │      └─ 再失败 → RouteResult.fallback()
  ▼
[MemoryService]（可选）               agent/memory/
  │  process_write_intent + build_context
  ▼
[Supervisor.run]（仅当复杂度门=complex）  agent/supervisor/executor.py
  │  ComplexityGate.decide（纯规则，无模型）
  │  SupervisorPlanner.plan（单次 JSON，唯一调模型处）
  │  build_agent → run_subtask（3 专业 Agent → 转调 Skill）
  │  Aggregator.aggregate（确定性汇总 + 冲突抑制）
  │
  │  （若 Supervisor 返回 SINGLE / FALLBACK）
  ▼
[SkillRegistry] 单 skill 路径
  │
  ├─ medical_qa + react 启用 → ToolAssistedMedicalQASkill
  │     └─ ControlledToolExecutor.run（受控三阶段）
  │          Phase1 规划（带 tools 白名单）
  │          Phase2 执行（≤2 次工具调用）
  │          Phase3 汇总（无 tools 单次）
  │
  └─ 其余 route → 确定性 Skill
  ▼
[OutputGuard.check]                  agent/output_guard.py
  │  诊断边界 / 免责声明 / 反伪造引用
  ▼
[SessionStore] 持久化（仅存用户问题 + 最终回答）
  │
  ▼
Final Answer
```

**装配点唯一**：`agent/harness/factory.py::HarnessFactory.build()` 是整套框架的组装入口，`config/agent_harness.yaml` 是唯一策略来源。架构无需重构。

---

## 2. 真实执行链缺口

| 缺口 | 严重度 | 说明 |
|---|---|---|
| **ReAct 默认关闭** | 中 | `config/agent_harness.yaml` 中 `react.enabled_routes: []`，当前生产走确定性 `MedicalQASkill` |
| **模型端点原生 tool calling 未验证** | **高（阻断）** | GLM-4-9B-Chat + vLLM 是否支持 OpenAI `tools` 参数并返回结构化 `tool_calls`，无确凿证据 |
| **ReAct 是「受控三阶段」非自由多轮** | 设计取舍 | 有意为之：最多 2 次模型往返 + 2 次工具调用，第二次仍要工具即 `LOOP_OVERRIDE` 安全回退 |
| **Supervisor 与 ReAct 互斥** | 设计取舍 | 多 Agent 模式下强制禁用 ReAct（`allow_in_multi_agent=false`） |

**关键区分（必须诚实区分，不能混淆）：**
1. ✅ **代码支持**：`model_client.py` 有 `tools` 字段透传、`_parse_tool_call` 解析、`ControlledToolExecutor` 三阶段循环。
2. ✅ **Mock 测试通过**：本模块新增 + 既有 247 条测试全绿（全 Fake/Stub，零网络）。
3. ⚠️ **真实端点支持**：**未知 / BLOCKED**，需运行探测脚本验证。
4. ⚠️ **真实端到端执行成功**：**未验证**，需主控批准后做一次真实冒烟。

---

## 3. 实际修改文件（本轮）

| 文件 | 类型 | 说明 |
|---|---|---|
| `evaluation/tool_calling_probe.py` | 新增 | 独立 Tool Calling 探测脚本，四分类（supported/ignored/format_incompatible/rejected），只泄露 JSON 键路径不泄露文本 |
| `tests/test_tool_calling_probe.py` | 新增 | 探测脚本分类逻辑的离线测试（9 条） |
| `tests/test_harness_react_wiring.py` | 新增 | HarnessFactory ReAct 装配 + 安全降级测试（6 条） |

**未修改任何禁止文件**：`app/runtime.py`、`app/config.py`、`agent/harness/factory.py`、`agent/orchestrator.py`、`agent/model_client.py`、`config/agent_harness.yaml` 均保持原样。

**环境依赖**：本轮安装了两个项目 `requirements*.txt` 已声明的依赖 `PyYAML` 和 `pytest`（此前环境缺失，导致 `load_harness_config` 回退 `yaml_unavailable`）。

---

## 4. Mock 测试结果

```
新增测试（15 条）：
  tests/test_tool_calling_probe.py       9 passed
  tests/test_harness_react_wiring.py     6 passed

既有相关测试（232 条）：
  test_harness_factory.py / test_controlled_tool_executor.py /
  test_react_medical_integration.py / test_tool_registry.py /
  test_model_client.py / test_router_and_output_guard.py /
  test_supervisor_planner.py / test_supervisor_aggregation.py /
  test_complexity_gate.py / test_professional_agents.py     232 passed

集成/并行（110 条）：
  test_supervisor_integration.py / test_parallel_supervisor.py /
  test_harness_config.py / test_harness_runtime.py /
  test_agent_flow.py                                       110 passed
```

**新增测试覆盖的关键断言：**
- ReAct 启用（`react.enabled_routes=[medical_qa]`）→ `HarnessFactory.build` 产出 `ToolAssistedMedicalQASkill`（补齐了此前缺失的「配置→装配」链路测试）。
- ReAct 关闭（`[]`）→ 回退确定性 `MedicalQASkill`。
- `legacy_medical_qa_skill` 在 ReAct 启用时**仍**保持单轮（多 Agent 路径安全）。
- 模型忽略 `tools` 参数（只返回 content）→ executor 优雅返回 content、零工具调用、不崩溃。
- 模型忽略 `tools` + 伪造「根据指南」→ skill 剥离伪造声明 + 追加「未使用外部检索证据」notice。
- 端点报错 → executor 返回 `SAFE_LOOP_FALLBACK`。

---

## 5. Tool Calling 探测脚本

**位置**：`evaluation/tool_calling_probe.py`

**用法**（需主控确认模型服务在线并批准后执行）：
```bash
python -m evaluation.tool_calling_probe \
  --base-url http://127.0.0.1:8000/v1 \
  --model glm4-med-30000
```

**四分类结果**：
| verdict | 含义 | 后续动作 |
|---|---|---|
| `supported` | 返回标准 `tool_calls[]` | 可将 `react.enabled_routes` 改为 `[medical_qa]` |
| `ignored` | 请求成功但模型静默丢弃 tools | 保持 ReAct 关闭，确定性路径 |
| `format_incompatible` | 返回 `function_call` 等非标准结构 | 提交实际响应格式 + 适配方案，**不改 model_client.py** |
| `rejected` | HTTP 错误 / 非 JSON | 记录错误类型，回交主控 |

**安全设计**：探测消息是非医疗内容（无害 `noop_probe` 工具），只打印分类码和 JSON 键路径（`reply_shape`），**绝不打印模型文本或响应体**。

---

## 6. 端点真实验证状态

| 项目 | 状态 |
|---|---|
| 代码支持 Tool Calling | ✅ 已实现 |
| Mock 测试通过 | ✅ 247 条全绿 |
| 真实端点是否支持 | 🔴 **BLOCKED / 待验证**（未擅自请求端点） |
| 真实端到端执行 | 🔴 **未验证** |

**下一步**：等待主控确认 `http://127.0.0.1:8000/v1` 的 vLLM 服务在线并批准后，运行一次探测脚本，依据 verdict 决定是「一行配置激活」还是「提交格式适配方案」。

---

## 7. 主控集成建议

### 7.1 若探测结果为 `supported`
- 主控将 `config/agent_harness.yaml` 的 `react.enabled_routes` 从 `[]` 改为 `[medical_qa]`（一处改动）。
- 无需改任何 Python 文件。

### 7.2 若探测结果为 `format_incompatible`
- **不要直接重写 `agent/model_client.py`**。
- 建议在 `model_client.py::_parse_tool_call` 前增加一个「格式适配层」（新文件，例如 `agent/model_client_adapter.py`），把 GLM 的 `function_call` 单字段规范化为 `tool_calls[]`。接口需求：
  - 输入：`OpenAICompatibleModelClient._request` 返回的原始 `response` dict；
  - 输出：标准 `choices[0].message.tool_calls[]` 结构（含 `id`/`function.name`/`function.arguments`）。
  - 由主控统一集成到 `_parse_reply`。

### 7.3 若探测结果为 `ignored` / `rejected`
- 保持 ReAct 关闭，确定性 RAG 是安全路径。
- 记录端点具体错误（供后续选型参考）。

### 7.4 其他建议（可选，非本轮必做）
- 补一条「真实端点冒烟」集成测试（标记 `@pytest.mark.integration`，默认 skip），仅在主控显式批准时运行。
