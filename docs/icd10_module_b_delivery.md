# 模块 B：ICD-10 医疗编码查询工具 —— 交付说明

> 本轮目标：复用已有 ICD-10 工具/Skill/Router/检索代码，补齐真实数据准备与测试，
> 不重复开发已有功能。本轮完成数据来源调研、Schema、加载器增强、Mock 测试、
> 数据验证脚本。**Runtime 加载与索引注入由主控统一处理（本轮未改动）。**

---

## 1. 数据来源与授权说明

详见 `data/icd10/README.md`。核心结论：

| 候选 | 来源 | 许可 | 结论 |
|---|---|---|---|
| A（推荐） | 国家人口健康科学数据中心 PHDA「ICD10 中文本体 V1.0」 | CC0（公共领域贡献） | 字段对齐最好，但"暂不共享"，需发邮件申请 |
| B | WHO 官方 ICD-10 | 需申请许可，中文仅印刷版 | 英文库可作校验基准 |
| C | GB/T 14396-2016 国家标准 | 国家标准文本受版权保护 | 权威但获取成本高 |
| D（备选） | data.gov.tw 2023 ICD-10-CM | 政府开放条款，免费 | 为 ICD-10-CM 体系，繁体，与国标有差异 |

**禁止事项**：不编造编码/别名/描述；不把测试 fixture 当真实数据；不擅自下载未授权数据；
不把编码匹配包装成临床诊断。

## 2. 数据 Schema

详见 `data/icd10/SCHEMA.md`。目标结构（`tools/icd10/schemas.py` 已定义，无需改动）：

```
code (必填) / name (必填) / category / parent_code / aliases / description
```

CSV 表头：`code,name,category,parent_code,aliases,description`；aliases 支持 `|` `;` `；` 分隔或 JSON 列表。

## 3. 实际修改文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `tools/icd10/loader.py` | 修改 | 归一化去重（`E11.9`≡`E119`）、跳过空行、新增 `validate_icd10_entries` 公开校验函数 |
| `tools/icd10/__init__.py` | 修改 | 导出 `validate_icd10_entries` |
| `tests/test_icd10_module.py` | 新增 | 23 个 Mock 测试，覆盖全部要求场景 |
| `scripts/verify_icd10_data.py` | 新增 | 数据导入/验证 CLI 脚本 |
| `data/icd10/README.md` | 新增 | 数据来源与授权说明 |
| `data/icd10/SCHEMA.md` | 新增 | Schema 与字段映射方案 |

**未改动**（按约束）：`app/config.py`、`app/runtime.py`、`agent/harness/factory.py`、
`agent/orchestrator.py`、`config/agent_harness.yaml`。

## 4. 测试结果

运行环境：`python.exe`（pytest 8.3.4）。

- 新增 `tests/test_icd10_module.py`：**23 passed**
- 关联回归：`test_stage13_icd_sentence.py` + `test_tool_registry.py`：**40 passed**
- 更广回归（tool executor / harness / react / engineering）：**161 passed**

覆盖矩阵（10/10）：

| 场景 | 覆盖 |
|---|---|
| 精确疾病名称 | ✅ name_exact |
| 中文别名 | ✅ alias_exact |
| 编码精确查询 | ✅ code_exact（含 `E11.9`） |
| 模糊疾病名称 | ✅ fuzzy（SequenceMatcher 分支） |
| 多候选结果 | ✅ |
| 无匹配结果 | ✅ 返回空 / Skill 降级话术 |
| 非法参数 | ✅ 空 query、非法 top_k |
| 数据文件不存在 | ✅ FileNotFoundError |
| 重复编码 | ✅ 含归一化后重复（`E11.9` vs `E119`） |
| 数据加载异常 | ✅ 非法 JSON root、非法扩展名、空数据、坏编码 |

## 5. 与 Router / Skill / Supervisor 的接口说明

- **数据模型**：`tools.icd10.schemas.ICD10Entry`（6 字段）。
- **加载**：`tools.icd10.loader.load_icd10(path)` → `list[ICD10Entry]`，含去重与异常。
- **检索**：`tools.icd10.search.ICD10SearchIndex(entries).search(query, top_k)` →
  `list[ICD10Candidate]`，四级打分（code_exact > name_exact > alias_exact > keyword > fuzzy）。
- **Tool**：`agent.tooling.icd10_tools.LookupICD10CandidatesTool`，`allowed_routes={"medical_qa"}`，
  输出含 `NON_DIAGNOSTIC_NOTICE`。
- **Skill**：`agent.skills.icd10_lookup.ICD10LookupSkill`，route `icd10_lookup`，
  无数据/无匹配两种降级话术。
- **Router**：`RouteType.ICD10_LOOKUP` + `reason_code: icd10_candidate_query`，
  规则路由用 `_ICD_TERMS` + 编码正则兜底。
- **Supervisor**：`MedicalResearchAgent`（`clinical_guideline` + `icd10_lookup`），
  `icd10_index` 通过 `Supervisor(...)` / `HarnessFactory(...)` 注入。

## 6. 主控需要执行的接入步骤（本轮未做，需主控统一处理）

1. **取数**：按 `data/icd10/README.md` 候选 A 联系 PHDA 获取 CC0 许可的 ICD10 中文本体。
2. **落地**：清洗后写成 `data/icd10/icd10_candidates.csv`（字段见 `SCHEMA.md`），
   用 `python scripts/verify_icd10_data.py data/icd10/icd10_candidates.csv` 校验通过。
3. **注入**（涉及被禁止改动的文件，由主控执行）：
   - `app/config.py` 增加 `ICD10_DATA_PATH` 配置项（对标 `RAG_INDEX_PATH`）。
   - `app/runtime.py` 在 `create_application_runtime` 中：
     `load_icd10(...)` 构建 `ICD10SearchIndex`，传入
     `HarnessFactory(model_client, retriever=retriever, icd10_index=index)`。
4. **验证**：启动后发"查询高血压的 ICD-10 编码"应命中 `I10`，而非"未配置"回退。

## 7. 面试必须理解的代码

1. `tools/icd10/search.py::_score` —— 四级打分与 0.45 阈值。
2. `tools/icd10/loader.py::load_icd10` —— 归一化去重与异常处理。
3. `agent/tooling/icd10_tools.py::NON_DIAGNOSTIC_NOTICE` —— 非诊断声明。
4. `agent/tooling/registry.py::_FORBIDDEN_SCHEMA_KEYS` —— 禁止 `top_k` 等参数外泄给模型。
5. `agent/harness/factory.py::_build_tool_registry` —— 工具按 route 白名单注册。
6. `app/runtime.py` —— 为什么当前是"未配置"（`icd10_index` 未注入）。
