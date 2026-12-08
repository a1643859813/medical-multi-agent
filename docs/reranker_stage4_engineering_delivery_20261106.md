# 第四阶段：Reranker 参数化工程化交付记录（2026-11-06）

## 1. 目标与范围

将候选池大小（candidate_k）、批大小（batch_size）、截断上限（max_length）、设备（device）与
CPU 线程数（torch_threads）固化为可配置参数，默认值与既有行为一致；补齐安全截断检测与
WARNING 日志；补充配置 / 运行时 / 边界测试。**Reranker 默认关闭**，开箱行为与本次改动前一致。

## 2. 修改文件与备份位置

| 文件 | 动作 | 备份（改动前快照） |
|---|---|---|
| `rag/reranker.py` | 修改 | `rag/reranker.py.bak_20261106_stage4` |
| `app/config.py` | 修改 | `app/config.py.bak_20261106_stage4` |
| `app/runtime.py` | 修改 | `app/runtime.py.bak_20261106_stage4` |
| `tests/test_reranker_config.py` | 新增 | — |
| `tests/test_reranker_runtime.py` | 追加测试 | — |
| `tests/test_reranker_status.py` | 追加测试 | — |
| `.env.example` | 追加 RERANKER_* 说明 | — |
| `rag/README.md` | 追加 §3.1 | — |
| `docs/reranker_stage4_engineering_delivery_20261106.md` | 本记录 | — |

未改动 `rag/retriever.py`、`rag/runtime.py`、`agent/*`、`config/*` 等无关模块（`reranker_candidate_k`
原本已由 `Retriever` / `create_openai_compatible_retriever` 接受，无需改动）。

## 3. 参数默认值

| 参数 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| Reranker 开关 | `RERANKER_ENABLED` | `false` | 默认关闭 |
| 模型路径 | `RERANKER_MODEL_PATH` | 空 | 缺模型时安全降级向量检索并 WARNING |
| 候选池 | `RERANKER_CANDIDATE_K` | `20` | 需为正整数 |
| 批大小 | `RERANKER_BATCH_SIZE` | `16` | 需为正整数 |
| 截断上限 | `RERANKER_MAX_LENGTH` | `None` | 空则沿用模型自身有效长度 |
| 设备 | `RERANKER_DEVICE` | `cpu` | 仅允许 `cpu` |
| 线程数 | `RERANKER_TORCH_THREADS` | `None` | 显式配置才调用 `torch.set_num_threads` |

## 4. 关键设计决策与风险点

- **`torch.set_num_threads` 为进程级调用**：仅当 `RERANKER_TORCH_THREADS` 显式配置时才在首次
  加载模型时调用；不调用 `torch.set_num_interop_threads`。该设置会影响同进程内其他 torch 计算，
  故默认关闭。
- **不假定模型 max_length 为 8192**：`_effective_max_length` 从模型实例读取 `max_seq_length`，
  配置 `max_length` 仅覆盖它；两者都缺失时不产生截断误报。
- **截断检测日志内容安全**：仅记录 `max_length`、pair 总数与截断 pair 数，不记录任何 query 或
  证据正文。日志通道独立：`logging.getLogger("medical_agent.reranker")`。
- **失败回退保持**：模型加载 / 依赖缺失 / 推理异常持续失败关闭，回退向量排序；`_build_optional_reranker`
  在路径缺失或构造异常时仅 WARNING 并返回 `None`。
- **两条检索路径不变**：`selection_limit = max(top_k, reranker_candidate_k)` 语义不变——Path A
  （MedicalQASkill，top_k=3）在 candidate_k=10 时池大小为 10；Path B（EvidenceRAGSkill，top_k=15）
  维持 15，之后的 Skill 过滤 / 去重语义不变。

## 5. 测试结果

`python -m pytest` 针对性套件：

```
tests/test_reranker_config.py tests/test_reranker_runtime.py
tests/test_reranker_status.py tests/test_reranker_ab.py tests/test_api_config.py
```

结果：**88 passed in 0.17s**，无失败。

覆盖点：构造校验（正/非法参数）、线程与 max_length 仅在配置时生效、截断检测按模型长度生效、
截断 WARNING 不含真实正文、默认值向后兼容、显式值解析、非法值拒绝、candidate_k 从配置注入
（10 / 15 / 20 三档）、两条路径候选池大小锁定、加载失败/缺路径安全降级。

## 6. 剩余风险

1. **sentence-transformers 与真实 BGE 权重在本机未装**：重排实际生效仍需补依赖 + 权重，属第五阶段
   真实端到端验证前置条件。
2. **长 query 截断**：`RERANKER_MAX_LENGTH` 显式设置时需自行加长查询保护，否则长医疗 query 可能
   被截断从而影响重排质量（已在 `.env.example` 与 §3.1 备注）。
3. **`torch.set_num_threads` 的进程级影响**：若 Reranker 与其它 torch 工作负载同进程，需评估线程
   抢占；当前默认关避让。

## 7. 第五阶段就绪判断

第四阶段代码、测试、文档均已落地，测试全绿；未开启正式 Reranker，未启动或修改 vLLM。
**待第五阶段**：补 `sentence-transformers` + BGE 权重后，做真实端到端验证并锁定长 query 保护。