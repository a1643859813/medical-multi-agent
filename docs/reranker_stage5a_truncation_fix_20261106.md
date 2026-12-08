# 第五阶段 5A 修复：BatchEncoding 截断检测兼容性（2026-11-06）

## 背景

5A 真实验证发现：`rag/reranker.py` 的 `_token_length` 用 `isinstance(encoded, dict)` 判断
tokenizer 返回值。真实 transformers 4.46.3 返回的是 `BatchEncoding`（继承 `collections.UserDict`，
**不是** `dict` 子类），导致 `isinstance(..., dict)` 恒为 False，`len(encoded)` 退化为键个数（2），
截断计数恒为 0，安全 WARNING 永不触发。mock 测试用普通 `dict` 未覆盖此差异。

## 最小变更

| 文件 | 变更 | 行数 |
|---|---|---|
| `rag/reranker.py` | ① 顶部新增 `from collections.abc import Mapping`；② `isinstance(encoded, dict)` → `isinstance(encoded, Mapping)` | +1 / ±1（共 2 行） |
| `tests/test_reranker_config.py` | 新增 `_FakeBatchEncodingTokenizer`（返回 `UserDict`）+ 2 条回归测试 | +2 测试 |

备份：`rag/reranker.py.bak_20261106_stage5a`（修复前快照，sha256 `7dc6ad0e…`）。

**未改动**：CrossEncoder 排序逻辑、模型加载行为、模型参数、默认配置、`app/config.py`、
`app/runtime.py`、`Retriever`、Router、Supervisor、Skill。

## 验证结果

- 针对性 pytest：**90 passed**（原 88 + 新增 2），0 失败。
- 仅加载 tokenizer（未加载 2.27GB 权重）的真实验证：
  - 真实 `BatchEncoding` pair `token_len = 604`（正确，不再是 2）；
  - `max_length=128` 时 `_count_truncated_pairs = 1`；
  - 截断 WARNING 正常触发：`reranker input truncated to max_length=128 (pairs=1, truncated_pairs=1)`；
  - 日志不含 query / 证据正文 / 密钥。