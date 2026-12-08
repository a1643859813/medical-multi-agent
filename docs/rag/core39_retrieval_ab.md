# Core39 切片检索 A/B

最终工程选择：使用 `embedding_v4_core39` 的 2,605 条语义切片作为下一轮
RAG 索引输入，同时保留 4,630 条 deterministic baseline 作为可复现实验对照。

## 正式 88 条结果

两套切片使用相同的 `text-embedding-v4`、相同 39 份文档、相同查询和 Top-5
口径。语义切片相对 baseline 的主要结果如下：

- Document Hit@1：93.18% → 93.18%
- Document Hit@5：98.86% → 97.73%
- Evidence Hit@1：42.05% → 42.05%
- Evidence Hit@3：67.05% → 77.27%
- Evidence Hit@5：72.73% → 90.91%
- Evidence MRR：0.538 → 0.606
- fragment rate：1.253% → 0.576%
- 平均本地检索耗时：1458.6 ms → 803.6 ms

本次正式补跑只新增 58 次 API 请求，7,353 次向量读取命中 SQLite 缓存。

## 分组解释

原始 30 条人工可追溯案例中，语义切片的 Evidence Hit@1 为 76.67%，baseline
为 56.67%；Evidence Hit@5 为 93.33% 对 86.67%；Evidence MRR 为 0.832
对 0.700。

新增 58 条是为覆盖全部 39 份文档构造的 deterministic coverage cases，不是医学
专家标注集。该子集上语义切片的 Evidence Hit@1 从 34.48% 降到 24.14%，但
Hit@3 从 56.90% 升到 72.41%，Hit@5 从 65.52% 升到 89.66%。因此当前选择
依据是更好的 Top-3/Top-5 证据召回、更低碎片率和更小索引，而不是宣称所有指标
全面领先。

## 产物

- `evaluation/results/chunking_core39_embedding_v4_formal88.json`
- `evaluation/results/chunking_core39_embedding_v4_pilot30.json`
- `evaluation/datasets/chunking_core39_cases.jsonl`
- `evaluation/results/chunking_core39_selection.json`
- `evaluation/cache/text_embedding_v4_core39.sqlite3`（本机断点缓存，不进入同步包）

医疗安全声明：本项目仅用于学习研究，检索指标不证明模型能够诊断、处方或替代医生。
