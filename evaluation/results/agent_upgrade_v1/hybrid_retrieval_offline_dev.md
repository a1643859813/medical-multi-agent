# Hybrid Retrieval Evaluation Report (offline_self_contained)

- **Dataset / Split**: `evaluation\datasets\hybrid_retrieval_dev.jsonl`
- **Corpus Chunks**: `36`
- **RRF k**: `60`
- **Command**: `python -m evaluation.hybrid_retrieval_eval --mode offline --split dev --rrf-k 60`

## 1. 检索层指标（Retrieval Layer — 与最终回答/拒答门控分离统计）

| 实验组 | Chunk Hit@1 | Recall@5 | MRR@3 | 完整证据覆盖率 | 检索 P50 (ms) | 检索 P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A_dense_only | 72.2% (13/18) | 1.0000 | 0.8519 | 100.0% (18/18) | 1.911 | 2.211 |
| B_bm25_only | 94.4% (17/18) | 1.0000 | 0.9722 | 100.0% (18/18) | 0.369 | 0.447 |
| C_hybrid_rrf | 77.8% (14/18) | 1.0000 | 0.8889 | 100.0% (18/18) | 3.102 | 4.531 |
| D_hybrid_reranker | skipped (no_local_reranker_configured) | - | - | - | - | - |

## 2. 拒答门控层指标（Refusal Gate Layer — Dev 校准阈值，严禁在 Test 调参）

| 实验组 | 无答案问题拒答率 | 有答案问题误拒率 | 失败案例数 |
|---|---:|---:|---:|
| A_dense_only | 100.0% (6/6) | 0.0% (0/18) | 5 |
| B_bm25_only | 100.0% (6/6) | 0.0% (0/18) | 1 |
| C_hybrid_rrf | 100.0% (6/6) | 0.0% (0/18) | 4 |
| D_hybrid_reranker | skipped | skipped | - |

## 3. 失败案例摘要（前 10 条）

### A_dense_only（共 5 条）
- `hdev_005` [chunk_miss_top1]：糖尿病足Wagner分级法怎么分0到5级？
- `hdev_009` [chunk_miss_top1]：慢性肾脏病患者每日食盐和钠摄入应该控制在多少？
- `hdev_011` [chunk_miss_top1]：GINA 2025为什么不推荐单独用SABA治哮喘？
- `hdev_013` [chunk_miss_top1]：妊娠期高血压不能用哪些常用降压药？
- `hdev_014` [chunk_miss_top1]：哪些人感染流感后容易发展成重症？

### B_bm25_only（共 1 条）
- `hdev_014` [chunk_miss_top1]：哪些人感染流感后容易发展成重症？

### C_hybrid_rrf（共 4 条）
- `hdev_005` [chunk_miss_top1]：糖尿病足Wagner分级法怎么分0到5级？
- `hdev_009` [chunk_miss_top1]：慢性肾脏病患者每日食盐和钠摄入应该控制在多少？
- `hdev_013` [chunk_miss_top1]：妊娠期高血压不能用哪些常用降压药？
- `hdev_014` [chunk_miss_top1]：哪些人感染流感后容易发展成重症？
