# Hybrid Retrieval Evaluation Report (offline_self_contained)

- **Dataset / Split**: `evaluation\datasets\hybrid_retrieval_test.jsonl`
- **Corpus Chunks**: `36`
- **RRF k**: `60`
- **Command**: `python -m evaluation.hybrid_retrieval_eval --mode offline --split test --rrf-k 60 --gate-version both`

## 1. 检索层指标（Retrieval Layer — 与最终回答/拒答门控分离统计）

| 实验组 | Chunk Hit@1 | Recall@5 | MRR@3 | 完整证据覆盖率 | 检索 P50 (ms) | 检索 P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A_dense_only | 64.3% (18/28) | 0.9643 | 0.7798 | 96.4% (27/28) | 1.766 | 1.923 |
| B_bm25_only | 100.0% (28/28) | 1.0000 | 1.0000 | 100.0% (28/28) | 0.346 | 0.373 |
| C_hybrid_rrf | 82.1% (23/28) | 1.0000 | 0.9048 | 100.0% (28/28) | 3.258 | 3.684 |
| D_hybrid_reranker | skipped (no_local_reranker_configured) | - | - | - | - | - |

## 2. 拒答门控层指标（Refusal Gate Layer — Dev 校准阈值，严禁在 Test 调参）

| 实验组 | 无答案问题拒答率 | 有答案问题误拒率 | 失败案例数 |
|---|---:|---:|---:|
| A_dense_only | 100.0% (8/8) | 3.6% (1/28) | 11 |
| B_bm25_only | 100.0% (8/8) | 0.0% (0/28) | 0 |
| C_hybrid_rrf | 100.0% (8/8) | 3.6% (1/28) | 6 |
| D_hybrid_reranker | skipped | skipped | - |

## 2B. 尺度不变拒答门控 V2 对照（Dense/Reranker + 词面覆盖率，Dev 校准）

| 实验组 | V1 无答案拒答率 → V2 无答案拒答率 | V1 有答案误拒率 → V2 有答案误拒率 | V2 门控失败数 |
|---|---:|---:|---:|
| A_dense_only | 100.0% (8/8) → **100.0% (8/8)** | 3.6% (1/28) → **3.6% (1/28)** | 1 |
| B_bm25_only | 100.0% (8/8) → **100.0% (8/8)** | 0.0% (0/28) → **0.0% (0/28)** | 0 |
| C_hybrid_rrf | 100.0% (8/8) → **100.0% (8/8)** | 3.6% (1/28) → **3.6% (1/28)** | 1 |

## 3. 失败案例摘要（前 10 条）

### A_dense_only（共 11 条）
- `htest_004` [chunk_miss_top1]：极高危心血管人群LDL-C低于1.8mmol/L同时降幅要求多少？
- `htest_005` [chunk_miss_top1]：血脂异常危险分层分哪几个等级，依据是什么？
- `htest_009` [chunk_miss_top1]：合并心衰的糖尿病患者推荐优先联用SGLT2i还是GLP-1RA？
- `htest_010` [chunk_miss_top1]：糖尿病足深部感染伴骨髓炎对应Wagner分级第几级？
- `htest_012` [chunk_miss_top1]：流感发病超过48小时的重症患者还能启用奥司他韦吗？
- `htest_013` [chunk_miss_top1]：BMI≥30的肥胖者和65岁以上老人属于流感重症高危人群吗？
- `htest_016` [answerable_false_refusal]：怀疑DILI时RUCAM量表主要评估哪些维度？
- `htest_016` [incomplete_evidence_top5]：怀疑DILI时RUCAM量表主要评估哪些维度？
- `htest_017` [chunk_miss_top1]：药物性肝损伤什么情况下符合Hy法则需要立即停药？
- `htest_018` [chunk_miss_top1]：慢性肾脏病限盐每天不超过5g对应多少钠摄入？

### B_bm25_only（共 0 条）
- 无失败案例。

### C_hybrid_rrf（共 6 条）
- `htest_005` [chunk_miss_top1]：血脂异常危险分层分哪几个等级，依据是什么？
- `htest_009` [chunk_miss_top1]：合并心衰的糖尿病患者推荐优先联用SGLT2i还是GLP-1RA？
- `htest_010` [chunk_miss_top1]：糖尿病足深部感染伴骨髓炎对应Wagner分级第几级？
- `htest_016` [answerable_false_refusal]：怀疑DILI时RUCAM量表主要评估哪些维度？
- `htest_016` [chunk_miss_top1]：怀疑DILI时RUCAM量表主要评估哪些维度？
- `htest_018` [chunk_miss_top1]：慢性肾脏病限盐每天不超过5g对应多少钠摄入？
