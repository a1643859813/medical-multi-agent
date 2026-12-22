# Hybrid Retrieval Evaluation Report (offline_self_contained)

- **Dataset / Split**: `evaluation\datasets\hybrid_retrieval_paraphrase_test.jsonl`
- **Corpus Chunks**: `36`
- **RRF k**: `60`
- **Command**: `python -m evaluation.hybrid_retrieval_eval --mode offline --split paraphrase --rrf-k 60 --gate-version both`

## 1. 检索层指标（Retrieval Layer — 与最终回答/拒答门控分离统计）

| 实验组 | Chunk Hit@1 | Recall@5 | MRR@3 | 完整证据覆盖率 | 检索 P50 (ms) | 检索 P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| A_dense_only | 50.0% (6/12) | 0.7500 | 0.6111 | 75.0% (9/12) | 1.620 | 1.811 |
| B_bm25_only | 66.7% (8/12) | 0.9167 | 0.7778 | 91.7% (11/12) | 0.259 | 0.478 |
| C_hybrid_rrf | 58.3% (7/12) | 0.9167 | 0.7222 | 91.7% (11/12) | 3.324 | 3.772 |
| D_hybrid_reranker | skipped (no_local_reranker_configured) | - | - | - | - | - |

## 2. 拒答门控层指标（Refusal Gate Layer — Dev 校准阈值，严禁在 Test 调参）

| 实验组 | 无答案问题拒答率 | 有答案问题误拒率 | 失败案例数 |
|---|---:|---:|---:|
| A_dense_only | 100.0% (4/4) | 33.3% (4/12) | 10 |
| B_bm25_only | 100.0% (4/4) | 16.7% (2/12) | 6 |
| C_hybrid_rrf | 100.0% (4/4) | 16.7% (2/12) | 7 |
| D_hybrid_reranker | skipped | skipped | - |

## 2B. 尺度不变拒答门控 V2 对照（Dense/Reranker + 词面覆盖率，Dev 校准）

| 实验组 | V1 无答案拒答率 → V2 无答案拒答率 | V1 有答案误拒率 → V2 有答案误拒率 | V2 门控失败数 |
|---|---:|---:|---:|
| A_dense_only | 100.0% (4/4) → **100.0% (4/4)** | 33.3% (4/12) → **33.3% (4/12)** | 4 |
| B_bm25_only | 100.0% (4/4) → **100.0% (4/4)** | 16.7% (2/12) → **16.7% (2/12)** | 2 |
| C_hybrid_rrf | 100.0% (4/4) → **100.0% (4/4)** | 16.7% (2/12) → **33.3% (4/12)** | 4 |

## 3. 失败案例摘要（前 10 条）

### A_dense_only（共 10 条）
- `hpara_001` [chunk_miss_top1]：怀了宝宝血压高，哪些常见降压药绝对不能碰？
- `hpara_003` [answerable_false_refusal]：肾功能差到什么地步就不能再吃二甲双胍了？
- `hpara_004` [answerable_false_refusal]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_004` [incomplete_evidence_top5]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_005` [answerable_false_refusal]：得了流行性感冒老人小孩孕妇胖人是不是更容易变重症？
- `hpara_005` [incomplete_evidence_top5]：得了流行性感冒老人小孩孕妇胖人是不是更容易变重症？
- `hpara_007` [chunk_miss_top1]：吃中药保健品把肝吃坏了，转氨酶高到几倍必须马上停药？
- `hpara_008` [answerable_false_refusal]：肾不好平时做菜每天最多能放几克盐？
- `hpara_008` [incomplete_evidence_top5]：肾不好平时做菜每天最多能放几克盐？
- `hpara_010` [chunk_miss_top1]：哮喘发作老靠单喷沙丁胺醇行不行，现在新指南推荐什么吸入剂？

### B_bm25_only（共 6 条）
- `hpara_004` [answerable_false_refusal]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_004` [incomplete_evidence_top5]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_005` [chunk_miss_top1]：得了流行性感冒老人小孩孕妇胖人是不是更容易变重症？
- `hpara_007` [chunk_miss_top1]：吃中药保健品把肝吃坏了，转氨酶高到几倍必须马上停药？
- `hpara_008` [answerable_false_refusal]：肾不好平时做菜每天最多能放几克盐？
- `hpara_011` [chunk_miss_top1]：脚趾关节长了痛风石，尿酸得降到多少以下才算达标？

### C_hybrid_rrf（共 7 条）
- `hpara_001` [chunk_miss_top1]：怀了宝宝血压高，哪些常见降压药绝对不能碰？
- `hpara_004` [answerable_false_refusal]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_004` [incomplete_evidence_top5]：老糖友脚烂出洞甚至发黑，医院怎么分轻重级别？
- `hpara_005` [chunk_miss_top1]：得了流行性感冒老人小孩孕妇胖人是不是更容易变重症？
- `hpara_007` [chunk_miss_top1]：吃中药保健品把肝吃坏了，转氨酶高到几倍必须马上停药？
- `hpara_008` [answerable_false_refusal]：肾不好平时做菜每天最多能放几克盐？
- `hpara_011` [chunk_miss_top1]：脚趾关节长了痛风石，尿酸得降到多少以下才算达标？
