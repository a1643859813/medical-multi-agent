# Local BGE Reranker A/B

- 候选池：Top20 → 最终 Top5（两组共用同一候选池）
- 样本：88，reranker 成功：88（coverage=1.0，success_rate=1.0，有效候选池=88）
- 空候选池：0，fallback：0，degraded：False

| Metric | Vector Top5 | Reranker Top5 | Delta |
|---|---:|---:|---:|
| Evidence Hit@1 | 0.420455 | 0.772727 | 0.352272 |
| Evidence Hit@3 | 0.772727 | 0.954545 | 0.181818 |
| Evidence Hit@5 | 0.909091 | 0.977273 | 0.068182 |
| Evidence MRR | 0.605682 | 0.866856 | 0.261174 |
| Document Hit@1 | 0.931818 | 0.931818 | 0.0 |
| Document Hit@3 | 0.977273 | 0.988636 | 0.011363 |
| Document MRR | 0.954545 | 0.9625 | 0.007955 |
