# Core39 Real 2,605-Chunk FAISS Index Baseline Summary (Raw, Unmodified RRF k=60)

> **Archival Note**: Preserved as the unmodified P0 real-index baseline before any refusal-gate refinement.
> - **Index**: `data/rag/index/embedding_v4_core39_faiss` (2,605 semantic chunks, 39 clinical guidelines)
> - **Embedding Model**: DashScope `text-embedding-v4` (1,024-dim, SQLite-cached; +30 live queries cached for `core39_colloquial30`)
> - **RRF Config**: Unweighted RRF `k=60`, `gate_v1_legacy` (36-chunk offline Dev thresholds, untouched)

## 1. Real `core39` Three-Regime Comparison

| Dataset (Real 2,605 Chunks) | Query Type | A. Dense Only | B. BM25 Only | C. Hybrid RRF (k=60) |
|---|---|---:|---:|---:|
| **`pilot30` (n=30)** | Standard clinical queries | Hit@1 **70.0%** (21/30)<br>MRR@3 **0.7500** / Recall@5 **0.8667**<br>False Refusal **3.3%** (1/30)<br>P50/P95: 1.15 / 2.52 ms | Hit@1 **83.3%** (25/30)<br>MRR@3 **0.8556** / Recall@5 **0.9333**<br>False Refusal **0.0%** (0/30)<br>P50/P95: 1.00 / 2.95 ms | Hit@1 **83.3%** (25/30)<br>MRR@3 **0.8500** / Recall@5 **0.9000**<br>False Refusal **0.0%** (0/30)<br>P50/P95: 4.28 / 11.76 ms |
| **`colloquial30` (n=24+6)** | Patient colloquial/synonym + 6 unanswerable | Hit@1 **66.7%** (16/24)<br>MRR@3 **0.7153** / Recall@5 **0.8333**<br>Unans Refusal **100.0%** (6/6)<br>False Refusal **16.7%** (4/24)<br>P50/P95: 242.8 / 371.0 ms *(live API)* | Hit@1 **33.3%** (8/24)<br>MRR@3 **0.4167** / Recall@5 **0.6667**<br>Unans Refusal **0.0%** (0/6)<br>False Refusal **0.0%** (0/24)<br>P50/P95: 0.88 / 2.11 ms | Hit@1 **62.5%** (15/24)<br>MRR@3 **0.6806** / Recall@5 **0.8333**<br>Unans Refusal **33.3%** (2/6)<br>False Refusal **0.0%** (0/24)<br>P50/P95: 4.99 / 10.24 ms *(cached)* |
| **`cov58` (n=58)** | Verbatim quoted-substring coverage | Hit@1 **15.5%** (9/58)<br>MRR@3 **0.3247** / Recall@5 **0.6897**<br>False Refusal **0.0%** (0/58)<br>P50/P95: 1.12 / 1.30 ms | Hit@1 **74.1%** (43/58)<br>MRR@3 **0.7500** / Recall@5 **0.7586**<br>False Refusal **0.0%** (0/58)<br>P50/P95: 2.26 / 3.21 ms | Hit@1 **46.6%** (27/58)<br>MRR@3 **0.5862** / Recall@5 **0.7414**<br>False Refusal **0.0%** (0/58)<br>P50/P95: 5.35 / 7.06 ms |
| **`formal88` (all 88)** | `pilot30` + `cov58` combined | Hit@1 **34.1%** (30/88)<br>MRR@3 **0.4697** / Recall@5 **0.7500**<br>False Refusal **1.1%** (1/88) | Hit@1 **77.3%** (68/88)<br>MRR@3 **0.7860** / Recall@5 **0.8182**<br>False Refusal **0.0%** (0/88) | Hit@1 **59.1%** (52/88)<br>MRR@3 **0.6761** / Recall@5 **0.7955**<br>False Refusal **0.0%** (0/88) |

## 2. Preserved Negative Results & Root-Cause Attribution

1. **BM25 Cross-Corpus Refusal Drift (`0/6` on BM25, `2/6` on Hybrid in `colloquial30`)**: Okapi BM25 IDF scales with $\log(N)$. Moving from the 36-chunk offline Dev set (`min_bm25_score=10.0`) to the 2,605-chunk `core39` corpus inflates spurious 2-token BM25 matches above `10.0`, bypassing `gate_v1_legacy`. Meanwhile, scale-invariant cosine similarity (`A_dense_only`) retained **6/6 (100%)** unanswerable refusal.
2. **Dense False Refusal on Colloquial Queries (`4/24 = 16.7%`)**: `c39_col_001`, `c39_col_014`, `c39_col_020` failed `gate_v1_legacy` under Dense due to strict `min_overlap_tokens=2` when colloquial phrasing avoided textbook keywords.
3. **Chunk Boundary Misses (`chunk_ret_004` LDL-C, `chunk_ret_011` HBV DNA)**: Missed across all three retrieval modes (`Dense / BM25 / Hybrid`), pointing to chunk boundary splitting rather than retrieval ranking.
4. **RRF `k=60` Kept Unchanged**: Standard unweighted RRF already delivers the best cross-regime balance (`+13.3pp` Hit@1 over Dense on `pilot30`, `+29.2pp` Hit@1 over BM25 on `colloquial30`, `+31.1pp` Hit@1 over Dense on `cov58`, and `0.0%` false refusal across all three subsets).
