# Core39 Real 2,605-Chunk Gate V1 vs V2 A/B Summary (RRF k=60 Unchanged)

> **Methodology**: RRF `k=60` and all ranking paths are strictly unchanged. Gate V2 thresholds were calibrated **only** on the offline Dev split (`hybrid_retrieval_dev.jsonl`, 36 chunks) using scale-invariant Dense cosine similarity + query-token coverage, then evaluated zero-shot on the real 2,605-chunk `core39` FAISS index (`text-embedding-v4`) across both `core39_colloquial30` (cached) and the brand-new disjoint unseen set `core39_unseen24`.

## 1. Independent Unseen Test Set (`core39_unseen24`: 16 Answerable + 8 Unanswerable)

- **Retrieval Layer (V1 & V2 Identical)**:
  - `A_dense_only`: Chunk Hit@1 **56.2%** (9/16) | Recall@5 **0.8125** | MRR@3 **0.6771**
  - `B_bm25_only`: Chunk Hit@1 **75.0%** (12/16) | Recall@5 **0.8750** | MRR@3 **0.8125**
  - `C_hybrid_rrf`: Chunk Hit@1 **75.0%** (12/16, **+18.8pp vs Dense**) | Recall@5 **0.8750** | MRR@3 **0.7812** | P50 **4.61 ms**

| Group | Unanswerable Refusal (V1 → V2) | Answerable False Refusal (V1 → V2) | Gate Failures (V1 → V2) |
|---|---:|---:|---:|
| `A_dense_only` | 75.0% (6/8) → **87.5% (7/8)** (+12.5pp) | 6.2% (1/16) → **0.0% (0/16)** | 3 → **1** |
| `B_bm25_only` | 0.0% (0/8) → **37.5% (3/8)** (+37.5pp) | 0.0% (0/16) → **0.0% (0/16)** | 8 → **5** |
| **`C_hybrid_rrf`** | 12.5% (1/8) → **75.0% (6/8)** (**+62.5pp, 6×**) | 0.0% (0/16) → **0.0% (0/16)** | 7 → **2** |

## 2. Colloquial & Synonym Set (`core39_colloquial30`: 24 Answerable + 6 Unanswerable, 0 API Calls)

- **Retrieval Layer (V1 & V2 Identical)**:
  - `C_hybrid_rrf`: Chunk Hit@1 **62.5%** (15/24, **+29.2pp vs BM25**) | Recall@5 **0.8333** | MRR@3 **0.6806** | P50 **5.18 ms**

| Group | Unanswerable Refusal (V1 → V2) | Answerable False Refusal (V1 → V2) | Gate Failures (V1 → V2) |
|---|---:|---:|---:|
| `A_dense_only` | 100.0% (6/6) → **83.3% (5/6)** | 16.7% (4/24) → **0.0% (0/24)** | 4 → **1** |
| `B_bm25_only` | 0.0% (0/6) → **16.7% (1/6)** | 0.0% (0/24) → **4.2% (1/24)** | 6 → **6** |
| **`C_hybrid_rrf`** | 33.3% (2/6) → **66.7% (4/6)** (**+33.4pp, 2×**) | 0.0% (0/24) → **0.0% (0/24)** | 4 → **2** |

## 3. Remaining Boundary Attribution

- The 2 remaining unrefused unanswerable queries in `unseen24` (`c39_unseen_unans_001` Alzheimer's lecanemab, `c39_unseen_unans_005` ECMO hemolysis threshold) are **in-domain medical concepts absent from the 39 guidelines**, where bi-encoder cosine similarity naturally exceeds `0.52`. Closing that final gap requires either a Cross-Encoder Reranker (Group D) or downstream `evidence_grounding` + `MedicalOutputGuard`.
- Pure BM25 remains capped at `16.7% / 37.5%` unanswerable refusal even after normalizing for `log(N)`, confirming that anchoring Hybrid refusal on scale-invariant Dense similarity provides substantially stronger out-of-scope protection than BM25 alone.
