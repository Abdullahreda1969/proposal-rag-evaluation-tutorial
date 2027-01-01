# RAG Iterative Improvement Comparison (BM25 vs. Hybrid)

| Retriever | k | Precision@k | Recall@k | MRR | Answer Relevance | Avg Latency (ms) |
|---|---|---|---|---|---|---|
| bm25 | 1 | 0.7 | 0.7 | 0.7 | 0.585 | 6397 |
| hybrid | 1 | 0.8 | 0.8 | 0.8 | 0.634 | 5694 |
| bm25 | 3 | 0.3 | 0.9 | 0.8 | 0.673 | 6957 |
| hybrid | 3 | 0.3 | 0.9 | 0.85 | 0.654 | 7874 |

**Best Configuration Selected:** `retriever=hybrid`, `k=3` (MRR: 0.85, Relevance: 0.654).