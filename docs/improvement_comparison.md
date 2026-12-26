# Iterative Improvement Comparison

| k | Precision@k | Recall@k | MRR | Answer relevance | Avg latency (ms) |
|---|---|---|---|---|---|
| 1 | 0.875 | 0.875 | 0.875 | 0.689 | 5425 |
| 3 | 0.333 | 1.0 | 0.938 | 0.715 | 6535 |
| 5 | 0.2 | 1.0 | 0.938 | 0.779 | 8134 |

**Best configuration (by MRR, then answer relevance): k = 5**

Observations:
- Increasing k improves recall but can reduce precision because irrelevant docs enter the top-k.
- MRR rewards configurations where the first relevant doc appears early.
- Latency grows with longer prompts (more context) — trade-off between quality and speed.