# RAG Evaluation Report

- k: 3
- Questions: 10
- Precision@k: 0.3
- Recall@k: 0.9
- MRR: 0.85
- Answer relevance (simple overlap): 0.654
- Faithfulness (LLM judge): None
- Avg latency (ms): 7874

## Per-question results

| ID | Precision@k | Recall@k | MRR | Relevance | Latency (ms) | Retrieved |
|---|---|---|---|---|---|---|
| q1 | 0.333 | 1.0 | 1.0 | 0.68 | 7535 | doc1, doc8, doc4 |
| q2 | 0.333 | 1.0 | 1.0 | 1.0 | 7941 | doc2, doc8, doc6 |
| q3 | 0.333 | 1.0 | 1.0 | 0.538 | 6679 | doc3, doc1, doc6 |
| q4 | 0.333 | 1.0 | 0.5 | 0.857 | 5799 | doc1, doc4, doc2 |
| q5 | 0.333 | 1.0 | 1.0 | 0.706 | 8840 | doc5, doc3, doc2 |
| q6 | 0.333 | 1.0 | 1.0 | 0.5 | 6165 | doc8, doc1, doc2 |
| q7 | 0.333 | 1.0 | 1.0 | 0.5 | 8704 | doc3, doc5, doc1 |
| q8 | 0.333 | 1.0 | 1.0 | 0.714 | 7728 | doc6, doc3, doc1 |
| q9 | 0.0 | 0.0 | 0.0 | 0.357 | 10603 | doc2, doc3, doc1 |
| q10 | 0.333 | 1.0 | 1.0 | 0.688 | 8752 | doc6, doc3, doc8 |