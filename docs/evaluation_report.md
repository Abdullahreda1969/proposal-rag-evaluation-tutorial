# RAG Evaluation Report

- k: 5
- Questions: 8
- Precision@k: 0.2
- Recall@k: 1.0
- MRR: 0.938
- Answer relevance (simple overlap): 0.779
- Faithfulness (LLM judge): None
- Avg latency (ms): 8122

## Per-question results

| ID | Precision@k | Recall@k | MRR | Relevance | Latency (ms) | Retrieved |
|---|---|---|---|---|---|---|
| q1 | 0.2 | 1.0 | 1.0 | 0.64 | 6048 | doc1, doc2, doc3, doc4, doc5 |
| q2 | 0.2 | 1.0 | 1.0 | 1.0 | 9631 | doc2, doc6, doc8, doc7, doc1 |
| q3 | 0.2 | 1.0 | 1.0 | 0.846 | 6405 | doc3, doc1, doc2, doc4, doc5 |
| q4 | 0.2 | 1.0 | 1.0 | 1.0 | 7648 | doc4, doc1, doc8, doc2, doc3 |
| q5 | 0.2 | 1.0 | 1.0 | 0.765 | 10251 | doc5, doc3, doc2, doc6, doc8 |
| q6 | 0.2 | 1.0 | 1.0 | 0.5 | 7061 | doc8, doc1, doc2, doc4, doc3 |
| q7 | 0.2 | 1.0 | 1.0 | 0.625 | 10737 | doc3, doc1, doc7, doc5, doc2 |
| q8 | 0.2 | 1.0 | 0.5 | 0.857 | 7202 | doc3, doc6, doc1, doc4, doc2 |