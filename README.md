# RAG Evaluation & Hybrid Retrieval Pipeline

A complete, production-oriented RAG (Retrieval-Augmented Generation) sample project focused on **evaluating, diagnosing, and iteratively improving answer quality**. Built with **Hybrid Retrieval (BM25 + Dense Embeddings via Reciprocal Rank Fusion)**, local **Ollama** generation & judging, and automated **retrieval + generation metrics**. Zero external API keys or cloud costs required.

## What This Project Demonstrates

1. **End-to-End Local RAG Architecture**
   - Load and index a knowledge corpus (`data/corpus.jsonl`).
   - **Baseline Retriever:** Lexical keyword search using `BM25Okapi`.
   - **Upgraded Hybrid Retriever:** Combines `BM25` with local dense embeddings (`all-minilm` via Ollama) using **Reciprocal Rank Fusion (RRF)** to capture both exact keywords and semantic meaning.
   - **Grounded Generation:** Generates concise, context-bound answers locally via Ollama (`tinyllama`).

2. **Comprehensive Automated Evaluation**
   - **Retrieval Metrics:** `Precision@k`, `Recall@k`, and `Mean Reciprocal Rank (MRR)`.
   - **Generation Metrics:** `Answer Relevance` (token overlap with reference) and `Faithfulness` (**LLM-as-a-Judge** via `qwen2.5:1.5b` to detect hallucinations).

3. **Data-Driven Iterative Improvement**
   - Benchmarks multiple configurations (`bm25` vs. `hybrid` across `k = 1, 3`) on lexical and paraphrased semantic queries.
   - Automatically selects the optimal configuration and generates Markdown + JSON reports in `docs/`.

## Project Structure

```text
proposal-rag-evaluation-tutorial/
├── data/
│   └── corpus.jsonl                 # Domain knowledge documents
├── eval/
│   └── questions.jsonl              # 10 lexical & semantic test questions with ground-truth IDs
├── src/
│   ├── rag_pipeline.py              # BM25 & Hybrid (RRF) retrievers + Ollama generator
│   ├── evaluate.py                  # Retrieval & generation metrics + LLM-as-a-Judge
│   └── improve.py                   # Automated grid comparison & best-model selector
├── docs/
│   ├── evaluation_report.md         # Detailed per-question evaluation report
│   ├── evaluation_report.json
│   ├── improvement_comparison.md    # Benchmark comparison table
│   └── improvement_comparison.json
├── requirements.txt
└── README.md
```

## Requirements & Setup

- **Python 3.10+**
- **[Ollama](https://ollama.com)** running locally with lightweight models:
  ```bash
  ollama pull tinyllama
  ollama pull all-minilm
  ollama pull qwen2.5:1.5b
  ```
- **Install Python dependencies:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

## Usage

1. **Run Hybrid Pipeline Test:**
   ```powershell
   python src\rag_pipeline.py
   ```
2. **Run Evaluation & Generate Reports:**
   ```powershell
   cd src
   python evaluate.py
   ```
3. **Run Iterative Benchmark (BM25 vs. Hybrid across k=1, 3):**
   ```powershell
   python improve.py
   ```

## Benchmark Results: BM25 vs. Hybrid Retrieval

Evaluated across 10 questions (including paraphrased semantic queries where exact keywords do not match):

| Retriever | k | Precision@k | Recall@k | MRR | Answer Relevance | Avg Latency (ms) |
|---|---|---|---|---|---|---|
| **BM25 (Baseline)** | 1 | 0.700 | 0.700 | 0.700 | 0.585 | 6,397 |
| **Hybrid (BM25 + Dense)** | 1 | **0.800** | **0.800** | **0.800** | **0.634** | **5,694** |
| **BM25 (Baseline)** | 3 | 0.300 | 0.900 | 0.800 | 0.673 | 6,957 |
| **Hybrid (BM25 + Dense)** | 3 | 0.300 | 0.900 | **0.850** | 0.654 | 7,874 |

### Key Takeaways
- **+14.3% Top-1 Accuracy Jump:** At `k=1`, Hybrid Retrieval boosted `Precision@1`, `Recall@1`, and `MRR` from `0.700` to `0.800` while reducing latency.
- **Semantic Resilience:** On paraphrased queries lacking exact keyword overlap, BM25 failed to retrieve the target document (`score = 0`), whereas Hybrid RRF successfully ranked the correct document first.
- **Optimal Trade-off:** `hybrid` at `k=3` maximizes `MRR` (`0.850`), while `hybrid` at `k=1` delivers the best balance of speed and top-1 precision.

## License
MIT
