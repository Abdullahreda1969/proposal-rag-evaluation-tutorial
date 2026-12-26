# RAG Evaluation Tutorial

A complete, working RAG (Retrieval-Augmented Generation) sample project focused on **evaluating and iteratively improving answer quality**. Built with **BM25 retrieval**, local **Ollama (`tinyllama`)** generation, and automated **retrieval + generation metrics**. No external API keys are required.

## What this project demonstrates

1. **End-to-end RAG pipeline**
   - Load a small corpus (`data/corpus.jsonl`)
   - Retrieve top-k documents with BM25
   - Generate a grounded answer with a local LLM via Ollama
2. **Evaluation**
   - Retrieval metrics: **Precision@k**, **Recall@k**, **MRR**
   - Generation metric: **Answer Relevance** (token-overlap with reference answer)
   - Optional **LLM-as-judge** Faithfulness metric (configurable)
3. **Iterative improvement**
   - Compare multiple configurations (k = 1, 3, 5)
   - Automatically pick the best configuration (by MRR, then answer relevance)
   - Produce Markdown + JSON reports

## Project structure
proposal-rag-evaluation-tutorial/
├── data/
│ └── corpus.jsonl # 8 short documents
├── eval/
│ └── questions.jsonl # 8 questions with ground-truth relevant_ids + reference answers
├── src/
│ ├── rag_pipeline.py # BM25 retriever + Ollama generator
│ ├── evaluate.py # metrics + report writer
│ └── improve.py # iterative k comparison
├── docs/
│ ├── evaluation_report.md # baseline evaluation report
│ ├── evaluation_report.json
│ ├── improvement_comparison.md # k=1,3,5 comparison
│ └── improvement_comparison.json
├── requirements.txt
├── .gitignore
└── README.md

text

## Requirements

- Python 3.10+ (tested on 3.14)
- [Ollama](https://ollama.com/) running locally with the `tinyllama` model:
  ```bash
  ollama pull tinyllama
  ollama serve
Python packages listed in requirements.txt (rank-bm25, scikit-learn, numpy, requests)

Setup
powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Run
1. Quick pipeline test
powershell
python src\rag_pipeline.py
Prints the retrieved documents, the generated answer, and the latency.

2. Baseline evaluation
powershell
cd src
python evaluate.py
Writes docs/evaluation_report.md and docs/evaluation_report.json.

3. Iterative improvement
powershell
python improve.py
Runs k = 1, 3, 5 and writes docs/improvement_comparison.md + .json, plus updates the primary report with the best configuration.

Evaluation metrics
Precision@k: fraction of top-k retrieved documents that are relevant.

Recall@k: fraction of relevant documents that appear in the top-k.

MRR: reciprocal rank of the first relevant document.

Answer Relevance (simple): token overlap between the generated answer and the reference answer.

Faithfulness (optional, LLM-as-judge): a local LLM scores whether each claim in the answer is supported by the retrieved context.

Results: baseline vs. iterative comparison
Baseline (k = 3):

MetricValue
Precision@30.333
Recall@31.000
MRR0.938
Answer relevance0.715
Avg latency6,535 ms
Comparison over k = 1, 3, 5:

kPrecision@kRecall@kMRRAnswer relevanceAvg latency (ms)
10.8750.8750.8750.6895,425
30.3331.0000.9380.7156,535
50.2001.0000.9380.7798,134
Observations

Increasing k improves recall and answer relevance but reduces precision (irrelevant docs enter the top-k) and increases latency.

k = 1 is fastest but misses some relevant documents.

k = 3 is a good balance for MRR and recall.

k = 5 maximizes answer relevance at higher latency.

The improve.py script selects the best configuration automatically (by MRR, then answer relevance).

How to improve further
Add re-ranking (cross-encoder or LLM-based).

Add dense embeddings and hybrid retrieval (BM25 + vector).

Tune chunking strategy (fixed-size with overlap, sentence-based, semantic).

Add LLM-as-judge for Faithfulness and Answer Relevance (already scaffolded in evaluate.py).

Parallelize generation calls to reduce end-to-end latency.

License
MIT
