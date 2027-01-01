"""
Iterative RAG improvement: compares retriever strategies (BM25 vs Hybrid) and k values (1, 3).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any

from evaluate import evaluate, write_reports

ROOT = Path(__file__).resolve().parents[1]
COMP_JSON = ROOT / "docs" / "improvement_comparison.json"
COMP_MD = ROOT / "docs" / "improvement_comparison.md"


def run_comparison() -> None:
    configs = [
        {"retriever": "bm25", "k": 1},
        {"retriever": "hybrid", "k": 1},
        {"retriever": "bm25", "k": 3},
        {"retriever": "hybrid", "k": 3},
    ]

    results: List[Dict[str, Any]] = []
    best_report = None
    best_score = (-1.0, -1.0)  # (MRR, Answer Relevance)

    for cfg in configs:
        ret_type = cfg["retriever"]
        k = cfg["k"]
        print(f"Evaluating retriever={ret_type}, k={k}...")
        rep = evaluate(k=k, retriever_type=ret_type, use_llm_judge=True)
        summary = rep["summary"]
        results.append(summary)

        score = (summary["mrr"], summary["answer_relevance_simple"])
        if score > best_score:
            best_score = score
            best_report = rep

    # حفظ تقرير المقارنة JSON
    COMP_JSON.parent.mkdir(parents=True, exist_ok=True)
    COMP_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # كتابة تقرير المقارنة Markdown
    lines = [
        "# RAG Iterative Improvement Comparison (BM25 vs. Hybrid)",
        "",
        "| Retriever | k | Precision@k | Recall@k | MRR | Answer Relevance | Avg Latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in results:
        lines.append(
            f"| {s['retriever']} | {s['k']} | {s['precision_at_k']} | {s['recall_at_k']} "
            f"| {s['mrr']} | {s['answer_relevance_simple']} | {s['avg_latency_ms']} |"
        )

    if best_report:
        write_reports(best_report)
        b = best_report["summary"]
        lines.extend([
            "",
            f"**Best Configuration Selected:** `retriever={b['retriever']}`, `k={b['k']}` "
            f"(MRR: {b['mrr']}, Relevance: {b['answer_relevance_simple']}).",
        ])

    COMP_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\nComparison complete! Saved to docs/improvement_comparison.md")
    print("\n".join(lines[2:8]))


if __name__ == "__main__":
    run_comparison()
