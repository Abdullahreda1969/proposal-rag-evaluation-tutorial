"""
Iterative improvement:
Runs the evaluation over multiple k values, compares metrics, and writes a comparison report.
Demonstrates the iterative workflow requested by the client.
"""
from __future__ import annotations

import json
from pathlib import Path

from evaluate import evaluate, write_reports

ROOT = Path(__file__).resolve().parents[1]
CMP_MD = ROOT / "docs" / "improvement_comparison.md"
CMP_JSON = ROOT / "docs" / "improvement_comparison.json"


def run() -> None:
    configs = [1, 3, 5]
    results = []
    for k in configs:
        rep = evaluate(k=k, use_llm_judge=False)
        results.append(rep["summary"])

    CMP_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Iterative Improvement Comparison",
        "",
        "| k | Precision@k | Recall@k | MRR | Answer relevance | Avg latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for s in results:
        lines.append(
            f"| {s['k']} | {s['precision_at_k']} | {s['recall_at_k']} | {s['mrr']} "
            f"| {s['answer_relevance_simple']} | {s['avg_latency_ms']} |"
        )
    best = max(results, key=lambda s: (s["mrr"], s["answer_relevance_simple"]))
    lines += [
        "",
        f"**Best configuration (by MRR, then answer relevance): k = {best['k']}**",
        "",
        "Observations:",
        "- Increasing k improves recall but can reduce precision because irrelevant docs enter the top-k.",
        "- MRR rewards configurations where the first relevant doc appears early.",
        "- Latency grows with longer prompts (more context) — trade-off between quality and speed.",
    ]
    CMP_MD.write_text("\n".join(lines), encoding="utf-8")

    # Write best report as the primary one
    best_rep = evaluate(k=best["k"], use_llm_judge=False)
    write_reports(best_rep)

    print("Improvement comparison written to docs/improvement_comparison.md")
    print(json.dumps(results, indent=2))
    print(f"Best k = {best['k']}")


if __name__ == "__main__":
    run()
