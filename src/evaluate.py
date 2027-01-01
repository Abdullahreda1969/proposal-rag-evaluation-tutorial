"""
RAG evaluation:
- Retrieval metrics: Precision@k, Recall@k, MRR
- Generation metrics: token-overlap answer relevance, and optional LLM-as-judge via tinyllama
Runs over eval/questions.jsonl and writes a JSON + Markdown report.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Dict, Any

from rag_pipeline import load_corpus, BM25Retriever, HybridRetriever, run_query, call_ollama

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
REPORT_JSON = ROOT / "docs" / "evaluation_report.json"
REPORT_MD = ROOT / "docs" / "evaluation_report.md"


def load_questions(path: Path = QUESTIONS_PATH) -> List[Dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    top = retrieved_ids[:k]
    hits = sum(1 for rid in top if rid in relevant_ids)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for rid in relevant_ids if rid in top)
    return hits / len(relevant_ids)


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def simple_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def answer_relevance_simple(answer: str, reference_answer: str) -> float:
    a = set(simple_tokenize(answer))
    r = set(simple_tokenize(reference_answer))
    if not r:
        return 0.0
    return len(a & r) / len(r)


def llm_judge_faithfulness(question: str, context: str, answer: str) -> float:
    prompt = (
        "You are a strict evaluator. Rate how well the ANSWER is supported by the CONTEXT for the QUESTION, "
        "on a scale from 0.0 to 1.0 (0.0 = unsupported/hallucinated, 1.0 = fully supported). "
        "Return ONLY a single decimal number between 0.0 and 1.0, nothing else.\n\n"
        f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}\n\nSCORE:"
    )
    try:
        raw = call_ollama(prompt, model="qwen2.5:1.5b", timeout=60)
        m = re.search(r"([01](?:\.\d+)?)", raw)
        if m:
            val = float(m.group(1))
            return max(0.0, min(1.0, val))
    except Exception:
        pass
    return 0.0



def evaluate(k: int = 3, retriever_type: str = "hybrid", use_llm_judge: bool = True) -> Dict[str, Any]:
    docs = load_corpus()
    retriever = HybridRetriever(docs) if retriever_type == "hybrid" else BM25Retriever(docs)
    questions = load_questions()
    # ... (بقية الكود داخل الحلقة كما هو تماماً دون تغيير) ...

    per_q = []
    p_sum = r_sum = mrr_sum = rel_sum = faith_sum = 0.0
    lat_sum = 0

    for item in questions:
        q = item["question"]
        relevant = item["relevant_ids"]
        ref = item["reference_answer"]

        result = run_query(retriever, q, k=k)
        retrieved_ids = [d["id"] for d in result["retrieved"]]
        context_text = "\n".join(d["text"] for d in result["retrieved"])

        p = precision_at_k(retrieved_ids, relevant, k)
        r = recall_at_k(retrieved_ids, relevant, k)
        m = mrr(retrieved_ids, relevant)
        rel = answer_relevance_simple(result["answer"], ref)
        faith = llm_judge_faithfulness(q, context_text, result["answer"]) if use_llm_judge else None

        p_sum += p; r_sum += r; mrr_sum += m; rel_sum += rel
        if faith is not None:
            faith_sum += faith
        lat_sum += result["latency_ms"]

        per_q.append({
            "id": item["id"],
            "question": q,
            "relevant_ids": relevant,
            "retrieved_ids": retrieved_ids,
            "precision_at_k": round(p, 3),
            "recall_at_k": round(r, 3),
            "mrr": round(m, 3),
            "answer": result["answer"],
            "answer_relevance_simple": round(rel, 3),
            "faithfulness_llm_judge": None if faith is None else round(faith, 3),
            "latency_ms": result["latency_ms"],
        })

    n = len(questions)
    summary = {
        "retriever": retriever_type,
        "k": k,
        "questions": n,
        "precision_at_k": round(p_sum / n, 3),
        "recall_at_k": round(r_sum / n, 3),
        "mrr": round(mrr_sum / n, 3),
        "answer_relevance_simple": round(rel_sum / n, 3),
        "faithfulness_llm_judge": None if not use_llm_judge else round(faith_sum / n, 3),
        "avg_latency_ms": int(lat_sum / n),
    }
    return {"summary": summary, "per_question": per_q}


def write_reports(report: Dict[str, Any]) -> None:
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    s = report["summary"]
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- k: {s['k']}",
        f"- Questions: {s['questions']}",
        f"- Precision@k: {s['precision_at_k']}",
        f"- Recall@k: {s['recall_at_k']}",
        f"- MRR: {s['mrr']}",
        f"- Answer relevance (simple overlap): {s['answer_relevance_simple']}",
        f"- Faithfulness (LLM judge): {s['faithfulness_llm_judge']}",
        f"- Avg latency (ms): {s['avg_latency_ms']}",
        "",
        "## Per-question results",
        "",
        "| ID | Precision@k | Recall@k | MRR | Relevance | Latency (ms) | Retrieved |",
        "|---|---|---|---|---|---|---|",
    ]
    for q in report["per_question"]:
        lines.append(
            f"| {q['id']} | {q['precision_at_k']} | {q['recall_at_k']} | {q['mrr']} "
            f"| {q['answer_relevance_simple']} | {q['latency_ms']} | {', '.join(q['retrieved_ids'])} |"
        )
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")



if __name__ == "__main__":
    print("--- Running Baseline (BM25) ---")
    rep_bm25 = evaluate(k=3, retriever_type="bm25", use_llm_judge=False)
    print(json.dumps(rep_bm25["summary"], indent=2))

    print("\n--- Running Upgraded (Hybrid: BM25 + all-minilm) ---")
    rep_hybrid = evaluate(k=3, retriever_type="hybrid", use_llm_judge=False)
    write_reports(rep_hybrid)
    print(json.dumps(rep_hybrid["summary"], indent=2))
    print("\nUpgraded reports written to docs/evaluation_report.json and docs/evaluation_report.md")
