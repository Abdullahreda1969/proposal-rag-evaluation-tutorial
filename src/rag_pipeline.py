"""
RAG pipeline: BM25 retrieval + tinyllama (via Ollama) generation.
No external API keys required; requires Ollama running locally.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Dict, Any

import requests
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "tinyllama"


def load_corpus(path: Path = CORPUS_PATH) -> List[Dict[str, Any]]:
    docs = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in text.split() if t.strip()]


class BM25Retriever:
    def __init__(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        corpus_tokens = [tokenize(d["title"] + " " + d["text"]) for d in docs]
        self.bm25 = BM25Okapi(corpus_tokens)

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        q_tokens = tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked_indices[:k]:
            doc = dict(self.docs[idx])
            doc["score"] = float(scores[idx])
            results.append(doc)
        return results


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    context_block = "\n\n".join(
        f"[{i+1}] {c['title']}\n{c['text']}" for i, c in enumerate(contexts)
    )
    return (
        "You are a helpful assistant. Answer the question using ONLY the context below. "
        "If the answer is not in the context, say 'I don't know'.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer in English, in 1-3 sentences:"
    )


def call_ollama(prompt: str, model: str = OLLAMA_MODEL, timeout: int = 60) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "").strip()


def generate_answer(question: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
    prompt = build_prompt(question, contexts)
    start = time.time()
    try:
        answer = call_ollama(prompt)
        error = None
    except Exception as e:
        answer = ""
        error = str(e)
    latency_ms = int((time.time() - start) * 1000)
    return {"answer": answer, "latency_ms": latency_ms, "error": error, "prompt": prompt}


def run_query(retriever: BM25Retriever, question: str, k: int = 3) -> Dict[str, Any]:
    retrieved = retriever.retrieve(question, k=k)
    gen = generate_answer(question, retrieved)
    return {
        "question": question,
        "retrieved": retrieved,
        "answer": gen["answer"],
        "latency_ms": gen["latency_ms"],
        "error": gen["error"],
    }


if __name__ == "__main__":
    docs = load_corpus()
    retriever = BM25Retriever(docs)
    q = "What are common retrieval metrics?"
    result = run_query(retriever, q, k=3)
    print("QUESTION:", q)
    print("RETRIEVED:")
    for d in result["retrieved"]:
        print(f"  - {d['id']} | {d['title']} | score={d['score']:.3f}")
    print("ANSWER:", result["answer"])
    print("LATENCY_MS:", result["latency_ms"])
    if result["error"]:
        print("ERROR:", result["error"])

