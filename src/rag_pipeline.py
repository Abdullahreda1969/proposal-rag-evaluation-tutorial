"""
RAG pipeline: BM25 & Hybrid (BM25 + Ollama Embeddings) retrieval + tinyllama generation.
No external API keys required; requires Ollama running locally.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import requests
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.jsonl"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GEN_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_EMBED_URL = f"{OLLAMA_BASE_URL}/api/embeddings"
OLLAMA_MODEL = "tinyllama"
EMBED_MODEL = "all-minilm"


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
        corpus_tokens = [tokenize(d.get("title", "") + " " + d["text"]) for d in docs]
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


class HybridRetriever:
    def __init__(self, docs: List[Dict[str, Any]], embed_model: str = EMBED_MODEL):
        self.docs = docs
        self.embed_model = embed_model
        full_texts = [d.get("title", "") + " " + d["text"] for d in docs]

        # 1. BM25
        corpus_tokens = [tokenize(t) for t in full_texts]
        self.bm25 = BM25Okapi(corpus_tokens)

        # 2. Dense Embeddings via Ollama
        self.doc_embeddings = np.array([self._get_embedding(t) for t in full_texts])

    def _get_embedding(self, text: str) -> np.ndarray:
        r = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": self.embed_model, "prompt": text},
            timeout=30,
        )
        r.raise_for_status()
        vec = np.array(r.json()["embedding"], dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _rrf_fusion(self, bm25_ranks: List[int], dense_ranks: List[int], rrf_k: int = 60) -> List[int]:
        scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        # BM25 ranking
        q_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_ranks = list(np.argsort(bm25_scores)[::-1])

        # Dense ranking
        q_emb = self._get_embedding(query)
        dense_scores = np.dot(self.doc_embeddings, q_emb)
        dense_ranks = list(np.argsort(dense_scores)[::-1])

        # Fuse and return top-k
        fused_indices = self._rrf_fusion(bm25_ranks, dense_ranks)[:k]
        results = []
        for idx in fused_indices:
            doc = dict(self.docs[idx])
            doc["score"] = float(dense_scores[idx])
            doc["bm25_score"] = float(bm25_scores[idx])
            results.append(doc)
        return results


def build_prompt(question: str, contexts: List[Dict[str, Any]]) -> str:
    context_block = "\n\n".join(
        f"[{i+1}] {c.get('title', '')}\n{c['text']}" for i, c in enumerate(contexts)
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
    r = requests.post(OLLAMA_GEN_URL, json=payload, timeout=timeout)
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


def run_query(retriever: Any, question: str, k: int = 3) -> Dict[str, Any]:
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
    retriever = HybridRetriever(docs)
    q = "How do we evaluate RAG?"
    result = run_query(retriever, q, k=3)
    print("QUESTION:", q)
    print("RETRIEVED:")
    for d in result["retrieved"]:
        print(f"  - {d['id']} | {d.get('title', '')} | dense={d['score']:.3f} | bm25={d['bm25_score']:.2f}")
    print("ANSWER:", result["answer"])
    print("LATENCY_MS:", result["latency_ms"])
