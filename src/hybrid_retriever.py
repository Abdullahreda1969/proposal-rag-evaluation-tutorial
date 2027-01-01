import numpy as np
import requests
from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, documents: list[dict], embed_model: str = "all-minilm", ollama_url: str = "http://localhost:11434"):
        self.documents = documents
        self.texts = [doc["text"] for doc in documents]
        self.doc_ids = [doc["id"] for doc in documents]
        self.embed_model = embed_model
        self.ollama_url = ollama_url

        # 1. تجهيز BM25 (البحث بالكلمات المفتاحية)
        tokenized_corpus = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. حساب المتجهات للمستندات عبر Ollama المحلي
        print(f"Generating embeddings via Ollama ({self.embed_model})...")
        self.doc_embeddings = np.array([self._get_embedding(text) for text in self.texts])

    def _get_embedding(self, text: str) -> np.ndarray:
        response = requests.post(
            f"{self.ollama_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        vec = np.array(response.json()["embedding"], dtype=np.float32)
        # تطبيع المتجه (L2 Normalization) لحساب تشابه جيب التمام (Cosine Similarity) بدقة
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _rrf_fusion(self, bm25_ranks: list[int], dense_ranks: list[int], k: int = 60) -> list[int]:
        """دمج نتائج BM25 والبحث الدلالي باستخدام Reciprocal Rank Fusion"""
        scores = {}
        for rank, idx in enumerate(bm25_ranks):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        
        return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        # أ) ترتيب BM25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_ranks = list(np.argsort(bm25_scores)[::-1])

        # ب) ترتيب البحث الدلالي (Dense Vector Search)
        query_embedding = self._get_embedding(query)
        dense_scores = np.dot(self.doc_embeddings, query_embedding)
        dense_ranks = list(np.argsort(dense_scores)[::-1])

        # ج) دمج النتائج
        fused_indices = self._rrf_fusion(bm25_ranks, dense_ranks)[:top_k]

        results = []
        for idx in fused_indices:
            results.append({
                "id": self.doc_ids[idx],
                "text": self.texts[idx],
                "bm25_score": float(bm25_scores[idx]),
                "dense_score": float(dense_scores[idx])
            })
        return results

if __name__ == "__main__":
    import json
    import time

    start_time = time.time()
    with open("../data/corpus.jsonl", "r", encoding="utf-8-sig") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    retriever = HybridRetriever(docs)
    query = "How do we evaluate RAG?"
    results = retriever.retrieve(query, top_k=3)

    print(f"\nQuery: {query}")
    print(f"Total time: {time.time() - start_time:.2f}s\n")
    for r in results:
        print(f"ID: {r['id']} | BM25: {r['bm25_score']:.2f} | Dense: {r['dense_score']:.3f} | Text: {r['text'][:65]}...")
