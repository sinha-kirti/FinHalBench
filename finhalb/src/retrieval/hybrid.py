from typing import List, Tuple


class HybridRetriever:
    def __init__(self, faiss_indexer=None, bm25_indexer=None, alpha: float = 0.5):
        self.faiss = faiss_indexer
        self.bm25 = bm25_indexer
        self.alpha = alpha

    def retrieve(self, query: str, query_embedding, query_tokens: List[str], top_k: int = 5) -> List[Tuple[int, float]]:
        scores = {}
        if self.faiss is not None and query_embedding is not None:
            dense = self.faiss.search(query_embedding, top_k)
            for doc_id, score in dense:
                scores[doc_id] = scores.get(doc_id, 0.0) + self.alpha * float(score)
        if self.bm25 is not None and query_tokens is not None:
            sparse = self.bm25.search(query_tokens, top_k)
            for doc_idx, score in sparse:
                scores[doc_idx] = scores.get(doc_idx, 0.0) + (1.0 - self.alpha) * float(score)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return ranked
