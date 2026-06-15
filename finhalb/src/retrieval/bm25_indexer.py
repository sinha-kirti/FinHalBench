import math
from collections import Counter
from typing import List, Tuple

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


class BM25Indexer:
    def __init__(self, docs_tokens: List[List[str]], ids: List = None):
        self.docs_tokens = docs_tokens
        self.ids = list(ids) if ids is not None else list(range(len(docs_tokens)))
        self.bm25 = BM25Okapi(docs_tokens) if BM25Okapi is not None else None
        self._fallback_idf = None
        self._fallback_avgdl = None
        if self.bm25 is None:
            self._prepare_fallback()

    def _prepare_fallback(self):
        n_docs = len(self.docs_tokens)
        doc_freq = Counter()
        total_len = 0
        for doc in self.docs_tokens:
            total_len += len(doc)
            for token in set(doc):
                doc_freq[token] += 1
        self._fallback_avgdl = total_len / max(n_docs, 1)
        self._fallback_idf = {
            token: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }

    def search(self, query_tokens: List[str], top_k: int = 5) -> List[Tuple[int, float]]:
        if self.bm25 is not None:
            scores = self.bm25.get_scores(query_tokens)
        else:
            scores = []
            k1 = 1.5
            b = 0.75
            for doc in self.docs_tokens:
                tf = Counter(doc)
                score = 0.0
                doc_len = len(doc) or 1
                for token in query_tokens:
                    if token not in self._fallback_idf:
                        continue
                    freq = tf.get(token, 0)
                    denom = freq + k1 * (1 - b + b * doc_len / (self._fallback_avgdl or 1.0))
                    if denom == 0:
                        continue
                    score += self._fallback_idf[token] * (freq * (k1 + 1)) / denom
                scores.append(score)
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.ids[i], float(scores[i])) for i in idxs]
