import numpy as np
try:
    import faiss
except Exception:
    faiss = None


class FaissIndexer:
    def __init__(self, dim: int = None):
        self.dim = dim
        self.index = None
        self.ids = []
        self.vectors = None

    def build(self, vectors: np.ndarray, ids: list):
        if faiss is None:
            # fallback: store vectors for brute-force search
            vecs = np.asarray(vectors).astype("float32")
            if self.dim is None:
                self.dim = vecs.shape[1]
            self.ids = list(ids)
            self.vectors = vecs
            self.index = None
            return
        vecs = np.asarray(vectors).astype("float32")
        if self.dim is None:
            self.dim = vecs.shape[1]
        self.ids = list(ids)
        self.vectors = vecs
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)

    def search(self, query_vec: np.ndarray, top_k: int = 5):
        q = np.asarray(query_vec).astype("float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        # if faiss available and index built, use it
        if self.index is not None and faiss is not None:
            faiss.normalize_L2(q)
            D, I = self.index.search(q, top_k)
            results = []
            for score, idx in zip(D[0], I[0]):
                if idx < 0:
                    continue
                results.append((self.ids[int(idx)], float(score)))
            return results
        # fallback brute-force cosine similarity using stored vectors
        if self.vectors is None:
            return []
        # normalize
        vecs = self.vectors.astype("float32")
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        vn = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        sims = (vn @ qn.T).squeeze()
        idxs = sims.argsort()[::-1][:top_k]
        results = [(self.ids[int(i)], float(sims[int(i)])) for i in idxs]
        return results
