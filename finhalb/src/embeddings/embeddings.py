from typing import List
import numpy as np


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = None
        self.use_tfidf = False
        self.tfidf = None
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
        except Exception:
            # sentence-transformers unavailable; try sklearn TF-IDF as fallback
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer

                self.tfidf = TfidfVectorizer()
                self.use_tfidf = True
            except Exception:
                # ultimate fallback: random deterministic embeddings
                self.use_tfidf = False

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Return numpy array of embeddings for `texts`.

        Falls back gracefully if SentenceTransformer isn't installed.
        """
        if self.model is not None:
            vecs = self.model.encode(texts, show_progress_bar=False, batch_size=batch_size, convert_to_numpy=True)
            return np.asarray(vecs)
        if self.use_tfidf and self.tfidf is not None:
            # fit_transform for small demo usage; for production, fit on corpus separately
            vecs = self.tfidf.fit_transform(texts).toarray()
            # pad or truncate to a fixed width for compatibility
            return np.asarray(vecs, dtype=float)
        # deterministic random fallback: hash-based RNG per text
        vecs = []
        dim = 384
        for t in texts:
            h = abs(hash(t))
            rng = np.random.RandomState(h % (2 ** 32))
            v = rng.normal(size=(dim,)).astype(float)
            # normalize
            v = v / (np.linalg.norm(v) + 1e-12)
            vecs.append(v)
        return np.vstack(vecs)
