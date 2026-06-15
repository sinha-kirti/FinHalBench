"""A small demo to exercise the minimal pipeline implementation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finhalb.src.embeddings.embeddings import Embedder
from finhalb.src.retrieval.faiss_indexer import FaissIndexer
from finhalb.src.retrieval.bm25_indexer import BM25Indexer
from finhalb.src.retrieval.hybrid import HybridRetriever
from finhalb.src.qa.runner import run_qa


def demo():
    docs = [
        "Acme Corp reported revenue of $1,000,000 for 2024. The company is headquartered in New York.",
        "Beta LLC saw a decrease in operating expenses year-over-year due to automation investments.",
        "Gamma Inc filed Form 10-K with detailed risk disclosures about market volatility.",
    ]
    # build embeddings
    embedder = Embedder()
    vectors = embedder.embed(docs)
    # FAISS
    indexer = FaissIndexer()
    indexer.build(vectors, ids=list(range(len(docs))))
    # BM25
    tokenized = [d.split() for d in docs]
    bm25 = BM25Indexer(tokenized)
    # hybrid
    retriever = HybridRetriever(faiss_indexer=indexer, bm25_indexer=bm25, alpha=0.6)

    question = "Where is Acme Corp headquartered?"
    result = run_qa(question, retriever, embedder, docs, top_k=3)
    print("Question:", result["question"])
    print("Answer:\n", result["answer"])
    print("Contexts:")
    for c in result["contexts"]:
        print(f" - id={c['id']} score={c['score']:.4f} text={c['text'][:80]}...")


if __name__ == "__main__":
    demo()
