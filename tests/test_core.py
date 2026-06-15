from finhalb.src.data.chunker import chunk_text
from finhalb.src.eval.evaluator import exact_match, f1_score
from finhalb.src.retrieval.bm25_indexer import BM25Indexer
from finhalb.src.retrieval.faiss_indexer import FaissIndexer
from finhalb.src.embeddings.embeddings import Embedder


def test_chunk_text_produces_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_text(text, chunk_size=10, overlap=3)
    assert chunks[0]["text"] == text[:10]
    assert chunks[1]["start"] < chunks[1]["end"]
    assert chunks[1]["start"] < chunks[0]["end"]


def test_exact_match_and_f1():
    assert exact_match("Hello World", "hello world")
    assert f1_score("a b c", "a c") > 0.7


def test_bm25_fallback_search():
    docs = [["acme", "revenue"], ["beta", "costs"]]
    index = BM25Indexer(docs)
    results = index.search(["acme"], top_k=1)
    assert results[0][0] == 0


def test_faiss_fallback_search_and_embedder_shape():
    embedder = Embedder()
    vectors = embedder.embed(["alpha", "beta", "gamma"])
    index = FaissIndexer()
    index.build(vectors, ids=[0, 1, 2])
    result = index.search(vectors[0], top_k=1)
    assert result[0][0] == 0
    assert vectors.shape[0] == 3
