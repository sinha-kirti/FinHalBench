from typing import Dict, List, Mapping, Sequence


class DummyModel:
    """A placeholder model that returns concatenated context as answer."""

    def answer(self, question: str, contexts: List[Dict]) -> str:
        joined = "\n\n".join([c.get("text", "") for c in contexts])
        return (question + "\n\n" + joined)[:2000]


def _resolve_doc_text(doc_id, docs):
    if isinstance(docs, Mapping):
        return docs.get(doc_id, "")
    if isinstance(doc_id, int) and 0 <= doc_id < len(docs):
        return docs[doc_id]
    try:
        index = int(doc_id)
    except Exception:
        return ""
    if 0 <= index < len(docs):
        return docs[index]
    return ""


def run_qa(question: str, retriever, embedder, docs: Sequence[str] | Mapping, top_k: int = 3):
    q_emb = None
    try:
        q_emb = embedder.embed([question])[0]
    except Exception:
        q_emb = None
    query_tokens = question.split()
    retrieved = retriever.retrieve(question, q_emb, query_tokens, top_k)
    contexts = []
    for doc_id, score in retrieved:
        text = _resolve_doc_text(doc_id, docs)
        contexts.append({"id": doc_id, "score": float(score), "text": text})
    model = DummyModel()
    answer = model.answer(question, contexts)
    return {"question": question, "answer": answer, "contexts": contexts}
