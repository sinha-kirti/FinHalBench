from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from finhalb.src.embeddings.embeddings import Embedder
from finhalb.src.eval.evaluator import exact_match, f1_score
from finhalb.src.eval.hallucination_detector import is_hallucination
from finhalb.src.models.adapters import BenchmarkModelAdapter, available_families, get_adapter
from finhalb.src.retrieval.bm25_indexer import BM25Indexer
from finhalb.src.retrieval.faiss_indexer import FaissIndexer
from finhalb.src.retrieval.hybrid import HybridRetriever
from finhalb.src.qa.runner import run_qa

from .predictor import BenchmarkPrediction, select_supporting_sentence


@dataclass
class BenchmarkDocument:
    doc_id: str
    text: str


@dataclass
class BenchmarkCase:
    question_id: str
    question: str
    gold_answer: str
    doc_ids: List[str]


def load_benchmark_dataset(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "documents" not in payload or "cases" not in payload:
        raise ValueError("Benchmark dataset must contain 'documents' and 'cases' keys")
    return payload


def default_benchmark_dataset() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "documents": [
            {
                "doc_id": "acme-10k",
                "text": "Acme Corp reported revenue of $1,000,000 for 2024. The company is headquartered in New York. Its operating margin improved by 2 percentage points.",
            },
            {
                "doc_id": "beta-10q",
                "text": "Beta LLC reduced operating expenses by 8% due to automation investments. The filing notes continued supply chain risk in Asia.",
            },
            {
                "doc_id": "gamma-10k",
                "text": "Gamma Inc filed Form 10-K and disclosed market volatility as a primary risk factor. The company maintained strong cash reserves.",
            },
        ],
        "cases": [
            {
                "question_id": "q1",
                "question": "Where is Acme Corp headquartered?",
                "gold_answer": "New York",
                "doc_ids": ["acme-10k"],
            },
            {
                "question_id": "q2",
                "question": "What revenue did Acme Corp report for 2024?",
                "gold_answer": "$1,000,000",
                "doc_ids": ["acme-10k"],
            },
            {
                "question_id": "q3",
                "question": "Why did Beta LLC reduce expenses?",
                "gold_answer": "automation investments",
                "doc_ids": ["beta-10q"],
            },
            {
                "question_id": "q4",
                "question": "What risk did Gamma Inc disclose?",
                "gold_answer": "market volatility",
                "doc_ids": ["gamma-10k"],
            },
        ],
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_retriever(documents: List[BenchmarkDocument], alpha: float = 0.6):
    embedder = Embedder()
    vectors = embedder.embed([doc.text for doc in documents])
    faiss_indexer = FaissIndexer()
    faiss_indexer.build(vectors, ids=[doc.doc_id for doc in documents])
    bm25_indexer = BM25Indexer([doc.text.split() for doc in documents], ids=[doc.doc_id for doc in documents])
    retriever = HybridRetriever(faiss_indexer=faiss_indexer, bm25_indexer=bm25_indexer, alpha=alpha)
    return embedder, retriever


def _compute_retrieval_metrics(retrieved_contexts: List[Dict[str, Any]], relevant_doc_ids: List[str]) -> Dict[str, float]:
    retrieved_ids = [context["id"] for context in retrieved_contexts]
    relevant_set = set(relevant_doc_ids)
    hit_count = sum(1 for doc_id in retrieved_ids if doc_id in relevant_set)
    recall_at_k = hit_count / max(len(relevant_set), 1)
    precision_at_k = hit_count / max(len(retrieved_ids), 1)
    return {"recall_at_k": recall_at_k, "precision_at_k": precision_at_k}


def run_benchmark(
    dataset_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    top_k: int = 3,
    model_family: str = "chatgpt",
    temperature: float = 0.0,
) -> Dict[str, Any]:
    payload = load_benchmark_dataset(Path(dataset_path)) if dataset_path else default_benchmark_dataset()
    documents = [BenchmarkDocument(**item) for item in payload["documents"]]
    cases = [BenchmarkCase(**item) for item in payload["cases"]]
    document_lookup = {document.doc_id: document for document in documents}
    adapter = get_adapter(model_family)

    embedder, retriever = _build_retriever(documents)
    doc_text_map = {document.doc_id: document.text for document in documents}

    output_path = Path(output_dir) if output_dir else Path("experiments") / "runs" / "benchmark"
    output_path.mkdir(parents=True, exist_ok=True)

    predictions: List[BenchmarkPrediction] = []
    rows: List[Dict[str, Any]] = []

    for case in cases:
        allowed_documents = [document_lookup[doc_id] for doc_id in case.doc_ids if doc_id in document_lookup]
        if not allowed_documents:
            allowed_documents = documents
        qa_result = run_qa(case.question, retriever, embedder, doc_text_map, top_k=top_k)
        retrieved_contexts = qa_result["contexts"]
        model_output = adapter.generate(case.question, retrieved_contexts, temperature=temperature)
        prediction = model_output.answer or select_supporting_sentence(case.question, retrieved_contexts)
        score_exact = exact_match(prediction, case.gold_answer)
        score_f1 = f1_score(prediction, case.gold_answer)
        hallucinated = is_hallucination(prediction, [ctx["text"] for ctx in retrieved_contexts])
        retrieval_metrics = _compute_retrieval_metrics(retrieved_contexts, case.doc_ids)

        prediction_row = BenchmarkPrediction(
            question_id=case.question_id,
            question=case.question,
            prediction=prediction,
            gold_answer=case.gold_answer,
            retrieved_contexts=retrieved_contexts,
            exact_match=score_exact,
            f1=score_f1,
            hallucinated=hallucinated,
        )
        predictions.append(prediction_row)
        rows.append({
            "question_id": case.question_id,
            "question": case.question,
            "model_family": adapter.family,
            "prediction": prediction,
            "gold_answer": case.gold_answer,
            "exact_match": score_exact,
            "f1": score_f1,
            "hallucinated": hallucinated,
            "recall_at_k": retrieval_metrics["recall_at_k"],
            "precision_at_k": retrieval_metrics["precision_at_k"],
            "retrieved_doc_ids": [context["id"] for context in retrieved_contexts],
            "retrieved_scores": [context["score"] for context in retrieved_contexts],
            "adapter_rationale": model_output.rationale,
        })

    average_f1 = sum(row["f1"] for row in rows) / max(len(rows), 1)
    exact_match_rate = sum(1 for row in rows if row["exact_match"]) / max(len(rows), 1)
    hallucination_rate = sum(1 for row in rows if row["hallucinated"]) / max(len(rows), 1)
    average_recall_at_k = sum(row["recall_at_k"] for row in rows) / max(len(rows), 1)
    average_precision_at_k = sum(row["precision_at_k"] for row in rows) / max(len(rows), 1)

    summary = {
        "num_cases": len(rows),
        "exact_match_rate": exact_match_rate,
        "average_f1": average_f1,
        "hallucination_rate": hallucination_rate,
        "average_recall_at_k": average_recall_at_k,
        "average_precision_at_k": average_precision_at_k,
        "top_k": top_k,
        "model_family": adapter.family,
        "available_families": available_families(),
        "temperature": temperature,
    }

    _write_jsonl(output_path / "predictions.jsonl", rows)
    _write_csv(output_path / "predictions.csv", rows)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "summary": summary,
        "predictions": [asdict(prediction) for prediction in predictions],
        "output_dir": str(output_path),
        "dataset_path": dataset_path,
    }


def run_benchmark_suite(
    dataset_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    top_k: int = 3,
    model_families: Optional[List[str]] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    families = model_families or available_families()
    suite_output = Path(output_dir) if output_dir else Path("experiments") / "runs" / "suite"
    suite_output.mkdir(parents=True, exist_ok=True)

    family_runs = []
    for family in families:
        family_output = suite_output / family
        result = run_benchmark(
            dataset_path=dataset_path,
            output_dir=str(family_output),
            top_k=top_k,
            model_family=family,
            temperature=temperature,
        )
        family_runs.append(result)

    comparison_rows = [run["summary"] for run in family_runs]
    (suite_output / "comparison.json").write_text(json.dumps(comparison_rows, indent=2), encoding="utf-8")
    return {"output_dir": str(suite_output), "families": families, "runs": family_runs, "comparison": comparison_rows}
