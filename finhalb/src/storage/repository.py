from __future__ import annotations

from typing import Any, Iterable

from sqlalchemy.orm import Session

from finhalb.src.storage.models import BenchmarkCaseResult, BenchmarkRun


def create_run(db: Session, *, payload: dict, output_dir: str | None = None) -> BenchmarkRun:
    run = BenchmarkRun(
        model_family=payload["summary"]["model_family"],
        dataset_path=payload.get("dataset_path"),
        output_dir=output_dir or payload.get("output_dir"),
        top_k=payload["summary"].get("top_k", 3),
        temperature=payload["summary"].get("temperature", 0.0),
        summary=payload["summary"],
        comparison=payload.get("comparison", []),
    )
    db.add(run)
    db.flush()

    for case in payload.get("predictions", []):
        result = BenchmarkCaseResult(
            run_id=run.id,
            question_id=case["question_id"],
            question=case["question"],
            prediction=case["prediction"],
            gold_answer=case["gold_answer"],
            exact_match=bool(case["exact_match"]),
            f1=float(case["f1"]),
            hallucinated=bool(case["hallucinated"]),
            recall_at_k=float(case.get("recall_at_k", 0.0)),
            precision_at_k=float(case.get("precision_at_k", 0.0)),
            retrieved_contexts=case.get("retrieved_contexts", []),
            adapter_rationale=case.get("adapter_rationale"),
        )
        db.add(result)

    db.commit()
    db.refresh(run)
    return run


def list_runs(db: Session) -> list[BenchmarkRun]:
    return db.query(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).all()


def get_run(db: Session, run_id: int) -> BenchmarkRun | None:
    return db.get(BenchmarkRun, run_id)
