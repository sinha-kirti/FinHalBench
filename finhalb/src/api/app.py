from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from finhalb.src.benchmark.runner import run_benchmark_suite
from finhalb.src.storage.db import SessionLocal, init_db
from finhalb.src.storage.repository import create_run, get_run, list_runs


class BenchmarkRunRequest(BaseModel):
    dataset_path: str | None = None
    output_dir: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    model_families: list[str] | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)


def get_db():
    init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="FinHalBench API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/runs")
def get_runs(db: Session = Depends(get_db)):
    runs = list_runs(db)
    return [
        {
            "id": run.id,
            "model_family": run.model_family,
            "summary": run.summary,
            "comparison": run.comparison,
            "output_dir": run.output_dir,
            "created_at": run.created_at,
        }
        for run in runs
    ]


@app.get("/runs/{run_id}")
def get_run_detail(run_id: int, db: Session = Depends(get_db)):
    run = get_run(db, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "id": run.id,
        "model_family": run.model_family,
        "summary": run.summary,
        "comparison": run.comparison,
        "output_dir": run.output_dir,
        "created_at": run.created_at,
        "cases": [
            {
                "question_id": case.question_id,
                "question": case.question,
                "prediction": case.prediction,
                "gold_answer": case.gold_answer,
                "exact_match": case.exact_match,
                "f1": case.f1,
                "hallucinated": case.hallucinated,
                "recall_at_k": case.recall_at_k,
                "precision_at_k": case.precision_at_k,
                "retrieved_contexts": case.retrieved_contexts,
                "adapter_rationale": case.adapter_rationale,
            }
            for case in run.cases
        ],
    }


@app.post("/runs")
def create_benchmark_run(request: BenchmarkRunRequest, db: Session = Depends(get_db)):
    result = run_benchmark_suite(
        dataset_path=request.dataset_path,
        output_dir=request.output_dir,
        top_k=request.top_k,
        model_families=request.model_families,
        temperature=request.temperature,
    )
    run_ids = []
    for family_result in result["runs"]:
        run = create_run(
            db,
            payload={
                "summary": family_result["summary"],
                "comparison": result["comparison"],
                "predictions": family_result["predictions"],
                "dataset_path": request.dataset_path,
                "output_dir": family_result["output_dir"],
            },
            output_dir=family_result["output_dir"],
        )
        run_ids.append(run.id)
    return {
        "run_ids": run_ids,
        "result": result,
    }
