from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from finhalb.src.storage.db import Base


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_family: Mapped[str] = mapped_column(String(64), index=True)
    dataset_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    output_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    top_k: Mapped[int] = mapped_column(Integer, default=3)
    temperature: Mapped[float] = mapped_column(Float, default=0.0)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    comparison: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    cases: Mapped[list["BenchmarkCaseResult"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class BenchmarkCaseResult(Base):
    __tablename__ = "benchmark_case_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("benchmark_runs.id", ondelete="CASCADE"))
    question_id: Mapped[str] = mapped_column(String(64), index=True)
    question: Mapped[str] = mapped_column(Text)
    prediction: Mapped[str] = mapped_column(Text)
    gold_answer: Mapped[str] = mapped_column(Text)
    exact_match: Mapped[bool] = mapped_column(Boolean, default=False)
    f1: Mapped[float] = mapped_column(Float, default=0.0)
    hallucinated: Mapped[bool] = mapped_column(Boolean, default=False)
    recall_at_k: Mapped[float] = mapped_column(Float, default=0.0)
    precision_at_k: Mapped[float] = mapped_column(Float, default=0.0)
    retrieved_contexts: Mapped[list] = mapped_column(JSON, default=list)
    adapter_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    run: Mapped[BenchmarkRun] = relationship(back_populates="cases")
