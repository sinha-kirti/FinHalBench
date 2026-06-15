"""Local benchmark dashboard for FinHalBench.

Run with:
    streamlit run scripts/dashboard_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finhalb.src.benchmark.runner import default_benchmark_dataset, run_benchmark_suite
from finhalb.src.models.adapters import available_families


st.set_page_config(page_title="FinHalBench Dashboard", layout="wide")

API_URL = os.getenv("FINHALB_API_URL", "http://localhost:8000")


def _load_sample_dataset() -> dict:
    sample_path = ROOT / "experiments" / "sample_benchmark.json"
    if sample_path.exists():
        return json.loads(sample_path.read_text(encoding="utf-8"))
    return default_benchmark_dataset()


def _run_and_cache(selected_families, top_k, temperature, output_dir):
    api_payload = {
        "dataset_path": str(ROOT / "experiments" / "sample_benchmark.json"),
        "output_dir": output_dir,
        "top_k": top_k,
        "model_families": selected_families,
        "temperature": temperature,
    }
    try:
        response = requests.post(f"{API_URL}/runs", json=api_payload, timeout=120)
        response.raise_for_status()
        return response.json()["result"]
    except Exception:
        return run_benchmark_suite(
        dataset_path=str(ROOT / "experiments" / "sample_benchmark.json"),
        output_dir=output_dir,
        top_k=top_k,
        model_families=selected_families,
        temperature=temperature,
    )


def _list_runs_from_api():
    try:
        response = requests.get(f"{API_URL}/runs", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


st.title("FinHalBench Local Benchmark Dashboard")
st.caption("Toggle a model family, adjust settings, and compare benchmark outputs locally or through the API.")

sample_dataset = _load_sample_dataset()
families = available_families()

with st.sidebar:
    st.header("Run Controls")
    active_family = st.radio("Active model family", families, horizontal=True, index=0)
    compare_families = st.multiselect("Families to compare", families, default=families)
    top_k = st.slider("top_k", min_value=1, max_value=5, value=3, step=1)
    temperature = st.slider("temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    output_dir = st.text_input("Output directory", value=str(ROOT / "experiments" / "runs" / "dashboard"))
    run_clicked = st.button("Run benchmark suite", type="primary")

if run_clicked:
    if not compare_families:
        st.warning("Select at least one family to compare.")
    else:
        with st.spinner("Running benchmark suite..."):
            st.session_state["benchmark_result"] = _run_and_cache(compare_families, top_k, temperature, output_dir)

if "benchmark_result" not in st.session_state:
    st.session_state["benchmark_result"] = _run_and_cache(compare_families or families, top_k, temperature, output_dir)

result = st.session_state["benchmark_result"]
comparison = pd.DataFrame(result["comparison"])
persisted_runs = _list_runs_from_api()

summary_tabs = st.tabs(["Summary", "Per Question", "Retrieval", "Artifacts"])

with summary_tabs[0]:
    st.subheader("Benchmark comparison")
    if not comparison.empty:
        chart_columns = [
            "model_family",
            "exact_match_rate",
            "average_f1",
            "hallucination_rate",
            "average_recall_at_k",
            "average_precision_at_k",
        ]
        chart_df = comparison[chart_columns].set_index("model_family")
        st.bar_chart(chart_df)
        st.dataframe(chart_df.reset_index(), use_container_width=True)
    else:
        st.info("No benchmark results yet.")

with summary_tabs[1]:
    st.subheader(f"Per-question outputs for {active_family}")
    family_run = next((run for run in result["runs"] if run["summary"]["model_family"] == active_family), None)
    if family_run is not None:
        rows = pd.DataFrame(family_run["predictions"])
        display_cols = [
            "question_id",
            "question",
            "prediction",
            "gold_answer",
            "exact_match",
            "f1",
            "hallucinated",
            "retrieved_contexts",
        ]
        st.dataframe(rows[display_cols], use_container_width=True)
    else:
        st.info("Select a model family to view its predictions.")

with summary_tabs[2]:
    st.subheader("Retrieval metrics")
    if not comparison.empty:
        retrieval_df = comparison[["model_family", "average_recall_at_k", "average_precision_at_k"]].set_index("model_family")
        st.line_chart(retrieval_df)
        st.dataframe(retrieval_df.reset_index(), use_container_width=True)
    else:
        st.info("Retrieval metrics will appear after running the suite.")

with summary_tabs[3]:
    st.subheader("Run artifacts")
    st.write(f"Output directory: {result['output_dir']}")
    st.json({"comparison": result["comparison"]})
    st.write("Sample dataset")
    st.json(sample_dataset)
    if persisted_runs:
        st.write("Stored runs in Postgres-backed API")
        st.dataframe(pd.DataFrame(persisted_runs), use_container_width=True)
