FinHalBench

FinHalBench is a benchmark and scaffold for measuring and predicting LLM hallucination risk in financial question answering.

What is included
- Data ingestion, preprocessing, chunking, embeddings, retrieval, QA, and evaluation modules
- A runnable demo at `scripts/run_demo.py`
- A benchmark runner at `scripts/run_benchmark.py`
- A local dashboard at `scripts/dashboard_app.py`
- A Docker Compose stack with Postgres, API, and frontend services
- Lightweight tests under `tests/`
- Phase 1 design docs under `docs/`

Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
python scripts/run_benchmark.py
pytest
streamlit run scripts/dashboard_app.py
docker compose up --build
```

Benchmark workflow
1. Use the bundled sample dataset at `experiments/sample_benchmark.json` or point the runner at your own JSON file.
2. Run `python scripts/run_benchmark.py --output-dir experiments/runs/my-run`.
3. Inspect `predictions.jsonl`, `predictions.csv`, and `summary.json` in the output directory.

Dashboard workflow
1. Start the app with `streamlit run scripts/dashboard_app.py`.
2. Use the radio control to switch the active family between ChatGPT, Llama, and Claude-style adapters.
3. Use the multiselect to compare one or more families side by side.
4. Adjust `top_k` and `temperature` to see how the benchmark outputs change.
5. Review the charts for benchmark summary, per-question outputs, and retrieval metrics.

Docker workflow
1. Start the full stack with `docker compose up --build`.
2. Open the frontend at `http://localhost:8501`.
3. The API runs at `http://localhost:8000` and stores run history in Postgres.
4. Postgres data is persisted in the named Docker volume `postgres_data`.

Container layout
- `docker/backend.Dockerfile`: FastAPI API container
- `docker/frontend.Dockerfile`: Streamlit frontend container
- `docker-compose.yml`: Postgres, API, and frontend services

Dataset format
Each benchmark JSON file must contain a `documents` array and a `cases` array. Each case needs `question_id`, `question`, `gold_answer`, and `doc_ids`.

Model note
ChatGPT and Claude are supported here as local family-labeled adapters for comparison. If you want real API-backed behavior later, the same adapter layer can be extended without changing the dashboard UI.

Project layout
- `docs/`: architecture, dataset design, methodology, and experiment design
- `finhalb/src/`: implementation modules
- `scripts/`: local entry points and setup helpers
