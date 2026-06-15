FinHalBench — Experiment Design

Experiment goals
- Reproducible comparisons of retrieval methods and local LLMs for hallucination risk.
- Validate ConfScore-Fin as a predictor of hallucination.

Baseline experiment (dry run)
- Dataset: 50 QA pairs balanced across categories
- Model: one local small LLM (quantized)
- Retrievals: FAISS, BM25, Hybrid
- Metrics: Exact Match, F1, Hallucination Rate, Retrieval Recall@5, Precision@5
- Output: JSONL logs, CSV summary

Full experiment
- Dataset: 400 QA pairs
- Models: 2–3 Layer A local models
- Retrievals: FAISS, BM25, Hybrid
- Hyperparameters: top_k ∈ {1,3,5,10}; chunk_size ∈ {500,1000} chars
- Repeats: 3 seeds where non-deterministic
- Outputs: per-run JSONL, aggregated CSV, visualizations

Evaluation protocol
- For each QA: retrieve top_k, run model, save prompt+chunks+answer, compute metrics, flag hallucination (human verification required for final labeling).
- ConfScore-Fin: train on 80% labeled set, test on 20% held-out; report AUROC.
