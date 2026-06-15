FinHalBench — System Architecture

Overview
- Title: FinHalBench: A Benchmark for Measuring and Predicting LLM Hallucination Risk in Financial Question Answering
- Purpose: Reproducible RAG-based pipeline to measure hallucination risk on SEC 10-K and 10-Q derived QA pairs.

Components
- Data Ingestion: SEC Downloader (EDGAR), provenance logging, raw storage under data/raw/.
- Preprocessing: HTML/PDF → text extraction, section identification, boilerplate removal.
- Chunking: Overlap-aware paragraph/sentence chunking with metadata (doc_id, section, char offsets).
- Embeddings: Open-source sentence/document encoder, versioned vectors.
- Retrieval:
  - Dense: FAISS index of embeddings.
  - Sparse: BM25 (rank_bm25).
  - Hybrid: Weighted fusion of dense + sparse scores.
- RAG QA Runner:
  - Retriever selects top-k chunks
  - Prompt template + model interface (Layer A local models)
  - Produce answer, model log, token-level confidence when available
- Evaluation:
  - Exact Match, F1, Hallucination Rate, Retrieval Recall@k, Precision@k, AUROC for ConfScore-Fin
- Hallucination Detection:
  - Rule-based checks and ConfScore-Fin supervised model.
- Storage & Provenance:
  - Per-experiment logs (JSONL), CSV summaries, index snapshots.
- Reproducibility:
  - requirements.txt, scripts/setup_local.sh, dataset manifest with checksums, experiment config YAML.

Dataflow
1. Download → 2. Preprocess → 3. Chunk → 4. Embed → 5. Index → 6. Run QA → 7. Evaluate → 8. Store logs/results

Extension points
- Model adapter to plug Layer B APIs later without changing retrieval.
