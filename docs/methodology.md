FinHalBench — Research Methodology

Research objective
- Measure hallucination risk across question types and retrieval strategies; evaluate ability to predict hallucination with ConfScore-Fin.

Dataset scope
- Sources: SEC 10-K and 10-Q filings (EDGAR).
- Target dataset size: 400 QA pairs (range 350–450).
- Question categories:
  - Direct Extraction (~30%)
  - Numerical Reasoning (~25%)
  - Multi-Hop Reasoning (~25%)
  - Regulatory Definition (~20%)

Hypotheses
- H1: Dense retrieval provides higher retrieval recall for numerical reasoning passages than BM25.
- H2: Hybrid retrieval reduces hallucination rate vs sparse-only retrieval.
- H3: ConfScore-Fin predicts hallucination occurrences with AUROC > 0.75.

Ground truth & annotation
- Each QA: question_id, source_filing(s), canonical answer text, answer span(s), numeric tolerance, rationale, annotator id, verification status.
- Verification: double annotation + adjudication.

ConfScore-Fin (overview)
- Supervised classifier predicting hallucination probability using retrieval, overlap, and model-derived features.

Reproducibility & Ethics
- No fabricated results. All labels, logs, and code archived.
