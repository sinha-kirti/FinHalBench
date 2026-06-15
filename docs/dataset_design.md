FinHalBench — Dataset Design

Data sources
- SEC 10-K and 10-Q filings. Each record includes filing_url, company_name, cik, filing_date, form_type, accession_number.

Selection strategy
- Diverse industries; ~40–80 filings to reach ~400 QA pairs.
- Prefer recent filings (last 5 years) with variety.

Question generation guidelines
- Categories:
  - Direct Extraction
  - Numerical Reasoning (define numeric tolerance)
  - Multi-Hop Reasoning
  - Regulatory Definition
- Maintain evidence spans and provenance for every QA.

Annotation workflow
- Stage 1: Author creates QA + canonical answer + evidence span(s).
- Stage 2: Independent verifier checks and marks verified.
- Stage 3: Adjudicator resolves conflicts.

CSV schema (columns)
- question_id, question_text, category, company_name, cik, filing_date, form_type, accession_number, source_section, source_offset_start, source_offset_end, answer_text, answer_type, numeric_tolerance, evidence_text, evidence_proof (JSON), author_id, verifier_id, adjudicator_id, verification_status, hallucination_label, notes

Provenance & storage
- Save raw filings in data/raw/ named {cik}_{accession_number}.html and include manifest with checksum.
