from pathlib import Path

from finhalb.src.benchmark.runner import run_benchmark, run_benchmark_suite


def test_run_benchmark_creates_outputs(tmp_path: Path):
    output_dir = tmp_path / "benchmark-run"
    result = run_benchmark(output_dir=str(output_dir), top_k=2)

    summary = result["summary"]
    assert summary["num_cases"] > 0
    assert (output_dir / "predictions.jsonl").exists()
    assert (output_dir / "predictions.csv").exists()
    assert (output_dir / "summary.json").exists()
    assert 0.0 <= summary["exact_match_rate"] <= 1.0
    assert 0.0 <= summary["average_f1"] <= 1.0


def test_run_benchmark_suite_compares_families(tmp_path: Path):
    output_dir = tmp_path / "suite-run"
    result = run_benchmark_suite(output_dir=str(output_dir), top_k=2, model_families=["chatgpt", "llama", "claude"], temperature=0.2)

    assert result["families"] == ["chatgpt", "llama", "claude"]
    assert len(result["comparison"]) == 3
    for row in result["comparison"]:
        assert row["model_family"] in result["families"]
        assert 0.0 <= row["average_recall_at_k"] <= 1.0
        assert 0.0 <= row["average_precision_at_k"] <= 1.0
