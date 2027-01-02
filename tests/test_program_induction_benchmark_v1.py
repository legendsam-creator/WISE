from benchmarks.evaluate_program_induction_v1 import run_benchmark


def test_program_induction_benchmark_uses_counterexamples_and_heldout_cases():
    result = run_benchmark(max_candidates=20_000, max_rounds=5)
    assert result["schema"] == "WISE.ProgramInductionBenchmark.v1"
    assert result["tasks"] == 12
    assert result["heldout_cases"] == 24
    assert result["heldout_correct"] >= 18
    assert result["verified_tasks"] >= 8
    assert result["total_candidates"] > 0
