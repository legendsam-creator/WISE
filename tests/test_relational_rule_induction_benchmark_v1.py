from benchmarks.evaluate_relational_rule_induction_v1 import run_benchmark


def test_relational_rule_benchmark_generalizes_to_heldout_nodes():
    result = run_benchmark(records=100, train_fraction=0.7)
    assert result["rule_status"] == "found"
    assert result["heldout_records"] == 30
    assert result["heldout_accuracy"] == 1.0
    assert result["heldout_precision"] == 1.0
    assert result["heldout_recall"] == 1.0
    assert result["heldout_accuracy"] > result["majority_baseline_accuracy"]
