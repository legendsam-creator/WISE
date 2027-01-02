from benchmarks.evaluate_vector_symbolic_memory_v1 import run_benchmark


def test_small_vector_symbolic_benchmark_is_reproducible_and_reports_limits():
    first = run_benchmark(
        records=100, dimension=256, queries=10, noise_fraction=0.05,
        collision_samples=200, batch_size=7, seed=91,
    )
    second = run_benchmark(
        records=100, dimension=256, queries=10, noise_fraction=0.05,
        collision_samples=200, batch_size=7, seed=91,
    )
    for key in (
        "exact_collision_count", "sampled_exact_collision_rate",
        "in_memory_exact_top1_recall", "sqlite_exact_top1_recall",
        "in_memory_noisy_top1_recall", "sqlite_noisy_top1_recall",
    ):
        assert first[key] == second[key]
    assert first["in_memory_exact_top1_recall"] == 1.0
    assert first["sqlite_exact_top1_recall"] == 1.0
    assert first["dictionary_exact_lookup_recall"] == 1.0
    assert first["packed_payload_bytes"] == 100 * 32
    assert "no semantic" in first["interpretation"]
