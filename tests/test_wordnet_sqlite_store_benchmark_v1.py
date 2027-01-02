from benchmarks.evaluate_wordnet_sqlite_store_v1 import run_benchmark


def test_disk_backed_wordnet_benchmark_imports_and_retrieves_records():
    result = run_benchmark(records=100)
    assert result["in_memory_senses"] == 100
    assert result["sqlite_senses"] == 100
    assert result["lookup_result_count"] == 1
    assert result["sqlite_file_bytes"] > 0
    assert result["in_memory_peak_tracemalloc_bytes"] > 0
    assert result["sqlite_import_peak_tracemalloc_bytes"] > 0
