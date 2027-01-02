# WISE WordNet SQLite memory benchmark

Run:

```bash
python -m benchmarks.evaluate_wordnet_sqlite_store_v1 --records 5000
```

The benchmark generates a deterministic GWN-LMF-like lexical graph and
compares the existing in-memory importer with the streaming SQLite importer.
It reports import time, Python allocation peak measured by tracemalloc, SQLite
file size and one indexed lookup.

The measurement excludes SQLite native allocations, page cache, OS file cache
and total process RSS. It is an engineering comparison, not a target-device
memory certification. Production evaluation must use the full OEWN release
and process-level RSS/PSS on ARM64.
