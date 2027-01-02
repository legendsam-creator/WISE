"""Measure collision and retrieval behavior of WISE binary vector memory.

This benchmark is an engineering characterization, not a semantic-reasoning
benchmark. It compares exact-key lookup with in-memory and SQLite Hamming scans.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

from wise_n.vector_symbolic_memory_v1 import (
    AssociativeMemory, BinaryVector, SQLiteAssociativeMemory, random_vector,
)


def _noisy(vector: BinaryVector, flips: int, rng: random.Random) -> BinaryVector:
    if flips < 0 or flips > vector.dimension:
        raise ValueError("noise flips must be between zero and the vector dimension")
    mask = 0
    for index in rng.sample(range(vector.dimension), flips):
        mask |= 1 << index
    return BinaryVector(vector.dimension, vector.bits ^ mask)


def run_benchmark(
    *, records: int = 2_000, dimension: int = 2_048, queries: int = 50,
    noise_fraction: float = 0.05, collision_samples: int = 5_000,
    batch_size: int = 256, seed: int = 1729,
) -> dict:
    if records < 2 or queries < 1 or collision_samples < 1:
        raise ValueError("records must be >=2; queries and collision_samples must be positive")
    if dimension < 64 or not 0.0 <= noise_fraction <= 1.0:
        raise ValueError("dimension must be >=64 and noise_fraction must be in [0,1]")
    rng = random.Random(seed)
    vectors = [
        random_vector(("wise-vsa-record", index), dimension, seed)
        for index in range(records)
    ]
    keys = [f"record-{index:08d}" for index in range(records)]
    in_memory = AssociativeMemory(dimension)
    start = time.perf_counter()
    for key, vector in zip(keys, vectors):
        in_memory.add(key, vector)
    in_memory_insert_ms = (time.perf_counter() - start) * 1000.0

    with tempfile.TemporaryDirectory(prefix="wise-vsa-benchmark-") as temp_dir:
        database = Path(temp_dir) / "memory.sqlite"
        disk = SQLiteAssociativeMemory(str(database), dimension, batch_size=batch_size)
        start = time.perf_counter()
        disk.add_many(zip(keys, vectors))
        disk_insert_ms = (time.perf_counter() - start) * 1000.0

        query_indices = [rng.randrange(records) for _ in range(queries)]
        exact_correct_memory = exact_correct_disk = 0
        noisy_correct_memory = noisy_correct_disk = 0
        exact_memory_ms = exact_disk_ms = noisy_memory_ms = noisy_disk_ms = 0.0
        noisy_flips = round(dimension * noise_fraction)
        for index in query_indices:
            key, vector = keys[index], vectors[index]

            start = time.perf_counter()
            memory_match = in_memory.query(vector, top_k=1)
            exact_memory_ms += (time.perf_counter() - start) * 1000.0
            exact_correct_memory += bool(memory_match and memory_match[0].key == key)

            start = time.perf_counter()
            disk_match = disk.query(vector, top_k=1)
            exact_disk_ms += (time.perf_counter() - start) * 1000.0
            exact_correct_disk += bool(disk_match and disk_match[0].key == key)

            corrupted = _noisy(vector, noisy_flips, rng)
            start = time.perf_counter()
            noisy_memory_match = in_memory.query(corrupted, top_k=1)
            noisy_memory_ms += (time.perf_counter() - start) * 1000.0
            noisy_correct_memory += bool(
                noisy_memory_match and noisy_memory_match[0].key == key
            )

            start = time.perf_counter()
            noisy_disk_match = disk.query(corrupted, top_k=1)
            noisy_disk_ms += (time.perf_counter() - start) * 1000.0
            noisy_correct_disk += bool(
                noisy_disk_match and noisy_disk_match[0].key == key
            )

        disk.close()
        sqlite_bytes = database.stat().st_size

    collisions = 0
    for _ in range(collision_samples):
        left, right = rng.sample(range(records), 2)
        collisions += vectors[left].bits == vectors[right].bits

    dictionary = {key: index for index, key in enumerate(keys)}
    start = time.perf_counter()
    dictionary_hits = sum(dictionary[keys[index]] == index for index in query_indices)
    dictionary_lookup_ms = (time.perf_counter() - start) * 1000.0

    return {
        "schema": "WISE.VectorSymbolicMemoryBenchmark.v1",
        "seed": seed,
        "records": records,
        "dimension_bits": dimension,
        "packed_vector_bytes": (dimension + 7) // 8,
        "packed_payload_bytes": records * ((dimension + 7) // 8),
        "sqlite_file_bytes": sqlite_bytes,
        "query_count": queries,
        "noise_fraction": noise_fraction,
        "noise_flipped_bits": noisy_flips,
        "collision_pair_samples": collision_samples,
        "exact_collision_count": collisions,
        "sampled_exact_collision_rate": collisions / collision_samples,
        "in_memory_insert_ms": in_memory_insert_ms,
        "sqlite_batched_insert_ms": disk_insert_ms,
        "dictionary_exact_lookup_ms": dictionary_lookup_ms,
        "in_memory_exact_query_ms_total": exact_memory_ms,
        "sqlite_exact_query_ms_total": exact_disk_ms,
        "in_memory_noisy_query_ms_total": noisy_memory_ms,
        "sqlite_noisy_query_ms_total": noisy_disk_ms,
        "in_memory_exact_top1_recall": exact_correct_memory / queries,
        "sqlite_exact_top1_recall": exact_correct_disk / queries,
        "in_memory_noisy_top1_recall": noisy_correct_memory / queries,
        "sqlite_noisy_top1_recall": noisy_correct_disk / queries,
        "dictionary_exact_lookup_recall": dictionary_hits / queries,
        "interpretation": (
            "Associative retrieval characterization only; no semantic "
            "understanding or reasoning capability is inferred."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=2_000)
    parser.add_argument("--dimension", type=int, default=2_048)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--noise-fraction", type=float, default=0.05)
    parser.add_argument("--collision-samples", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(
        records=args.records, dimension=args.dimension, queries=args.queries,
        noise_fraction=args.noise_fraction,
        collision_samples=args.collision_samples,
        batch_size=args.batch_size, seed=args.seed,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
