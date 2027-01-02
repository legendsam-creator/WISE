"""Compare in-memory versus disk-backed WordNet import working sets."""
from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

from wise_n.wordnet_semantics_v15 import WORDNET_LICENSE, WORDNET_RELEASE, WordNetLexicalGraph
from wise_n.wordnet_sqlite_store_v1 import SQLiteWordNetLexicalStore


def _write_synthetic_gwn_lmf(path: Path, records: int) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            f'<Lexicon id="synthetic" version="{WORDNET_RELEASE}" '
            f'license="{WORDNET_LICENSE}">\n'
        )
        for index in range(records):
            handle.write(
                f'<LexicalEntry id="entry-{index}"><Lemma writtenForm="concept{index}" '
                f'partOfSpeech="n"/><Sense id="sense-{index}" synset="synset-{index}"/>'
                f'</LexicalEntry>\n'
            )
            handle.write(
                f'<Synset id="synset-{index}" partOfSpeech="n" members="entry-{index}">'
                f'<Definition>synthetic definition {index}</Definition></Synset>\n'
            )
        handle.write("</Lexicon>\n")


def _peak_bytes(callable_):
    tracemalloc.start()
    try:
        result = callable_()
        _, peak = tracemalloc.get_traced_memory()
        return result, peak
    finally:
        tracemalloc.stop()


def run_benchmark(records: int = 5_000) -> dict:
    if isinstance(records, bool) or not isinstance(records, int) or records < 10:
        raise ValueError("records must be an integer >= 10")
    with tempfile.TemporaryDirectory(prefix="wise-wordnet-bench-") as temp:
        root = Path(temp)
        source = root / "synthetic-wordnet.xml"
        database = root / "synthetic-wordnet.sqlite"
        _write_synthetic_gwn_lmf(source, records)

        started = time.perf_counter()
        graph, in_memory_peak = _peak_bytes(
            lambda: WordNetLexicalGraph.from_gwn_lmf(source)
        )
        in_memory_ms = (time.perf_counter() - started) * 1000.0
        graph_senses = len(graph.senses)
        del graph
        gc.collect()

        started = time.perf_counter()
        store, sqlite_peak = _peak_bytes(
            lambda: SQLiteWordNetLexicalStore.import_gwn_lmf(source, str(database))
        )
        sqlite_ms = (time.perf_counter() - started) * 1000.0
        try:
            query_started = time.perf_counter()
            found = store.senses_for(f"concept{records // 2}", "n")
            lookup_ms = (time.perf_counter() - query_started) * 1000.0
            counts = store.counts()
        finally:
            store.close()

        return {
            "schema": "WISE.WordNetSQLiteMemoryBenchmark.v1",
            "records": records,
            "in_memory_senses": graph_senses,
            "sqlite_senses": counts["lexical_senses"],
            "in_memory_import_ms": in_memory_ms,
            "sqlite_import_ms": sqlite_ms,
            "in_memory_peak_tracemalloc_bytes": in_memory_peak,
            "sqlite_import_peak_tracemalloc_bytes": sqlite_peak,
            "peak_python_allocation_ratio": (
                in_memory_peak / sqlite_peak if sqlite_peak else None
            ),
            "sqlite_file_bytes": database.stat().st_size,
            "indexed_lookup_ms": lookup_ms,
            "lookup_result_count": len(found),
            "interpretation": (
                "Synthetic import-memory comparison only. tracemalloc excludes "
                "SQLite page cache, OS cache, native allocations and total process RSS."
            ),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=5_000)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_benchmark(args.records)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
