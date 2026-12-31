from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def aggregate(directory: Path, expected_shards: int) -> dict:
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("shard_*.json"))
    ]
    by_shard = {item.get("shard"): item for item in reports}
    expected = set(range(expected_shards))
    if set(by_shard) != expected:
        raise ValueError(f"expected shards {sorted(expected)}, received {sorted(by_shard)}")
    if any(item.get("schema") != "WISE.LogicGeneralisationShard.v1" for item in reports):
        raise ValueError("invalid v1.4 benchmark shard schema")
    if any(item.get("version") != "WISE-N-v1.4" for item in reports):
        raise ValueError("benchmark version mismatch")
    if any(item.get("shard_count") != expected_shards for item in reports):
        raise ValueError("shard-count mismatch")
    if any(item.get("held_out_task_count") != 20 for item in reports):
        raise ValueError("each v1.4 shard must contain exactly 20 tasks")

    cases = [case for item in reports for case in item["cases"]]
    total = len(cases)
    if total != expected_shards * 20:
        raise ValueError("held-out task count does not match requested shard total")
    domains = defaultdict(lambda: {"count": 0, "semantic_frame_exact": 0, "verified": 0})
    modes = defaultdict(lambda: {"count": 0, "verified": 0})
    for case in cases:
        domain = domains[case["domain"]]
        domain["count"] += 1
        domain["semantic_frame_exact"] += int(case["semantic_frame_exact"])
        domain["verified"] += int(case["verified"])
        mode = modes[case["mode"]]
        mode["count"] += 1
        mode["verified"] += int(case["verified"])

    metrics = {
        "semantic_frame_exact": sum(c["semantic_frame_exact"] for c in cases) / total,
        "reference_answer_match": sum(c["reference_match"] for c in cases) / total,
        "verified_execution": sum(c["verified"] for c in cases) / total,
        "unknown_concept_abstained_all_shards": all(
            item["metrics"]["unknown_concept_abstained"] for item in reports
        ),
        "memory_serialized_bytes_max": max(
            item["metrics"]["memory_serialized_bytes"] for item in reports
        ),
        "peak_process_rss_mib_max": max(
            item["metrics"]["peak_process_rss_mib"] for item in reports
        ),
        "mean_task_total_ms": sum(case["total_ms"] for case in cases) / total,
        "shard_elapsed_seconds_sum": sum(item["metrics"]["elapsed_seconds"] for item in reports),
        "per_domain": {
            name: {
                "count": values["count"],
                "semantic_frame_exact": values["semantic_frame_exact"] / values["count"],
                "verified_execution": values["verified"] / values["count"],
            }
            for name, values in sorted(domains.items())
        },
        "per_logic_mode": {
            name: {
                "count": values["count"],
                "verified_execution": values["verified"] / values["count"],
            }
            for name, values in sorted(modes.items())
        },
    }
    return {
        "schema": "WISE.LogicGeneralisationBenchmark.v1",
        "version": "WISE-N-v1.4",
        "shard_count": expected_shards,
        "held_out_task_count": total,
        "distinct_task_cases": total,
        "complete_query_training_examples": 0,
        "metrics": metrics,
        "cases": sorted(cases, key=lambda item: item["case"]),
        "scope": (
            "Project-authored held-out instructions with known, separately supervised lexical "
            "associations, testing AND/OR/NOT semantics across two new typed-graph domains. "
            "This is a bounded grammar benchmark, not an independent human study or unrestricted NLU."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = aggregate(args.directory, args.shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"tasks": report["held_out_task_count"], "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
