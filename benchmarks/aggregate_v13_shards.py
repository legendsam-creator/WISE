from __future__ import annotations

import argparse
import json
from pathlib import Path


def aggregate(directory: Path, expected_shards: int) -> dict:
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("shard_*.json"))
    ]
    by_shard = {item.get("shard"): item for item in reports}
    required = set(range(expected_shards))
    if set(by_shard) != required:
        raise ValueError(f"expected shards {sorted(required)}, received {sorted(by_shard)}")
    if any(item.get("schema") != "WISE.EndToEndBenchmarkShard.v1" for item in reports):
        raise ValueError("an artifact is not a WISE v1.3 benchmark shard")
    if any(item.get("version") != "WISE-N-v1.3" for item in reports):
        raise ValueError("benchmark shard version mismatch")
    if any(item.get("shard_count") != expected_shards for item in reports):
        raise ValueError("benchmark shard-count metadata mismatch")

    total = sum(item["held_out_task_count"] for item in reports)
    if total != expected_shards * 20 or any(
        item["held_out_task_count"] != 20 for item in reports
    ):
        raise ValueError("each shard must contain exactly 20 tasks")
    cases = [case for item in reports for case in item["cases"]]
    signatures = {sig for item in reports for sig in item["task_signatures"]}

    def weighted(metric: str) -> float:
        return sum(
            item["metrics"][metric] * item["held_out_task_count"]
            for item in reports
        ) / total

    metrics = {
        "semantic_frame_exact": weighted("semantic_frame_exact"),
        "answer_match_independent_reference": weighted("answer_match_independent_reference"),
        "verified_execution": weighted("verified_execution"),
        "memory_cache_replay_verified_all_shards": all(
            item["metrics"]["memory_cache_replay_verified"] for item in reports
        ),
        "unknown_content_abstained_all_shards": all(
            item["metrics"]["unknown_content_abstained"] for item in reports
        ),
        "memory_serialized_bytes_max": max(
            item["metrics"]["memory_serialized_bytes"] for item in reports
        ),
        "peak_process_rss_mib_max": max(
            item["metrics"]["peak_process_rss_mib"] for item in reports
        ),
        "mean_task_total_ms": sum(case["total_ms"] for case in cases) / total,
        "shard_elapsed_seconds_sum": sum(item["metrics"]["elapsed_seconds"] for item in reports),
    }
    return {
        "schema": "WISE.EndToEndBenchmark.v1",
        "version": "WISE-N-v1.3",
        "shard_count": expected_shards,
        "held_out_task_count": total,
        "unique_semantic_task_compositions": len(signatures),
        "complete_query_training_examples": 0,
        "task_scope": (
            "Previously unseen combinations of learned words and relations over new randomized "
            "relational Worlds. This is bounded compositional transfer, not open-domain language "
            "understanding or arbitrary task discovery."
        ),
        "metrics": metrics,
        "cases": sorted(cases, key=lambda item: item["case"]),
        "shards": [
            {"shard": item["shard"], "metrics": item["metrics"]}
            for item in sorted(reports, key=lambda value: value["shard"])
        ],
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
