"""Synthetic held-out benchmark for WISE relational rule induction.

This measures a narrow graph-rule learner under a controlled split. It is not
a natural-language, causal-reasoning or general-intelligence benchmark.
"""
from __future__ import annotations

import argparse
import json
import time

from wise_n.relational_rule_induction_v1 import learn_conjunction
from wise_n.world import Edge, Node, World


def build_world(records: int, start: int, stop: int) -> tuple[World, dict[str, bool]]:
    nodes = []
    edges = []
    labels = {}
    for index in range(start, stop):
        root_id = f"entity-{index:06d}"
        target_id = f"sensor-{index:06d}"
        positive = index % 2 == 0
        nodes.append(Node(root_id, "entity", frozenset({"candidate"})))
        nodes.append(Node(
            target_id, "sensor",
            frozenset({"active"} if positive else {"offline"}),
        ))
        edges.append(Edge(root_id, "connected_to", target_id))
        labels[root_id] = positive
    return World(tuple(nodes), tuple(edges)), labels


def run_benchmark(records: int = 1_000, train_fraction: float = 0.7) -> dict:
    if records < 20 or not 0.1 <= train_fraction <= 0.9:
        raise ValueError("records must be >=20 and train_fraction must be in [0.1, 0.9]")
    split = int(records * train_fraction)
    train_world, train_labels = build_world(records, 0, split)
    test_world, test_labels = build_world(records, split, records)

    started = time.perf_counter()
    learned = learn_conjunction(
        train_world, train_labels, max_path_depth=1,
        max_features=10_000, max_candidates=100_000,
    )
    train_ms = (time.perf_counter() - started) * 1000.0
    if learned.status != "found" or learned.rule is None:
        raise RuntimeError(f"rule induction did not find a rule: {learned.reason}")

    started = time.perf_counter()
    predictions = {
        node_id: learned.rule.matches(test_world, node_id)
        for node_id in test_labels
    }
    inference_ms = (time.perf_counter() - started) * 1000.0
    tp = sum(predictions[key] and label for key, label in test_labels.items())
    tn = sum(not predictions[key] and not label for key, label in test_labels.items())
    fp = sum(predictions[key] and not label for key, label in test_labels.items())
    fn = sum(not predictions[key] and label for key, label in test_labels.items())
    total = len(test_labels)
    majority_accuracy = max(sum(train_labels.values()), len(train_labels) - sum(train_labels.values())) / len(train_labels)
    return {
        "schema": "WISE.RelationalRuleInductionBenchmark.v1",
        "records": records,
        "train_records": len(train_labels),
        "heldout_records": total,
        "train_fraction": train_fraction,
        "rule_status": learned.status,
        "rule_length": len(learned.rule.features),
        "rule": [
            {
                "path": [
                    {
                        "relation": relation,
                        "target_type": target_type,
                        "target_attribute": target_attribute,
                    }
                    for relation, target_type, target_attribute in feature.path
                ],
                "root_type": feature.target_type or None,
                "root_attribute": feature.target_attribute or None,
            }
            for feature in learned.rule.features
        ],
        "explored_candidates": learned.explored_candidates,
        "eligible_features": learned.eligible_features,
        "train_time_ms": train_ms,
        "heldout_inference_time_ms": inference_ms,
        "heldout_accuracy": (tp + tn) / total,
        "heldout_precision": tp / (tp + fp) if tp + fp else 0.0,
        "heldout_recall": tp / (tp + fn) if tp + fn else 0.0,
        "majority_baseline_accuracy": majority_accuracy,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "interpretation": (
            "Synthetic graph-rule generalization only; no natural-language or "
            "general-intelligence claim is supported."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1_000)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run_benchmark(args.records, args.train_fraction)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(rendered + "\\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
