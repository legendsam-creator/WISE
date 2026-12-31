from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path

from wise_n.induction import Literal
from wise_n.induction_data import TargetSpecification
from wise_n.robust_data import make_partial_dataset
from wise_n.robust_induction import NoiseRobustInducer, TernaryDecisionTree, evaluate_predictions


def _mean_metric(rows: list[dict], name: str) -> float:
    return statistics.mean(float(row[name]) for row in rows)


def run_case(seed: int, noise_rate: float) -> dict:
    specification = TargetSpecification(
        root_type="device",
        root_attribute="green",
        required_edges=(
            Literal.outgoing_relation("connected_to", "tree", "red"),
            Literal.outgoing_relation("protected_by", "guardian", "silver"),
        ),
    )
    train = make_partial_dataset(
        specification,
        positives=80,
        negatives_per_literal=20,
        seed=seed * 100 + int(noise_rate * 1000),
        evidence_missing_rate=0.12,
        label_noise_rate=noise_rate,
        label_missing_rate=0.10,
    )
    clean_test = make_partial_dataset(
        specification,
        positives=80,
        negatives_per_literal=20,
        seed=seed * 100_000 + 7001,
        shifted_environment=True,
    )
    partial_test = make_partial_dataset(
        specification,
        positives=80,
        negatives_per_literal=20,
        seed=seed * 100_000 + 8001,
        shifted_environment=True,
        evidence_missing_rate=0.20,
    )

    start = time.perf_counter()
    concept = NoiseRobustInducer().induce("robust_target", train)
    induction_ms = (time.perf_counter() - start) * 1000
    tree = TernaryDecisionTree(max_depth=5, min_samples_leaf=3).fit(train)

    robust_clean = evaluate_predictions(clean_test, concept.predict)
    tree_clean = evaluate_predictions(clean_test, tree.predict)
    robust_partial = evaluate_predictions(partial_test, concept.predict)
    tree_partial = evaluate_predictions(partial_test, tree.predict)
    return {
        "seed": seed,
        "training": {
            "examples": len(train),
            "labeled_examples": sum(item.label is not None for item in train),
            "unlabeled_examples": sum(item.label is None for item in train),
            "label_noise_rate_requested": noise_rate,
            "feature_evidence_missing_rate_per_relation": 0.12,
            "induction_wall_ms": induction_ms,
        },
        "robust_induction": {
            "concept": concept.to_dict(),
            "oracle_rule_recovered": set(concept.literals) == set(specification.as_concept().literals),
            "clean_shifted_test": robust_clean,
            "partially_observed_shifted_test": robust_partial,
        },
        "ternary_decision_tree_baseline": {
            "description": "Greedy Gini tree; true/false/unknown branches; same examples and candidate vocabulary.",
            "clean_shifted_test": tree_clean,
            "partially_observed_shifted_test": tree_partial,
        },
    }


def main() -> None:
    seeds = [17, 37, 73]
    noise_rates = [0.01, 0.05, 0.10]
    cases = [
        run_case(seed, noise_rate)
        for noise_rate in noise_rates
        for seed in seeds
    ]
    aggregate = []
    for rate in noise_rates:
        rows = [case for case in cases if case["training"]["label_noise_rate_requested"] == rate]
        robust_clean = [row["robust_induction"]["clean_shifted_test"] for row in rows]
        tree_clean = [row["ternary_decision_tree_baseline"]["clean_shifted_test"] for row in rows]
        robust_partial = [row["robust_induction"]["partially_observed_shifted_test"] for row in rows]
        tree_partial = [row["ternary_decision_tree_baseline"]["partially_observed_shifted_test"] for row in rows]
        aggregate.append({
            "label_noise_rate": rate,
            "seeds": len(rows),
            "robust_induction_clean_balanced_accuracy": _mean_metric(robust_clean, "balanced_accuracy"),
            "decision_tree_clean_balanced_accuracy": _mean_metric(tree_clean, "balanced_accuracy"),
            "robust_induction_partial_balanced_accuracy": _mean_metric(robust_partial, "balanced_accuracy"),
            "decision_tree_partial_balanced_accuracy": _mean_metric(tree_partial, "balanced_accuracy"),
            "robust_induction_partial_coverage": _mean_metric(robust_partial, "coverage"),
            "decision_tree_partial_coverage": _mean_metric(tree_partial, "coverage"),
            "exact_rule_recovery_seeds": sum(row["robust_induction"]["oracle_rule_recovered"] for row in rows),
        })
    report = {
        "name": "WISE-N v0.5 noise-robust example-driven concept induction",
        "cases": cases,
        "aggregate_by_noise_rate": aggregate,
        "resource": {
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "measurement": "Linux process VM cap and RSS on GitHub-hosted x86-64; not physical Raspberry Pi whole-device memory.",
        },
        "limitations": [
            "Synthetic relational worlds and a fixed primitive ontology.",
            "Missingness is explicit only for outgoing relation observations; node type and root attributes remain fully observed.",
            "The robust learner searches bounded conjunctions with one root type and one root attribute; it does not yet induce disjunction, negation, recursive concepts or unseen primitives.",
            "The decision-tree baseline is a greedy Gini CART-style implementation, not a broad comparison against ILP, Bayesian program learning, neural models or optimized external libraries.",
            "The experiment tests controlled random label corruption and label/evidence omission, not naturally collected human data.",
            "Hosted-runner memory results are not a physical Raspberry Pi 2 GB validation.",
        ],
    }
    output = Path("results/robust_induction_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
