from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path

from wise_n.induction import ConceptInducer, ConceptLibrary, Literal
from wise_n.induction_data import (
    TargetSpecification,
    make_induction_dataset,
    make_shifted_concept_composition_dataset,
)


def reference_matches(concept, world, node_id):
    """Independent implementation used to verify held-out predictions."""
    by_id = {node.node_id: node for node in world.nodes}
    root = by_id[node_id]
    for item in concept.literals:
        if item.kind == "node_type":
            if root.kind != item.value:
                return False
        elif item.kind == "node_attribute":
            if item.value not in root.attributes:
                return False
        elif item.kind == "outgoing_relation":
            satisfied = False
            for edge in world.edges:
                if edge.source != node_id or edge.relation != item.value:
                    continue
                target = by_id.get(edge.target)
                if target and target.kind == item.target_type and item.target_attribute in target.attributes:
                    satisfied = True
                    break
            if not satisfied:
                return False
    return True


def evaluate(concept, examples):
    tp = tn = fp = fn = 0
    timings = []
    for example in examples:
        start = time.perf_counter()
        pred = concept.matches(example.world, example.node_id)
        timings.append((time.perf_counter() - start) * 1000)
        ref = reference_matches(concept, example.world, example.node_id)
        if pred != ref:
            raise AssertionError("induced concept disagrees with independent reference")
        if pred and example.positive:
            tp += 1
        elif not pred and not example.positive:
            tn += 1
        elif pred and not example.positive:
            fp += 1
        else:
            fn += 1
    total = len(examples)
    return {
        "examples": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / total if total else 0,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "specificity": tn / (tn + fp) if tn + fp else 0,
        "balanced_accuracy": 0.5 * ((tp / (tp + fn) if tp + fn else 0) + (tn / (tn + fp) if tn + fp else 0)),
        "mean_inference_ms": statistics.mean(timings) if timings else 0,
    }


def run_seed(seed: int) -> dict:
    first_spec = TargetSpecification(
        "device", "green",
        (Literal.outgoing_relation("connected_to", "tree", "red"),),
    )
    second_spec = TargetSpecification(
        "device", "green",
        (Literal.outgoing_relation("protected_by", "guardian", "silver"),),
    )
    inducer = ConceptInducer()
    library = ConceptLibrary()

    first_train = make_induction_dataset(first_spec, positives=48, negatives_per_literal=24, seed=seed * 10 + 1)
    second_train = make_induction_dataset(second_spec, positives=48, negatives_per_literal=24, seed=seed * 10 + 2)
    t0 = time.perf_counter()
    first = inducer.induce("alpha", first_train)
    second = inducer.induce("beta", second_train)
    induction_ms = (time.perf_counter() - t0) * 1000
    library.add(first)
    library.add(second)
    composed = library.compose("gamma", "alpha", "beta")

    combined_spec = TargetSpecification(
        "device", "green",
        (
            Literal.outgoing_relation("connected_to", "tree", "red"),
            Literal.outgoing_relation("protected_by", "guardian", "silver"),
        ),
    )
    shifted_test = make_shifted_concept_composition_dataset(
        combined_spec, positives=60, negatives_per_literal=35, seed=seed * 100_000 + 888,
    )
    metrics = evaluate(composed, shifted_test)
    identity_memorizer_balanced_accuracy = 0.5  # unseen IDs are never in its training cache
    return {
        "seed": seed,
        "first_concept": first.to_dict(),
        "second_concept": second.to_dict(),
        "composed_concept": composed.to_dict(),
        "training": {
            "first_examples": len(first_train),
            "second_examples": len(second_train),
            "combined_concept_training_examples": 0,
            "total_labeled_examples": len(first_train) + len(second_train),
            "induction_wall_ms": induction_ms,
        },
        "shifted_environment_test": metrics,
        "baselines": {
            "unseen_entity_id_memorizer_balanced_accuracy": identity_memorizer_balanced_accuracy,
            "note": "Identity memorization is a deliberately weak reference baseline, not a competitive learning algorithm.",
        },
        "exact_oracle_rule_recovered": set(composed.literals) == set(combined_spec.as_concept().literals),
    }


def main() -> None:
    seeds = [41, 73, 2026]
    results = [run_seed(seed) for seed in seeds]
    aggregate_examples = sum(x["shifted_environment_test"]["examples"] for x in results)
    aggregate_correct = sum(
        x["shifted_environment_test"]["true_positive"] + x["shifted_environment_test"]["true_negative"]
        for x in results
    )
    aggregate_positive = sum(x["shifted_environment_test"]["true_positive"] + x["shifted_environment_test"]["false_negative"] for x in results)
    aggregate_negative = sum(x["shifted_environment_test"]["true_negative"] + x["shifted_environment_test"]["false_positive"] for x in results)
    report = {
        "name": "WISE-N v0.4 example-driven concept induction and compositional transfer",
        "seeds": results,
        "aggregate": {
            "independent_seeds": len(seeds),
            "held_out_examples": aggregate_examples,
            "accuracy": aggregate_correct / aggregate_examples if aggregate_examples else 0,
            "positive_examples": aggregate_positive,
            "negative_examples": aggregate_negative,
            "balanced_accuracy": statistics.mean(x["shifted_environment_test"]["balanced_accuracy"] for x in results),
            "exact_oracle_rule_recovery_all_seeds": all(x["exact_oracle_rule_recovered"] for x in results),
        },
        "resource": {
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "measurement": "Linux process virtual-address-space limit and process RSS on GitHub-hosted x86-64; not Raspberry Pi physical RAM.",
        },
        "limitations": [
            "This is exact conjunctive symbolic program induction over a fixed ontology, not an unconstrained neural learner.",
            "The synthetic data generator knows the oracle rule; WISE sees only labeled graph examples, not the oracle definition.",
            "Current concept rules use node type, node attribute and one-hop relational predicates; disjunction, negation, noisy labels and deeper recursive induction remain unsupported.",
            "Environment transfer changes identifiers, distractor counts and graph density but preserves the primitive ontology.",
            "No BitNet or small LLM comparison is included in this experiment.",
        ],
    }
    path = Path("results/induction_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
