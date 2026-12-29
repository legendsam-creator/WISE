from __future__ import annotations

import json
import resource
import statistics
import time
from itertools import combinations
from pathlib import Path

from wise_n.behavioral_data_v08 import (
    ALIAS_RELATIONS,
    add_incomplete_and_noisy_evidence,
    make_alias_component_dataset,
)
from wise_n.behavioral_equivalence_v08 import (
    BehavioralEquivalenceInducer,
    canonicalize_labeled_examples,
)
from wise_n.robust_induction_v06 import PathConceptInducer, binary_metrics


def pair_metrics(groups) -> dict:
    expected = {
        frozenset(pair) for pair in combinations(ALIAS_RELATIONS, 2)
    }
    predicted = {
        frozenset(pair)
        for group in groups
        for pair in combinations(group.relations, 2)
    }
    true_positive = len(expected & predicted)
    false_positive = len(predicted - expected)
    false_negative = len(expected - predicted)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "true_positive_pairs": true_positive,
        "false_positive_pairs": false_positive,
        "false_negative_pairs": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def run_seed(seed: int) -> dict:
    train = make_alias_component_dataset(
        positives=72, negatives=72, seed=seed * 1000 + 101,
        domain="v08_train",
    )
    noisy = add_incomplete_and_noisy_evidence(
        train, seed=seed * 1000 + 202,
        unknown_rate=0.08, label_noise_rate=0.04, label_missing_rate=0.04,
    )

    started = time.perf_counter()
    discovery = BehavioralEquivalenceInducer(
        max_depth=3,
        min_support=5,
        min_observed_per_class=12,
        similarity_threshold=0.85,
        prevalence_tolerance=0.20,
    ).induce(noisy)
    discovery_ms = (time.perf_counter() - started) * 1000

    pairs = pair_metrics(discovery.groups)
    recovered = any(
        set(ALIAS_RELATIONS).issubset(group.relations)
        for group in discovery.groups
    )

    canonical_train = canonicalize_labeled_examples(train, discovery.groups)
    canonical_heldout = canonicalize_labeled_examples(
        make_alias_component_dataset(
            positives=64, negatives=64, seed=seed * 10000 + 303,
            domain="v08_heldout",
        ),
        discovery.groups,
    )
    heldout_source = [
        item for item in make_alias_component_dataset(
            positives=64, negatives=64, seed=seed * 10000 + 303,
            domain="v08_heldout",
        )
    ]

    induction_error = None
    heldout_metrics = None
    canonical_induction_ms = 0.0
    if recovered:
        try:
            induction_started = time.perf_counter()
            concept = PathConceptInducer(
                max_depth=3, max_predicates=3, max_patterns=512
            ).induce("alpha_after_behavioral_equivalence", canonical_train)
            canonical_induction_ms = (time.perf_counter() - induction_started) * 1000
            predicted = [
                concept.matches(item.world, item.node_id)
                for item in canonical_heldout
            ]
            heldout_metrics = binary_metrics(
                [item.positive for item in heldout_source], predicted
            )
        except Exception as exc:
            induction_error = f"{type(exc).__name__}: {exc}"

    raw_induction_succeeded = False
    try:
        PathConceptInducer(
            max_depth=3, max_predicates=3, max_patterns=512
        ).induce("alpha_without_alias_canonicalization", train)
        raw_induction_succeeded = True
    except Exception:
        pass

    resource_report = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "seed": seed,
        "training_examples": len(train),
        "heldout_examples": len(heldout_source),
        "noisy_evidence_examples": len(noisy),
        "unlabeled_examples_skipped": discovery.skipped_unlabeled_examples,
        "discovery_ms": discovery_ms,
        "discovered_groups": [list(group.relations) for group in discovery.groups],
        "relation_profiles": [
            {
                "relation": p.relation,
                "observed_positive": p.observed_positive,
                "observed_negative": p.observed_negative,
                "positive_support": p.positive_support,
                "negative_support": p.negative_support,
                "positive_rate": p.positive_rate,
                "negative_rate": p.negative_rate,
                "positive_contexts": [
                    {"context": repr(context), "count": count}
                    for context, count in p.positive_contexts
                ],
                "negative_contexts": [
                    {"context": repr(context), "count": count}
                    for context, count in p.negative_contexts
                ],
            }
            for p in discovery.profiles
        ],
        "pair_scores": [
            {
                "first": pair.first,
                "second": pair.second,
                "similarity": pair.similarity,
                "positive_rate_delta": pair.positive_rate_delta,
                "negative_rate_delta": pair.negative_rate_delta,
            }
            for pair in discovery.pair_scores
        ],
        "pair_metrics": pairs,
        "all_aliases_recovered": recovered,
        "canonical_induction_ms": canonical_induction_ms,
        "canonical_heldout_metrics": heldout_metrics,
        "canonical_induction_error": induction_error,
        "raw_induction_succeeded_without_alias_mapping": raw_induction_succeeded,
    }


def main() -> None:
    seeds = [19, 37, 61, 89, 131]
    runs = [run_seed(seed) for seed in seeds]
    accuracies = [
        row["canonical_heldout_metrics"]["accuracy"]
        for row in runs if row["canonical_heldout_metrics"] is not None
    ]
    report = {
        "name": "WISE-N v0.8 bounded behavioral relation-equivalence discovery",
        "runs": runs,
        "aggregate": {
            "seeds": len(runs),
            "heldout_examples": sum(row["heldout_examples"] for row in runs),
            "mean_pair_precision": statistics.mean(row["pair_metrics"]["precision"] for row in runs),
            "mean_pair_recall": statistics.mean(row["pair_metrics"]["recall"] for row in runs),
            "all_aliases_recovered": all(row["all_aliases_recovered"] for row in runs),
            "mean_canonical_heldout_accuracy": statistics.mean(accuracies) if accuracies else 0.0,
            "mean_discovery_ms": statistics.mean(row["discovery_ms"] for row in runs),
            "mean_canonical_induction_ms": statistics.mean(
                row["canonical_induction_ms"] for row in runs
            ),
        },
        "resource": {
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "measurement": "Hosted Linux x86-64 process RSS and per-process virtual-address-space cap; not physical Raspberry Pi whole-device memory.",
        },
        "noise": {
            "unknown_relation_evidence_rate": 0.08,
            "label_noise_rate": 0.04,
            "missing_label_rate": 0.04,
        },
        "limitations": [
            "Equivalence is inferred from finite root-relative typed-context and label-conditioned distributions.",
            "This establishes observational equivalence only within sampled contexts; it does not prove unrestricted synonymy or natural-language meaning.",
            "Synthetic data uses one hidden canonical relation replaced by three opaque aliases, plus a same-context decoy with different class-conditional prevalence.",
            "Labels are noisy and some relation evidence and labels are missing; unknown evidence is excluded rather than treated as false.",
            "The downstream path learner remains bounded symbolic induction with maximum depth three.",
            "No neural model, pretrained checkpoint, embedding model, tokenizer model, external LLM, or trainable dense parameter matrix is added.",
            "Hosted x86-64 RSS and a per-process VM cap are not a physical Raspberry Pi deployment test.",
        ],
    }

    print(json.dumps(report, indent=2), flush=True)

    if not report["aggregate"]["all_aliases_recovered"]:
        raise AssertionError("behavioral-equivalence benchmark failed to recover the alias group")
    if report["aggregate"]["mean_pair_precision"] < 1.0:
        raise AssertionError("behavioral-equivalence benchmark produced false-positive merges")
    if report["aggregate"]["mean_pair_recall"] < 1.0:
        raise AssertionError("behavioral-equivalence benchmark missed expected alias pairs")
    if report["aggregate"]["mean_canonical_heldout_accuracy"] < 0.99:
        raise AssertionError("canonicalized concept failed held-out transfer")

    out = Path("results/behavioral_equivalence_v08_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
