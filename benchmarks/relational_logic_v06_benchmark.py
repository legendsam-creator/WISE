from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path

from wise_n.robust_induction_v06 import (
    PathConceptInducer,
    PathDecisionTree,
    RelationalConceptLibrary,
    binary_metrics,
    collect_path_vocabulary,
)
from wise_n.robust_data_v06 import (
    ALPHA,
    BETA,
    BLOCKER,
    make_component_dataset,
    make_heldout_composition_dataset,
)


def run_seed(seed: int) -> dict:
    datasets = {
        name: make_component_dataset(
            name,
            positives=72,
            negatives=72,
            seed=seed * 10_000 + index * 1000,
        )
        for index, name in enumerate(("alpha", "beta", "blocker"))
    }

    started = time.perf_counter()
    inducer = PathConceptInducer(max_depth=3, max_predicates=3)
    concepts = {name: inducer.induce(name, rows) for name, rows in datasets.items()}
    induction_ms = (time.perf_counter() - started) * 1000

    library = RelationalConceptLibrary()
    for concept in concepts.values():
        library.add(concept)
    expression = library.all_of(
        library.any_of("alpha", "beta"),
        library.negate("blocker"),
    )

    training_union = [item for rows in datasets.values() for item in rows]
    vocabulary = collect_path_vocabulary(training_union, max_depth=3)
    trees = {
        name: PathDecisionTree(max_depth=4, min_samples_leaf=2).fit(rows, vocabulary)
        for name, rows in datasets.items()
    }

    heldout = make_heldout_composition_dataset(
        repetitions_per_state=64,
        seed=seed * 1_000_000 + 12345,
    )
    expected = [item.positive for item in heldout]
    symbolic_predictions = [expression.matches(item.world, item.node_id) for item in heldout]
    tree_predictions = [
        (
            trees["alpha"].predict(item.world, item.node_id)
            or trees["beta"].predict(item.world, item.node_id)
        )
        and not trees["blocker"].predict(item.world, item.node_id)
        for item in heldout
    ]
    symbolic_metrics = binary_metrics(expected, symbolic_predictions)
    tree_metrics = binary_metrics(expected, tree_predictions)

    def pattern_equal(concept_name: str, target) -> bool:
        concept = concepts[concept_name]
        return (
            len(concept.predicates) == 1
            and concept.predicates[0].pattern == target
            and not concept.predicates[0].negated
        )

    return {
        "seed": seed,
        "independently_labeled_training_examples": sum(len(rows) for rows in datasets.values()),
        "combined_concept_training_examples": 0,
        "learned_components": {name: concept.to_dict() for name, concept in concepts.items()},
        "exact_component_rule_recovery": {
            "alpha": pattern_equal("alpha", ALPHA),
            "beta": pattern_equal("beta", BETA),
            "blocker": pattern_equal("blocker", BLOCKER),
        },
        "heldout_composition_examples": len(heldout),
        "composed_symbolic_expression": expression.to_dict(),
        "symbolic_compositional_metrics": symbolic_metrics,
        "matched_path_tree_compositional_baseline": tree_metrics,
        "induction_wall_ms": induction_ms,
        "candidate_path_vocabulary_size": len(vocabulary),
    }


def main() -> None:
    seeds = [23, 47, 89, 131, 197]
    results = [run_seed(seed) for seed in seeds]
    report = {
        "name": "WISE-N v0.6 bounded relational logic induction and zero-shot composition",
        "seeds": results,
        "aggregate": {
            "independent_seeds": len(seeds),
            "combined_concept_training_examples": 0,
            "total_heldout_composition_examples": sum(
                item["heldout_composition_examples"] for item in results
            ),
            "symbolic_mean_accuracy": statistics.mean(
                item["symbolic_compositional_metrics"]["accuracy"] for item in results
            ),
            "symbolic_mean_balanced_accuracy": statistics.mean(
                item["symbolic_compositional_metrics"]["balanced_accuracy"] for item in results
            ),
            "path_tree_mean_accuracy": statistics.mean(
                item["matched_path_tree_compositional_baseline"]["accuracy"] for item in results
            ),
            "path_tree_mean_balanced_accuracy": statistics.mean(
                item["matched_path_tree_compositional_baseline"]["balanced_accuracy"] for item in results
            ),
            "exact_component_recovery_all_seeds": all(
                all(item["exact_component_rule_recovery"].values()) for item in results
            ),
        },
        "resource": {
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "measurement": "Linux process virtual-address-space limit and peak RSS on GitHub-hosted x86-64; not physical Raspberry Pi whole-device memory.",
        },
        "limitations": [
            "Synthetic relational graph data with a fixed set of relation/type/attribute labels.",
            "Path patterns are mined from paths observed in labeled component data; maximum path depth is three.",
            "Each independently induced component is a conjunction of one root type, one shared root attribute and signed existential path predicates.",
            "OR, AND and NOT are composed after separate component induction; the final Boolean expression receives zero training examples.",
            "The decision-tree baseline receives the same independent component labels and the same candidate path vocabulary, then uses the same Boolean composition.",
            "This does not demonstrate unrestricted natural-language understanding, novel primitive discovery, unbounded program induction or frontier intelligence.",
            "Hosted-runner RSS and per-process VM limits do not establish physical Raspberry Pi 2 GB readiness.",
        ],
    }
    output = Path("results/relational_logic_v06_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
