from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path

from wise_n.robust_induction_v06 import PathConceptInducer, binary_metrics
from wise_n.robust_data_v06 import make_component_dataset
from wise_n.primitive_discovery_v07 import OpaqueVocabulary, discover_primitive_inventory


def run_seed(seed: int) -> dict:
    names = ("alpha", "beta", "blocker")
    training = {
        name: make_component_dataset(
            name, positives=72, negatives=72, seed=seed * 10000 + index * 1000
        )
        for index, name in enumerate(names)
    }
    combined = [item for rows in training.values() for item in rows]
    inventory = discover_primitive_inventory(combined)
    opaque = OpaqueVocabulary.from_inventory(inventory, seed=seed + 991)
    transformed = {
        name: opaque.transform_examples(rows) for name, rows in training.items()
    }

    started = time.perf_counter()
    inducer = PathConceptInducer(max_depth=3, max_predicates=3, max_patterns=512)
    concepts = {
        name: inducer.induce(name, rows) for name, rows in transformed.items()
    }
    induction_ms = (time.perf_counter() - started) * 1000

    # Test on fresh graph IDs and fresh distractor layouts, using only the
    # opaque symbols inferred from training. No English ontology is supplied.
    heldout_original = {
        name: make_component_dataset(
            name, positives=64, negatives=64, seed=seed * 100000 + index * 5000,
            domain="heldout_opaque",
        )
        for index, name in enumerate(names)
    }
    predictions = []
    labels = []
    for name in names:
        test_rows = opaque.transform_examples(heldout_original[name])
        concept = concepts[name]
        predictions.extend(concept.matches(item.world, item.node_id) for item in test_rows)
        labels.extend(item.positive for item in test_rows)
    metrics = binary_metrics(labels, predictions)
    return {
        "seed": seed,
        "training_examples": len(combined),
        "heldout_examples": len(labels),
        "inventory": opaque.to_dict(),
        "induction_ms": induction_ms,
        "metrics": metrics,
        "exact_training_fit": all(c.training_accuracy == 1.0 for c in concepts.values()),
        "opaque_labels_used": True,
    }


def main() -> None:
    seeds = [17, 31, 59, 83, 127]
    runs = [run_seed(seed) for seed in seeds]
    report = {
        "name": "WISE-N v0.7 structural primitive inventory and opaque-vocabulary transfer",
        "runs": runs,
        "aggregate": {
            "seeds": len(runs),
            "heldout_examples": sum(x["heldout_examples"] for x in runs),
            "mean_accuracy": statistics.mean(x["metrics"]["accuracy"] for x in runs),
            "mean_balanced_accuracy": statistics.mean(x["metrics"]["balanced_accuracy"] for x in runs),
            "mean_induction_ms": statistics.mean(x["induction_ms"] for x in runs),
            "all_training_fits_exact": all(x["exact_training_fit"] for x in runs),
        },
        "resource": {
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "process_vmem_limit_mib": 2048,
            "measurement": "Hosted Linux x86-64 process RSS and per-process virtual-address-space cap; not physical Raspberry Pi whole-device memory.",
        },
        "limitations": [
            "Primitive discovery means identifying token roles from graph position: node type, attribute, or relation.",
            "Opaque labels are randomized identifiers; no natural-language meaning or synonym relation is inferred.",
            "The concept learner remains bounded symbolic path induction with maximum depth three and capped vocabulary.",
            "Synthetic examples and fixed graph-generation rules are used.",
            "No neural model, pretrained checkpoint, embedding model, or external LLM is loaded.",
            "This is not evidence of general intelligence or physical Raspberry Pi readiness.",
        ],
    }
    out = Path("results/primitive_discovery_v07_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
