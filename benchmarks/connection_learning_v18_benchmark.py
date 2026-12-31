from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path

from wise_n.connection_learning_v18 import (
    ConceptProfile, ConnectionExample, ConnectionPatternLearner,
    CompositionExample, RelationCompositionLearner, RelationPath,
)


def _profile(identifier: str, label: str, *categories: str) -> ConceptProfile:
    return ConceptProfile(identifier, label, frozenset(categories), ("synthetic_benchmark_ontology",))


def _connection(prefix: str, index: int, positive: bool) -> ConnectionExample:
    if positive:
        subject = _profile(f"{prefix}-subject-{index}", f"unseen specialist {index}",
                           "person", "worker", f"trade_{index}")
        target = _profile(f"{prefix}-object-{index}", f"unseen apparatus {index}",
                          "equipment", "machine", f"device_{index}")
    else:
        subject = _profile(f"{prefix}-subject-{index}", f"negative source {index}",
                           "vehicle" if index % 2 else "animal")
        target = _profile(f"{prefix}-object-{index}", f"negative target {index}",
                          "person" if index % 2 else "equipment", "unrelated")
    return ConnectionExample(
        "maintains", subject, target, positive,
        f"{prefix}-doc-{index}", f"{prefix}-edge-{index}",
    )


def _connection_split(prefix: str, count: int = 8) -> list[ConnectionExample]:
    return [
        *(_connection(prefix, i, True) for i in range(count)),
        *(_connection(prefix, i + count, False) for i in range(count)),
    ]


def _path(prefix: str, index: int, positive: bool) -> CompositionExample:
    if positive:
        source = _profile(f"{prefix}-source-{index}", f"new employee {index}", "person", "worker")
        middle = _profile(f"{prefix}-middle-{index}", f"new team {index}", "team", "group")
        target = _profile(f"{prefix}-target-{index}", f"new facility {index}", "facility", "workplace")
    else:
        source = _profile(f"{prefix}-source-{index}", f"decoy source {index}", "animal", "pet")
        middle = _profile(f"{prefix}-middle-{index}", f"new team {index}", "team", "group")
        target = _profile(f"{prefix}-target-{index}", f"new facility {index}", "facility", "workplace")
    path = RelationPath(
        f"{prefix}-path-{index}", source.concept_id, middle.concept_id, target.concept_id,
        "assigned_to", "located_at", source, middle, target,
        (f"{prefix}-premise-1-{index}", f"{prefix}-premise-2-{index}"),
    )
    return CompositionExample(path, "works_at", positive, f"{prefix}-doc-{index}")


def _composition_split(prefix: str, count: int = 8) -> list[CompositionExample]:
    return [
        *(_path(prefix, i, True) for i in range(count)),
        *(_path(prefix, i + count, False) for i in range(count)),
    ]


def _score(actual, predicted) -> dict:
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum((not a) and p for a, p in zip(actual, predicted))
    tn = sum((not a) and (not p) for a, p in zip(actual, predicted))
    fn = sum(a and (not p) for a, p in zip(actual, predicted))
    return {
        "true_positive": tp, "false_positive": fp,
        "true_negative": tn, "false_negative": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / len(actual) if actual else 0.0,
    }


def run_benchmark() -> dict:
    connection_learner = ConnectionPatternLearner()
    connection_proposal = connection_learner.propose("maintains", _connection_split("train"))
    connection_validation = connection_learner.validate(
        connection_proposal, _connection_split("validation")
    )
    connection_rule = connection_learner.promote(connection_proposal, connection_validation)
    connection_test = _connection_split("heldout")
    connection_metrics = connection_learner.evaluate_heldout(connection_rule, connection_test)
    seen_pairs = {
        (item.subject.concept_id, item.object.concept_id)
        for item in _connection_split("train") if item.positive
    }
    pair_baseline = _score(
        [item.positive for item in connection_test],
        [(item.subject.concept_id, item.object.concept_id) in seen_pairs for item in connection_test],
    )

    composition_learner = RelationCompositionLearner()
    composition_proposal = composition_learner.propose("works_at", _composition_split("train"))
    composition_validation = composition_learner.validate(
        composition_proposal, _composition_split("validation")
    )
    composition_rule = composition_learner.promote(composition_proposal, composition_validation)
    composition_test = _composition_split("heldout")
    composition_metrics = composition_learner.evaluate_heldout(composition_rule, composition_test)
    path_baseline = _score(
        [item.positive for item in composition_test],
        [
            item.path.first_relation == "assigned_to"
            and item.path.second_relation == "located_at"
            for item in composition_test
        ],
    )
    derived = composition_rule.derive([item.path for item in composition_test])
    return {
        "schema": "WISE.ConnectionLearningBenchmark.v1",
        "name": "WISE-N v1.8 example-driven connection learning",
        "data": {
            "training_examples_per_learner": 16,
            "validation_examples_per_learner": 16,
            "heldout_examples_per_learner": 16,
            "all_splits_use_disjoint_document_ids": True,
            "heldout_entity_ids_and_display_labels_seen_during_training": False,
            "category_metadata_source": "explicit synthetic ontology annotations",
        },
        "participant_role_learning": {
            "proposal": connection_proposal.to_dict(),
            "validation": connection_validation.to_dict(),
            "heldout": connection_metrics.to_dict(),
            "exact_entity_pair_memorizer_baseline": pair_baseline,
        },
        "two_edge_composition": {
            "output_relation": "works_at",
            "proposal_patterns": [item.to_dict() for item in composition_proposal.patterns],
            "validation": composition_validation.to_dict(),
            "heldout": composition_metrics.to_dict(),
            "relation_sequence_only_baseline": path_baseline,
            "derived_hypotheses": len(derived),
            "premise_evidence_preserved": all(bool(item.premise_evidence_ids) for item in derived),
            "all_derived_items_remain_hypotheses": all(
                item.disposition == "hypothesis_not_asserted_fact" for item in derived
            ),
        },
        "limitations": [
            "Synthetic labeled examples; not a natural-language corpus evaluation.",
            "Concept categories are supplied as grounded evidence by the caller; this module does not infer categories from raw text.",
            "The first version learns category-pair role patterns and two-edge relation compositions only.",
            "The output relation label is supervised; autonomous invention of relation names is not claimed.",
            "WordNet is not imported or required. It may be one optional upstream provider of category evidence.",
            "Passing this benchmark is not evidence of open-domain language understanding.",
        ],
        "resource": {
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "environment": "GitHub-hosted Linux x86-64",
            "measurement_caveat": "Process RSS is not a physical-device RAM certification.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/wise_v18_connection_learning_report.json")
    args = parser.parse_args()
    report = run_benchmark()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
