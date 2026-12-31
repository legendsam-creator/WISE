from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

from wise_n.connection_learning_v18 import (
    ConnectionPatternLearner,
    RelationCompositionLearner,
)
from wise_n.linguistic_analysis_v15 import read_conllu
from wise_n.linguistic_connection_v18 import (
    DocumentAwareEntityTypeLearner,
    GroundingDiagnostics,
    MultiSourceMentionGrounder,
    build_composition_examples,
    build_relation_examples,
    load_scier_jsonl,
    prepare_records,
    split_document_summary,
)
from wise_n.linguistic_transfer_v17 import EnglishLinguisticTransfer
from wise_n.wordnet_semantics_v15 import WORDNET_RELEASE, WordNetLexicalGraph


SCIER_COMMIT = "db347813de379eb200e0813bbfee350d67e7c701"


def _scores(actual: list[bool], predicted: list[bool]) -> dict | None:
    if not actual:
        return None
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum((not a) and p for a, p in zip(actual, predicted))
    tn = sum((not a) and (not p) for a, p in zip(actual, predicted))
    fn = sum(a and (not p) for a, p in zip(actual, predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "examples": len(actual),
        "positive_examples": sum(actual),
        "negative_examples": len(actual) - sum(actual),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(actual),
        "false_acceptance_rate": fp / (fp + tn) if fp + tn else 0.0,
        "predicted_positive": tp + fp,
        "prediction_coverage": (tp + fp) / len(actual),
    }


def _sum_scores(values: list[dict | None]) -> dict | None:
    rows = [value for value in values if value is not None]
    if not rows:
        return None
    tp = sum(row["true_positive"] for row in rows)
    fp = sum(row["false_positive"] for row in rows)
    tn = sum(row["true_negative"] for row in rows)
    fn = sum(row["false_negative"] for row in rows)
    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "relations_with_candidates": len(rows),
        "examples": total,
        "positive_examples": tp + fn,
        "negative_examples": tn + fp,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else 0.0,
        "false_acceptance_rate": fp / (fp + tn) if fp + tn else 0.0,
        "predicted_positive": tp + fp,
        "prediction_coverage": (tp + fp) / total if total else 0.0,
        "macro_f1": statistics.mean(row["f1"] for row in rows),
        "macro_false_acceptance_rate": statistics.mean(
            row["false_acceptance_rate"] for row in rows
        ),
    }


def _check_document_separation(train, validation, test, ood) -> dict:
    split_sets = {
        "train": {item.document_id for item in train},
        "validation": {item.document_id for item in validation},
        "test": {item.document_id for item in test},
        "test_ood": {item.document_id for item in ood},
    }
    overlaps = {}
    names = tuple(split_sets)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            common = split_sets[left] & split_sets[right]
            overlaps[f"{left}__{right}"] = len(common)
            if common:
                raise ValueError(
                    f"SciER document leakage between {left} and {right}: {sorted(common)[:5]}"
                )
    return {
        "documents_per_split": {name: len(values) for name, values in split_sets.items()},
        "overlap_counts": overlaps,
        "all_disjoint": all(value == 0 for value in overlaps.values()),
    }


def _example_counts(examples) -> dict:
    return {
        "examples": len(examples),
        "positive": sum(item.positive for item in examples),
        "negative": sum(not item.positive for item in examples),
        "positive_documents": len({
            item.document_id for item in examples if item.positive
        }),
        "negative_documents": len({
            item.document_id for item in examples if not item.positive
        }),
    }


def _relation_example_counts(examples) -> dict:
    """Add predicate-grounding diagnostics for relation examples only."""
    report = _example_counts(examples)
    report.update({
        "positive_shared_predicate": sum(
            item.positive and "frame:shared_predicate" in item.context_categories
            for item in examples
        ),
        "positive_without_shared_predicate": sum(
            item.positive and "frame:shared_predicate" not in item.context_categories
            for item in examples
        ),
        "negative_shared_predicate": sum(
            not item.positive and "frame:shared_predicate" in item.context_categories
            for item in examples
        ),
    })
    return report


def _type_pair_baseline(train_examples, test_examples) -> list[bool]:
    learned_pairs = set()
    for item in train_examples:
        if not item.positive:
            continue
        subject_types = [
            value for value in item.subject.categories
            if value.startswith("entity_type:")
        ]
        object_types = [
            value for value in item.object.categories
            if value.startswith("entity_type:")
        ]
        learned_pairs.update((left, right) for left in subject_types for right in object_types)
    return [
        any(
            (left, right) in learned_pairs
            for left in item.subject.categories if left.startswith("entity_type:")
            for right in item.object.categories if right.startswith("entity_type:")
        )
        for item in test_examples
    ]


def _surface_pair_baseline(train_examples, test_examples) -> list[bool]:
    memorized = {
        (item.subject.label.casefold(), item.object.label.casefold())
        for item in train_examples if item.positive
    }
    return [
        (item.subject.label.casefold(), item.object.label.casefold()) in memorized
        for item in test_examples
    ]


def _entity_pair_signature(item):
    return (item.subject.label.casefold(), item.object.label.casefold())


def _entity_type_signature(item):
    subjects = tuple(sorted(
        value for value in item.subject.categories if value.startswith("entity_type:")
    ))
    objects = tuple(sorted(
        value for value in item.object.categories if value.startswith("entity_type:")
    ))
    return (subjects, objects) if subjects and objects else None


def _relation_novelty(train, evaluation):
    seen_names = {_entity_pair_signature(item) for item in train if item.positive}
    seen_types = {
        signature for item in train if item.positive
        if (signature := _entity_type_signature(item)) is not None
    }
    unseen_named = [
        item for item in evaluation
        if _entity_pair_signature(item) not in seen_names
    ]
    unseen_typed = [
        item for item in evaluation
        if (signature := _entity_type_signature(item)) is not None
        and signature not in seen_types
    ]
    return unseen_named, unseen_typed


def _path_signature(item):
    return (
        item.path.first_relation,
        item.path.second_relation,
        tuple(sorted(value for value in item.path.source.categories
                     if value.startswith("entity_type:"))),
        tuple(sorted(value for value in item.path.middle.categories
                     if value.startswith("entity_type:"))),
        tuple(sorted(value for value in item.path.target.categories
                     if value.startswith("entity_type:"))),
    )


def _composition_novelty(train, evaluation):
    seen_sequences = {
        (item.path.first_relation, item.path.second_relation)
        for item in train if item.positive
    }
    seen_typed_paths = {_path_signature(item) for item in train if item.positive}
    unseen_sequences = [
        item for item in evaluation
        if (item.path.first_relation, item.path.second_relation) not in seen_sequences
    ]
    unseen_typed_paths = [
        item for item in evaluation
        if all(_path_signature(item)[2:]) and _path_signature(item) not in seen_typed_paths
    ]
    return unseen_sequences, unseen_typed_paths


def _predict_connection(rule, examples) -> list[bool]:
    if rule is None:
        return [False for _ in examples]
    return [
        rule.predict(
            item.subject, item.object, item.context_categories
        ).supported
        for item in examples
    ]


def _predict_composition(rule, examples) -> list[bool]:
    if rule is None:
        return [False for _ in examples]
    return [
        bool(rule.derive([item.path]))
        for item in examples
    ]


def _relation_stage(
    labels,
    relation_splits,
    *,
    min_validation_precision: float,
    min_validation_recall: float,
) -> dict:
    per_relation = {}
    model_test_scores = []
    model_ood_scores = []
    typed_test_scores = []
    typed_ood_scores = []
    surface_test_scores = []
    surface_ood_scores = []
    unseen_named_test_scores = []
    unseen_named_ood_scores = []
    unseen_typed_test_scores = []
    unseen_typed_ood_scores = []
    promoted_count = 0

    for relation in labels:
        train = relation_splits["train"].get(relation, ())
        validation = relation_splits["validation"].get(relation, ())
        test = relation_splits["test"].get(relation, ())
        ood = relation_splits["test_ood"].get(relation, ())
        status = "not_trainable"
        proposal_report = None
        validation_report = None
        rule = None
        failure_reason = None
        if train and any(item.positive for item in train) and any(not item.positive for item in train):
            learner = ConnectionPatternLearner(
                min_pattern_support_documents=2,
                max_patterns=32,
                min_validation_precision=min_validation_precision,
                min_validation_recall=min_validation_recall,
                min_validation_coverage=0.01,
                max_validation_false_acceptance_rate=0.02,
                required_context_category="frame:shared_predicate",
            )
            try:
                proposal = learner.propose(relation, train)
                proposal_report = proposal.to_dict()
                if validation and any(item.positive for item in validation) and any(
                    not item.positive for item in validation
                ):
                    validation_result = learner.validate(proposal, validation)
                    validation_report = validation_result.to_dict()
                    if validation_result.accepted:
                        rule = learner.promote(proposal, validation_result)
                        status = "promoted"
                        promoted_count += 1
                    else:
                        status = "rejected_by_validation"
                else:
                    status = "validation_missing_both_classes"
            except (ValueError, AssertionError) as exc:
                status = "proposal_failed"
                failure_reason = f"{type(exc).__name__}: {exc}"

        test_predicted = _predict_connection(rule, test)
        ood_predicted = _predict_connection(rule, ood)
        test_score = _scores([item.positive for item in test], test_predicted)
        ood_score = _scores([item.positive for item in ood], ood_predicted)
        typed_test = _scores(
            [item.positive for item in test],
            _type_pair_baseline(train, test),
        )
        typed_ood = _scores(
            [item.positive for item in ood],
            _type_pair_baseline(train, ood),
        )
        novel_named_test, novel_typed_test = _relation_novelty(train, test)
        novel_named_ood, novel_typed_ood = _relation_novelty(train, ood)
        novel_named_test_metrics = _scores(
            [item.positive for item in novel_named_test],
            _predict_connection(rule, novel_named_test),
        )
        novel_named_ood_metrics = _scores(
            [item.positive for item in novel_named_ood],
            _predict_connection(rule, novel_named_ood),
        )
        novel_typed_test_metrics = _scores(
            [item.positive for item in novel_typed_test],
            _predict_connection(rule, novel_typed_test),
        )
        novel_typed_ood_metrics = _scores(
            [item.positive for item in novel_typed_ood],
            _predict_connection(rule, novel_typed_ood),
        )
        surface_test = _scores(
            [item.positive for item in test],
            _surface_pair_baseline(train, test),
        )
        surface_ood = _scores(
            [item.positive for item in ood],
            _surface_pair_baseline(train, ood),
        )
        model_test_scores.append(test_score)
        model_ood_scores.append(ood_score)
        typed_test_scores.append(typed_test)
        typed_ood_scores.append(typed_ood)
        surface_test_scores.append(surface_test)
        surface_ood_scores.append(surface_ood)
        unseen_named_test_scores.append(novel_named_test_metrics)
        unseen_named_ood_scores.append(novel_named_ood_metrics)
        unseen_typed_test_scores.append(novel_typed_test_metrics)
        unseen_typed_ood_scores.append(novel_typed_ood_metrics)
        per_relation[relation] = {
            "status": status,
            "failure_reason": failure_reason,
            "train": _relation_example_counts(train),
            "validation": _relation_example_counts(validation),
            "test": _relation_example_counts(test),
            "test_ood": _relation_example_counts(ood),
            "proposal": proposal_report,
            "validation_metrics": validation_report,
            "test_metrics": test_score,
            "test_ood_metrics": ood_score,
            "type_pair_baseline_test": typed_test,
            "type_pair_baseline_ood": typed_ood,
            "unseen_entity_pair_test_metrics": novel_named_test_metrics,
            "unseen_entity_pair_ood_metrics": novel_named_ood_metrics,
            "unseen_entity_type_pair_test_metrics": novel_typed_test_metrics,
            "unseen_entity_type_pair_ood_metrics": novel_typed_ood_metrics,
            "surface_pair_memorizer_test": surface_test,
            "surface_pair_memorizer_ood": surface_ood,
            "context_conditioned_pattern_count": (
                sum(bool(item.get("context_category")) for item in proposal_report["patterns"])
                if proposal_report else 0
            ),
        }

    model_test = _sum_scores(model_test_scores)
    model_ood = _sum_scores(model_ood_scores)
    type_test = _sum_scores(typed_test_scores)
    type_ood = _sum_scores(typed_ood_scores)
    surface_test = _sum_scores(surface_test_scores)
    surface_ood = _sum_scores(surface_ood_scores)
    unseen_named_test = _sum_scores(unseen_named_test_scores)
    unseen_named_ood = _sum_scores(unseen_named_ood_scores)
    unseen_typed_test = _sum_scores(unseen_typed_test_scores)
    unseen_typed_ood = _sum_scores(unseen_typed_ood_scores)
    return {
        "relations": per_relation,
        "summary": {
            "relation_labels": len(labels),
            "promoted_rules": promoted_count,
            "id_test": {
                "connection_learner": model_test,
                "typed_entity_pair_baseline": type_test,
                "surface_pair_memorizer": surface_test,
                "false_acceptance_rate_delta_vs_type_baseline": (
                    model_test["false_acceptance_rate"] - type_test["false_acceptance_rate"]
                    if model_test and type_test else None
                ),
            },
            "ood_test": {
                "connection_learner": model_ood,
                "typed_entity_pair_baseline": type_ood,
                "surface_pair_memorizer": surface_ood,
                "false_acceptance_rate_delta_vs_type_baseline": (
                    model_ood["false_acceptance_rate"] - type_ood["false_acceptance_rate"]
                    if model_ood and type_ood else None
                ),
            },
            "unseen_named_entity_pairs": {
                "id_test": unseen_named_test,
                "ood_test": unseen_named_ood,
            },
            "unseen_entity_type_pairs": {
                "id_test": unseen_typed_test,
                "ood_test": unseen_typed_ood,
            },
        },
    }


def _composition_stage(
    labels,
    split_examples,
    *,
    min_validation_precision: float,
    min_validation_recall: float,
) -> dict:
    per_relation = {}
    model_test_scores = []
    model_ood_scores = []
    path_only_test_scores = []
    path_only_ood_scores = []
    unseen_sequence_test_scores = []
    unseen_sequence_ood_scores = []
    unseen_typed_test_scores = []
    unseen_typed_ood_scores = []
    promoted_count = 0

    for relation in labels:
        train = split_examples["train"].get(relation, ())
        validation = split_examples["validation"].get(relation, ())
        test = split_examples["test"].get(relation, ())
        ood = split_examples["test_ood"].get(relation, ())
        status = "not_trainable"
        proposal_report = None
        validation_report = None
        rule = None
        failure_reason = None
        if train and any(item.positive for item in train) and any(not item.positive for item in train):
            learner = RelationCompositionLearner(
                min_pattern_support_documents=2,
                max_patterns=32,
                min_validation_precision=min_validation_precision,
                min_validation_recall=min_validation_recall,
                min_validation_coverage=0.01,
                max_validation_false_acceptance_rate=0.02,
            )
            try:
                proposal = learner.propose(relation, train)
                proposal_report = proposal.to_dict()
                if validation and any(item.positive for item in validation) and any(
                    not item.positive for item in validation
                ):
                    validation_result = learner.validate(proposal, validation)
                    validation_report = validation_result.to_dict()
                    if validation_result.accepted:
                        rule = learner.promote(proposal, validation_result)
                        status = "promoted"
                        promoted_count += 1
                    else:
                        status = "rejected_by_validation"
                else:
                    status = "validation_missing_both_classes"
            except (ValueError, AssertionError) as exc:
                status = "proposal_failed"
                failure_reason = f"{type(exc).__name__}: {exc}"

        test_predicted = _predict_composition(rule, test)
        ood_predicted = _predict_composition(rule, ood)
        test_score = _scores([item.positive for item in test], test_predicted)
        ood_score = _scores([item.positive for item in ood], ood_predicted)
        known_path_sequences = {
            (item.path.first_relation, item.path.second_relation)
            for item in train if item.positive
        }
        path_test = _scores(
            [item.positive for item in test],
            [
                (item.path.first_relation, item.path.second_relation) in known_path_sequences
                for item in test
            ],
        )
        path_ood = _scores(
            [item.positive for item in ood],
            [
                (item.path.first_relation, item.path.second_relation) in known_path_sequences
                for item in ood
            ],
        )
        unseen_sequence_test, unseen_typed_test = _composition_novelty(train, test)
        unseen_sequence_ood, unseen_typed_ood = _composition_novelty(train, ood)
        unseen_sequence_test_metrics = _scores(
            [item.positive for item in unseen_sequence_test],
            _predict_composition(rule, unseen_sequence_test),
        )
        unseen_sequence_ood_metrics = _scores(
            [item.positive for item in unseen_sequence_ood],
            _predict_composition(rule, unseen_sequence_ood),
        )
        unseen_typed_test_metrics = _scores(
            [item.positive for item in unseen_typed_test],
            _predict_composition(rule, unseen_typed_test),
        )
        unseen_typed_ood_metrics = _scores(
            [item.positive for item in unseen_typed_ood],
            _predict_composition(rule, unseen_typed_ood),
        )
        model_test_scores.append(test_score)
        model_ood_scores.append(ood_score)
        path_only_test_scores.append(path_test)
        path_only_ood_scores.append(path_ood)
        unseen_sequence_test_scores.append(unseen_sequence_test_metrics)
        unseen_sequence_ood_scores.append(unseen_sequence_ood_metrics)
        unseen_typed_test_scores.append(unseen_typed_test_metrics)
        unseen_typed_ood_scores.append(unseen_typed_ood_metrics)
        per_relation[relation] = {
            "status": status,
            "failure_reason": failure_reason,
            "train": _example_counts(train),
            "validation": _example_counts(validation),
            "test": _example_counts(test),
            "test_ood": _example_counts(ood),
            "proposal": proposal_report,
            "validation_metrics": validation_report,
            "test_metrics": test_score,
            "test_ood_metrics": ood_score,
            "relation_sequence_only_baseline_test": path_test,
            "relation_sequence_only_baseline_ood": path_ood,
            "unseen_relation_sequence_test_metrics": unseen_sequence_test_metrics,
            "unseen_relation_sequence_ood_metrics": unseen_sequence_ood_metrics,
            "unseen_typed_path_test_metrics": unseen_typed_test_metrics,
            "unseen_typed_path_ood_metrics": unseen_typed_ood_metrics,
        }

    model_test = _sum_scores(model_test_scores)
    model_ood = _sum_scores(model_ood_scores)
    path_test = _sum_scores(path_only_test_scores)
    path_ood = _sum_scores(path_only_ood_scores)
    unseen_sequence_test = _sum_scores(unseen_sequence_test_scores)
    unseen_sequence_ood = _sum_scores(unseen_sequence_ood_scores)
    unseen_typed_test = _sum_scores(unseen_typed_test_scores)
    unseen_typed_ood = _sum_scores(unseen_typed_ood_scores)
    return {
        "relations": per_relation,
        "summary": {
            "output_relations": len(labels),
            "promoted_composition_rules": promoted_count,
            "id_test": {
                "composition_learner": model_test,
                "relation_sequence_only_baseline": path_test,
                "false_acceptance_rate_delta_vs_sequence_baseline": (
                    model_test["false_acceptance_rate"] - path_test["false_acceptance_rate"]
                    if model_test and path_test else None
                ),
            },
            "ood_test": {
                "composition_learner": model_ood,
                "relation_sequence_only_baseline": path_ood,
                "false_acceptance_rate_delta_vs_sequence_baseline": (
                    model_ood["false_acceptance_rate"] - path_ood["false_acceptance_rate"]
                    if model_ood and path_ood else None
                ),
            },
            "unseen_relation_sequences": {
                "id_test": unseen_sequence_test,
                "ood_test": unseen_sequence_ood,
            },
            "unseen_typed_paths": {
                "id_test": unseen_typed_test,
                "ood_test": unseen_typed_ood,
            },
        },
    }


def run(
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    ood_path: Path,
    ud_train_path: Path,
    wordnet_path: Path | None,
    min_validation_precision: float = 0.90,
    min_validation_recall: float = 0.70,
) -> dict:
    started = time.perf_counter()
    splits = {
        "train": load_scier_jsonl(train_path, split_name="train"),
        "validation": load_scier_jsonl(validation_path, split_name="validation"),
        "test": load_scier_jsonl(test_path, split_name="test"),
        "test_ood": load_scier_jsonl(ood_path, split_name="test_ood"),
    }
    document_separation = _check_document_separation(
        splits["train"], splits["validation"], splits["test"], splits["test_ood"]
    )
    relation_labels = tuple(sorted({
        relation.relation.casefold().replace(" ", "-")
        for record in splits["train"] for relation in record.relations
    }))
    if not relation_labels:
        raise ValueError("SciER training split contains no annotated relation labels")

    ud_train = read_conllu(ud_train_path)
    if not ud_train:
        raise ValueError("pinned UD EWT train split is empty")
    wordnet = None
    if wordnet_path is not None:
        wordnet = WordNetLexicalGraph.from_gwn_lmf(
            wordnet_path, expected_version=WORDNET_RELEASE
        )
        integrity = wordnet.integrity_report()
        if integrity["senses_missing_synset"] or integrity["synset_relations_missing_target"]:
            raise ValueError("Open English WordNet graph failed integrity validation")

    analyzer = EnglishLinguisticTransfer(graph=wordnet).fit(ud_train)
    entity_type_learner = DocumentAwareEntityTypeLearner().fit(splits["train"])
    grounder = MultiSourceMentionGrounder(entity_type_learner, wordnet)

    diagnostics = {name: GroundingDiagnostics() for name in splits}
    prepared = {
        "train": prepare_records(
            splits["train"], analyzer, grounder,
            exclude_current_document=True, diagnostics=diagnostics["train"],
        ),
        "validation": prepare_records(
            splits["validation"], analyzer, grounder,
            exclude_current_document=False, diagnostics=diagnostics["validation"],
        ),
        "test": prepare_records(
            splits["test"], analyzer, grounder,
            exclude_current_document=False, diagnostics=diagnostics["test"],
        ),
        "test_ood": prepare_records(
            splits["test_ood"], analyzer, grounder,
            exclude_current_document=False, diagnostics=diagnostics["test_ood"],
        ),
    }
    relation_splits = {
        name: build_relation_examples(
            prepared[name], relation_labels,
            training=(name == "train"),
        )
        for name in prepared
    }
    relation_results = _relation_stage(
        relation_labels, relation_splits,
        min_validation_precision=min_validation_precision,
        min_validation_recall=min_validation_recall,
    )
    composition_splits = {
        name: build_composition_examples(
            prepared[name], relation_labels,
            training=(name == "train"),
        )
        for name in prepared
    }
    composition_results = _composition_stage(
        relation_labels, composition_splits,
        min_validation_precision=min_validation_precision,
        min_validation_recall=min_validation_recall,
    )

    observed_ood_relations = {
        relation.relation.casefold().replace(" ", "-")
        for record in splits["test_ood"] for relation in record.relations
    }
    unseen_ood_relations = sorted(observed_ood_relations - set(relation_labels))
    report = {
        "schema": "WISE.ConnectionLearningNaturalLanguageBenchmark.v1",
        "name": "WISE v1.8 linguistic-to-connection learning on SciER",
        "source": {
            "dataset": "SciER",
            "repository": "https://github.com/edzq/SciER",
            "pinned_commit": SCIER_COMMIT,
            "citation": "Zhang et al., EMNLP 2024, DOI 10.18653/v1/2024.emnlp-main.726",
            "splits": split_document_summary(splits),
            "document_separation": document_separation,
            "data_handling": (
                "Fetched at CI runtime; corpus sentences and annotations are not committed "
                "to WISE or included in uploaded artifacts. The source repository has a "
                "GPL-3.0 root license, but rights for every underlying paper text are not "
                "independently asserted by WISE."
            ),
        },
        "training_policy": {
            "entity_type_model_fit_on": "training split only",
            "training_mention_type_prediction": "leave-current-document-out lexical evidence",
            "validation_and_test_entity_type_prediction": "training-only entity-type learner",
            "relation_learning": "gold relation labels supervise positive examples only",
            "required_prediction_context": "frame:shared_predicate; both aligned participants must attach to one predicate head",
            "unanchored_pair_policy": "proximity and intervening lexical cues are diagnostics only; no prediction without a shared predicate",
            "negative_examples": (
                "other ordered entity pairs within the same sentence that have no "
                "annotated relation of any type; capped and hard-negative ranked in training"
            ),
            "entity_mentions": (
                "SciER gold NER spans are used to isolate connection learning from NER; "
                "WISE linguistic analysis aligns them and supplies POS, morphology and context"
            ),
            "wordnet": "optional taxonomy evidence; ambiguous noun senses are not merged",
            "relation_labels_seen_in_training": list(relation_labels),
            "minimum_validation_precision": min_validation_precision,
            "minimum_validation_recall": min_validation_recall,
            "minimum_validation_prediction_coverage": 0.01,
            "maximum_validation_false_acceptance_rate": 0.02,
            "proposal_search": (
                "compact entity-type and argument-role categories; at most 32 selected "
                "patterns per relation; partial training coverage is allowed and "
                "document-disjoint validation gates determine promotion"
            ),
        },
        "grounding": {
            name: diagnostics[name].to_dict() for name in diagnostics
        },
        "participant_role_learning": relation_results,
        "two_edge_composition": composition_results,
        "unseen_ood_relation_labels": unseen_ood_relations,
        "resources": {
            "ud_training_sentences": len(ud_train),
            "wordnet_release": wordnet.version if wordnet else None,
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "elapsed_seconds": time.perf_counter() - started,
            "environment": "GitHub-hosted Linux x86-64",
            "memory_caveat": "The CI 2 GiB limit is a process virtual-memory cap, not a whole-device RAM measurement.",
        },
        "limitations": [
            "SciER is one specialist scientific-writing domain, not general English or broad cross-domain coverage.",
            "The split test_ood is the dataset's out-of-distribution scientific-paper split; it is not an arbitrary unseen-world guarantee.",
            "Gold NER mentions isolate relation learning and do not measure WISE's end-to-end entity detection.",
            "Relations are sentence-local in the LLM-friendly SciER format used here; cross-sentence coreference is not solved.",
            "Unlinked same-sentence entity pairs are weak negatives because annotation absence is not universal proof that a relation is false.",
            "The lexical entity-type learner, UD/POS/morphology and optional WordNet are evidence sources, not a complete semantic ontology.",
            "A hypothesis is not inserted into a knowledge graph or upgraded to fact status by this benchmark.",
            "Synthetic v1.8 graph results and this natural-text benchmark are reported separately.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--test-ood", type=Path, required=True)
    parser.add_argument("--ud-train", type=Path, required=True)
    parser.add_argument("--wordnet", type=Path, default=None)
    parser.add_argument("--min-validation-precision", type=float, default=0.90)
    parser.add_argument("--min-validation-recall", type=float, default=0.70)
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/wise_v18_scier_connection_report.json"),
    )
    args = parser.parse_args()
    report = run(
        args.train, args.validation, args.test, args.test_ood,
        args.ud_train, args.wordnet,
        args.min_validation_precision, args.min_validation_recall,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "schema": report["schema"],
        "documents": report["source"]["document_separation"],
        "grounding": report["grounding"],
        "role_learning_summary": report["participant_role_learning"]["summary"],
        "composition_summary": report["two_edge_composition"]["summary"],
        "unseen_ood_relation_labels": report["unseen_ood_relation_labels"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
