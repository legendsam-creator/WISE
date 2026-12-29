from __future__ import annotations

import pytest

from wise_n.induction import ConceptInductionError, Literal
from wise_n.induction_data import TargetSpecification
from wise_n.robust_data import build_partial_example, make_partial_dataset
from wise_n.robust_induction import (
    NoiseRobustInducer,
    PartiallyObservedExample,
    TernaryDecisionTree,
    evaluate_predictions,
)
from wise_n.world import Node, World


def make_spec():
    return TargetSpecification(
        root_type="device",
        root_attribute="green",
        required_edges=(
            Literal.outgoing_relation("connected_to", "tree", "red"),
            Literal.outgoing_relation("protected_by", "guardian", "silver"),
        ),
    )


def test_recovers_rule_with_noisy_labels_missing_labels_and_partial_evidence():
    spec = make_spec()
    samples = make_partial_dataset(
        spec,
        positives=80,
        negatives_per_literal=20,
        seed=502,
        evidence_missing_rate=0.12,
        label_noise_rate=0.05,
        label_missing_rate=0.10,
    )
    concept = NoiseRobustInducer().induce("robust_target", samples)
    assert set(concept.literals) == set(spec.as_concept().literals)
    assert concept.training_balanced_accuracy > 0.75
    assert concept.training_coverage > 0.70


def test_unobserved_required_relation_produces_abstention_not_false():
    spec = make_spec()
    clean = make_partial_dataset(spec, positives=80, negatives_per_literal=20, seed=503)
    concept = NoiseRobustInducer().induce("target", clean)
    partial_positive = build_partial_example(
        spec,
        seed=801,
        evidence_missing_rate=1.0,
    )
    assert partial_positive.label is True
    assert concept.predict(partial_positive) is None


def test_unlabeled_examples_do_not_count_as_positive_or_negative():
    spec = make_spec()
    samples = make_partial_dataset(
        spec,
        positives=24,
        negatives_per_literal=8,
        seed=504,
        label_missing_rate=1.0,
    )
    with pytest.raises(ConceptInductionError):
        NoiseRobustInducer().induce("no_labels", samples)


def test_unknown_evidence_is_distinct_from_a_known_absent_relation():
    literal = Literal.outgoing_relation("connected_to", "tree", "red")
    world = World(nodes=(Node("root", "device", frozenset({"green"})),), edges=())
    known_absent = PartiallyObservedExample(world, "root", False)
    unknown = PartiallyObservedExample(
        world, "root", False, unknown_relations=frozenset({"connected_to"})
    )
    assert known_absent.literal_state(literal) is False
    assert unknown.literal_state(literal) is None


def test_decision_tree_baseline_uses_same_partial_training_examples():
    spec = make_spec()
    train = make_partial_dataset(
        spec,
        positives=60,
        negatives_per_literal=15,
        seed=505,
        evidence_missing_rate=0.10,
        label_noise_rate=0.05,
        label_missing_rate=0.10,
    )
    test = make_partial_dataset(
        spec,
        positives=30,
        negatives_per_literal=8,
        seed=506,
        shifted_environment=True,
        evidence_missing_rate=0.15,
    )
    tree = TernaryDecisionTree().fit(train)
    metrics = evaluate_predictions(test, tree.predict)
    assert metrics["examples"] > 0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert 0.0 <= metrics["coverage"] <= 1.0


def test_robust_inducer_and_tree_report_clean_shifted_accuracy():
    spec = make_spec()
    train = make_partial_dataset(
        spec,
        positives=80,
        negatives_per_literal=20,
        seed=507,
        evidence_missing_rate=0.10,
        label_noise_rate=0.05,
        label_missing_rate=0.10,
    )
    test = make_partial_dataset(
        spec,
        positives=50,
        negatives_per_literal=12,
        seed=508,
        shifted_environment=True,
    )
    concept = NoiseRobustInducer().induce("robust", train)
    tree = TernaryDecisionTree().fit(train)
    robust_metrics = evaluate_predictions(test, concept.predict)
    tree_metrics = evaluate_predictions(test, tree.predict)
    assert robust_metrics["examples"] == tree_metrics["examples"]
