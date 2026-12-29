from __future__ import annotations

from dataclasses import replace

import pytest

from wise_n.induction import ConceptInductionError
from wise_n.robust_induction_v06 import (
    LogicExpression,
    PathConceptInducer,
    PathDecisionTree,
    PathPattern,
    PathStep,
    RelationalConceptLibrary,
    SignedPathPredicate,
    binary_metrics,
    collect_path_vocabulary,
    enumerate_path_patterns,
    path_exists,
)
from wise_n.robust_data_v06 import (
    ALPHA,
    BETA,
    BLOCKER,
    make_component_dataset,
    make_heldout_composition_dataset,
)


def train_components(seed: int = 10):
    datasets = {
        name: make_component_dataset(name, positives=48, negatives=48, seed=seed + index * 1000)
        for index, name in enumerate(("alpha", "beta", "blocker"))
    }
    inducer = PathConceptInducer(max_depth=3)
    concepts = {name: inducer.induce(name, data) for name, data in datasets.items()}
    return datasets, concepts


def test_induces_three_hop_path_from_labeled_examples_without_rule_input():
    data = make_component_dataset("alpha", positives=32, negatives=32, seed=101)
    learned = PathConceptInducer(max_depth=3).induce("learned_alpha", data)
    assert learned.root_type == "device"
    assert learned.root_attribute == "green"
    assert len(learned.predicates) == 1
    assert learned.predicates[0] == SignedPathPredicate(ALPHA, negated=False)
    assert learned.training_accuracy == 1.0


def test_inducer_can_learn_a_negated_path_predicate():
    data = make_component_dataset("blocker", positives=32, negatives=32, seed=102)
    inverted = [replace(item, positive=not item.positive) for item in data]
    learned = PathConceptInducer(max_depth=3).induce("absence_of_blocker", inverted)
    assert learned.predicates == (SignedPathPredicate(BLOCKER, negated=True),)
    assert all(learned.matches(item.world, item.node_id) == item.positive for item in inverted)


def test_path_evaluator_handles_depth_three_and_rejects_wrong_intermediate_type():
    data = make_component_dataset("alpha", positives=8, negatives=8, seed=103)
    positive = next(item for item in data if item.positive)
    assert path_exists(positive.world, positive.node_id, ALPHA)
    assert ALPHA in enumerate_path_patterns(positive.world, positive.node_id, max_depth=3)
    wrong = PathPattern((
        PathStep("connected_to", "stone", "red"),
        PathStep("protected_by", "guardian", "silver"),
    ))
    assert not path_exists(positive.world, positive.node_id, wrong)


def test_composes_disjunction_and_negation_without_combined_training_labels():
    datasets, concepts = train_components(seed=104)
    library = RelationalConceptLibrary()
    for concept in concepts.values():
        library.add(concept)
    expression = library.all_of(
        library.any_of("alpha", "beta"),
        library.negate("blocker"),
    )
    heldout = make_heldout_composition_dataset(repetitions_per_state=20, seed=105)
    predictions = [expression.matches(item.world, item.node_id) for item in heldout]
    expected = [item.positive for item in heldout]
    metrics = binary_metrics(expected, predictions)
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert sum(len(rows) for rows in datasets.values()) == 288
    assert metrics["examples"] == len(heldout)


def test_decision_tree_component_baseline_uses_same_independent_component_labels():
    datasets, _ = train_components(seed=106)
    all_training = [item for rows in datasets.values() for item in rows]
    vocabulary = collect_path_vocabulary(all_training, max_depth=3)
    trees = {
        name: PathDecisionTree(max_depth=4, min_samples_leaf=2).fit(rows, vocabulary)
        for name, rows in datasets.items()
    }
    heldout = make_heldout_composition_dataset(repetitions_per_state=16, seed=107)
    predictions = [
        (
            trees["alpha"].predict(item.world, item.node_id)
            or trees["beta"].predict(item.world, item.node_id)
        )
        and not trees["blocker"].predict(item.world, item.node_id)
        for item in heldout
    ]
    metrics = binary_metrics([item.positive for item in heldout], predictions)
    assert metrics["accuracy"] == 1.0
    assert metrics["examples"] == len(heldout)


def test_missing_component_names_and_invalid_boolean_nodes_fail_explicitly():
    library = RelationalConceptLibrary()
    with pytest.raises(ConceptInductionError):
        library.negate("does_not_exist")
    with pytest.raises(ValueError):
        LogicExpression("or", children=())


def test_inducer_rejects_positive_examples_with_conflicting_root_types():
    data = make_component_dataset("alpha", positives=8, negatives=8, seed=108)
    positives = [item for item in data if item.positive]
    altered = []
    for index, item in enumerate(positives):
        if index % 2 == 0:
            nodes = list(item.world.nodes)
            nodes[0] = replace(nodes[0], kind="vehicle")
            altered.append(replace(item, world=replace(item.world, nodes=tuple(nodes))))
        else:
            altered.append(item)
    negatives = [item for item in data if not item.positive]
    with pytest.raises(ConceptInductionError):
        PathConceptInducer().induce("conflict", altered + negatives)
