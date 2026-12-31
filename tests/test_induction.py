from __future__ import annotations

import random

import pytest

from wise_n.induction import (
    ConceptInducer,
    ConceptInductionError,
    ConceptLibrary,
    LabeledExample,
    Literal,
)
from wise_n.induction_data import (
    TargetSpecification,
    make_induction_dataset,
    make_shifted_concept_composition_dataset,
)
from wise_n.world import Edge, Node, World


def make_spec_one():
    return TargetSpecification(
        root_type="device",
        root_attribute="green",
        required_edges=(Literal.outgoing_relation("connected_to", "tree", "red"),),
    )


def make_spec_two():
    return TargetSpecification(
        root_type="device",
        root_attribute="green",
        required_edges=(Literal.outgoing_relation("protected_by", "guardian", "silver"),),
    )


def reference_matches(concept, world, node_id):
    """Independent reference predicate using a different evaluation path."""
    by_id = {item.node_id: item for item in world.nodes}
    node = by_id[node_id]
    for literal in concept.literals:
        if literal.kind == "node_type" and node.kind != literal.value:
            return False
        if literal.kind == "node_attribute" and literal.value not in node.attributes:
            return False
        if literal.kind == "outgoing_relation":
            targets = [
                by_id[edge.target]
                for edge in world.edges
                if edge.source == node_id and edge.relation == literal.value and edge.target in by_id
            ]
            if not any(
                target.kind == literal.target_type
                and literal.target_attribute in target.attributes
                for target in targets
            ):
                return False
    return True


def test_induces_concept_from_positive_and_negative_examples():
    inducer = ConceptInducer()
    spec = make_spec_one()
    samples = make_induction_dataset(spec, positives=48, negatives_per_literal=24, seed=41)
    concept = inducer.induce("unknown_concept", samples)
    assert set(concept.literals) == set(spec.as_concept().literals)
    assert concept.training_accuracy == 1.0
    assert concept.support == 48
    assert concept.counterexamples == 72


def test_concept_composition_works_without_combined_training_examples():
    inducer = ConceptInducer()
    library = ConceptLibrary()
    a_data = make_induction_dataset(make_spec_one(), positives=48, negatives_per_literal=24, seed=42)
    b_data = make_induction_dataset(make_spec_two(), positives=48, negatives_per_literal=24, seed=73)
    a = inducer.induce("concept_alpha", a_data)
    b = inducer.induce("concept_beta", b_data)
    library.add(a)
    library.add(b)
    combined = library.compose("new_concept_gamma", "concept_alpha", "concept_beta")

    expected = {
        Literal.node_type("device"),
        Literal.node_attribute("green"),
        Literal.outgoing_relation("connected_to", "tree", "red"),
        Literal.outgoing_relation("protected_by", "guardian", "silver"),
    }
    assert set(combined.literals) == expected
    assert combined.name == "new_concept_gamma"


def test_composed_concept_transfers_to_shifted_environment():
    inducer = ConceptInducer()
    library = ConceptLibrary()
    library.add(inducer.induce(
        "alpha",
        make_induction_dataset(make_spec_one(), positives=48, negatives_per_literal=24, seed=51),
    ))
    library.add(inducer.induce(
        "beta",
        make_induction_dataset(make_spec_two(), positives=48, negatives_per_literal=24, seed=52),
    ))
    combined = library.compose("composed", "alpha", "beta")
    full_spec = TargetSpecification(
        root_type="device",
        root_attribute="green",
        required_edges=(
            Literal.outgoing_relation("connected_to", "tree", "red"),
            Literal.outgoing_relation("protected_by", "guardian", "silver"),
        ),
    )
    held_out = make_shifted_concept_composition_dataset(
        full_spec, positives=60, negatives_per_literal=35, seed=987654
    )
    correct = 0
    for sample in held_out:
        prediction = combined.matches(sample.world, sample.node_id)
        correct += int(prediction == sample.positive)
        assert prediction == reference_matches(combined, sample.world, sample.node_id)
    assert correct == len(held_out)


def test_induced_concepts_handle_unseen_node_identifiers():
    inducer = ConceptInducer()
    spec = make_spec_one()
    concept = inducer.induce(
        "portable_concept",
        make_induction_dataset(spec, positives=40, negatives_per_literal=20, seed=80),
    )
    held_out = make_induction_dataset(spec, positives=20, negatives_per_literal=10, seed=900001, shifted_environment=True)
    assert all(concept.matches(x.world, x.node_id) == x.positive for x in held_out)
    assert all(x.node_id.startswith("novel_domain_") for x in held_out)


def test_inconsistent_examples_are_rejected():
    world = World(
        nodes=(Node("x", "device", frozenset({"green"})),),
        edges=(),
    )
    samples = [
        LabeledExample(world, "x", True),
        LabeledExample(world, "x", False),
    ]
    with pytest.raises(ConceptInductionError):
        ConceptInducer().induce("contradiction", samples)


def test_missing_positive_or_negative_examples_are_rejected():
    samples = make_induction_dataset(make_spec_one(), positives=10, negatives_per_literal=5, seed=100)
    with pytest.raises(ConceptInductionError):
        ConceptInducer().induce("positive_only", [x for x in samples if x.positive])


def test_composition_rejects_incompatible_root_concepts():
    inducer = ConceptInducer()
    library = ConceptLibrary()
    c1 = inducer.induce("c1", make_induction_dataset(make_spec_one(), 24, 12, seed=1))
    c2_spec = TargetSpecification(
        root_type="tree",
        root_attribute="red",
        required_edges=(Literal.outgoing_relation("connected_to", "stone", "blue"),),
    )
    c2 = inducer.induce("c2", make_induction_dataset(c2_spec, 24, 12, seed=2))
    library.add(c1)
    library.add(c2)
    with pytest.raises(ConceptInductionError):
        library.compose("invalid", "c1", "c2")


def test_composition_deduplicates_shared_root_literals():
    inducer = ConceptInducer()
    library = ConceptLibrary()
    c1 = inducer.induce("c1", make_induction_dataset(make_spec_one(), 24, 12, seed=111))
    c2 = inducer.induce("c2", make_induction_dataset(make_spec_two(), 24, 12, seed=112))
    library.add(c1)
    library.add(c2)
    combined = library.compose("combined", "c1", "c2")
    assert sum(l.kind == "node_type" for l in combined.literals) == 1
    assert sum(l.kind == "node_attribute" for l in combined.literals) == 1
    assert len(combined.literals) == 4
