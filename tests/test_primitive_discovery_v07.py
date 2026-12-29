from __future__ import annotations

import pytest
from dataclasses import replace

from wise_n.robust_induction_v06 import PathConceptInducer
from wise_n.robust_data_v06 import make_component_dataset
from wise_n.primitive_discovery_v07 import (
    OpaqueVocabulary,
    discover_primitive_inventory,
)


def test_inventory_discovers_structural_roles_without_semantic_labels():
    examples = make_component_dataset("alpha", positives=16, negatives=16, seed=701)
    inventory = discover_primitive_inventory(examples)
    assert "device" in inventory.node_types
    assert "connected_to" in inventory.relations
    assert "green" in inventory.attributes
    assert inventory.examples_seen == 32
    assert inventory.total_symbols == (
        len(inventory.node_types) + len(inventory.attributes) + len(inventory.relations)
    )


def test_opaque_renaming_preserves_induced_rule_and_predictions():
    examples = make_component_dataset("alpha", positives=32, negatives=32, seed=702)
    inventory = discover_primitive_inventory(examples)
    opaque = OpaqueVocabulary.from_inventory(inventory, seed=703)
    transformed = opaque.transform_examples(examples)
    original_concept = PathConceptInducer(max_depth=3).induce("alpha", examples)
    opaque_concept = PathConceptInducer(max_depth=3).induce("opaque_alpha", transformed)
    assert original_concept.training_accuracy == opaque_concept.training_accuracy == 1.0
    assert len(original_concept.predicates) == len(opaque_concept.predicates)
    assert all(
        opaque_concept.matches(item.world, item.node_id) == item.positive
        for item in transformed
    )


def test_opaque_vocabulary_is_deterministic_and_seed_sensitive():
    examples = make_component_dataset("beta", positives=8, negatives=8, seed=704)
    inventory = discover_primitive_inventory(examples)
    first = OpaqueVocabulary.from_inventory(inventory, seed=705)
    repeated = OpaqueVocabulary.from_inventory(inventory, seed=705)
    other = OpaqueVocabulary.from_inventory(inventory, seed=706)
    assert first == repeated
    assert first != other


def test_transform_rejects_unseen_symbol_instead_of_silently_mapping_it():
    examples = make_component_dataset("beta", positives=8, negatives=8, seed=707)
    inventory = discover_primitive_inventory(examples)
    opaque = OpaqueVocabulary.from_inventory(inventory, seed=708)
    novel = make_component_dataset("beta", positives=2, negatives=2, seed=709)
    first = novel[0]
    assert first.world.edges
    changed_world = replace(
        first.world,
        edges=(replace(first.world.edges[0], relation="never_seen_relation"),) + first.world.edges[1:],
    )
    changed = [replace(first, world=changed_world)]
    with pytest.raises(ValueError, match="absent from the discovered inventory"):
        opaque.transform_examples(changed)


def test_inventory_rejects_empty_training_data():
    with pytest.raises(ValueError, match="at least one"):
        discover_primitive_inventory([])
