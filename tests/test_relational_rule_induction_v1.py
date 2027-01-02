import pytest

from wise_n.relational_rule_induction_v1 import (
    LearnedConjunction, RelationalFeature, learn_conjunction,
)
from wise_n.world import Edge, Node, World


def sample_world():
    return World(
        nodes=(
            Node("lab-a", "lab", frozenset({"secure"})),
            Node("lab-b", "lab", frozenset({"secure"})),
            Node("lab-c", "lab", frozenset({"secure"})),
            Node("sensor-a", "sensor", frozenset({"active"})),
            Node("sensor-b", "sensor", frozenset({"offline"})),
        ),
        edges=(
            Edge("lab-a", "connected_to", "sensor-a"),
            Edge("lab-b", "connected_to", "sensor-b"),
            Edge("lab-c", "connected_to", "sensor-a"),
        ),
    )


def test_learns_minimal_relational_rule_from_positive_and_negative_examples():
    world = sample_world()
    result = learn_conjunction(
        world,
        {"lab-a": True, "lab-b": False, "lab-c": True},
        max_path_depth=1,
    )
    assert result.status == "found"
    assert result.rule is not None
    assert result.rule.matches(world, "lab-a")
    assert not result.rule.matches(world, "lab-b")
    assert result.rule.matches(world, "lab-c")


def test_rule_generalizes_to_a_new_matching_node():
    world = sample_world()
    result = learn_conjunction(
        world,
        {"lab-a": True, "lab-b": False, "lab-c": True},
        max_path_depth=1,
    )
    expanded = World(
        nodes=world.nodes + (
            Node("lab-d", "lab", frozenset({"secure"})),
            Node("sensor-d", "sensor", frozenset({"active"})),
        ),
        edges=world.edges + (Edge("lab-d", "connected_to", "sensor-d"),),
    )
    assert result.rule is not None
    assert result.rule.matches(expanded, "lab-d")


def test_requires_both_positive_and_negative_examples():
    world = sample_world()
    with pytest.raises(ValueError, match="both positive and negative"):
        learn_conjunction(world, {"lab-a": True})


def test_rejects_unknown_ids_and_non_boolean_labels():
    world = sample_world()
    with pytest.raises(ValueError, match="must exist"):
        learn_conjunction(world, {"missing": True, "lab-b": False})
    with pytest.raises(TypeError, match="booleans"):
        learn_conjunction(world, {"lab-a": 1, "lab-b": False})


def test_bounds_feature_vocabulary_and_search():
    world = sample_world()
    result = learn_conjunction(
        world, {"lab-a": True, "lab-b": False, "lab-c": True},
        max_path_depth=3, max_features=1,
    )
    assert result.status == "truncated"
    assert result.truncated


def test_rejects_invalid_world_edges():
    world = World(
        nodes=(Node("lab", "lab", frozenset({"secure"})),),
        edges=(Edge("lab", "connected_to", "missing"),),
    )
    with pytest.raises(ValueError, match="existing nodes"):
        learn_conjunction(world, {"lab": True, "other": False})


def test_feature_matching_handles_cycles_with_bounded_paths():
    world = World(
        nodes=(
            Node("a", "lab", frozenset({"secure"})),
            Node("b", "sensor", frozenset({"active"})),
        ),
        edges=(Edge("a", "to", "b"), Edge("b", "back", "a")),
    )
    feature = RelationalFeature(("to", "back"), "lab", "secure")
    assert feature.matches(world, "a")
