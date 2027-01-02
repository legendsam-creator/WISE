import pytest

from wise_n.relational_rule_induction_v1 import (
    LearnedConjunction, RelationalFeature, learn_conjunction,
)
from wise_n.world import Edge, Node, World
from wise_n.unified import WorldTaskExecutor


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
    feature = RelationalFeature((("to", "sensor", "active"), ("back", "lab", "secure")))
    assert LearnedConjunction("lab", "secure", (feature,)).matches(world, "a")



def test_every_path_step_enforces_its_target_type_and_attribute():
    world = World(
        nodes=(
            Node("root", "lab", frozenset({"secure"})),
            Node("middle", "bridge", frozenset({"open"})),
            Node("end", "sensor", frozenset({"active"})),
        ),
        edges=(Edge("root", "first", "middle"), Edge("middle", "second", "end")),
    )
    valid = RelationalFeature((
        ("first", "bridge", "open"),
        ("second", "sensor", "active"),
    ))
    invalid_intermediate = RelationalFeature((
        ("first", "sensor", "active"),
        ("second", "sensor", "active"),
    ))
    assert LearnedConjunction("lab", "secure", (valid,)).matches(world, "root")
    assert not LearnedConjunction("lab", "secure", (invalid_intermediate,)).matches(world, "root")


def test_path_state_expansion_has_an_independent_bound():
    nodes = [Node(f"root-{i}", "root", frozenset({"candidate"})) for i in range(30)]
    nodes += [Node(f"target-{i}", "target", frozenset({"active"})) for i in range(30)]
    edges = [Edge(f"root-{i}", "links", f"target-{i}") for i in range(30)]
    world = World(tuple(nodes), tuple(edges))
    result = learn_conjunction(
        world,
        {"root-0": True, "root-1": False},
        max_path_depth=1,
        max_features=2,
    )
    assert result.status == "truncated"
    assert result.truncated



def test_learned_rule_exports_to_existing_symbolic_rule_contract():
    world = sample_world()
    result = learn_conjunction(
        world, {"lab-a": True, "lab-b": False, "lab-c": True},
        max_path_depth=1,
    )
    assert result.rule is not None
    frame = result.rule.to_semantic_frame(
        name="labs-connected-to-active-sensors",
        source="relational-rule-induction-test",
        confidence=0.95,
    )
    receipt = WorldTaskExecutor().execute(frame, world)
    assert receipt.verified
    assert receipt.answer == ["lab-a", "lab-c"]


def test_root_only_rule_is_exportable_when_root_attributes_separate_examples():
    world = World(
        nodes=(
            Node("positive", "lab", frozenset({"secure"})),
            Node("negative", "lab", frozenset({"open"})),
        ),
        edges=(),
    )
    result = learn_conjunction(world, {"positive": True, "negative": False})
    assert result.status == "found"
    assert result.rule is not None
    assert result.rule.features == ()
    frame = result.rule.to_semantic_frame(name="secure-labs", source="root-only-test")
    receipt = WorldTaskExecutor().execute(frame, world)
    assert receipt.verified
    assert receipt.answer == ["positive"]


def test_relational_rule_depth_cannot_exceed_export_contract():
    world = sample_world()
    with pytest.raises(ValueError, match="SymbolicRule contract"):
        learn_conjunction(
            world, {"lab-a": True, "lab-b": False, "lab-c": True},
            max_path_depth=4,
        )



def test_learned_conjunction_rejects_invalid_structure():
    with pytest.raises(ValueError, match="root_type"):
        LearnedConjunction("", "secure", ())
    with pytest.raises(TypeError, match="tuple of RelationalFeature"):
        LearnedConjunction("lab", "secure", [RelationalFeature((), "lab", "secure")])



def test_multihop_learned_rule_exports_and_verifies_through_symbolic_rule_executor():
    world = World(
        nodes=(
            Node("lab-a", "lab", frozenset({"secure"})),
            Node("lab-b", "lab", frozenset({"secure"})),
            Node("lab-c", "lab", frozenset({"secure"})),
            Node("bridge-a", "bridge", frozenset({"open"})),
            Node("bridge-b", "bridge", frozenset({"open"})),
            Node("bridge-c", "bridge", frozenset({"open"})),
            Node("sensor-a", "sensor", frozenset({"active"})),
            Node("sensor-b", "sensor", frozenset({"offline"})),
            Node("sensor-c", "sensor", frozenset({"active"})),
        ),
        edges=(
            Edge("lab-a", "has_bridge", "bridge-a"),
            Edge("bridge-a", "connected_to", "sensor-a"),
            Edge("lab-b", "has_bridge", "bridge-b"),
            Edge("bridge-b", "connected_to", "sensor-b"),
            Edge("lab-c", "has_bridge", "bridge-c"),
            Edge("bridge-c", "connected_to", "sensor-c"),
        ),
    )
    learned = learn_conjunction(
        world,
        {"lab-a": True, "lab-b": False, "lab-c": True},
        max_path_depth=2,
    )
    assert learned.status == "found"
    assert learned.rule is not None
    assert any(len(feature.path) == 2 for feature in learned.rule.features)
    frame = learned.rule.to_semantic_frame(
        name="labs-with-active-sensors-through-bridges",
        source="multihop-relational-induction-test",
    )
    receipt = WorldTaskExecutor().execute(frame, world)
    assert receipt.verified
    assert receipt.answer == ["lab-a", "lab-c"]
