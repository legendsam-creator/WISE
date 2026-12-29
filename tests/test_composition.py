from __future__ import annotations

import random

import pytest

from wise_n.data import make_examples
from wise_n.grounder import TinyLexicalGrounder
from wise_n.system import WISENCompositional


@pytest.fixture(scope="module")
def model():
    return WISENCompositional(TinyLexicalGrounder.train())


def test_grounder_learns_primitive_aliases(model):
    aliases = {
        "azure": "attr:blue",
        "scarlet": "attr:red",
        "boulder": "type:stone",
        "sentinel": "type:guardian",
        "touching": "rel:connected_to",
        "shielded": "rel:protected_by",
    }
    for token, expected in aliases.items():
        got, confidence, _ = model.grounder.predict_token(token)
        assert got == expected
        assert confidence > 0.5


def test_unseen_three_relation_composition(model):
    from wise_n.composition import ConceptQuery, RelationConstraint
    from wise_n.data import make_world, render_query
    rng = random.Random(11)
    query = ConceptQuery("count", "stone", "blue", (
        RelationConstraint("connected_to", "tree", "red"),
        RelationConstraint("protected_by", "guardian", "silver"),
        RelationConstraint("adjacent_to", "tower", "green"),
    ))
    text = render_query(query, rng, variant=0)
    result = model.solve(text, make_world(rng))
    assert result.task_ir == query.to_task_ir()
    assert result.verified


def test_1200_deep_unseen_compositions(model):
    examples = make_examples(1200, seed=8088, min_constraints=3, max_constraints=4)
    for ex in examples:
        result = model.solve(ex.text, ex.world)
        assert result.task_ir == ex.query.to_task_ir(), ex.text
        assert result.answer == ex.expected, ex.text
        assert result.verified


def test_novel_action_composition(model):
    from wise_n.composition import ConceptQuery, RelationConstraint
    from wise_n.data import make_world, render_query
    rng = random.Random(91)
    query = ConceptQuery("exists", "device", "green", (
        RelationConstraint("contains", "tower", "silver"),
        RelationConstraint("supports", "stone", "red"),
        RelationConstraint("above", "tree", "blue"),
    ))
    for variant in range(4):
        text = render_query(query, rng, variant=variant)
        result = model.solve(text, make_world(rng))
        assert result.task_ir == query.to_task_ir()
        assert result.verified


def test_missing_target_rejected(model):
    with pytest.raises(ValueError):
        model.interpret("count blue stones connected")


def test_unrecognized_request_not_silently_accepted(model):
    with pytest.raises(ValueError):
        model.interpret("explain quantum entanglement")


def test_define_and_compose_entirely_new_named_concepts(model):
    """New names are taught at runtime, then composed without retraining."""
    from wise_n.data import make_world
    rng = random.Random(777)
    assert model.define("define flarn as blue stone connected to a red tree") == "flarn"
    assert model.define("define zindle as silver guardian protected by flarn") == "zindle"
    assert model.define("define vext as green device adjacent to zindle") == "vext"
    query = model.interpret("count vexts")
    assert query.base_type == "device"
    assert query.base_attribute == "green"
    assert len(query.constraints) == 1
    assert len(query.constraints[0].target_constraints) == 1
    assert len(query.constraints[0].target_constraints[0].target_constraints) == 1
    for _ in range(100):
        world = make_world(rng)
        result = model.solve("count vexts", world)
        assert result.verified
        assert result.answer == world.evaluate(query)


def test_new_concept_definitions_reject_forward_references(model):
    from wise_n.composition import ParseError
    with pytest.raises(ParseError):
        model.define("define unknown_nested as silver guardian protected by notyetdefined")


def test_definition_query_does_not_ignore_unparsed_modifiers(model):
    from wise_n.composition import ParseError
    model.define("define glarn as blue stone connected to red tree")
    with pytest.raises(ParseError):
        model.interpret("count glarns adjacent to silver towers")
