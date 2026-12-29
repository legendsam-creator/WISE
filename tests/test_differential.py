from __future__ import annotations

import random

from wise_n.data import make_examples, make_world
from wise_n.grounder import TinyLexicalGrounder
from wise_n.system import WISENCompositional
from wise_n.world import reference_evaluate


def test_2000_random_worlds_match_independent_reference():
    model = WISENCompositional(TinyLexicalGrounder.train())
    examples = make_examples(2000, seed=1337, min_constraints=1, max_constraints=4)
    for ex in examples:
        parsed = model.interpret(ex.text)
        assert parsed == ex.query
        assert ex.world.evaluate(parsed) == reference_evaluate(ex.world, parsed)


def test_nested_concept_evaluator_matches_independent_reference():
    from wise_n.composition import ConceptQuery, RelationConstraint
    model = WISENCompositional(TinyLexicalGrounder.train())
    nested = RelationConstraint(
        "protected_by", "guardian", "silver",
        (RelationConstraint("connected_to", "stone", "blue"),),
    )
    query = ConceptQuery(
        "count", "device", "green",
        (RelationConstraint("adjacent_to", "tree", "red", (nested,)),),
    )
    rng = random.Random(2026)
    for _ in range(250):
        world = make_world(rng)
        assert world.evaluate(query) == reference_evaluate(world, query)


def test_grounder_save_load_round_trip(tmp_path):
    model = TinyLexicalGrounder.train()
    path = tmp_path / "grounder.npz"
    model.save(path)
    restored = TinyLexicalGrounder.load(path)
    assert restored.parameter_count == model.parameter_count
    for token in ("azure", "scarlet", "emerald", "boulder", "sentinel", "guarded"):
        assert restored.predict_token(token)[0] == model.predict_token(token)[0]
