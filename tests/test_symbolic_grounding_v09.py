from __future__ import annotations

import subprocess
import sys

import pytest

from wise_n.composition import ParseError
from wise_n.data import make_examples, make_world
from wise_n.symbolic_grounding_v09 import SymbolicGrounder
from wise_n.system_v09 import WISENSymbolic


@pytest.fixture(scope="module")
def system():
    grounder = SymbolicGrounder.from_examples(
        SymbolicGrounder.default_training_examples(repeats=2),
        min_support=2,
    )
    return WISENSymbolic(grounder)


def test_learns_word_to_primitive_associations_without_neural_parameters(system):
    lexicon = system.grounder
    aliases = {
        "azure": "attr:blue",
        "scarlet": "attr:red",
        "jade": "attr:green",
        "boulder": "type:stone",
        "sentinel": "type:guardian",
        "touching": "rel:connected_to",
        "shielded": "rel:protected_by",
    }
    for token, expected in aliases.items():
        matches = lexicon.ground(token)
        assert len(matches) == 1
        assert matches[0].label == expected
    assert lexicon.parameter_count == 0
    assert lexicon.vocabulary_size == 61


def test_exact_taskir_from_familiar_words(system):
    query = system.interpret(
        "how many azure boulders touching crimson oaks"
    )
    assert query.action == "count"
    assert query.base_type == "stone"
    assert query.base_attribute == "blue"
    assert len(query.constraints) == 1
    assert query.constraints[0].relation == "connected_to"
    assert query.constraints[0].target_type == "tree"
    assert query.constraints[0].target_attribute == "red"


def test_compositional_generalisation_on_1200_unseen_queries(system):
    examples = make_examples(
        1200, seed=20261230, min_constraints=3, max_constraints=4
    )
    for example in examples:
        parsed = system.interpret(example.text)
        assert parsed.to_task_ir() == example.query.to_task_ir(), example.text
        result = system.solve(example.text, example.world)
        assert result.task_ir == example.query.to_task_ir(), example.text
        assert result.answer == example.expected, example.text
        assert result.verified


def test_parser_supports_all_four_controlled_surface_templates(system):
    examples = make_examples(
        4, seed=1009, min_constraints=3, max_constraints=3
    )
    assert len(examples) == 4
    for example in examples:
        parsed = system.interpret(example.text)
        assert parsed == example.query


def test_plural_forms_are_normalised_conservatively(system):
    query = system.interpret("count blue stones connected to red trees")
    assert query.base_type == "stone"
    assert query.constraints[0].target_type == "tree"


def test_ambiguous_word_is_rejected_instead_of_guessing():
    rows = SymbolicGrounder.default_training_examples(repeats=2)
    rows.extend([("azure", "attr:red")])
    grounder = SymbolicGrounder.from_examples(rows, min_support=2)
    with pytest.raises(ParseError, match="ambiguous primitive"):
        WISENSymbolic(grounder).interpret(
            "count azure stone connected to crimson tree"
        )


def test_unsupported_content_word_is_rejected():
    system = WISENSymbolic(SymbolicGrounder.from_examples(
        SymbolicGrounder.default_training_examples(repeats=2), min_support=2
    ))
    with pytest.raises(ParseError, match="unsupported word"):
        system.interpret(
            "count blue stone connected to red tree through quantum"
        )


def test_unattached_recognised_primitives_are_rejected():
    system = WISENSymbolic(SymbolicGrounder.from_examples(
        SymbolicGrounder.default_training_examples(repeats=2), min_support=2
    ))
    with pytest.raises(ParseError, match="unattached semantic"):
        system.interpret(
            "count blue stone connected to red tree green guardian"
        )


def test_insufficient_support_does_not_create_a_guess():
    grounder = SymbolicGrounder(
        [("azure", "attr:blue")],
        min_support=2,
    )
    assert grounder.ground("azure") == []
    assert grounder.unsupported_tokens_in("azure") == ["azure"]


def test_contradictory_training_order_does_not_change_abstention():
    base = SymbolicGrounder.default_training_examples(repeats=2)
    forward = SymbolicGrounder.from_examples(
        base + [("near", "attr:blue"), ("near", "rel:adjacent_to")],
        min_support=2,
    )
    reverse = SymbolicGrounder.from_examples(
        base + [("near", "rel:adjacent_to"), ("near", "attr:blue")],
        min_support=2,
    )
    assert forward.ambiguous_tokens == reverse.ambiguous_tokens == ("near",)
    with pytest.raises(ParseError, match="ambiguous primitive"):
        WISENSymbolic(forward).interpret(
            "list blue stone near red tree"
        )


def test_legacy_neural_model_is_not_imported_by_symbolic_route():
    code = (
        "import sys; "
        "from wise_n.symbolic_grounding_v09 import SymbolicGrounder; "
        "from wise_n.system_v09 import WISENSymbolic; "
        "assert 'numpy' not in sys.modules; "
        "g=SymbolicGrounder.from_examples(SymbolicGrounder.default_training_examples(2), 2); "
        "assert g.parameter_count == 0; "
        "assert 'numpy' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_symbolic_solver_verifies_against_independent_evaluator(system):
    import random

    rng = random.Random(55)
    text = "list the jade device guarded by the metallic sentinel"
    world = make_world(rng)
    result = system.solve(text, world)
    assert result.verified
    assert result.answer == world.evaluate(system.interpret(text))
