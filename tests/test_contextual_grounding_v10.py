from __future__ import annotations

import subprocess
import sys

import pytest

from wise_n.contextual_grounding_v10 import ContextualLexicon, ParseError
from wise_n.data import make_world
from wise_n.system_v10 import WISENContextual


def training_rows():
    rows = []
    aliases = {
        "attr:blue": ["blue", "cobalt", "azure", "cerulean"],
        "attr:red": ["red", "crimson", "scarlet"],
        "attr:green": ["green", "jade", "emerald"],
        "attr:silver": ["silver", "metallic", "chrome"],
        "type:stone": ["stone", "rock", "boulder", "pebble"],
        "type:tree": ["tree", "oak", "cedar"],
        "type:device": ["device", "machine"],
        "type:guardian": ["guardian", "sentinel"],
        "type:tower": ["tower", "spire"],
        "rel:connected_to": ["connected", "touching", "linked", "joined"],
        "rel:protected_by": ["protected", "guarded", "shielding", "shielded"],
        "rel:adjacent_to": ["adjacent", "beside", "near"],
    }
    for label, words in aliases.items():
        for word in words:
            rows.extend([(word, label, "known example of " + word)] * 2)
    # New vocabulary is learned from small, explicit examples, not added to an ontology.
    rows.extend([
        ("glimmerstone", "type:stone", "The glimmerstone was a hard mineral rock."),
        ("glimmerstone", "type:stone", "A glimmerstone is a small stone found outdoors."),
        ("ceruleaf", "attr:blue", "The ceruleaf colour looked blue in daylight."),
        ("ceruleaf", "attr:blue", "A ceruleaf object has a blue surface."),
        ("snarled", "rel:connected_to", "The cable snarled around the post and joined it."),
        ("snarled", "rel:connected_to", "The branches snarled together and became connected."),
    ])
    return rows


@pytest.fixture()
def lexicon():
    return ContextualLexicon(training_rows(), min_support=2)


def test_context_resolves_two_meanings_of_the_same_word():
    rows = [
        ("bank", "type:riverbank", "The river bank flooded after heavy rain."),
        ("bank", "type:riverbank", "Water from the stream eroded the bank."),
        ("bank", "type:financial_institution", "She deposited money at the bank."),
        ("bank", "type:financial_institution", "The bank approved a loan for her account."),
    ]
    model = ContextualLexicon(rows, min_support=2)
    river = model.resolve("bank", "The bank beside the river was muddy.")
    finance = model.resolve("bank", "She deposited cash at the bank.")
    assert river.label == "type:riverbank"
    assert finance.label == "type:financial_institution"
    assert river.status == finance.status == "context_resolved"


def test_ambiguous_word_without_useful_context_is_rejected():
    rows = [
        ("bank", "type:riverbank", "river bank water shore"),
        ("bank", "type:riverbank", "river bank stream shore"),
        ("bank", "type:financial_institution", "bank money loan account"),
        ("bank", "type:financial_institution", "bank deposit cash account"),
    ]
    model = ContextualLexicon(rows, min_support=2)
    decision = model.resolve("bank", "I walked to the bank.")
    assert decision.label is None
    assert decision.status == "ambiguous_without_context"


def test_incremental_new_vocabulary_maps_to_newly_learned_labels(lexicon):
    assert lexicon.resolve("glimmerstone").label == "type:stone"
    assert lexicon.resolve("ceruleaf").label == "attr:blue"
    assert lexicon.resolve("snarled").label == "rel:connected_to"
    lexicon.add_example("flinder", "type:crystal", "A flinder is a crystal mineral.")
    lexicon.add_example("flinder", "type:crystal", "The mineral flinder is crystalline.")
    assert lexicon.resolve("flinder").label == "type:crystal"
    assert lexicon.resolve("flinder").label == "type:crystal"


def test_unfamiliar_words_are_not_silently_ignored(lexicon):
    with pytest.raises(ParseError, match="unlearned content word"):
        WISENContextual(lexicon).interpret(
            "Count the cobalt stones connected to a crimson tree via quantum"
        )


def test_uncertain_ambiguous_word_does_not_get_guessed():
    rows = training_rows() + [
        ("light", "attr:bright", "A bright lamp lit the dark room."),
        ("light", "attr:bright", "The lamp gave bright illumination."),
        ("light", "type:aircraft", "The light aircraft flew above the runway."),
        ("light", "type:aircraft", "A small aircraft flew through the sky."),
    ]
    model = ContextualLexicon(rows, min_support=2)
    system = WISENContextual(model)
    # "light" has no clear lexical context in this deliberately incomplete phrase.
    with pytest.raises(ParseError, match="ambiguous"):
        system.interpret("count light")


def test_paraphrase_robustness_on_human_written_instructions(lexicon):
    system = WISENContextual(lexicon)
    cases = [
        (
            "Count the cobalt boulders touching crimson oaks.",
            {"schema": "WISE.ConceptQuery.v1", "action": "count",
             "select": {"type": "stone", "attribute": "blue"},
             "where_all": [{"relation": "connected_to", "target_type": "tree",
                            "target_attribute": "red"}]},
        ),
        (
            "How many blue stones are linked to red trees?",
            {"schema": "WISE.ConceptQuery.v1", "action": "count",
             "select": {"type": "stone", "attribute": "blue"},
             "where_all": [{"relation": "connected_to", "target_type": "tree",
                            "target_attribute": "red"}]},
        ),
        (
            "Find every scarlet oak adjacent to a jade machine.",
            {"schema": "WISE.ConceptQuery.v1", "action": "list",
             "select": {"type": "tree", "attribute": "red"},
             "where_all": [{"relation": "adjacent_to", "target_type": "device",
                            "target_attribute": "green"}]},
        ),
        (
            "Show me blue pebbles that are joined with red cedars.",
            {"schema": "WISE.ConceptQuery.v1", "action": "list",
             "select": {"type": "stone", "attribute": "blue"},
             "where_all": [{"relation": "connected_to", "target_type": "tree",
                            "target_attribute": "red"}]},
        ),
        (
            "Are there silver sentinels shielding green towers?",
            {"schema": "WISE.ConceptQuery.v1", "action": "exists",
             "select": {"type": "guardian", "attribute": "silver"},
             "where_all": [{"relation": "protected_by", "target_type": "tower",
                            "target_attribute": "green"}]},
        ),
        (
            "List green devices beside silver guardians.",
            {"schema": "WISE.ConceptQuery.v1", "action": "list",
             "select": {"type": "device", "attribute": "green"},
             "where_all": [{"relation": "adjacent_to", "target_type": "guardian",
                            "target_attribute": "silver"}]},
        ),
        (
            "Count the ceruleaf glimmerstones snarled to a scarlet oak.",
            {"schema": "WISE.ConceptQuery.v1", "action": "count",
             "select": {"type": "stone", "attribute": "blue"},
             "where_all": [{"relation": "connected_to", "target_type": "tree",
                            "target_attribute": "red"}]},
        ),
        (
            "How many cobalt stones are there?",
            {"schema": "WISE.ConceptQuery.v1", "action": "count",
             "select": {"type": "stone", "attribute": "blue"},
             "where_all": []},
        ),
    ]
    for sentence, expected in cases:
        assert system.interpret(sentence).to_task_ir() == expected, sentence


def test_contextual_solver_keeps_independent_answer_verification(lexicon):
    import random

    rng = random.Random(42)
    world = make_world(rng)
    system = WISENContextual(lexicon)
    result = system.solve("Count the cobalt stones touching crimson oaks.", world)
    assert result.verified
    assert result.answer == world.evaluate(system.interpret(
        "Count the cobalt stones touching crimson oaks."
    ))


def test_symbolic_contextual_route_does_not_import_numpy():
    code = (
        "import sys; "
        "from wise_n.contextual_grounding_v10 import ContextualLexicon; "
        "from wise_n.system_v10 import WISENContextual; "
        "m=ContextualLexicon(); "
        "assert m.parameter_count == 0; "
        "assert 'numpy' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_contextual_sense_resolution_is_used_by_taskir_parser():
    rows = training_rows() + [
        ("bank", "type:riverbank", "The river bank flooded after heavy rain."),
        ("bank", "type:riverbank", "Water from the stream eroded the bank."),
        ("bank", "type:financial_institution", "She deposited money at the bank."),
        ("bank", "type:financial_institution", "The bank approved a loan for her account."),
    ]
    model = ContextualLexicon(rows, min_support=2)
    query = WISENContextual(model).interpret(
        "Count the blue bank beside red trees by the river."
    )
    assert query.base_type == "riverbank"
    assert query.base_attribute == "blue"
