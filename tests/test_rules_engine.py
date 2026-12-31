from __future__ import annotations

import random

import pytest

from wise_n.data import make_random_query, make_world
from wise_n.robust_data_v06 import make_heldout_composition_dataset
from wise_n.rules_bridge import answer_with_rules, world_facts
from wise_n.rules_engine import RuleError, Rulebook, UnknownSymbol, parse_facts
from wise_n.world import reference_evaluate

HOUSE = """
agent(robot). at(robot, hall). hand_free(robot).
joins(d1, hall, kitchen). joins(d2, hall, study). locked(d2).
at(drawer, hall). shut(drawer). in(brass_key, drawer). portable(brass_key). key_for(brass_key, d2).
at(kettle, kitchen). portable(kettle). vessel(kettle). kettle(kettle). empty(kettle).
at(cup, kitchen). portable(cup). vessel(cup). cup(cup). empty(cup).
at(bag, kitchen). portable(bag). teabag(bag).
at(tap, kitchen). tap(tap). at(stove, kitchen). stove(stove).
"""


@pytest.fixture(scope="module")
def book():
    return Rulebook.load()


def test_three_valued_answers_and_exceptions(book):
    facts = parse_facts("kind(tweety, bird). kind(pingu, penguin). kind(rex, animal).")
    assert book.ask("flies(tweety)", facts) == "yes"
    assert book.ask("flies(pingu)", facts) == "no"
    assert book.ask("flies(rex)", facts) == "unknown"
    assert book.ask("needs(pingu, water)", facts) == "yes"


def test_unknown_words_are_refused(book):
    with pytest.raises(UnknownSymbol):
        book.ask("photosynthesises(tweety)")
    with pytest.raises(UnknownSymbol):
        book.infer({("radioactive", "cup")})


def test_explanation_names_rules_and_facts(book):
    lines = book.explain("needs(pingu, water)", parse_facts("kind(pingu, penguin)."))
    assert any("kind(pingu, penguin)" in line and "[fact]" in line for line in lines)
    assert any("alive(X)" in line for line in lines)


def test_shared_neighbour_and_recursion():
    book = Rulebook("""
        pair(A, B) :- likes(A, C), likes(B, C), A != B.
        path(A, B) :- step(A, B).
        path(A, C) :- path(A, B), step(B, C).
    """)
    assert book.find("pair(ann, X)", parse_facts("likes(ann, tea). likes(bo, tea). likes(cy, rum).")) == [{"X": "bo"}]
    chain = parse_facts("step(a, b). step(b, c). step(c, d).")
    assert book.ask("path(a, d)", chain) == "yes"
    assert book.ask("path(d, a)", chain) == "unknown"


@pytest.mark.parametrize("text", [
    "p(X) :- not q(X).",                      # unbound under not
    "p(X) :- r(X), not q(X). q(X) :- r(X), not p(X).",  # circular negation
    "p(X) :- q(X). p(a, b).",                 # inconsistent arity
    "d(X) :- b(X). action a(X) when b(X) add d(X).",    # edits a derived fact
])
def test_unsafe_rules_are_rejected(text):
    with pytest.raises(RuleError):
        Rulebook(text)


@pytest.mark.parametrize("shortest", [True, False])
def test_plan_combines_separate_rule_files(book, shortest):
    plan = book.plan("served(study)", parse_facts(HOUSE), shortest=shortest)
    assert plan.status == "solved"
    assert any(step.startswith("unlock(") for step in plan.steps)
    assert any(step.startswith("brew(") and step.endswith("cup)") for step in plan.steps)


def test_missing_rule_is_named():
    book = Rulebook("shiny(X) :- washed(X). ready(X) :- shiny(X). thing(cup).")
    plan = book.plan("ready(cup)", set())
    assert plan.status == "missing_rule" and plan.missing == ("washed",)


def test_impossible_and_budget_are_different(book):
    stuck = parse_facts("agent(robot). at(robot, hall). joins(d2, hall, study). locked(d2).")
    assert book.plan("at(robot, study)", stuck).status == "impossible"
    assert book.plan("served(study)", parse_facts(HOUSE), max_states=3).status == "budget"


def test_rules_agree_with_existing_evaluator():
    rng = random.Random(7)
    for _ in range(300):
        query, world = make_random_query(rng, 1, 3), make_world(rng, nodes_per_type=4)
        assert answer_with_rules(world, query) == reference_evaluate(world, query)


def test_saved_concepts_need_no_training():
    book = Rulebook.load("wise_concepts")
    for item in make_heldout_composition_dataset(repetitions_per_state=20, seed=4242):
        store = book.infer(world_facts(item.world))
        assert (("accepted", item.node_id) in store.facts) == item.positive
