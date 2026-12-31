from __future__ import annotations

import random

import pytest

from wise_n.data import make_random_query, make_world
from wise_n.robust_data_v06 import make_heldout_composition_dataset
from wise_n.rules_bridge import answer_with_rules, world_facts
from wise_n.rules_engine import BudgetExceeded, RuleError, Rulebook, UnknownSymbol, parse_facts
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


def test_planner_caps_all_discovered_states_and_reports_frontier():
    book = Rulebook("""
        action spawn(X, Y) when seed(X), option(X, Y)
          add seed(Y), goal(Y).
    """)
    facts = {("seed", "root")}
    facts.update(("option", "root", f"c{i:03d}") for i in range(100))
    result = book.plan("goal(c099)", facts, max_states=5)
    assert result.status == "budget"
    assert result.states_generated == 5
    assert result.states_expanded <= 5


def test_explain_does_not_treat_negation_as_positive_proof():
    book = Rulebook("p(a).")
    lines = book.explain("not p(a)")
    assert len(lines) == 1
    assert "not satisfied" in lines[0]
    assert not any("[fact]" in line for line in lines)
    with pytest.raises(RuleError):
        book.explain("p(a), p(b)")


def test_find_rejects_unbound_variables_inside_negation():
    book = Rulebook("""
        person(ann).
        blocked(ann).
        answer(X) :- person(X).
        blocked(X) :- person(X).
    """)
    with pytest.raises(RuleError, match="unbound variables"):
        book.find("answer(X), not blocked(Y)")


def test_closed_predicate_answers_negative_query_consistently():
    book = Rulebook("closed locked/1.")
    assert book.ask("locked(door)") == "no"
    assert book.ask("-locked(door)") == "yes"


def test_infer_rejects_malformed_and_over_budget_input_facts():
    book = Rulebook("known(X) :- seed(X).", max_facts=2)
    with pytest.raises(RuleError):
        book.infer({("seed",)})
    with pytest.raises(BudgetExceeded):
        book.infer({("seed", "a"), ("seed", "b"), ("seed", "c")})


def test_rule_pack_loader_rejects_path_traversal():
    with pytest.raises(RuleError):
        Rulebook.load("../README")


def test_rulebook_rejects_actions_with_contradictory_effects():
    with pytest.raises(RuleError, match="adds and deletes the same fact"):
        Rulebook("action set(A) when seed(A) add ready(A) del ready(A).")
    with pytest.raises(RuleError, match="contradictory"):
        Rulebook("action set(A) when seed(A) add ready(A), -ready(A).")


def test_household_unlock_requires_an_agent():
    book = Rulebook.load("space", "household")
    facts = parse_facts("""
        at(box, hall). holding(box, key). key_for(key, door).
        joins(door, hall, kitchen). locked(door).
    """)
    result = book.plan("passable(hall, kitchen)", facts, max_states=50)
    assert result.status == "impossible"


def test_rule_inference_has_a_hard_join_work_budget():
    book = Rulebook(
        "joined(X, Y) :- left(X), right(Y).",
        max_facts=20,
        max_rule_matches=2,
    )
    facts = parse_facts("left(a). left(b). right(c). right(d).")
    with pytest.raises(BudgetExceeded, match="rule matches"):
        book.infer(facts)


def test_query_results_have_a_hard_match_budget():
    book = Rulebook("closed item/1.", max_rule_matches=2)
    facts = {("item", "a"), ("item", "b"), ("item", "c")}
    with pytest.raises(BudgetExceeded, match="query matches"):
        book.find("item(X)", facts)


def test_action_matching_budget_returns_plan_budget_status():
    book = Rulebook(
        """
        action spawn(X, Y) when seed(X), option(X, Y) add goal(Y).
        """,
        max_rule_matches=2,
    )
    facts = {("seed", "root")}
    facts.update(("option", "root", f"c{i}") for i in range(5))
    result = book.plan("goal(c4)", facts, max_states=20)
    assert result.status == "budget"
    assert 1 <= result.states_generated <= 3
