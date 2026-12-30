from __future__ import annotations

from dataclasses import replace

import pytest

from wise_n.agent_v13 import VerifiedMemory
from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.logic_query_v14 import (
    LogicParseError,
    LogicQueryAgent,
    LogicQueryInterpreter,
    LogicQueryPlanner,
    UnsupportedLogicPlan,
    reference_evaluate_logic,
)
from wise_n.semantic_ir import LOGIC_QUERY_SCHEMA, SemanticFrame
from wise_n.world import Edge, Node, World


def _lexicon() -> ContextualLexicon:
    rows = {
        "attr:secure": ["secure", "protected"],
        "attr:active": ["active", "online"],
        "attr:available": ["available", "ready"],
        "attr:offline": ["offline", "disconnected"],
        "attr:powered": ["powered", "energized"],
        "attr:accessible": ["accessible", "reachable"],
        "attr:serviceable": ["serviceable", "maintained"],
        "attr:certified": ["certified", "approved"],
        "type:lab": ["lab", "laboratory", "laboratories"],
        "type:device": ["device", "devices", "machine", "machines"],
        "type:sensor": ["sensor", "sensors"],
        "type:gateway": ["gateway", "gateways"],
        "type:technician": ["technician", "technicians", "engineer", "engineers"],
        "type:classroom": ["classroom", "classrooms"],
        "type:aircraft": ["aircraft", "plane", "planes"],
        "type:engine": ["engine", "engines"],
        "type:hangar": ["hangar", "hangars"],
        "type:runway": ["runway", "runways"],
        "rel:connected_to": ["connected", "linked", "attached"],
        "rel:monitored_by": ["monitored", "observed"],
        "rel:maintained_by": ["serviced", "maintained_by"],
        "rel:located_in": ["located", "housed"],
        "rel:powered_by": ["supplied", "driven"],
        "rel:inspected_by": ["inspected", "checked"],
        "rel:adjacent_to": ["adjacent", "neighboring"],
    }
    examples = []
    for label, surfaces in rows.items():
        for word in surfaces:
            examples.extend([
                (word, label, f"technical glossary definition of {word}"),
                (word, label, f"another independent glossary use of {word}"),
            ])
    return ContextualLexicon(examples, min_support=2)


@pytest.fixture()
def interpreter():
    return LogicQueryInterpreter(_lexicon())


def _campus_world() -> World:
    return World(
        nodes=(
            Node("lab-1", "lab", frozenset({"secure"})),
            Node("lab-2", "lab", frozenset({"secure"})),
            Node("lab-3", "lab", frozenset({"secure"})),
            Node("sensor-1", "sensor", frozenset({"active"})),
            Node("sensor-2", "sensor", frozenset({"offline"})),
            Node("gateway-1", "gateway", frozenset({"secure"})),
            Node("technician-1", "technician", frozenset({"available"})),
            Node("technician-2", "technician", frozenset({"offline"})),
            Node("device-1", "device", frozenset({"powered"})),
        ),
        edges=(
            Edge("lab-1", "connected_to", "sensor-1"),
            Edge("lab-1", "monitored_by", "technician-1"),
            Edge("lab-2", "connected_to", "sensor-2"),
            Edge("lab-2", "monitored_by", "technician-2"),
            Edge("lab-3", "connected_to", "sensor-2"),
            Edge("lab-3", "monitored_by", "technician-1"),
            Edge("device-1", "connected_to", "gateway-1"),
        ),
    )


def _fleet_world() -> World:
    return World(
        nodes=(
            Node("plane-1", "aircraft", frozenset({"serviceable"})),
            Node("plane-2", "aircraft", frozenset({"serviceable"})),
            Node("plane-3", "aircraft", frozenset({"offline"})),
            Node("engine-1", "engine", frozenset({"active"})),
            Node("hangar-1", "hangar", frozenset({"accessible"})),
            Node("technician-1", "technician", frozenset({"certified"})),
            Node("technician-2", "technician", frozenset({"available"})),
            Node("runway-1", "runway", frozenset({"accessible"})),
        ),
        edges=(
            Edge("plane-1", "powered_by", "engine-1"),
            Edge("plane-1", "inspected_by", "technician-1"),
            Edge("plane-1", "located_in", "hangar-1"),
            Edge("plane-2", "powered_by", "engine-1"),
            Edge("plane-2", "located_in", "hangar-1"),
            Edge("plane-3", "located_in", "runway-1"),
        ),
    )


def test_parser_builds_conjunctive_query_without_complete_query_training(interpreter):
    frame = interpreter.interpret(
        "Count secure laboratories linked to active sensors and monitored by available technicians."
    )
    assert frame.task_schema == LOGIC_QUERY_SCHEMA
    assert frame.task["where"] == {
        "all": [
            {"relation": "connected_to", "target_type": "sensor", "target_attribute": "active"},
            {"relation": "monitored_by", "target_type": "technician", "target_attribute": "available"},
        ],
        "any": [],
        "none": [],
    }
    assert frame.executable
    assert frame.evidence


def test_or_is_represented_as_any_instead_of_two_required_conditions(interpreter):
    frame = interpreter.interpret(
        "List powered devices connected to secure gateways or located in available laboratories."
    )
    assert frame.task["where"]["all"] == []
    assert frame.task["where"]["none"] == []
    assert [item["relation"] for item in frame.task["where"]["any"]] == [
        "connected_to", "located_in"
    ]


def test_negation_is_represented_as_none_not_as_a_positive_filter(interpreter):
    frame = interpreter.interpret(
        "Count serviceable aircraft supplied by active engines and not inspected by certified technicians."
    )
    assert len(frame.task["where"]["all"]) == 1
    assert len(frame.task["where"]["none"]) == 1
    assert frame.task["where"]["none"][0] == {
        "relation": "inspected_by",
        "target_type": "technician",
        "target_attribute": "certified",
    }


def test_end_to_end_campus_and_fleet_domains_are_verified(interpreter, tmp_path):
    agent = LogicQueryAgent(
        interpreter,
        memory=VerifiedMemory(tmp_path / "verified-memory.json", max_entries=32),
    )
    campus = agent.solve(
        "Count secure laboratories linked to active sensors or monitored by available technicians.",
        _campus_world(),
    )
    # lab-1 meets both conditions and lab-3 meets the OR's second branch.
    assert campus.answer == campus.expected == 2
    assert campus.verified

    fleet = agent.solve(
        "List serviceable aircraft supplied by active engines and not inspected by certified technicians.",
        _fleet_world(),
    )
    assert fleet.answer == fleet.expected == ["plane-2"]
    assert fleet.verified
    assert agent.memory.entry_count == 2


def test_verified_memory_replays_only_for_same_task_and_world(interpreter, tmp_path):
    memory = VerifiedMemory(tmp_path / "memory.json", max_entries=8)
    instruction = "List serviceable aircraft located in accessible hangars."
    agent = LogicQueryAgent(interpreter, memory=memory)
    first = agent.solve(instruction, _fleet_world())
    second = agent.solve(instruction, _fleet_world())
    assert first.verified and not first.memory_hit
    assert second.verified and second.memory_hit

    changed = World(
        nodes=_fleet_world().nodes,
        edges=_fleet_world().edges + (Edge("plane-2", "located_in", "runway-1"),),
    )
    third = agent.solve(instruction, changed)
    assert third.verified and not third.memory_hit


def test_independent_reference_evaluator_and_fast_planner_agree(interpreter):
    text = "Count secure laboratories linked to active sensors and monitored by available technicians."
    frame = interpreter.interpret(text)
    plan = LogicQueryPlanner().plan(frame, _campus_world())
    fast = LogicQueryPlanner().execute(frame, _campus_world(), plan)
    reference = reference_evaluate_logic(frame, _campus_world())
    assert fast == reference == 1


def test_unknown_content_is_rejected_instead_of_guessed(interpreter):
    with pytest.raises(LogicParseError, match="unlearned content word"):
        interpreter.interpret("Count secure microreactors linked to active sensors.")


def test_ambiguous_mixed_and_or_precedence_is_rejected(interpreter):
    with pytest.raises(LogicParseError, match="mixed AND/OR"):
        interpreter.interpret(
            "Count secure laboratories linked to active sensors and monitored by available technicians or located in accessible classrooms."
        )


def test_semantic_ir_rejects_empty_or_malformed_logic_groups():
    with pytest.raises(ValueError, match="at least one predicate"):
        SemanticFrame(
            task={
                "schema": LOGIC_QUERY_SCHEMA,
                "action": "count",
                "select": {"type": "lab", "attribute": "secure"},
                "where": {"all": [], "any": [], "none": []},
            },
            source="test",
        )
    with pytest.raises(ValueError, match="must be a list"):
        SemanticFrame(
            task={
                "schema": LOGIC_QUERY_SCHEMA,
                "action": "count",
                "select": {"type": "lab", "attribute": "secure"},
                "where": {"all": {}, "any": [], "none": []},
            },
            source="test",
        )


def test_executor_rejects_stale_and_tampered_plans(interpreter):
    frame = interpreter.interpret("Count secure laboratories linked to active sensors.")
    world = _campus_world()
    planner = LogicQueryPlanner()
    plan = planner.plan(frame, world)

    changed_world = World(
        nodes=world.nodes,
        edges=world.edges + (Edge("lab-2", "connected_to", "sensor-1"),),
    )
    with pytest.raises(UnsupportedLogicPlan, match="stale"):
        planner.execute(frame, changed_world, plan)

    altered_step = replace(
        plan.steps[2],
        detail={"predicate": {
            "relation": "monitored_by",
            "target_type": "technician",
            "target_attribute": "available",
        }},
    )
    altered = replace(plan, steps=(plan.steps[0], plan.steps[1], altered_step, *plan.steps[3:]))
    with pytest.raises(UnsupportedLogicPlan, match="do not match"):
        planner.execute(frame, world, altered)


def test_logic_frame_round_trip_preserves_boolean_semantics(interpreter):
    frame = interpreter.interpret(
        "Count serviceable aircraft supplied by active engines and not inspected by certified technicians."
    )
    restored = SemanticFrame.from_dict(frame.to_dict())
    assert restored.to_dict() == frame.to_dict()
    assert restored.task["where"]["none"] == frame.task["where"]["none"]
