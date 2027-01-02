from __future__ import annotations

import json
from dataclasses import replace

import pytest

from wise_n.agent_v13 import EndToEndWISE, QueryPlanner, VerifiedMemory, world_fingerprint
from wise_n.contextual_grounding_v10 import ContextualLexicon
from wise_n.learner_adapters import ContextualLexiconAdapter, SparseLabelMemoryAdapter, SymbolicReasoningAdapter
from wise_n.induction import InducedConcept, Literal
from wise_n.sparse_language_v11 import SparseLabelMemory
from wise_n.unified import UnsupportedTaskError
from wise_n.world import Edge, Node, World


def _adapter():
    aliases = {
        "attr:blue": ["blue", "cobalt", "azure"],
        "attr:red": ["red", "crimson", "scarlet"],
        "attr:green": ["green", "emerald", "jade"],
        "attr:silver": ["silver", "chrome", "metallic"],
        "type:stone": ["stone", "stones", "rock", "rocks", "boulder", "boulders"],
        "type:tree": ["tree", "trees", "oak", "oaks"],
        "type:device": ["device", "devices", "machine", "machines"],
        "type:guardian": ["guardian", "guardians", "sentinel", "sentinels"],
        "type:tower": ["tower", "towers", "spire", "spires"],
        "rel:connected_to": ["touching", "linked", "joined", "connected"],
        "rel:protected_by": ["guarded", "shielded", "protected"],
        "rel:adjacent_to": ["beside", "adjacent", "neighboring"],
    }
    examples = []
    for label, words in aliases.items():
        for word in words:
            examples.extend([
                (word, label, f"dictionary use of {word}"),
                (word, label, f"another meaning example for {word}"),
            ])
    return ContextualLexiconAdapter(ContextualLexicon(examples, min_support=2))


def _world():
    return World(
        nodes=(
            Node("s1", "stone", frozenset({"blue"})),
            Node("s2", "stone", frozenset({"blue"})),
            Node("s3", "stone", frozenset({"red"})),
            Node("t1", "tree", frozenset({"red"})),
            Node("t2", "tree", frozenset({"green"})),
            Node("g1", "guardian", frozenset({"silver"})),
        ),
        edges=(
            Edge("s1", "connected_to", "t1"),
            Edge("s1", "protected_by", "g1"),
            Edge("s2", "connected_to", "t2"),
        ),
    )


def test_end_to_end_language_plan_execution_verification_and_persistent_memory(tmp_path):
    adapter = _adapter()
    path = tmp_path / "verified-memory.json"
    agent = EndToEndWISE(adapter, memory=VerifiedMemory(path, max_entries=8))
    instruction = "Count cobalt stones linked to crimson trees and guarded by silver sentinels."
    first = agent.solve(instruction, _world())
    assert first.frame.task_schema == "WISE.ConceptQuery.v1"
    assert first.answer == first.expected == 1
    assert first.verified and not first.memory_hit
    assert [step.operation for step in first.plan.steps] == [
        "lookup_verified_memory", "select_root_entities", "filter_relation",
        "filter_relation", "materialize_answer", "independent_reference_check",
        "persist_only_if_verified",
    ]
    assert [item["status"] for item in first.trace][-2:] == ["passed", "persisted"]
    assert agent.memory.entry_count == 1
    assert path.exists()

    restored = VerifiedMemory(path, max_entries=8)
    second = EndToEndWISE(adapter, memory=restored).solve(instruction, _world())
    assert second.answer == second.expected == 1
    assert second.verified and second.memory_hit


def test_memory_is_invalidated_by_any_change_to_the_world():
    agent = EndToEndWISE(_adapter())
    instruction = "Count blue stones touching red trees."
    original = _world()
    first = agent.solve(instruction, original)
    changed = World(nodes=original.nodes, edges=original.edges + (Edge("s2", "connected_to", "t1"),))
    second = agent.solve(instruction, changed)
    assert first.verified and second.verified
    assert not second.memory_hit
    assert world_fingerprint(original) != world_fingerprint(changed)


def test_memory_refuses_unverified_and_non_json_answers():
    frame = _adapter().interpret("Count blue stones touching red trees.")
    memory = VerifiedMemory()
    with pytest.raises(ValueError, match="independently verified"):
        memory.remember(frame, _world(), 999, 0, "test")
    with pytest.raises(ValueError, match="JSON serializable"):
        unserializable = object()
        memory.remember(frame, _world(), unserializable, unserializable, "test")


def test_memory_integrity_is_checked_on_load(tmp_path):
    path = tmp_path / "memory.json"
    agent = EndToEndWISE(_adapter(), memory=VerifiedMemory(path))
    agent.solve("Count blue stones touching red trees.", _world())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["entries"][0]["answer"] = 999
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check"):
        VerifiedMemory(path)


def test_planner_orders_more_selective_relation_filters_first():
    frame = _adapter().interpret(
        "Count blue stones touching red trees and guarded by silver sentinels."
    )
    world = World(
        nodes=(
            Node("s1", "stone", frozenset({"blue"})),
            Node("s2", "stone", frozenset({"blue"})),
            Node("s3", "stone", frozenset({"blue"})),
            Node("t1", "tree", frozenset({"red"})),
            Node("g1", "guardian", frozenset({"silver"})),
        ),
        edges=(
            Edge("s1", "connected_to", "t1"),
            Edge("s2", "connected_to", "t1"),
            Edge("s3", "connected_to", "t1"),
            Edge("s1", "protected_by", "g1"),
        ),
    )
    plan = QueryPlanner().plan(frame, world)
    filters = [step for step in plan.steps if step.operation == "filter_relation"]
    assert filters[0].detail["constraint"]["relation"] == "protected_by"
    assert filters[0].detail["estimated_candidates"] <= filters[1].detail["estimated_candidates"]


def test_stale_plan_cannot_be_replayed_against_changed_world():
    frame = _adapter().interpret("Count blue stones touching red trees.")
    original = _world()
    plan = QueryPlanner().plan(frame, original)
    changed = World(nodes=original.nodes, edges=original.edges + (Edge("s2", "connected_to", "t1"),))
    with pytest.raises(ValueError, match="stale"):
        QueryPlanner().execute_query(frame, changed, plan)


def test_plan_cannot_be_changed_to_execute_another_constraint():
    frame = _adapter().interpret("Count blue stones touching red trees.")
    plan = QueryPlanner().plan(frame, _world())
    altered_steps = tuple(
        replace(step, detail={"constraint": {
            "relation": "protected_by", "target_type": "guardian",
            "target_attribute": "silver",
        }}) if step.operation == "filter_relation" else step
        for step in plan.steps
    )
    altered = replace(plan, steps=altered_steps)
    with pytest.raises(ValueError, match="do not match"):
        QueryPlanner().execute_query(frame, _world(), altered)


def test_induced_symbolic_rule_uses_same_verified_pipeline():
    rule = InducedConcept(
        name="blue_stone_connected_to_red_tree",
        literals=(
            Literal.node_type("stone"),
            Literal.node_attribute("blue"),
            Literal.outgoing_relation("connected_to", "tree", "red"),
        ),
        support=4,
        counterexamples=0,
        training_accuracy=1.0,
    )
    frame = SymbolicReasoningAdapter().from_induced_concept(rule)

    class FixedFrameInterpreter:
        def interpret(self, text):
            assert text == "apply the validated learned rule"
            return frame

    result = EndToEndWISE(FixedFrameInterpreter()).solve(
        "apply the validated learned rule", _world()
    )
    assert result.frame.task_schema == "WISE.SymbolicRule.v1"
    assert result.answer == result.expected == ["s1"]
    assert result.verified
    assert result.plan.steps[-2].operation == "independent_reference_check"


def test_classification_predictions_are_never_executable_commands():
    memory = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    memory.observe("weka kengele saa tano", "alarm_set")
    frame = SparseLabelMemoryAdapter(memory).classify("weka kengele saa tano")

    class FixedFrameInterpreter:
        def interpret(self, text):
            return frame

    with pytest.raises(UnsupportedTaskError, match="validated concept queries"):
        EndToEndWISE(FixedFrameInterpreter()).solve("not an executable instruction", _world())


def test_planner_rejects_world_edges_with_missing_endpoints():
    broken = World(
        nodes=(Node("s1", "stone", frozenset({"blue"})),),
        edges=(Edge("s1", "connected_to", "missing"),),
    )
    with pytest.raises(ValueError, match="missing node"):
        EndToEndWISE(_adapter()).solve("Count blue stones touching red trees.", broken)
