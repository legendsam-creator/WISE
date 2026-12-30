from __future__ import annotations

import random

import pytest

from wise_n.contextual_grounding_v10 import ContextualLexicon, ParseError
from wise_n.data import make_world
from wise_n.learner_adapters import (
    ContextualLexiconAdapter,
    SparseLabelMemoryAdapter,
    SymbolicGrounderAdapter,
    SymbolicReasoningAdapter,
    TinyLexicalGrounderAdapter,
)
from wise_n.semantic_ir import SemanticFrame, SemanticEvidence, UnresolvedEvidence
from wise_n.sparse_language_v11 import SparseLabelMemory
from wise_n.symbolic_grounding_v09 import SymbolicGrounder
from wise_n.induction import InducedConcept, Literal
from wise_n.robust_induction import RobustConcept
from wise_n.primitive_discovery_v07 import PrimitiveInventory
from wise_n.robust_induction_v06 import PathPattern, PathStep, RelationalConcept, SignedPathPredicate
from wise_n.world import Edge, Node, World
from wise_n.behavioral_equivalence_v08 import EquivalenceDiscovery
from wise_n.unified import UnifiedWISE, UnsupportedTaskError, WorldTaskExecutor
from wise_n.word_sense_v16 import SensePrediction


def contextual_rows():
    aliases = {
        "attr:blue": ["blue", "cobalt", "azure", "cerulean", "ceruleaf"],
        "attr:red": ["red", "crimson", "scarlet", "ruby"],
        "attr:green": ["green", "emerald", "jade"],
        "attr:silver": ["silver", "chrome", "metallic"],
        "type:stone": ["stone", "stones", "rock", "rocks", "boulder", "pebble", "glimmerstone"],
        "type:tree": ["tree", "trees", "oak", "oaks", "cedar", "cedars"],
        "type:device": ["device", "devices", "machine"],
        "type:guardian": ["guardian", "guardians", "sentinel", "sentinels"],
        "type:tower": ["tower", "towers", "spire", "spires"],
        "rel:connected_to": ["connected", "touching", "linked", "joined", "snarled"],
        "rel:protected_by": ["protected", "guarded", "shielding", "shielded", "defending"],
        "rel:adjacent_to": ["adjacent", "beside", "neighboring"],
    }
    rows = []
    for label, words in aliases.items():
        for word in words:
            rows.extend([
                (word, label, f"example meaning of {word}"),
                (word, label, f"another example of {word}"),
            ])
    return rows


@pytest.fixture()
def contextual_adapter():
    return ContextualLexiconAdapter(
        ContextualLexicon(contextual_rows(), min_support=2)
    )


@pytest.fixture()
def symbolic_adapter():
    return SymbolicGrounderAdapter(
        SymbolicGrounder(SymbolicGrounder.default_training_examples(repeats=2), min_support=2)
    )


def test_semantic_frame_round_trip_preserves_task_and_evidence():
    frame = SemanticFrame(
        task={
            "schema": "WISE.ConceptQuery.v1",
            "action": "count",
            "select": {"type": "stone", "attribute": "blue"},
            "where_all": [],
        },
        source="unit_test",
        evidence=(SemanticEvidence("cobalt", "attr:blue", 10, 16, 0.98, "unit_test"),),
        unresolved=(UnresolvedEvidence("unmapped", 20, 28, "unknown", "unit_test"),),
        confidence=0.98,
    )
    restored = SemanticFrame.from_dict(frame.to_dict())
    assert restored.to_dict() == frame.to_dict()
    assert restored.executable


def test_symbolic_and_contextual_learners_emit_the_same_semantic_contract(
    symbolic_adapter, contextual_adapter
):
    sentence = "Count cobalt stones linked to crimson trees."
    symbolic_frame = symbolic_adapter.interpret(sentence)
    contextual_frame = contextual_adapter.interpret(sentence)

    assert symbolic_frame.schema == contextual_frame.schema == "WISE.SemanticFrame.v1"
    assert symbolic_frame.task == contextual_frame.task
    assert symbolic_frame.source != contextual_frame.source
    assert all(item.source == symbolic_frame.source for item in symbolic_frame.evidence)
    assert all(item.source == contextual_frame.source for item in contextual_frame.evidence)


def test_unified_solver_uses_one_execution_and_verification_contract(contextual_adapter):
    system = UnifiedWISE(contextual_adapter, WorldTaskExecutor())
    world = make_world(random.Random(42))
    result = system.solve("Count cobalt stones linked to crimson trees.", world)
    assert result.frame.task_schema == "WISE.ConceptQuery.v1"
    assert result.verified
    assert result.answer == result.expected
    assert result.parse_ms >= 0
    assert result.execute_ms >= 0


def test_diverse_human_written_instructions_reach_the_shared_ir(contextual_adapter):
    system = UnifiedWISE(contextual_adapter)
    cases = [
        ("Count the cobalt boulders touching crimson oaks.", "count", "stone", "blue", "connected_to", "tree", "red"),
        ("How many blue stones are linked to red trees?", "count", "stone", "blue", "connected_to", "tree", "red"),
        ("Find every scarlet oak adjacent to a jade machine.", "list", "tree", "red", "adjacent_to", "device", "green"),
        ("Show me blue pebbles that are joined with red cedars.", "list", "stone", "blue", "connected_to", "tree", "red"),
        ("Are there silver sentinels shielding green towers?", "exists", "guardian", "silver", "protected_by", "tower", "green"),
        ("List green devices beside silver guardians.", "list", "device", "green", "adjacent_to", "guardian", "silver"),
        ("Count the ceruleaf glimmerstones snarled to a scarlet oak.", "count", "stone", "blue", "connected_to", "tree", "red"),
    ]
    for text, action, base_type, base_attr, relation, target_type, target_attr in cases:
        frame = system.interpret(text)
        assert frame.task == {
            "schema": "WISE.ConceptQuery.v1",
            "action": action,
            "select": {"type": base_type, "attribute": base_attr},
            "where_all": [{
                "relation": relation,
                "target_type": target_type,
                "target_attribute": target_attr,
            }],
        }, text


def test_validated_wsd_prediction_flows_through_unifiedwise_but_cannot_execute():
    prediction = SensePrediction(
        "contextual_log_odds",
        "bank",
        "n",
        "bank-finance",
        (("bank-finance", 0.8), ("bank-river", 0.2)),
        0.94,
        "ranked_candidate_senses",
    )

    class WordSenseInterpreter:
        def interpret(self, text: str) -> SemanticFrame:
            assert text == "the bank approved the loan"
            return SemanticFrame.from_word_sense_prediction(
                prediction,
                source="wise-n-wsd",
                calibrated_confidence=0.94,
                acceptance_threshold=0.90,
                surface="bank",
                start=4,
                end=8,
            )

    system = UnifiedWISE(WordSenseInterpreter())
    frame = system.interpret("the bank approved the loan")

    assert frame.task_schema == "WISE.WordSensePrediction.v1"
    assert frame.task["accepted"] is True
    assert not frame.executable
    with pytest.raises(UnsupportedTaskError, match="not an executable task"):
        system.execute(frame, make_world(random.Random(42)))



def test_sparse_intent_classifier_uses_shared_frame_but_is_not_executable():
    memory = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    memory.observe("weka kengele saa tano", "alarm_set")
    memory.observe("weka kengele saa sita", "alarm_set")
    memory.observe("cheza wimbo wa taarab", "music_play")
    frame = SparseLabelMemoryAdapter(memory).classify("weka kengele saa tano")
    assert frame.schema == "WISE.SemanticFrame.v1"
    assert frame.task_schema == "WISE.IntentClassification.v1"
    assert frame.task["label"] == "alarm_set"
    assert not frame.executable
    with pytest.raises(UnsupportedTaskError, match="not an executable task"):
        WorldTaskExecutor().execute(frame, make_world(random.Random(42)))


def test_contextual_unknown_and_ambiguous_evidence_is_not_promoted_to_meaning():
    rows = contextual_rows() + [
        ("bank", "type:riverbank", "river water shore bank"),
        ("bank", "type:riverbank", "stream eroded bank"),
        ("bank", "type:financial_institution", "money loan account bank"),
        ("bank", "type:financial_institution", "deposit cash account bank"),
    ]
    adapter = ContextualLexiconAdapter(ContextualLexicon(rows, min_support=2))
    unresolved = adapter.ground("the bank is unfamiliar")
    assert any(item.surface == "bank" for item in unresolved.unresolved)
    with pytest.raises(ParseError):
        adapter.interpret("Count the cobalt bank linked to crimson trees.")


def test_tiny_grounder_adapter_normalizes_existing_grounder_output():
    class Token:
        token = "cobalt"
        label = "attr:blue"
        start = 0
        end = 6
        confidence = 0.91

    class FakeTinyGrounder:
        def ground(self, text, threshold):
            assert text == "cobalt"
            assert threshold == 0.5
            return [Token()]

    batch = TinyLexicalGrounderAdapter(FakeTinyGrounder(), threshold=0.5).ground("cobalt")
    assert len(batch.evidence) == 1
    assert batch.evidence[0].label == "attr:blue"
    assert batch.evidence[0].source == "tiny_lexical_grounder_v03"


def test_sparse_memory_can_emit_slot_classification_without_calling_it_an_intent():
    from wise_n.semantic_ir import SLOT_CLASSIFICATION_SCHEMA

    memory = SparseLabelMemory(min_score=0.0, min_margin=0.0)
    memory.observe("saa tano asubuhi", "time")
    memory.observe("jumatatu ijayo", "date")
    frame = SparseLabelMemoryAdapter(
        memory, task_schema=SLOT_CLASSIFICATION_SCHEMA
    ).classify("saa tano asubuhi")
    assert frame.task_schema == SLOT_CLASSIFICATION_SCHEMA
    assert frame.task["label"] == "time"
    assert not frame.executable



def _symbolic_rule_world():
    return World(
        nodes=(
            Node("stone-1", "stone", frozenset({"blue"})),
            Node("tree-1", "tree", frozenset({"red"})),
            Node("guardian-1", "guardian", frozenset({"silver"})),
            Node("stone-2", "stone", frozenset({"blue"})),
            Node("stone-3", "stone", frozenset({"green"})),
        ),
        edges=(
            Edge("stone-1", "connected_to", "tree-1"),
            Edge("tree-1", "protected_by", "guardian-1"),
        ),
    )


def test_v04_induced_concept_uses_shared_rule_frame_and_executor():
    concept = InducedConcept(
        name="blue_connected_stone",
        literals=(
            Literal.node_type("stone"),
            Literal.node_attribute("blue"),
            Literal.outgoing_relation("connected_to", "tree", "red"),
        ),
        support=4,
        counterexamples=0,
        training_accuracy=1.0,
    )
    frame = SymbolicReasoningAdapter().from_induced_concept(concept)
    assert frame.task_schema == "WISE.SymbolicRule.v1"
    assert frame.executable
    receipt = WorldTaskExecutor().execute(frame, _symbolic_rule_world())
    assert receipt.answer == ["stone-1"]
    assert receipt.verified


def test_v05_robust_concept_uses_same_rule_frame_and_executor():
    concept = RobustConcept(
        name="robust_blue_connected_stone",
        literals=(
            Literal.node_type("stone"),
            Literal.node_attribute("blue"),
            Literal.outgoing_relation("connected_to", "tree", "red"),
        ),
        labeled_positive_examples=5,
        labeled_negative_examples=4,
        training_balanced_accuracy=0.95,
        training_coverage=0.90,
        candidate_count=7,
    )
    frame = SymbolicReasoningAdapter().from_robust_concept(concept)
    assert frame.task_schema == "WISE.SymbolicRule.v1"
    assert frame.task["training_metrics"]["training_coverage"] == 0.90
    assert WorldTaskExecutor().execute(frame, _symbolic_rule_world()).answer == ["stone-1"]



def test_v06_multi_hop_and_negated_rules_use_shared_executor():
    concept = RelationalConcept(
        name="unprotected_blue_stone",
        root_type="stone",
        root_attribute="blue",
        predicates=(
            SignedPathPredicate(
                PathPattern((
                    PathStep("connected_to", "tree", "red"),
                    PathStep("protected_by", "guardian", "silver"),
                )),
                negated=True,
            ),
        ),
        support=1,
        counterexamples=0,
        training_accuracy=1.0,
        searched_patterns=3,
    )
    frame = SymbolicReasoningAdapter().from_relational_concept(concept)
    receipt = WorldTaskExecutor().execute(frame, _symbolic_rule_world())
    assert receipt.answer == ["stone-2"]
    assert receipt.verified


def test_v07_v08_discovery_artifacts_share_ir_but_cannot_execute():
    adapter = SymbolicReasoningAdapter()
    inventory = PrimitiveInventory(
        node_types=frozenset({"stone", "tree"}),
        attributes=frozenset({"blue", "red"}),
        relations=frozenset({"connected_to"}),
        examples_seen=12,
        worlds_seen=3,
    )
    inventory_frame = adapter.from_primitive_inventory(inventory)
    equivalence = EquivalenceDiscovery(
        profiles=(), groups=(), pair_scores=(),
        labeled_examples=10, skipped_unlabeled_examples=2,
    )
    equivalence_frame = adapter.from_relation_equivalence(equivalence)
    assert inventory_frame.schema == equivalence_frame.schema == "WISE.SemanticFrame.v1"
    assert inventory_frame.task_schema == "WISE.SymbolicDiscovery.v1"
    assert equivalence_frame.task["artifact_type"] == "relation_equivalence"
    assert not inventory_frame.executable
    with pytest.raises(UnsupportedTaskError):
        WorldTaskExecutor().execute(inventory_frame, _symbolic_rule_world())
