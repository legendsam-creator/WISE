import pytest

from wise_n.adaptive_reasoning_controller_v1 import (
    AdaptiveReasoningController, CostEstimate, EngineProfile, EngineRegistry,
    ResourceBudget,
)
from wise_n.semantic_ir import (
    INTENT_CLASSIFICATION_SCHEMA, LOGIC_QUERY_SCHEMA, SemanticFrame,
    UnresolvedEvidence,
)


def logic_frame(confidence=0.9, unresolved=()):
    return SemanticFrame(
        task={
            "schema": LOGIC_QUERY_SCHEMA,
            "action": "exists",
            "select": {"type": "person", "attribute": "person"},
            "where": {"all": [
                {"relation": "owns", "target_type": "animal", "target_attribute": "pet"}
            ]},
        },
        source="test",
        confidence=confidence,
        unresolved=tuple(unresolved),
    )


def profile(name, ops, memory, latency, priority=100, **kwargs):
    return EngineProfile(
        name=name,
        task_schemas=frozenset({LOGIC_QUERY_SCHEMA}),
        estimate=lambda frame, complexity: CostEstimate(ops + complexity, memory, latency),
        priority=priority,
        **kwargs,
    )


def test_routes_to_lowest_normalized_estimated_cost():
    registry = EngineRegistry((
        profile("slow-large", 100, 100_000, 1000),
        profile("small-fast", 20, 10_000, 100),
    ))
    decision = AdaptiveReasoningController().route(logic_frame(), registry)
    assert decision.status == "routed"
    assert decision.selected_engine == "small-fast"
    assert decision.alternatives == ("slow-large",)
    assert decision.task_complexity == 1


def test_resource_budget_rejects_infeasible_engines():
    registry = EngineRegistry((profile("too-large", 100, 10_000_000, 100),))
    decision = AdaptiveReasoningController().route(
        logic_frame(), registry,
        ResourceBudget(max_estimated_operations=1000, max_estimated_memory_bytes=1024,
                       max_estimated_latency_ms=1000),
    )
    assert decision.status == "abstain"
    assert "memory" in decision.rejected[0]


def test_low_confidence_abstains_before_routing():
    decision = AdaptiveReasoningController().route(
        logic_frame(confidence=0.2),
        EngineRegistry((profile("engine", 1, 1, 1),)),
    )
    assert decision.status == "abstain"
    assert "confidence" in decision.reason


def test_non_executable_classification_frame_is_never_routed():
    frame = SemanticFrame(
        task={
            "schema": INTENT_CLASSIFICATION_SCHEMA,
            "candidate": "query",
            "label": "query",
            "score": 0.9,
            "margin": 0.5,
            "status": "selected",
        },
        source="test",
    )
    decision = AdaptiveReasoningController().route(
        frame, EngineRegistry((profile("engine", 1, 1, 1),))
    )
    assert decision.status == "abstain"
    assert "not executable" in decision.reason


def test_unresolved_evidence_is_respected():
    unresolved = UnresolvedEvidence(
        surface="unknown", start=0, end=7, reason="unresolved term", source="test"
    )
    decision = AdaptiveReasoningController().route(
        logic_frame(unresolved=(unresolved,)),
        EngineRegistry((profile("engine", 1, 1, 1),)),
    )
    assert decision.status == "abstain"
    assert "unresolved evidence" in decision.reason


def test_engine_specific_evidence_threshold_is_respected():
    registry = EngineRegistry((
        profile("strict", 1, 1, 1, max_unresolved_evidence=0),
        profile("tolerant", 1, 1, 1, max_unresolved_evidence=1),
    ))
    unresolved = UnresolvedEvidence(
        surface="unknown", start=0, end=7, reason="unresolved term", source="test"
    )
    decision = AdaptiveReasoningController().route(
        logic_frame(unresolved=(unresolved,)), registry,
        ResourceBudget(max_unresolved_evidence=1),
    )
    assert decision.selected_engine == "tolerant"
    assert decision.rejected == ("strict: unresolved evidence exceeds engine limit",)


def test_equal_cost_uses_priority_then_name_deterministically():
    registry = EngineRegistry((
        profile("z-engine", 1, 1, 1, priority=10),
        profile("a-engine", 1, 1, 1, priority=5),
        profile("b-engine", 1, 1, 1, priority=5),
    ))
    decision = AdaptiveReasoningController().route(logic_frame(), registry)
    assert decision.selected_engine == "a-engine"
    assert decision.alternatives == ("b-engine", "z-engine")


def test_duplicate_engine_names_are_rejected():
    engine = profile("same", 1, 1, 1)
    with pytest.raises(ValueError, match="already registered"):
        EngineRegistry((engine, engine))


def test_engine_cost_estimates_must_be_typed():
    invalid = EngineProfile(
        "bad", frozenset({LOGIC_QUERY_SCHEMA}),
        estimate=lambda frame, complexity: (1, 2, 3),
    )
    with pytest.raises(TypeError, match="invalid cost estimate"):
        AdaptiveReasoningController().route(logic_frame(), EngineRegistry((invalid,)))


def test_budget_rejects_invalid_limits():
    with pytest.raises(ValueError, match="must be an integer"):
        ResourceBudget(max_estimated_operations=True)
    with pytest.raises(ValueError, match="finite and positive"):
        ResourceBudget(max_estimated_latency_ms=float("inf"))
