"""Adapters that connect the adaptive controller to existing WISE engines.

All adapters consume an already validated SemanticFrame and a World. They do
not reinterpret text or persist memory. Each returns an answer plus an
independent reference result; the controller blocks mismatches.
"""
from __future__ import annotations

import math
from typing import Any

from .adaptive_reasoning_controller_v1 import (
    CostEstimate, EngineExecutionResult, EngineProfile, EngineRegistry,
)
from .engine_cost_model_v1 import SQLiteEngineCostModel
from .agent_v13 import QueryPlanner
from .logic_query_v14 import LogicQueryPlanner, reference_evaluate_logic
from .semantic_ir import (
    CONCEPT_QUERY_SCHEMA, LOGIC_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA,
    SemanticFrame,
)
from .unified import WorldTaskExecutor, concept_query_from_frame
from .world import reference_evaluate


def _estimate_world_cost(world: Any, frame: SemanticFrame, complexity: int,
                         latency_per_operation_ms: float) -> CostEstimate:
    nodes = len(world.nodes)
    edges = len(world.edges)
    operations = max(1, nodes + edges * max(1, complexity))
    memory_bytes = max(1, nodes * 128 + edges * 64 + complexity * 512)
    return CostEstimate(
        operations=operations,
        memory_bytes=memory_bytes,
        latency_ms=operations * latency_per_operation_ms,
    )


def build_reasoning_engine_registry(
    world: Any, *, latency_per_operation_ms: float = 0.005,
    cost_model: SQLiteEngineCostModel | None = None,
) -> EngineRegistry:
    """Build read-only adapters for the current World snapshot.

    Rebuild the registry when the world changes so its resource estimates
    describe the same graph that will be passed to execute().
    """
    if not hasattr(world, "nodes") or not hasattr(world, "edges"):
        raise TypeError("world must expose nodes and edges")
    if cost_model is not None and not isinstance(cost_model, SQLiteEngineCostModel):
        raise TypeError("cost_model must be a SQLiteEngineCostModel or None")
    if (isinstance(latency_per_operation_ms, bool)
            or not isinstance(latency_per_operation_ms, (int, float))
            or not math.isfinite(float(latency_per_operation_ms))
            or latency_per_operation_ms <= 0):
        raise ValueError("latency_per_operation_ms must be finite and positive")

    logic_planner = LogicQueryPlanner()
    concept_planner = QueryPlanner()
    rule_executor = WorldTaskExecutor()

    def require_matching_snapshot(context: Any) -> None:
        # Estimates are tied to the immutable World captured above. Refuse a
        # different execution context rather than routing with stale graph costs.
        if context != world:
            raise ValueError(
                "execution context differs from the World snapshot used for cost estimates; "
                "rebuild the registry for the current World"
            )

    def estimate_for(engine_name: str):
        def estimate(frame: SemanticFrame, complexity: int) -> CostEstimate:
            baseline = _estimate_world_cost(
                world, frame, complexity, float(latency_per_operation_ms)
            )
            if cost_model is None:
                return baseline
            return cost_model.estimate(
                engine_name, frame.task_schema, complexity, baseline
            )
        return estimate

    def execute_logic(frame: SemanticFrame, context: Any) -> EngineExecutionResult:
        require_matching_snapshot(context)
        plan = logic_planner.plan(frame, context)
        answer = logic_planner.execute(frame, context, plan)
        expected = reference_evaluate_logic(frame, context)
        return EngineExecutionResult(
            answer, expected, answer == expected, plan.schema
        )

    def execute_concept(frame: SemanticFrame, context: Any) -> EngineExecutionResult:
        require_matching_snapshot(context)
        plan = concept_planner.plan(frame, context)
        answer = concept_planner.execute_query(frame, context, plan)
        expected = reference_evaluate(context, concept_query_from_frame(frame))
        return EngineExecutionResult(
            answer, expected, answer == expected, plan.schema
        )

    def execute_rule(frame: SemanticFrame, context: Any) -> EngineExecutionResult:
        require_matching_snapshot(context)
        receipt = rule_executor.execute(frame, context)
        return EngineExecutionResult(
            receipt.answer, receipt.expected, receipt.verified, SYMBOLIC_RULE_SCHEMA
        )

    return EngineRegistry((
        EngineProfile(
            name="logic_query_planner_v14",
            task_schemas=frozenset({LOGIC_QUERY_SCHEMA}),
            estimate=estimate_for("logic_query_planner_v14"),
            minimum_confidence=0.5,
            max_unresolved_evidence=0,
            priority=10,
            execute=execute_logic,
        ),
        EngineProfile(
            name="concept_query_planner_v13",
            task_schemas=frozenset({CONCEPT_QUERY_SCHEMA}),
            estimate=estimate_for("concept_query_planner_v13"),
            minimum_confidence=0.5,
            max_unresolved_evidence=0,
            priority=10,
            execute=execute_concept,
        ),
        EngineProfile(
            name="symbolic_rule_executor_v1",
            task_schemas=frozenset({SYMBOLIC_RULE_SCHEMA}),
            estimate=estimate_for("symbolic_rule_executor_v1"),
            minimum_confidence=0.5,
            max_unresolved_evidence=0,
            priority=10,
            execute=execute_rule,
        ),
    ))
