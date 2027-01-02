"""Budget-aware routing between WISE reasoning engines.

This module selects an engine for an already validated SemanticFrame and can
dispatch a registered adapter. It does not parse language or make
non-executable utterance meanings executable. Cost values are estimates;
adapters execute and independently verify, while the controller blocks
unverified or inconsistent results.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable

from .semantic_ir import SemanticFrame


@dataclass(frozen=True)
class ResourceBudget:
    max_estimated_operations: int = 10_000
    max_estimated_memory_bytes: int = 128 * 1024 * 1024
    max_estimated_latency_ms: float = 5_000.0
    minimum_confidence: float = 0.5
    max_unresolved_evidence: int = 0

    def __post_init__(self) -> None:
        for name in ("max_estimated_operations", "max_estimated_memory_bytes", "max_unresolved_evidence"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.max_estimated_operations < 1 or self.max_estimated_memory_bytes < 1:
            raise ValueError("operation and memory budgets must be positive")
        if self.max_unresolved_evidence < 0:
            raise ValueError("max_unresolved_evidence cannot be negative")
        if (isinstance(self.max_estimated_latency_ms, bool)
                or not isinstance(self.max_estimated_latency_ms, (int, float))
                or not math.isfinite(float(self.max_estimated_latency_ms))
                or self.max_estimated_latency_ms <= 0):
            raise ValueError("max_estimated_latency_ms must be finite and positive")
        _validate_confidence(self.minimum_confidence, "minimum_confidence")


@dataclass(frozen=True)
class CostEstimate:
    operations: int
    memory_bytes: int
    latency_ms: float

    def __post_init__(self) -> None:
        for name in ("operations", "memory_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"estimated {name} must be a non-negative integer")
        if (isinstance(self.latency_ms, bool)
                or not isinstance(self.latency_ms, (int, float))
                or not math.isfinite(float(self.latency_ms))
                or self.latency_ms < 0):
            raise ValueError("estimated latency_ms must be finite and non-negative")


EstimateFunction = Callable[[SemanticFrame, int], CostEstimate]


@dataclass(frozen=True)
class EngineExecutionResult:
    answer: Any
    expected: Any
    verified: bool
    plan_schema: str


@dataclass(frozen=True)
class ExecutionDecision:
    status: str
    route: "RoutingDecision"
    engine_name: str | None
    answer: Any
    candidate_answer: Any
    expected: Any
    verified: bool
    actual_latency_ms: float | None
    plan_schema: str | None
    reason: str


ExecuteFunction = Callable[[SemanticFrame, Any], EngineExecutionResult]


@dataclass(frozen=True)
class EngineProfile:
    name: str
    task_schemas: frozenset[str]
    estimate: EstimateFunction
    minimum_confidence: float = 0.5
    max_unresolved_evidence: int = 0
    priority: int = 100
    execute: ExecuteFunction | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("engine name must be non-empty")
        if not self.task_schemas or any(not isinstance(item, str) or not item for item in self.task_schemas):
            raise ValueError("engine must declare at least one task schema")
        if not callable(self.estimate):
            raise TypeError("engine estimate must be callable")
        if self.execute is not None and not callable(self.execute):
            raise TypeError("engine execute must be callable or None")
        _validate_confidence(self.minimum_confidence, "engine minimum_confidence")
        if (isinstance(self.max_unresolved_evidence, bool)
                or not isinstance(self.max_unresolved_evidence, int)
                or self.max_unresolved_evidence < 0):
            raise ValueError("engine max_unresolved_evidence must be a non-negative integer")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError("engine priority must be an integer")


class EngineRegistry:
    """Deterministic registry; duplicate names are rejected rather than replaced."""

    def __init__(self, engines: tuple[EngineProfile, ...] = ()) -> None:
        self._engines: dict[str, EngineProfile] = {}
        for engine in engines:
            self.register(engine)

    def register(self, engine: EngineProfile) -> None:
        if not isinstance(engine, EngineProfile):
            raise TypeError("registry accepts EngineProfile instances")
        if engine.name in self._engines:
            raise ValueError(f"engine already registered: {engine.name}")
        self._engines[engine.name] = engine

    @property
    def engines(self) -> tuple[EngineProfile, ...]:
        return tuple(self._engines[name] for name in sorted(self._engines))

    def get(self, name: str) -> EngineProfile:
        return self._engines[name]


@dataclass(frozen=True)
class RouteCandidate:
    engine_name: str
    estimate: CostEstimate
    normalized_cost: float
    priority: int


@dataclass(frozen=True)
class RoutingDecision:
    status: str
    selected_engine: str | None
    selected_estimate: CostEstimate | None
    alternatives: tuple[str, ...]
    rejected: tuple[str, ...]
    task_complexity: int
    reason: str


def _validate_confidence(value: float, field: str) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not 0.0 <= value <= 1.0):
        raise ValueError(f"{field} must be finite and between 0 and 1")


def _constraint_complexity(constraint: dict) -> int:
    return 1 + sum(_constraint_complexity(child)
                   for child in constraint.get("target_where_all", ()))


def task_complexity(frame: SemanticFrame) -> int:
    """Count explicit predicate/path work without inspecting source-language text."""
    task = frame.task
    schema = frame.task_schema
    if schema == "WISE.ConceptQuery.v1":
        return sum(_constraint_complexity(item) for item in task.get("where_all", ()))
    if schema == "WISE.LogicQuery.v1":
        return sum(
            _constraint_complexity(item)
            for group in ("all", "any", "none")
            for item in task.get("where", {}).get(group, ())
        )
    if schema == "WISE.SymbolicRule.v1":
        return sum(len(predicate["path"]) for predicate in task.get("predicates", ()))
    return 0


class AdaptiveReasoningController:
    """Choose a feasible engine and dispatch only through registered adapters.

    Resource estimates are advisory, not hard runtime enforcement. The selected
    adapter must independently verify its result; the controller blocks any
    mismatch and never persists memory or retries an unverified alternative.
    """

    def route(
        self,
        frame: SemanticFrame,
        registry: EngineRegistry,
        budget: ResourceBudget = ResourceBudget(),
    ) -> RoutingDecision:
        if not isinstance(frame, SemanticFrame):
            raise TypeError("routing requires a validated SemanticFrame")
        if not isinstance(registry, EngineRegistry):
            raise TypeError("registry must be an EngineRegistry")
        if not isinstance(budget, ResourceBudget):
            raise TypeError("budget must be a ResourceBudget")
        complexity = task_complexity(frame)
        if not frame.executable:
            return RoutingDecision(
                "abstain", None, None, (), (), complexity,
                "task schema is evidence/classification and is not executable",
            )
        if frame.confidence < budget.minimum_confidence:
            return RoutingDecision(
                "abstain", None, None, (), (), complexity,
                "semantic confidence is below the routing threshold",
            )
        unresolved_count = len(frame.unresolved)
        if unresolved_count > budget.max_unresolved_evidence:
            return RoutingDecision(
                "abstain", None, None, (), (),
                complexity, "unresolved evidence exceeds the global routing budget",
            )

        candidates: list[RouteCandidate] = []
        rejected: list[str] = []
        for engine in registry.engines:
            if frame.task_schema not in engine.task_schemas:
                continue
            if frame.confidence < engine.minimum_confidence:
                rejected.append(f"{engine.name}: confidence below engine threshold")
                continue
            if unresolved_count > engine.max_unresolved_evidence:
                rejected.append(f"{engine.name}: unresolved evidence exceeds engine limit")
                continue
            estimate = engine.estimate(frame, complexity)
            if not isinstance(estimate, CostEstimate):
                raise TypeError(f"{engine.name} returned an invalid cost estimate")
            exceeded = []
            if estimate.operations > budget.max_estimated_operations:
                exceeded.append("operations")
            if estimate.memory_bytes > budget.max_estimated_memory_bytes:
                exceeded.append("memory")
            if estimate.latency_ms > budget.max_estimated_latency_ms:
                exceeded.append("latency")
            if exceeded:
                rejected.append(f"{engine.name}: estimated budget exceeded ({', '.join(exceeded)})")
                continue
            normalized = (
                0.4 * estimate.operations / budget.max_estimated_operations
                + 0.3 * estimate.memory_bytes / budget.max_estimated_memory_bytes
                + 0.3 * estimate.latency_ms / budget.max_estimated_latency_ms
            )
            candidates.append(RouteCandidate(
                engine.name, estimate, normalized, engine.priority
            ))

        candidates.sort(key=lambda item: (
            item.normalized_cost, item.priority, item.engine_name
        ))
        if not candidates:
            return RoutingDecision(
                "abstain", None, None, (), tuple(rejected), complexity,
                "no compatible engine satisfies the evidence and resource constraints",
            )
        selected = candidates[0]
        return RoutingDecision(
            "routed",
            selected.engine_name,
            selected.estimate,
            tuple(item.engine_name for item in candidates[1:]),
            tuple(rejected),
            complexity,
            "selected the compatible engine with the lowest normalized estimated cost",
        )

    def execute(
        self,
        frame: SemanticFrame,
        registry: EngineRegistry,
        budget: ResourceBudget,
        context: Any,
    ) -> ExecutionDecision:
        """Route, execute one selected adapter, and block unverified answers."""
        route = self.route(frame, registry, budget)
        if route.status != "routed" or route.selected_engine is None:
            return ExecutionDecision(
                "abstained", route, None, None, None, None, False, None, None,
                route.reason,
            )
        engine = registry.get(route.selected_engine)
        if engine.execute is None:
            return ExecutionDecision(
                "no_executor", route, engine.name, None, None, None, False,
                None, None, "selected engine has no execution adapter",
            )
        started = time.perf_counter()
        outcome = engine.execute(frame, context)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not isinstance(outcome, EngineExecutionResult):
            raise TypeError(f"{engine.name} returned an invalid execution result")
        if not isinstance(outcome.verified, bool):
            raise TypeError(f"{engine.name} verification status must be boolean")
        verified = outcome.verified and outcome.answer == outcome.expected
        return ExecutionDecision(
            "verified" if verified else "verification_failed",
            route,
            engine.name,
            outcome.answer if verified else None,
            outcome.answer,
            outcome.expected,
            verified,
            elapsed_ms,
            outcome.plan_schema,
            ("engine result passed independent verification"
             if verified else "unverified or inconsistent engine result was blocked"),
        )
