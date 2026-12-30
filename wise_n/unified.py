"""Unified interpretation and verified execution interfaces for WISE."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from .composition import ConceptQuery, RelationConstraint
from .semantic_ir import CONCEPT_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA, SemanticFrame
from .world import reference_evaluate


class SemanticInterpreter(Protocol):
    def interpret(self, text: str) -> SemanticFrame:
        """Convert human text into a validated SemanticFrame."""


class TaskExecutor(Protocol):
    def execute(self, frame: SemanticFrame, environment: Any) -> "ExecutionReceipt":
        """Execute a validated frame and independently verify its result."""


class UnsupportedTaskError(ValueError):
    """Raised when a semantic frame is not valid for the selected executor."""


@dataclass(frozen=True)
class ExecutionReceipt:
    answer: Any
    expected: Any
    verified: bool
    executor: str


@dataclass(frozen=True)
class UnifiedResult:
    frame: SemanticFrame
    answer: Any
    expected: Any
    verified: bool
    parse_ms: float
    execute_ms: float


def _rule_path_matches(world: Any, root_id: str, path: list[dict[str, Any]]) -> bool:
    nodes = {node.node_id: node for node in world.nodes}
    frontier = {root_id}
    for step in path:
        next_frontier: set[str] = set()
        for source_id in frontier:
            for edge in world.edges:
                if edge.source != source_id or edge.relation != step["relation"]:
                    continue
                target = nodes.get(edge.target)
                if (
                    target is not None
                    and target.kind == step["target_type"]
                    and step["target_attribute"] in target.attributes
                ):
                    next_frontier.add(target.node_id)
        if not next_frontier:
            return False
        frontier = next_frontier
    return bool(frontier)


def _reference_rule_path_matches(world: Any, root_id: str, path: list[dict[str, Any]]) -> bool:
    frontier = [root_id]
    for step in path:
        reached: list[str] = []
        for current_id in frontier:
            for edge in world.edges:
                if edge.source != current_id or edge.relation != step["relation"]:
                    continue
                for node in world.nodes:
                    if (
                        node.node_id == edge.target
                        and node.kind == step["target_type"]
                        and step["target_attribute"] in node.attributes
                    ):
                        reached.append(node.node_id)
        frontier = reached
        if not frontier:
            return False
    return bool(frontier)


def _execute_symbolic_rule(frame: SemanticFrame, world: Any, reference: bool = False) -> list[str]:
    if not callable(getattr(world, "nodes", None)) and not hasattr(world, "nodes"):
        raise TypeError("environment must expose nodes and edges")
    matches: list[str] = []
    for node in world.nodes:
        if node.kind != frame.task["root_type"]:
            continue
        if frame.task["root_attribute"] not in node.attributes:
            continue
        accepted = True
        for predicate in frame.task["predicates"]:
            path = predicate["path"]
            exists = (
                _reference_rule_path_matches(world, node.node_id, path)
                if reference else _rule_path_matches(world, node.node_id, path)
            )
            if exists == bool(predicate.get("negated", False)):
                accepted = False
                break
        if accepted:
            matches.append(node.node_id)
    return sorted(matches)


def _constraint_from_ir(value: dict[str, Any]) -> RelationConstraint:
    nested = tuple(
        _constraint_from_ir(child)
        for child in value.get("target_where_all", [])
    )
    return RelationConstraint(
        relation=value["relation"],
        target_type=value["target_type"],
        target_attribute=value["target_attribute"],
        target_constraints=nested,
    )


def concept_query_from_frame(frame: SemanticFrame) -> ConceptQuery:
    """Convert only the supported ConceptQuery task into the executable type."""
    if frame.task_schema != CONCEPT_QUERY_SCHEMA:
        raise UnsupportedTaskError(
            f"{frame.task_schema} is not a ConceptQuery task"
        )
    task = frame.task
    select = task["select"]
    return ConceptQuery(
        action=task["action"],
        base_type=select["type"],
        base_attribute=select["attribute"],
        constraints=tuple(_constraint_from_ir(item) for item in task.get("where_all", [])),
    )


class WorldTaskExecutor:
    """Common executor for the existing relational World environment."""

    name = "world_task_executor_v1"

    def execute(self, frame: SemanticFrame, environment: Any) -> ExecutionReceipt:
        if frame.task_schema == CONCEPT_QUERY_SCHEMA:
            query = concept_query_from_frame(frame)
            evaluate = getattr(environment, "evaluate", None)
            if not callable(evaluate):
                raise TypeError("environment must expose evaluate(ConceptQuery)")
            answer = evaluate(query)
            expected = reference_evaluate(environment, query)
        elif frame.task_schema == SYMBOLIC_RULE_SCHEMA:
            answer = _execute_symbolic_rule(frame, environment, reference=False)
            expected = _execute_symbolic_rule(frame, environment, reference=True)
        else:
            raise UnsupportedTaskError(
                f"{frame.task_schema} is evidence/classification, not an executable task"
            )
        return ExecutionReceipt(
            answer=answer,
            expected=expected,
            verified=(answer == expected),
            executor=self.name,
        )


class UnifiedWISE:
    """One public interface across compatible vocabulary learners and executors.

    Interpretation adapters may use different learning algorithms internally,
    but every successful route returns the same validated SemanticFrame.
    """

    def __init__(
        self,
        interpreter: SemanticInterpreter,
        executor: TaskExecutor | None = None,
    ) -> None:
        if not callable(getattr(interpreter, "interpret", None)):
            raise TypeError("interpreter must expose interpret(text)")
        self.interpreter = interpreter
        self.executor = executor or WorldTaskExecutor()

    def interpret(self, text: str) -> SemanticFrame:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("instruction must be a non-empty string")
        frame = self.interpreter.interpret(text)
        if not isinstance(frame, SemanticFrame):
            raise TypeError("interpreter must return SemanticFrame")
        return frame

    def execute(self, frame: SemanticFrame, environment: Any) -> ExecutionReceipt:
        if not isinstance(frame, SemanticFrame):
            raise TypeError("execute requires a SemanticFrame")
        return self.executor.execute(frame, environment)

    def solve(self, text: str, environment: Any) -> UnifiedResult:
        started = time.perf_counter()
        frame = self.interpret(text)
        interpreted = time.perf_counter()
        receipt = self.execute(frame, environment)
        completed = time.perf_counter()
        return UnifiedResult(
            frame=frame,
            answer=receipt.answer,
            expected=receipt.expected,
            verified=receipt.verified,
            parse_ms=(interpreted - started) * 1000.0,
            execute_ms=(completed - interpreted) * 1000.0,
        )
