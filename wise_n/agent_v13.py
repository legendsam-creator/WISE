"""End-to-end WISE-N agent pipeline (v1.3).

Joins a semantic interpreter, persistent verified memory, typed symbolic
query planning, read-only execution, and an independent reference evaluator.
This is bounded relational reasoning, not an unrestricted natural-language agent.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import Counter, OrderedDict, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .composition import ConceptQuery, RelationConstraint
from .semantic_ir import CONCEPT_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA, SemanticFrame
from .unified import UnsupportedTaskError, WorldTaskExecutor, concept_query_from_frame
from .world import Node, reference_evaluate

MEMORY_SCHEMA = "WISE.VerifiedMemory.v1"
PLAN_SCHEMA = "WISE.ExecutionPlan.v1"


class SemanticInterpreter(Protocol):
    def interpret(self, text: str) -> SemanticFrame:
        """Convert a supported instruction into a validated semantic frame."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _task_digest(frame: SemanticFrame) -> str:
    return _sha256(_canonical(frame.task))


def _constraint_ir(value: RelationConstraint) -> dict[str, Any]:
    result: dict[str, Any] = {
        "relation": value.relation,
        "target_type": value.target_type,
        "target_attribute": value.target_attribute,
    }
    if value.target_constraints:
        result["target_where_all"] = [_constraint_ir(item) for item in value.target_constraints]
    return result


def world_fingerprint(world: Any) -> str:
    """Order-independent digest of all node and edge facts in a World."""
    if not hasattr(world, "nodes") or not hasattr(world, "edges"):
        raise TypeError("environment must expose nodes and edges")
    nodes = []
    seen: set[str] = set()
    for node in world.nodes:
        node_id = str(node.node_id)
        if node_id in seen:
            raise ValueError(f"world contains duplicate node id: {node_id}")
        seen.add(node_id)
        nodes.append({
            "node_id": node_id,
            "kind": str(node.kind),
            "attributes": sorted(str(item) for item in node.attributes),
        })
    edges = [
        {"source": str(edge.source), "relation": str(edge.relation), "target": str(edge.target)}
        for edge in world.edges
    ]
    return _sha256(_canonical({
        "nodes": sorted(nodes, key=lambda item: item["node_id"]),
        "edges": sorted(edges, key=lambda item: (item["source"], item["relation"], item["target"])),
    }))


@dataclass(frozen=True)
class MemoryHit:
    key: str
    answer: Any
    task_digest: str
    world_digest: str
    provenance: str


class VerifiedMemory:
    """Bounded episodic memory; only independently verified answers are stored.

    The key binds a task to the fingerprint of the complete World, preventing
    result reuse after environmental changes. Persistent writes are atomic and
    every record carries a SHA-256 integrity digest.
    """

    def __init__(self, path: str | Path | None = None, max_entries: int = 256) -> None:
        if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.path = Path(path) if path is not None else None
        self.max_entries = max_entries
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        if self.path is not None and self.path.exists():
            self._load()

    @staticmethod
    def _key(task_digest: str, world_digest: str) -> str:
        return _sha256(task_digest + ":" + world_digest)

    @staticmethod
    def _record_digest(record: dict[str, Any]) -> str:
        return _sha256(_canonical({
            key: value for key, value in record.items() if key != "record_digest"
        }))

    def _load(self) -> None:
        assert self.path is not None
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("verified-memory file cannot be read safely") from exc
        if not isinstance(payload, dict) or payload.get("schema") != MEMORY_SCHEMA:
            raise ValueError("unsupported verified-memory schema")
        if payload.get("max_entries") != self.max_entries:
            raise ValueError("verified-memory capacity does not match configured capacity")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ValueError("verified-memory entries must be a list")
        for raw in entries:
            if not isinstance(raw, dict):
                raise ValueError("verified-memory record must be an object")
            record = deepcopy(raw)
            key = record.get("key")
            task_digest = record.get("task_digest")
            world_digest = record.get("world_digest")
            if not all(isinstance(value, str) and len(value) == 64 for value in (
                key, task_digest, world_digest
            )):
                raise ValueError("verified-memory record contains an invalid digest")
            try:
                bytes.fromhex(key)
                bytes.fromhex(task_digest)
                bytes.fromhex(world_digest)
            except ValueError as exc:
                raise ValueError("verified-memory digest is not hexadecimal") from exc
            if record.get("verified") is not True:
                raise ValueError("unverified records are not permitted in persistent memory")
            if key != self._key(task_digest, world_digest):
                raise ValueError("verified-memory key does not match its digests")
            if not isinstance(record.get("task"), dict):
                raise ValueError("verified-memory task must be an object")
            if _sha256(_canonical(record["task"])) != task_digest:
                raise ValueError("verified-memory task does not match its digest")
            if record.get("task_schema") != record["task"].get("schema"):
                raise ValueError("verified-memory task schema does not match its task")
            if not isinstance(record.get("provenance"), str) or not record["provenance"].strip():
                raise ValueError("verified-memory provenance is missing")
            if record.get("record_digest") != self._record_digest(record):
                raise ValueError("verified-memory record integrity check failed")
            self._entries[key] = record
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def _flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": MEMORY_SCHEMA,
            "max_entries": self.max_entries,
            "entries": list(self._entries.values()),
        }
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.path.parent,
                prefix=self.path.name + ".", suffix=".tmp", delete=False,
            ) as handle:
                temporary_path = handle.name
                handle.write(_canonical(payload))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def lookup(self, frame: SemanticFrame, world: Any) -> MemoryHit | None:
        task_digest = _task_digest(frame)
        world_digest = world_fingerprint(world)
        key = self._key(task_digest, world_digest)
        record = self._entries.get(key)
        if record is None:
            return None
        if record.get("record_digest") != self._record_digest(record):
            self._entries.pop(key, None)
            self._flush()
            return None
        self._entries.move_to_end(key)
        return MemoryHit(
            key=key,
            answer=deepcopy(record["answer"]),
            task_digest=task_digest,
            world_digest=world_digest,
            provenance=record["provenance"],
        )

    def remember(
        self,
        frame: SemanticFrame,
        world: Any,
        answer: Any,
        expected: Any,
        provenance: str,
    ) -> str:
        if answer != expected:
            raise ValueError("only an independently verified answer can enter memory")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("memory provenance must be non-empty")
        try:
            normalized_answer = json.loads(_canonical(answer))
        except (TypeError, ValueError) as exc:
            raise ValueError("memory answer must be JSON serializable") from exc
        task_digest = _task_digest(frame)
        world_digest = world_fingerprint(world)
        key = self._key(task_digest, world_digest)
        record: dict[str, Any] = {
            "key": key,
            "task_digest": task_digest,
            "world_digest": world_digest,
            "task_schema": frame.task_schema,
            "task": deepcopy(frame.task),
            "answer": normalized_answer,
            "verified": True,
            "provenance": provenance.strip(),
            "created_at_ns": time.time_ns(),
        }
        record["record_digest"] = self._record_digest(record)
        self._entries[key] = record
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._flush()
        return key

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    @property
    def serialized_size_bytes(self) -> int:
        return len(_canonical({
            "schema": MEMORY_SCHEMA,
            "max_entries": self.max_entries,
            "entries": list(self._entries.values()),
        }).encode("utf-8"))


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    operation: str
    depends_on: tuple[str, ...] = ()
    detail: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExecutionPlan:
    schema: str
    task_digest: str
    world_digest: str
    steps: tuple[PlanStep, ...]

    def __post_init__(self) -> None:
        if self.schema != PLAN_SCHEMA:
            raise ValueError("unsupported execution-plan schema")
        for digest in (self.task_digest, self.world_digest):
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("plan digests must be SHA-256 hex strings")
            try:
                bytes.fromhex(digest)
            except ValueError as exc:
                raise ValueError("plan digest must be hexadecimal") from exc
        seen: set[str] = set()
        for step in self.steps:
            if not isinstance(step.step_id, str) or not step.step_id:
                raise ValueError("plan step ids must be non-empty strings")
            if step.step_id in seen:
                raise ValueError("plan step ids must be unique")
            if not isinstance(step.operation, str) or not step.operation:
                raise ValueError("plan operations must be non-empty strings")
            if not isinstance(step.depends_on, tuple):
                raise ValueError("plan dependencies must be a tuple")
            if any(dependency not in seen for dependency in step.depends_on):
                raise ValueError("plan steps must be topologically ordered")
            if step.detail is not None and not isinstance(step.detail, dict):
                raise ValueError("plan step detail must be an object")
            seen.add(step.step_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_digest": self.task_digest,
            "world_digest": self.world_digest,
            "steps": [
                {"step_id": step.step_id, "operation": step.operation,
                 "depends_on": list(step.depends_on), "detail": deepcopy(step.detail or {})}
                for step in self.steps
            ],
        }


@dataclass(frozen=True)
class EndToEndResult:
    frame: SemanticFrame
    plan: ExecutionPlan
    answer: Any
    expected: Any
    verified: bool
    memory_hit: bool
    memory_rejected: bool
    interpretation_ms: float
    planning_ms: float
    execution_ms: float
    verification_ms: float
    total_ms: float
    trace: tuple[dict[str, Any], ...]


def _index_world(world: Any) -> tuple[dict[str, Node], dict[str, list[Any]]]:
    by_id: dict[str, Node] = {}
    outgoing: dict[str, list[Any]] = defaultdict(list)
    for node in world.nodes:
        if node.node_id in by_id:
            raise ValueError(f"world contains duplicate node id: {node.node_id}")
        by_id[node.node_id] = node
    for edge in world.edges:
        if edge.source not in by_id or edge.target not in by_id:
            raise ValueError("world edge references a missing node")
        outgoing[edge.source].append(edge)
    return by_id, outgoing


def _matches_entity(
    node_id: str,
    entity_type: str,
    attribute: str,
    constraints: tuple[RelationConstraint, ...],
    by_id: dict[str, Node],
    outgoing: dict[str, list[Any]],
    depth: int = 0,
) -> bool:
    if depth > 32:
        raise ValueError("nested query exceeds the supported execution depth")
    node = by_id.get(node_id)
    if node is None or node.kind != entity_type or attribute not in node.attributes:
        return False
    for constraint in constraints:
        matched = False
        for edge in outgoing.get(node_id, ()):
            if edge.relation == constraint.relation and _matches_entity(
                edge.target, constraint.target_type, constraint.target_attribute,
                constraint.target_constraints, by_id, outgoing, depth + 1,
            ):
                matched = True
                break
        if not matched:
            return False
    return True


def _constraint_from_ir(value: dict[str, Any]) -> RelationConstraint:
    return RelationConstraint(
        relation=value["relation"],
        target_type=value["target_type"],
        target_attribute=value["target_attribute"],
        target_constraints=tuple(
            _constraint_from_ir(child) for child in value.get("target_where_all", [])
        ),
    )


class QueryPlanner:
    """Compile typed queries into deterministic, selectivity-ordered plans."""

    def plan(self, frame: SemanticFrame, world: Any) -> ExecutionPlan:
        task_digest = _task_digest(frame)
        world_digest = world_fingerprint(world)
        steps: list[PlanStep] = [PlanStep("memory", "lookup_verified_memory")]
        if frame.task_schema == CONCEPT_QUERY_SCHEMA:
            query = concept_query_from_frame(frame)
            _, outgoing = _index_world(world)
            roots = [
                node for node in world.nodes
                if node.kind == query.base_type and query.base_attribute in node.attributes
            ]
            estimates: list[tuple[int, str, RelationConstraint]] = []
            for constraint in query.constraints:
                population = [node for node in world.nodes if node.kind == constraint.target_type]
                fraction = (
                    sum(constraint.target_attribute in node.attributes for node in population) / len(population)
                    if population else 0.0
                )
                sources = sum(
                    any(edge.relation == constraint.relation for edge in outgoing.get(node.node_id, ()))
                    for node in roots
                )
                estimates.append((
                    min(len(roots), int(round(sources * fraction))),
                    _canonical(_constraint_ir(constraint)),
                    constraint,
                ))
            estimates.sort(key=lambda item: (item[0], item[1]))
            steps.append(PlanStep(
                "seed", "select_root_entities", ("memory",),
                {"entity_type": query.base_type, "attribute": query.base_attribute,
                 "candidate_count": len(roots)},
            ))
            previous = "seed"
            for index, (estimate, _, constraint) in enumerate(estimates):
                step_id = f"filter_{index + 1}"
                steps.append(PlanStep(
                    step_id, "filter_relation", (previous,),
                    {"constraint": _constraint_ir(constraint), "estimated_candidates": estimate},
                ))
                previous = step_id
            steps.append(PlanStep("materialize", "materialize_answer", (previous,), {
                "action": query.action,
            }))
        elif frame.task_schema == SYMBOLIC_RULE_SCHEMA:
            steps.append(PlanStep(
                "evaluate_rule", "evaluate_bounded_symbolic_rule", ("memory",),
                {"rule_name": frame.task["name"]},
            ))
        else:
            raise UnsupportedTaskError(
                f"{frame.task_schema} is evidence/classification, not an executable task"
            )
        previous = "materialize" if frame.task_schema == CONCEPT_QUERY_SCHEMA else "evaluate_rule"
        steps.append(PlanStep("verify", "independent_reference_check", (previous,)))
        steps.append(PlanStep("remember", "persist_only_if_verified", ("verify",)))
        return ExecutionPlan(PLAN_SCHEMA, task_digest, world_digest, tuple(steps))

    def execute_query(self, frame: SemanticFrame, world: Any, plan: ExecutionPlan) -> Any:
        if plan.task_digest != _task_digest(frame):
            raise ValueError("execution plan does not belong to this semantic task")
        if plan.world_digest != world_fingerprint(world):
            raise ValueError("execution plan is stale for the current world")
        query: ConceptQuery = concept_query_from_frame(frame)
        filter_steps = [step for step in plan.steps if step.operation == "filter_relation"]
        planned = Counter(_canonical((step.detail or {}).get("constraint")) for step in filter_steps)
        expected = Counter(_canonical(_constraint_ir(item)) for item in query.constraints)
        if planned != expected:
            raise ValueError("execution plan filters do not match the semantic task")
        by_id, outgoing = _index_world(world)
        candidates = {
            node.node_id for node in world.nodes
            if node.kind == query.base_type and query.base_attribute in node.attributes
        }
        for step in filter_steps:
            constraint = _constraint_from_ir((step.detail or {})["constraint"])
            candidates = {
                node_id for node_id in candidates
                if _matches_entity(
                    node_id, query.base_type, query.base_attribute,
                    (constraint,), by_id, outgoing,
                )
            }
        selected = sorted(candidates)
        if query.action == "count":
            return len(selected)
        if query.action == "exists":
            return bool(selected)
        if query.action in {"list", "matches"}:
            return selected
        raise UnsupportedTaskError(f"unsupported query action: {query.action}")


class EndToEndWISE:
    """Read-only pipeline: language -> verified memory -> plan -> execute -> check."""

    def __init__(
        self,
        interpreter: SemanticInterpreter,
        memory: VerifiedMemory | None = None,
        planner: QueryPlanner | None = None,
        minimum_confidence: float = 0.50,
    ) -> None:
        if not callable(getattr(interpreter, "interpret", None)):
            raise TypeError("interpreter must expose interpret(text)")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")
        self.interpreter = interpreter
        self.memory = memory or VerifiedMemory()
        self.planner = planner or QueryPlanner()
        self.rule_executor = WorldTaskExecutor()
        self.minimum_confidence = minimum_confidence

    def solve(self, text: str, world: Any) -> EndToEndResult:
        total_started = time.perf_counter()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("instruction must be a non-empty string")
        phase_started = time.perf_counter()
        frame = self.interpreter.interpret(text)
        interpreted = time.perf_counter()
        if not isinstance(frame, SemanticFrame):
            raise TypeError("interpreter must return SemanticFrame")
        if not frame.executable or frame.task_schema not in {
            CONCEPT_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA,
        }:
            raise UnsupportedTaskError("only validated concept queries and symbolic rules can execute")
        if frame.confidence < self.minimum_confidence:
            raise UnsupportedTaskError("semantic confidence is below the execution threshold")

        plan = self.planner.plan(frame, world)
        planned = time.perf_counter()
        hit = self.memory.lookup(frame, world)
        execution_started = time.perf_counter()

        if frame.task_schema == CONCEPT_QUERY_SCHEMA:
            expected = reference_evaluate(world, concept_query_from_frame(frame))
            if hit is not None and hit.answer == expected:
                answer, memory_hit = hit.answer, True
                memory_rejected = False
            else:
                memory_hit, memory_rejected = False, hit is not None
                answer = self.planner.execute_query(frame, world, plan)
        else:
            receipt = self.rule_executor.execute(frame, world)
            expected = receipt.expected
            if hit is not None and hit.answer == expected:
                answer, memory_hit = hit.answer, True
                memory_rejected = False
            else:
                memory_hit, memory_rejected = False, hit is not None
                answer = receipt.answer
        executed = time.perf_counter()
        verified = answer == expected
        verification_finished = time.perf_counter()
        if verified:
            self.memory.remember(
                frame, world, answer, expected,
                provenance=f"{frame.source}:{frame.task_schema}:independent_reference_check",
            )

        trace = []
        for step in plan.steps:
            if step.operation == "lookup_verified_memory":
                status = "hit" if memory_hit else ("rejected" if memory_rejected else "miss")
            elif step.operation == "independent_reference_check":
                status = "passed" if verified else "failed"
            elif step.operation == "persist_only_if_verified":
                status = "persisted" if verified else "blocked_unverified"
            elif memory_hit:
                status = "reused_verified_result"
            else:
                status = "completed"
            trace.append({"step_id": step.step_id, "operation": step.operation, "status": status})

        return EndToEndResult(
            frame=frame,
            plan=plan,
            answer=answer,
            expected=expected,
            verified=verified,
            memory_hit=memory_hit,
            memory_rejected=memory_rejected,
            interpretation_ms=(interpreted - phase_started) * 1000.0,
            planning_ms=(planned - interpreted) * 1000.0,
            execution_ms=(executed - execution_started) * 1000.0,
            verification_ms=(verification_finished - executed) * 1000.0,
            total_ms=(time.perf_counter() - total_started) * 1000.0,
            trace=tuple(trace),
        )
