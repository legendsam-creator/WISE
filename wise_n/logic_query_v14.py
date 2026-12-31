"""Boolean relational query interpretation and verified execution (v1.4).

Adds bounded AND / OR / NOT semantics to the existing WISE semantic-frame,
memory, planning, and verification contracts. This is a deliberately limited
grammar; unsupported syntax and unknown content words cause abstention.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from .agent_v13 import VerifiedMemory, _task_digest, world_fingerprint
from .contextual_grounding_v10 import CONTEXT_STOP_WORDS, ContextualLexicon
from .lexical import TOKEN_RE
from .semantic_ir import LOGIC_QUERY_SCHEMA, SemanticEvidence, SemanticFrame, UnresolvedEvidence

ACTION_PATTERNS = (
    (re.compile(r"^(?:how many|count|what number of|number of|total)\b", re.I), "count"),
    (re.compile(r"^(?:list|show|find|identify|which|return)\b", re.I), "list"),
    (re.compile(r"^(?:are there|is there|does there exist|do any|does any|check whether|check if)\b", re.I), "exists"),
)
_NEGATION_RE = re.compile(r"\b(?:not|without|lacking|excluding|except|neither|no)\b", re.I)
_OR_RE = re.compile(r"\bor\b", re.I)
_AND_RE = re.compile(r"\band\b", re.I)
_LOGICAL_WORDS = {
    "not", "without", "lacking", "excluding", "except", "neither", "no",
    "or", "and", "either", "both", "only", "that", "which", "who",
    "whose", "where", "with", "having", "has", "have", "are", "is", "check",
    "being", "be", "to", "the", "a", "an", "of", "in", "on", "by",
    "for", "from", "me", "please", "all", "any", "every", "each",
}
_SKIP_WORDS = set(CONTEXT_STOP_WORDS) | _LOGICAL_WORDS


class LogicParseError(ValueError):
    """Instruction cannot be mapped to the bounded v1.4 logic grammar."""


class UnsupportedLogicPlan(ValueError):
    """Plan is stale, malformed, or does not represent its semantic frame."""


def _pair_entity(
    attributes: list[SemanticEvidence],
    types: list[SemanticEvidence],
    description: str,
) -> tuple[SemanticEvidence, SemanticEvidence]:
    candidates = [
        (type_item.start - attr.start, attr.start, type_item.start, attr, type_item)
        for attr in attributes
        for type_item in types
        if attr.start < type_item.start
    ]
    if not candidates:
        raise LogicParseError(f"{description} needs an attribute before its entity type")
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[0][3], candidates[0][4]


class LogicQueryInterpreter:
    """Interpret a limited but compositional English boolean-query grammar.

    Lexical associations are learned independently from complete instructions.
    Conjunction, disjunction and negation are grammar operators, not learned
    labels. Ambiguous mixtures of AND and OR are rejected rather than guessed.
    """

    def __init__(self, lexicon: ContextualLexicon, source: str = "logic_query_interpreter_v14") -> None:
        if not callable(getattr(lexicon, "ground_with_status", None)):
            raise TypeError("lexicon must expose ground_with_status(text)")
        self.lexicon = lexicon
        self.source = source

    def interpret(self, text: str) -> SemanticFrame:
        if not isinstance(text, str) or not text.strip():
            raise LogicParseError("instruction must be non-empty")
        stripped = text.strip()
        action = next(
            (candidate for pattern, candidate in ACTION_PATTERNS if pattern.search(stripped)),
            None,
        )
        if action is None:
            raise LogicParseError("unsupported action; use count, list, or existence wording")

        grounded, unresolved_raw = self.lexicon.ground_with_status(stripped)
        unresolved_items = []
        unknown_content = []
        for surface, reason in unresolved_raw:
            token = surface.casefold()
            if token in _SKIP_WORDS or self.lexicon.is_context_feature(token):
                continue
            unknown_content.append((surface, reason))
        if unknown_content:
            terms = sorted({surface for surface, _ in unknown_content})
            raise LogicParseError("unlearned content word(s): " + ", ".join(terms))

        evidence = tuple(
            SemanticEvidence(
                surface=item.token,
                label=item.label,
                start=item.start,
                end=item.end,
                confidence=item.confidence,
                source=self.source,
            )
            for item in grounded
            if item.label.startswith(("attr:", "type:", "rel:"))
        )
        attrs = [item for item in evidence if item.label.startswith("attr:")]
        types = [item for item in evidence if item.label.startswith("type:")]
        relations = sorted(
            (item for item in evidence if item.label.startswith("rel:")),
            key=lambda item: item.start,
        )
        if not relations:
            raise LogicParseError("at least one learned relationship is required")
        first_relation = relations[0]
        root_attrs = [item for item in attrs if item.start < first_relation.start]
        root_types = [item for item in types if item.start < first_relation.start]
        root_attr, root_type = _pair_entity(root_attrs, root_types, "root entity")

        predicates: list[dict[str, str]] = []
        target_pairs: list[tuple[SemanticEvidence, SemanticEvidence]] = []
        for index, relation in enumerate(relations):
            end = relations[index + 1].start if index + 1 < len(relations) else len(stripped)
            target_attrs = [
                item for item in attrs if relation.end <= item.start < end
            ]
            target_types = [
                item for item in types if relation.end <= item.start < end
            ]
            target_attr, target_type = _pair_entity(
                target_attrs, target_types, f"target of {relation.surface!r}"
            )
            target_pairs.append((target_attr, target_type))
            predicates.append({
                "relation": relation.label.removeprefix("rel:"),
                "target_type": target_type.label.removeprefix("type:"),
                "target_attribute": target_attr.label.removeprefix("attr:"),
            })

        consumed = {root_attr.start, root_type.start}
        for relation, (target_attr, target_type) in zip(relations, target_pairs):
            consumed.update((relation.start, target_attr.start, target_type.start))
        unattached = [
            item.surface for item in evidence
            if item.start not in consumed
        ]
        if unattached:
            raise LogicParseError("unattached learned concepts: " + ", ".join(unattached))

        categories = ["none" if _NEGATION_RE.search(
            stripped[root_type.end:relations[0].start]
        ) else "all"]
        positive_connectors: set[str] = set()
        connector_types: list[str] = []
        previous_end = target_pairs[0][1].end
        for index, relation in enumerate(relations[1:], start=1):
            segment = stripped[previous_end:relation.start]
            has_or = bool(_OR_RE.search(segment))
            has_negation = bool(_NEGATION_RE.search(segment))
            if has_or and has_negation:
                raise LogicParseError("mixed OR and negation in one clause needs explicit grouping")
            if has_or:
                connector = "or"
                positive_connectors.add("or")
            elif has_negation:
                connector = "none"
            else:
                connector = "and"
                if _AND_RE.search(segment):
                    positive_connectors.add("and")
            connector_types.append(connector)
            previous_end = target_pairs[index][1].end

        if len(positive_connectors) > 1:
            raise LogicParseError("mixed AND/OR precedence is unsupported; separate the clauses")
        for index, connector in enumerate(connector_types, start=1):
            if connector == "or":
                if categories[index - 1] == "none":
                    raise LogicParseError("OR with a preceding negated condition needs explicit grouping")
                categories[index - 1] = "any"
                categories.append("any")
            elif connector == "none":
                categories.append("none")
            else:
                categories.append("all")

        groups: dict[str, list[dict[str, str]]] = {"all": [], "any": [], "none": []}
        for category, predicate in zip(categories, predicates):
            groups[category].append(predicate)

        task = {
            "schema": LOGIC_QUERY_SCHEMA,
            "action": action,
            "select": {
                "type": root_type.label.removeprefix("type:"),
                "attribute": root_attr.label.removeprefix("attr:"),
            },
            "where": groups,
        }
        confidence = min((item.confidence for item in evidence), default=0.0)
        return SemanticFrame(
            task=task,
            source=self.source,
            evidence=evidence,
            unresolved=tuple(unresolved_items),
            confidence=confidence,
        )


@dataclass(frozen=True)
class LogicPlanStep:
    step_id: str
    operation: str
    detail: dict[str, Any]


@dataclass(frozen=True)
class LogicExecutionPlan:
    schema: str
    task_digest: str
    world_digest: str
    steps: tuple[LogicPlanStep, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_digest": self.task_digest,
            "world_digest": self.world_digest,
            "steps": [
                {"step_id": step.step_id, "operation": step.operation, "detail": step.detail}
                for step in self.steps
            ],
        }


def _predicate_key(item: dict[str, Any]) -> tuple[str, str, str]:
    return (item["relation"], item["target_type"], item["target_attribute"])


def _world_index(world: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    by_id: dict[str, Any] = {}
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


def _optimized_predicate_matches(
    node_id: str,
    predicate: dict[str, Any],
    by_id: dict[str, Any],
    outgoing: dict[str, list[Any]],
) -> bool:
    for edge in outgoing.get(node_id, ()):
        if edge.relation != predicate["relation"]:
            continue
        target = by_id.get(edge.target)
        if (
            target is not None
            and target.kind == predicate["target_type"]
            and predicate["target_attribute"] in target.attributes
        ):
            return True
    return False


def reference_evaluate_logic(frame: SemanticFrame, world: Any) -> int | bool | list[str]:
    """Independent reference evaluator using direct graph scans, no query index."""
    if frame.task_schema != LOGIC_QUERY_SCHEMA:
        raise UnsupportedLogicPlan("reference evaluator requires a LogicQuery frame")
    task = frame.task
    root_type = task["select"]["type"]
    root_attr = task["select"]["attribute"]
    where = task["where"]
    selected: list[str] = []
    for candidate in world.nodes:
        if candidate.kind != root_type or root_attr not in candidate.attributes:
            continue

        def exists(predicate: dict[str, Any]) -> bool:
            for edge in world.edges:
                if edge.source != candidate.node_id or edge.relation != predicate["relation"]:
                    continue
                for target in world.nodes:
                    if (
                        target.node_id == edge.target
                        and target.kind == predicate["target_type"]
                        and predicate["target_attribute"] in target.attributes
                    ):
                        return True
            return False

        all_ok = all(exists(item) for item in where.get("all", []))
        any_predicates = where.get("any", [])
        any_ok = not any_predicates or any(exists(item) for item in any_predicates)
        none_ok = not any(exists(item) for item in where.get("none", []))
        if all_ok and any_ok and none_ok:
            selected.append(candidate.node_id)

    selected.sort()
    action = task["action"]
    if action == "count":
        return len(selected)
    if action == "exists":
        return bool(selected)
    return selected


class LogicQueryPlanner:
    """Build a deterministic plan and execute only predicates in the IR."""

    PLAN_SCHEMA = "WISE.LogicExecutionPlan.v1"

    def plan(self, frame: SemanticFrame, world: Any) -> LogicExecutionPlan:
        if frame.task_schema != LOGIC_QUERY_SCHEMA:
            raise UnsupportedLogicPlan("planner requires a LogicQuery frame")
        by_id, outgoing = _world_index(world)
        task = frame.task
        select = task["select"]
        roots = [
            node for node in world.nodes
            if node.kind == select["type"] and select["attribute"] in node.attributes
        ]
        estimates = []
        for predicate in task["where"].get("all", []):
            target_population = [
                node for node in world.nodes if node.kind == predicate["target_type"]
            ]
            target_fraction = (
                sum(predicate["target_attribute"] in node.attributes for node in target_population)
                / len(target_population)
                if target_population else 0.0
            )
            source_count = sum(
                any(edge.relation == predicate["relation"] for edge in outgoing.get(node.node_id, []))
                for node in roots
            )
            estimate = int(round(source_count * target_fraction))
            estimates.append((estimate, _predicate_key(predicate), predicate))
        estimates.sort(key=lambda item: (item[0], item[1]))
        ordered = [item[2] for item in estimates]
        steps = [
            LogicPlanStep("memory", "lookup_verified_memory", {}),
            LogicPlanStep("seed", "select_root_entities", {
                "entity_type": select["type"],
                "attribute": select["attribute"],
                "candidate_count": len(roots),
            }),
        ]
        for index, (estimate, _, predicate) in enumerate(estimates):
            steps.append(LogicPlanStep(
                f"all_{index + 1}", "filter_all_predicate",
                {"predicate": predicate, "estimated_candidates": estimate},
            ))
        if task["where"].get("any"):
            steps.append(LogicPlanStep(
                "any", "require_any_predicate",
                {"predicates": task["where"]["any"]},
            ))
        if task["where"].get("none"):
            steps.append(LogicPlanStep(
                "none", "exclude_none_predicates",
                {"predicates": task["where"]["none"]},
            ))
        steps.extend([
            LogicPlanStep("materialize", "materialize_answer", {"action": task["action"]}),
            LogicPlanStep("verify", "independent_reference_check", {}),
            LogicPlanStep("remember", "persist_only_if_verified", {}),
        ])
        return LogicExecutionPlan(
            self.PLAN_SCHEMA, _task_digest(frame), world_fingerprint(world), tuple(steps)
        )

    def execute(self, frame: SemanticFrame, world: Any, plan: LogicExecutionPlan):
        if plan.schema != self.PLAN_SCHEMA:
            raise UnsupportedLogicPlan("unsupported logic execution plan")
        if plan.task_digest != _task_digest(frame):
            raise UnsupportedLogicPlan("plan does not belong to this semantic task")
        if plan.world_digest != world_fingerprint(world):
            raise UnsupportedLogicPlan("plan is stale for this world")
        if frame.task_schema != LOGIC_QUERY_SCHEMA:
            raise UnsupportedLogicPlan("executor requires a LogicQuery frame")

        task = frame.task
        where = task["where"]
        by_id, outgoing = _world_index(world)
        planned_all = [
            step.detail["predicate"] for step in plan.steps
            if step.operation == "filter_all_predicate"
        ]
        if sorted(map(_predicate_key, planned_all)) != sorted(
            map(_predicate_key, where.get("all", []))
        ):
            raise UnsupportedLogicPlan("planned ALL predicates do not match the task")
        any_steps = [step for step in plan.steps if step.operation == "require_any_predicate"]
        none_steps = [step for step in plan.steps if step.operation == "exclude_none_predicates"]
        if (any_steps[0].detail["predicates"] if any_steps else []) != where.get("any", []):
            raise UnsupportedLogicPlan("planned ANY predicates do not match the task")
        if (none_steps[0].detail["predicates"] if none_steps else []) != where.get("none", []):
            raise UnsupportedLogicPlan("planned NONE predicates do not match the task")

        select = task["select"]
        candidates = {
            node.node_id for node in world.nodes
            if node.kind == select["type"] and select["attribute"] in node.attributes
        }
        for predicate in planned_all:
            candidates = {
                node_id for node_id in candidates
                if _optimized_predicate_matches(node_id, predicate, by_id, outgoing)
            }
        any_predicates = where.get("any", [])
        if any_predicates:
            accepted = {
                node_id for node_id in candidates
                if any(
                    _optimized_predicate_matches(node_id, predicate, by_id, outgoing)
                    for predicate in any_predicates
                )
            }
            candidates = accepted
        for predicate in where.get("none", []):
            candidates = {
                node_id for node_id in candidates
                if not _optimized_predicate_matches(node_id, predicate, by_id, outgoing)
            }

        selected = sorted(candidates)
        if task["action"] == "count":
            return len(selected)
        if task["action"] == "exists":
            return bool(selected)
        return selected


@dataclass(frozen=True)
class LogicAgentResult:
    frame: SemanticFrame
    plan: LogicExecutionPlan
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
    trace: tuple[dict[str, str], ...]


class LogicQueryAgent:
    """v1.4 end-to-end boolean reasoning through persistent verified memory."""

    def __init__(
        self,
        interpreter: LogicQueryInterpreter,
        memory: VerifiedMemory | None = None,
        planner: LogicQueryPlanner | None = None,
        minimum_confidence: float = 0.5,
    ) -> None:
        if not callable(getattr(interpreter, "interpret", None)):
            raise TypeError("interpreter must expose interpret(text)")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum confidence must be between zero and one")
        self.interpreter = interpreter
        self.memory = memory or VerifiedMemory()
        self.planner = planner or LogicQueryPlanner()
        self.minimum_confidence = minimum_confidence

    def solve(self, text: str, world: Any) -> LogicAgentResult:
        started = time.perf_counter()
        frame = self.interpreter.interpret(text)
        interpreted = time.perf_counter()
        if frame.task_schema != LOGIC_QUERY_SCHEMA or not frame.executable:
            raise UnsupportedLogicPlan("only validated LogicQuery frames can execute")
        if frame.confidence < self.minimum_confidence:
            raise UnsupportedLogicPlan("semantic confidence is below the execution threshold")

        plan = self.planner.plan(frame, world)
        planned = time.perf_counter()
        hit = self.memory.lookup(frame, world)
        execution_started = time.perf_counter()
        expected = reference_evaluate_logic(frame, world)
        memory_hit = hit is not None and hit.answer == expected
        memory_rejected = hit is not None and not memory_hit
        answer = hit.answer if memory_hit else self.planner.execute(frame, world, plan)
        executed = time.perf_counter()
        verified = answer == expected
        verification_finished = time.perf_counter()
        if verified:
            self.memory.remember(
                frame, world, answer, expected,
                provenance=f"{frame.source}:{LOGIC_QUERY_SCHEMA}:independent_reference_check",
            )
        trace = (
            {"operation": "interpret", "status": "completed"},
            {"operation": "lookup_verified_memory", "status": "hit" if memory_hit else (
                "rejected" if memory_rejected else "miss"
            )},
            {"operation": "plan_and_execute", "status": "reused_verified_result" if memory_hit else "completed"},
            {"operation": "independent_reference_check", "status": "passed" if verified else "failed"},
            {"operation": "persist_only_if_verified", "status": "persisted" if verified else "blocked"},
        )
        return LogicAgentResult(
            frame=frame,
            plan=plan,
            answer=answer,
            expected=expected,
            verified=verified,
            memory_hit=memory_hit,
            memory_rejected=memory_rejected,
            interpretation_ms=(interpreted - started) * 1000.0,
            planning_ms=(planned - interpreted) * 1000.0,
            execution_ms=(executed - execution_started) * 1000.0,
            verification_ms=(verification_finished - executed) * 1000.0,
            total_ms=(time.perf_counter() - started) * 1000.0,
            trace=trace,
        )
