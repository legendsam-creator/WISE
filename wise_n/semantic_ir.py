"""Shared, versioned semantic representation for all WISE learning routes.

The frame deliberately separates an interpreted task from the evidence that
supports it. Intent classifications are representable but are not executable
commands.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable

SEMANTIC_FRAME_SCHEMA = "WISE.SemanticFrame.v1"
CONCEPT_QUERY_SCHEMA = "WISE.ConceptQuery.v1"
LOGIC_QUERY_SCHEMA = "WISE.LogicQuery.v1"
INTENT_CLASSIFICATION_SCHEMA = "WISE.IntentClassification.v1"
SLOT_CLASSIFICATION_SCHEMA = "WISE.SlotClassification.v1"
SYMBOLIC_RULE_SCHEMA = "WISE.SymbolicRule.v1"
SYMBOLIC_DISCOVERY_SCHEMA = "WISE.SymbolicDiscovery.v1"
_SUPPORTED_TASK_SCHEMAS = {
    CONCEPT_QUERY_SCHEMA,
    LOGIC_QUERY_SCHEMA,
    INTENT_CLASSIFICATION_SCHEMA,
    SLOT_CLASSIFICATION_SCHEMA,
    SYMBOLIC_RULE_SCHEMA,
    SYMBOLIC_DISCOVERY_SCHEMA,
}


def _confidence(value: float, field: str = "confidence") -> float:
    number = float(value)
    # Sparse cosine/normalization math can exceed one by a few machine epsilons.
    # Clamp only that rounding noise; materially invalid values still fail closed.
    tolerance = 1e-12
    if not isfinite(number) or number < -tolerance or number > 1.0 + tolerance:
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    return min(1.0, max(0.0, number))


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class SemanticEvidence:
    """One grounded surface form, with source and confidence preserved."""

    surface: str
    label: str
    start: int
    end: int
    confidence: float
    source: str
    support: int | None = None

    def __post_init__(self) -> None:
        _nonempty(self.surface, "surface")
        _nonempty(self.label, "label")
        _nonempty(self.source, "source")
        if self.start < 0 or self.end < self.start:
            raise ValueError("evidence span must satisfy 0 <= start <= end")
        object.__setattr__(self, "confidence", _confidence(self.confidence))
        if self.support is not None and self.support < 0:
            raise ValueError("support cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "source": self.source,
            "support": self.support,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SemanticEvidence":
        return cls(**value)


@dataclass(frozen=True)
class UnresolvedEvidence:
    """An input span the learner could not ground safely."""

    surface: str
    start: int
    end: int
    reason: str
    source: str

    def __post_init__(self) -> None:
        _nonempty(self.surface, "surface")
        _nonempty(self.reason, "reason")
        _nonempty(self.source, "source")
        if self.start < 0 or self.end < self.start:
            raise ValueError("unresolved span must satisfy 0 <= start <= end")

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
            "reason": self.reason,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "UnresolvedEvidence":
        return cls(**value)


def _validate_constraint(value: Any, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("concept query nesting exceeds the supported safety limit")
    if not isinstance(value, dict):
        raise ValueError("each relationship constraint must be an object")
    for field in ("relation", "target_type", "target_attribute"):
        _nonempty(value.get(field), f"constraint.{field}")
    nested = value.get("target_where_all", [])
    if not isinstance(nested, list):
        raise ValueError("target_where_all must be a list")
    for child in nested:
        _validate_constraint(child, depth + 1)


def validate_task(task: dict[str, Any]) -> None:
    if not isinstance(task, dict):
        raise ValueError("task must be an object")
    schema = task.get("schema")
    if schema not in _SUPPORTED_TASK_SCHEMAS:
        raise ValueError(f"unsupported task schema: {schema!r}")

    if schema == CONCEPT_QUERY_SCHEMA:
        action = task.get("action")
        if action not in {"count", "list", "exists", "matches"}:
            raise ValueError("unsupported concept-query action")
        select = task.get("select")
        if not isinstance(select, dict):
            raise ValueError("concept query select must be an object")
        _nonempty(select.get("type"), "select.type")
        _nonempty(select.get("attribute"), "select.attribute")
        constraints = task.get("where_all", [])
        if not isinstance(constraints, list):
            raise ValueError("where_all must be a list")
        for constraint in constraints:
            _validate_constraint(constraint)
        return

    if schema == LOGIC_QUERY_SCHEMA:
        action = task.get("action")
        if action not in {"count", "list", "exists", "matches"}:
            raise ValueError("unsupported logic-query action")
        select = task.get("select")
        if not isinstance(select, dict):
            raise ValueError("logic query select must be an object")
        _nonempty(select.get("type"), "select.type")
        _nonempty(select.get("attribute"), "select.attribute")
        where = task.get("where")
        if not isinstance(where, dict):
            raise ValueError("logic query where must be an object")
        if set(where) - {"all", "any", "none"}:
            raise ValueError("logic query where contains unsupported groups")
        total = 0
        for group in ("all", "any", "none"):
            predicates = where.get(group, [])
            if not isinstance(predicates, list):
                raise ValueError(f"logic query {group} group must be a list")
            total += len(predicates)
            for predicate in predicates:
                _validate_constraint(predicate)
        if total == 0:
            raise ValueError("logic query must contain at least one predicate")
        return

    if schema == SYMBOLIC_RULE_SCHEMA:
        _nonempty(task.get("name"), "rule.name")
        _nonempty(task.get("root_type"), "rule.root_type")
        _nonempty(task.get("root_attribute"), "rule.root_attribute")
        predicates = task.get("predicates")
        if not isinstance(predicates, list):
            raise ValueError("rule.predicates must be a list")
        for predicate in predicates:
            if not isinstance(predicate, dict) or not isinstance(predicate.get("path"), list):
                raise ValueError("each rule predicate needs a path list")
            path = predicate["path"]
            if not 1 <= len(path) <= 3:
                raise ValueError("symbolic rule path depth must be between 1 and 3")
            if not isinstance(predicate.get("negated", False), bool):
                raise ValueError("predicate.negated must be boolean")
            for step in path:
                if not isinstance(step, dict):
                    raise ValueError("path steps must be objects")
                for field in ("relation", "target_type", "target_attribute"):
                    _nonempty(step.get(field), f"path_step.{field}")
        for field in ("support", "counterexamples"):
            amount = task.get(field)
            if amount is not None and (not isinstance(amount, int) or amount < 0):
                raise ValueError(f"rule.{field} must be a non-negative integer")
        return

    if schema == SYMBOLIC_DISCOVERY_SCHEMA:
        if task.get("artifact_type") not in {"primitive_inventory", "relation_equivalence"}:
            raise ValueError("unsupported symbolic discovery artifact type")
        data = task.get("data")
        if not isinstance(data, dict):
            raise ValueError("symbolic discovery data must be an object")
        if task["artifact_type"] == "primitive_inventory":
            for field in ("node_types", "attributes", "relations"):
                if not isinstance(data.get(field), list):
                    raise ValueError(f"primitive inventory {field} must be a list")
        else:
            if not isinstance(data.get("groups"), list) or not isinstance(data.get("profiles"), list):
                raise ValueError("relation-equivalence data needs profiles and groups")
        return

    if schema == INTENT_CLASSIFICATION_SCHEMA:
        candidate = task.get("candidate")
        label = task.get("label")
        if candidate is not None:
            _nonempty(candidate, "candidate")
        if label is not None:
            _nonempty(label, "label")
        if task.get("status") not in {
            "accepted", "ambiguous", "low_evidence", "no_known_features",
            "untrained", "empty_input",
        }:
            raise ValueError("unsupported intent-classification status")
        _confidence(task.get("score", 0.0), "score")
        _confidence(task.get("margin", 0.0), "margin")
        return

    # Slot classification uses the same explicit abstention representation.
    if schema == SLOT_CLASSIFICATION_SCHEMA:
        candidate = task.get("candidate")
        label = task.get("label")
        if candidate is not None:
            _nonempty(candidate, "candidate")
        if label is not None:
            _nonempty(label, "label")
        _nonempty(task.get("status"), "status")
        _confidence(task.get("score", 0.0), "score")
        _confidence(task.get("margin", 0.0), "margin")


@dataclass(frozen=True)
class SemanticFrame:
    """Common envelope for query meaning and classification evidence."""

    task: dict[str, Any]
    source: str
    evidence: tuple[SemanticEvidence, ...] = ()
    unresolved: tuple[UnresolvedEvidence, ...] = ()
    confidence: float = 1.0

    def __post_init__(self) -> None:
        copied = deepcopy(self.task)
        validate_task(copied)
        if copied.get("schema") in {INTENT_CLASSIFICATION_SCHEMA, SLOT_CLASSIFICATION_SCHEMA}:
            copied["score"] = _confidence(copied.get("score", 0.0), "score")
            copied["margin"] = _confidence(copied.get("margin", 0.0), "margin")
        object.__setattr__(self, "task", copied)
        object.__setattr__(self, "source", _nonempty(self.source, "source"))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "unresolved", tuple(self.unresolved))
        object.__setattr__(self, "confidence", _confidence(self.confidence))

    @property
    def schema(self) -> str:
        return SEMANTIC_FRAME_SCHEMA

    @property
    def task_schema(self) -> str:
        return str(self.task["schema"])

    @property
    def executable(self) -> bool:
        return self.task_schema in {CONCEPT_QUERY_SCHEMA, LOGIC_QUERY_SCHEMA, SYMBOLIC_RULE_SCHEMA}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SEMANTIC_FRAME_SCHEMA,
            "source": self.source,
            "confidence": self.confidence,
            "task": deepcopy(self.task),
            "evidence": [item.to_dict() for item in self.evidence],
            "unresolved": [item.to_dict() for item in self.unresolved],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SemanticFrame":
        if not isinstance(value, dict) or value.get("schema") != SEMANTIC_FRAME_SCHEMA:
            raise ValueError("unsupported semantic-frame schema")
        evidence = value.get("evidence", [])
        unresolved = value.get("unresolved", [])
        if not isinstance(evidence, list) or not isinstance(unresolved, list):
            raise ValueError("evidence and unresolved must be lists")
        return cls(
            task=value["task"],
            source=value["source"],
            confidence=value.get("confidence", 1.0),
            evidence=tuple(SemanticEvidence.from_dict(item) for item in evidence),
            unresolved=tuple(UnresolvedEvidence.from_dict(item) for item in unresolved),
        )

    @classmethod
    def from_concept_query(
        cls,
        query: Any,
        source: str,
        evidence: Iterable[SemanticEvidence] = (),
        unresolved: Iterable[UnresolvedEvidence] = (),
    ) -> "SemanticFrame":
        if not callable(getattr(query, "to_task_ir", None)):
            raise TypeError("query must expose to_task_ir()")
        items = tuple(evidence)
        confidence = min((item.confidence for item in items), default=1.0)
        return cls(
            task=query.to_task_ir(),
            source=source,
            evidence=items,
            unresolved=tuple(unresolved),
            confidence=confidence,
        )

    @classmethod
    def from_classification(
        cls,
        prediction: Any,
        source: str,
        task_schema: str = INTENT_CLASSIFICATION_SCHEMA,
    ) -> "SemanticFrame":
        if task_schema not in {INTENT_CLASSIFICATION_SCHEMA, SLOT_CLASSIFICATION_SCHEMA}:
            raise ValueError("classification task_schema must be intent or slot classification")
        task = {
            "schema": task_schema,
            "candidate": prediction.candidate,
            "label": prediction.label,
            "score": float(prediction.score),
            "margin": float(prediction.margin),
            "status": prediction.status,
        }
        return cls(
            task=task,
            source=source,
            confidence=float(prediction.score) if prediction.label is not None else 0.0,
        )

    @classmethod
    def from_intent_prediction(cls, prediction: Any, source: str) -> "SemanticFrame":
        return cls.from_classification(prediction, source, INTENT_CLASSIFICATION_SCHEMA)

