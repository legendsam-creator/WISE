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
WORD_SENSE_PREDICTION_SCHEMA = "WISE.WordSensePrediction.v1"
MATH_PROBLEM_SCHEMA = "WISE.MathProblem.v1"
DECISION_PROBLEM_SCHEMA = "WISE.DecisionProblem.v1"
_SUPPORTED_TASK_SCHEMAS = {
    CONCEPT_QUERY_SCHEMA,
    LOGIC_QUERY_SCHEMA,
    INTENT_CLASSIFICATION_SCHEMA,
    SLOT_CLASSIFICATION_SCHEMA,
    SYMBOLIC_RULE_SCHEMA,
    SYMBOLIC_DISCOVERY_SCHEMA,
    WORD_SENSE_PREDICTION_SCHEMA,
    MATH_PROBLEM_SCHEMA,
    DECISION_PROBLEM_SCHEMA,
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


    if schema == WORD_SENSE_PREDICTION_SCHEMA:
        _nonempty(task.get("lemma"), "word_sense.lemma")
        if task.get("part_of_speech") not in {"n", "v", "a", "r"}:
            raise ValueError("word_sense.part_of_speech must be n, v, a, or r")
        _nonempty(task.get("method"), "word_sense.method")
        _nonempty(task.get("status"), "word_sense.status")
        top_synset_id = task.get("top_synset_id")
        if top_synset_id is not None:
            _nonempty(top_synset_id, "word_sense.top_synset_id")
        ranked = task.get("ranked_synsets")
        if not isinstance(ranked, list):
            raise ValueError("word_sense.ranked_synsets must be a list")
        seen_synsets: set[str] = set()
        previous_score = float("inf")
        for index, candidate in enumerate(ranked):
            if not isinstance(candidate, dict):
                raise ValueError("each ranked word-sense candidate must be an object")
            synset_id = _nonempty(candidate.get("synset_id"), "candidate.synset_id")
            if synset_id in seen_synsets:
                raise ValueError("ranked word-sense candidates must have unique synset IDs")
            seen_synsets.add(synset_id)
            score = _confidence(candidate.get("score"), "candidate.score")
            if score > previous_score + 1e-12:
                raise ValueError("ranked word-sense candidates must be ordered by descending score")
            previous_score = score
            if index == 0 and top_synset_id != synset_id:
                raise ValueError("top_synset_id must match the first ranked candidate")
        if top_synset_id is None and ranked:
            raise ValueError("abstaining word-sense predictions cannot contain ranked candidates")
        if top_synset_id is not None and not ranked:
            raise ValueError("a top word-sense candidate requires a ranked candidate list")
        accepted = task.get("accepted", False)
        if not isinstance(accepted, bool):
            raise ValueError("word_sense.accepted must be boolean")
        calibrated = task.get("calibrated_confidence")
        if calibrated is not None:
            calibrated = _confidence(calibrated, "word_sense.calibrated_confidence")
        threshold = task.get("acceptance_threshold")
        if threshold is not None:
            threshold = _confidence(threshold, "word_sense.acceptance_threshold")
        if accepted and (
            top_synset_id is None or calibrated is None or threshold is None
            or calibrated + 1e-12 < threshold
        ):
            raise ValueError(
                "an accepted word-sense prediction requires a candidate and "
                "calibrated confidence meeting an explicit acceptance threshold"
            )
        return

    if schema == MATH_PROBLEM_SCHEMA:
        operation = task.get("operation")
        if operation not in {
            "evaluate", "simplify", "solve_linear", "solve_quadratic",
            "differentiate", "integrate",
        }:
            raise ValueError("unsupported math operation")
        expression = _nonempty(task.get("expression"), "math.expression")
        if len(expression) > 2048:
            raise ValueError("math.expression exceeds the supported length limit")
        variable = task.get("variable")
        if variable is not None:
            _nonempty(variable, "math.variable")
        if operation in {"solve_linear", "solve_quadratic", "differentiate", "integrate"} and variable is None:
            raise ValueError(f"math.variable is required for {operation}")
        bindings = task.get("bindings", {})
        if not isinstance(bindings, dict) or len(bindings) > 32:
            raise ValueError("math.bindings must be an object with at most 32 entries")
        for name, value in bindings.items():
            _nonempty(name, "math.binding name")
            _nonempty(value, f"math.binding {name}")
        return

    if schema == DECISION_PROBLEM_SCHEMA:
        _nonempty(task.get("title"), "decision.title")
        criteria = task.get("criteria")
        scenarios = task.get("scenarios")
        alternatives = task.get("alternatives")
        evidence = task.get("evidence", [])
        if not isinstance(criteria, list) or not 1 <= len(criteria) <= 32:
            raise ValueError("decision.criteria must contain 1 to 32 criteria")
        if not isinstance(scenarios, list) or not 1 <= len(scenarios) <= 32:
            raise ValueError("decision.scenarios must contain 1 to 32 scenarios")
        if not isinstance(alternatives, list) or not 2 <= len(alternatives) <= 50:
            raise ValueError("decision.alternatives must contain 2 to 50 alternatives")
        if not isinstance(evidence, list) or len(evidence) > 256:
            raise ValueError("decision.evidence must be a list of at most 256 items")

        criterion_map: dict[str, dict[str, Any]] = {}
        total_weight = 0.0
        for item in criteria:
            if not isinstance(item, dict):
                raise ValueError("each decision criterion must be an object")
            name = _nonempty(item.get("name"), "criterion.name")
            if name in criterion_map:
                raise ValueError("decision criterion names must be unique")
            weight = item.get("weight")
            low = item.get("minimum")
            high = item.get("maximum")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(float(weight)) or not 0.0 <= float(weight) <= 1.0:
                raise ValueError("criterion.weight must be finite and between 0 and 1")
            if isinstance(low, bool) or not isinstance(low, (int, float)) or not isfinite(float(low)):
                raise ValueError("criterion.minimum must be finite")
            if isinstance(high, bool) or not isinstance(high, (int, float)) or not isfinite(float(high)) or float(high) <= float(low):
                raise ValueError("criterion.maximum must be finite and greater than minimum")
            if item.get("preference", "higher") not in {"higher", "lower"}:
                raise ValueError("criterion.preference must be higher or lower")
            threshold = item.get("required_threshold")
            if threshold is not None and (
                isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0
            ):
                raise ValueError("criterion.required_threshold must be between 0 and 1")
            criterion_map[name] = item
            total_weight += float(weight)
        if abs(total_weight - 1.0) > 1e-9:
            raise ValueError("decision criterion weights must sum to 1")

        scenario_names: set[str] = set()
        total_probability = 0.0
        for item in scenarios:
            if not isinstance(item, dict):
                raise ValueError("each decision scenario must be an object")
            name = _nonempty(item.get("name"), "scenario.name")
            if name in scenario_names:
                raise ValueError("decision scenario names must be unique")
            probability = item.get("probability")
            if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not isfinite(float(probability)) or not 0.0 < float(probability) <= 1.0:
                raise ValueError("scenario.probability must be finite and in (0, 1]")
            scenario_names.add(name)
            total_probability += float(probability)
        if abs(total_probability - 1.0) > 1e-9:
            raise ValueError("decision scenario probabilities must sum to 1")

        alternative_names: set[str] = set()
        for item in alternatives:
            if not isinstance(item, dict):
                raise ValueError("each decision alternative must be an object")
            name = _nonempty(item.get("name"), "alternative.name")
            if name in alternative_names:
                raise ValueError("decision alternative names must be unique")
            alternative_names.add(name)
            reversibility = item.get("reversibility", 0.0)
            if isinstance(reversibility, bool) or not isinstance(reversibility, (int, float)) or not isfinite(float(reversibility)) or not 0.0 <= float(reversibility) <= 1.0:
                raise ValueError("alternative.reversibility must be between 0 and 1")
            outcomes = item.get("outcomes")
            if not isinstance(outcomes, dict) or set(outcomes) != scenario_names:
                raise ValueError("alternative outcomes must define every scenario exactly once")
            for scenario_name, values in outcomes.items():
                if not isinstance(values, dict) or set(values) != set(criterion_map):
                    raise ValueError(f"outcomes for {scenario_name!r} must define every criterion exactly once")
                for criterion_name, raw in values.items():
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not isfinite(float(raw)):
                        raise ValueError("decision outcome values must be finite numbers")
                    criterion = criterion_map[criterion_name]
                    if not float(criterion["minimum"]) <= float(raw) <= float(criterion["maximum"]):
                        raise ValueError(f"outcome {criterion_name!r} is outside its declared bounds")

        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError("each decision evidence item must be an object")
            _nonempty(item.get("source"), "evidence.source")
            _nonempty(item.get("claim"), "evidence.claim")
            reliability = item.get("reliability")
            if isinstance(reliability, bool) or not isinstance(reliability, (int, float)) or not isfinite(float(reliability)) or not 0.0 <= float(reliability) <= 1.0:
                raise ValueError("evidence.reliability must be between 0 and 1")
            applies_to = item.get("alternatives")
            if applies_to is not None:
                if not isinstance(applies_to, list) or not set(applies_to).issubset(alternative_names):
                    raise ValueError("evidence.alternatives must reference known alternatives")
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
    def from_word_sense_prediction(
        cls,
        prediction: Any,
        source: str,
        *,
        calibrated_confidence: float | None = None,
        acceptance_threshold: float | None = None,
        surface: str | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> "SemanticFrame":
        """Adapt WSD output using an explicit calibrated selective-acceptance threshold.

        The adapter derives acceptance from calibrated confidence and threshold.
        Raw candidate scores are never treated as calibrated confidence, and a
        WSD prediction remains non-executable regardless of acceptance.
        """
        raw_ranked = getattr(prediction, "ranked_synsets", None)
        if not isinstance(raw_ranked, (tuple, list)):
            raise TypeError("prediction.ranked_synsets must be a sequence")
        ranked: list[dict[str, Any]] = []
        for item in raw_ranked:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each ranked_synsets item must be a (synset_id, score) pair")
            ranked.append({"synset_id": str(item[0]), "score": float(item[1])})

        calibrated = (
            None if calibrated_confidence is None
            else _confidence(calibrated_confidence, "calibrated_confidence")
        )
        threshold = (
            None if acceptance_threshold is None
            else _confidence(acceptance_threshold, "acceptance_threshold")
        )
        top_synset_id = getattr(prediction, "top_synset_id", None)
        accepted = (
            top_synset_id is not None
            and calibrated is not None
            and threshold is not None
            and calibrated + 1e-12 >= threshold
        )

        span_values = (surface, start, end)
        if any(value is not None for value in span_values) and not all(
            value is not None for value in span_values
        ):
            raise ValueError("surface, start and end must be supplied together")
        evidence: tuple[SemanticEvidence, ...] = ()
        unresolved: tuple[UnresolvedEvidence, ...] = ()
        if surface is not None:
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                raise ValueError("WSD surface span must satisfy 0 <= start <= end")
            lemma = str(getattr(prediction, "lemma", ""))
            if accepted and top_synset_id is not None:
                evidence = (SemanticEvidence(
                    surface=surface,
                    label=f"word_sense:{lemma}:{top_synset_id}",
                    start=start,
                    end=end,
                    confidence=calibrated or 0.0,
                    source=source,
                ),)
            else:
                if top_synset_id is None:
                    reason = "no_candidate_sense"
                elif calibrated is None or threshold is None:
                    reason = "no_calibrated_acceptance_threshold"
                else:
                    reason = "below_calibrated_acceptance_threshold"
                unresolved = (UnresolvedEvidence(
                    surface=surface,
                    start=start,
                    end=end,
                    reason=reason,
                    source=source,
                ),)

        task = {
            "schema": WORD_SENSE_PREDICTION_SCHEMA,
            "lemma": getattr(prediction, "lemma", None),
            "part_of_speech": getattr(prediction, "part_of_speech", None),
            "method": getattr(prediction, "method", None),
            "top_synset_id": top_synset_id,
            "ranked_synsets": ranked,
            "status": getattr(prediction, "status", None),
            "accepted": accepted,
            "calibrated_confidence": calibrated,
            "acceptance_threshold": threshold,
        }
        return cls(
            task=task,
            source=source,
            evidence=evidence,
            unresolved=unresolved,
            confidence=calibrated if accepted and calibrated is not None else 0.0,
        )

    @classmethod
    def from_intent_prediction(cls, prediction: Any, source: str) -> "SemanticFrame":
        return cls.from_classification(prediction, source, INTENT_CLASSIFICATION_SCHEMA)

