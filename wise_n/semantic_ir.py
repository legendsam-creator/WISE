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
COMPOSITIONAL_MEANING_PREDICTION_SCHEMA = "WISE.CompositionalMeaningPrediction.v1"
_SUPPORTED_TASK_SCHEMAS = {
    CONCEPT_QUERY_SCHEMA,
    LOGIC_QUERY_SCHEMA,
    INTENT_CLASSIFICATION_SCHEMA,
    SLOT_CLASSIFICATION_SCHEMA,
    SYMBOLIC_RULE_SCHEMA,
    SYMBOLIC_DISCOVERY_SCHEMA,
    WORD_SENSE_PREDICTION_SCHEMA,
    COMPOSITIONAL_MEANING_PREDICTION_SCHEMA,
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


    if schema == COMPOSITIONAL_MEANING_PREDICTION_SCHEMA:
        _nonempty(task.get("expression"), "meaning.expression")
        _nonempty(task.get("normalized_expression"), "meaning.normalized_expression")
        if task.get("inflectional_lemma") is not None:
            _nonempty(task.get("inflectional_lemma"), "meaning.inflectional_lemma")
        if task.get("inflectional_rule") is not None:
            _nonempty(task.get("inflectional_rule"), "meaning.inflectional_rule")
        status = task.get("status")
        if status not in {
            "selected", "ambiguous", "abstained", "unscored",
            "no_lexical_or_compositional_candidate",
        }:
            raise ValueError("unsupported compositional-meaning status")
        policy = task.get("selection_policy")
        if not isinstance(policy, dict):
            raise ValueError("meaning.selection_policy must be an object")
        minimum_support = _confidence(
            policy.get("minimum_support_probability"), "minimum_support_probability"
        )
        minimum_posterior = _confidence(
            policy.get("minimum_posterior_probability"), "minimum_posterior_probability"
        )
        minimum_margin = _confidence(
            policy.get("minimum_margin"), "minimum_margin"
        )
        _nonempty(policy.get("threshold_source"), "meaning.threshold_source")
        ranked = task.get("ranked_candidates")
        if not isinstance(ranked, list):
            raise ValueError("meaning.ranked_candidates must be a list")
        seen: set[str] = set()
        previous = float("inf")
        for index, candidate in enumerate(ranked):
            if not isinstance(candidate, dict):
                raise ValueError("each meaning candidate must be an object")
            candidate_id = _nonempty(candidate.get("candidate_id"), "candidate.candidate_id")
            if candidate_id in seen:
                raise ValueError("meaning candidate IDs must be unique")
            seen.add(candidate_id)
            if candidate.get("kind") not in {"lexical_sense", "morphological_composition"}:
                raise ValueError("unsupported meaning-candidate kind")
            _nonempty(candidate.get("lemma"), "candidate.lemma")
            if candidate.get("part_of_speech") not in {"n", "v", "a", "s", "r"}:
                raise ValueError("meaning candidate has unsupported part of speech")
            _nonempty(candidate.get("source"), "candidate.source")
            support = _confidence(candidate.get("support_probability"), "support_probability")
            posterior = _confidence(candidate.get("posterior_probability"), "posterior_probability")
            margin = _confidence(candidate.get("margin"), "candidate.margin")
            _confidence(candidate.get("morphology_confidence", 0.0), "candidate.morphology_confidence")
            if posterior > previous + 1e-12:
                raise ValueError("meaning candidates must be ordered by descending posterior")
            previous = posterior
            if candidate.get("synset_id") is not None:
                _nonempty(candidate.get("synset_id"), "candidate.synset_id")
            if candidate.get("operation") is not None:
                _nonempty(candidate.get("operation"), "candidate.operation")
            spelling_change = candidate.get("spelling_change", "direct")
            if spelling_change not in {
                "direct", "silent_e_drop", "y_to_i", "consonant_doubling"
            }:
                raise ValueError("meaning candidate has an unsupported spelling change")
            morphemes = candidate.get("morphemes", [])
            if not isinstance(morphemes, list) or any(not isinstance(item, str) or not item for item in morphemes):
                raise ValueError("candidate.morphemes must be a list of non-empty strings")
            if candidate["kind"] == "morphological_composition" and (
                candidate.get("operation") is None or len(morphemes) < 2
            ):
                raise ValueError("morphological candidates need an operation and morpheme sequence")
            if candidate["kind"] == "lexical_sense" and candidate.get("operation") is not None:
                raise ValueError("lexical-sense candidates cannot contain a derivational operation")
            # The explicit support/posterior fields remain separate. Neither is
            # silently renamed calibrated_confidence.
        if ranked:
            expected_margin = ranked[0]["posterior_probability"] - (
                ranked[1]["posterior_probability"] if len(ranked) > 1 else 0.0
            )
            if abs(ranked[0]["margin"] - expected_margin) > 1e-9:
                raise ValueError("top-candidate margin must match the first two posterior scores")
            if sum(item["posterior_probability"] for item in ranked) > 1.0 + 1e-9:
                raise ValueError("meaning posterior mass cannot exceed 1")
        selected = task.get("selected_candidate_id")
        if selected is not None:
            _nonempty(selected, "meaning.selected_candidate_id")
            if selected not in seen:
                raise ValueError("selected meaning candidate must be present in ranked_candidates")
        if status == "selected":
            if selected is None or not ranked or selected != ranked[0]["candidate_id"]:
                raise ValueError("selected meaning must choose the highest-ranked candidate")
            top = ranked[0]
            second = ranked[1]["posterior_probability"] if len(ranked) > 1 else 0.0
            if (
                top["support_probability"] + 1e-12 < minimum_support
                or top["posterior_probability"] + 1e-12 < minimum_posterior
                or top["posterior_probability"] - second + 1e-12 < minimum_margin
            ):
                raise ValueError("selected meaning does not satisfy its explicit selection policy")
        elif selected is not None:
            raise ValueError("an ambiguous or abstained meaning cannot select a candidate")
        if not ranked and status not in {"abstained", "no_lexical_or_compositional_candidate"}:
            raise ValueError("empty meaning candidate sets must be explicitly abstained")
        next_observation = task.get("next_observation")
        if next_observation is not None and (
            not isinstance(next_observation, str) or not next_observation.strip()
        ):
            raise ValueError("next_observation must be non-empty text when present")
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
    def from_compositional_meaning(
        cls,
        analysis: Any,
        source: str,
        *,
        surface: str | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> "SemanticFrame":
        """Adapt LSE compositional-meaning output without making it executable.

        Candidate posterior and support scores remain explicitly named as model
        scores; they are not relabelled as calibrated confidence. Selection is
        revalidated against the analysis' recorded support, posterior and margin
        policy before any evidence is accepted.
        """
        decision = getattr(analysis, "decision", None)
        candidates = tuple(getattr(analysis, "candidates", ()))
        ranked_views = tuple(getattr(decision, "ranked_views", ()))
        candidate_by_id = {item.view_id: item for item in candidates}
        ranked: list[dict[str, Any]] = []
        for index, item in enumerate(ranked_views):
            candidate = candidate_by_id.get(item.view_id)
            if candidate is None:
                raise ValueError("LSE ranked a candidate absent from the meaning candidate inventory")
            second = (
                ranked_views[index + 1].posterior_probability
                if index + 1 < len(ranked_views) else 0.0
            )
            ranked.append({
                "candidate_id": item.view_id,
                "kind": "morphological_composition" if candidate.operation else "lexical_sense",
                "lemma": candidate.lemma,
                "part_of_speech": candidate.part_of_speech,
                "gloss": candidate.gloss,
                "source": candidate.source,
                "synset_id": candidate.synset_id,
                "operation": candidate.operation,
                "morphemes": list(candidate.morphemes),
                "spelling_change": candidate.spelling_change,
                "morphology_confidence": float(candidate.morphology_confidence),
                "support_probability": float(item.support_probability),
                "posterior_probability": float(item.posterior_probability),
                "margin": float(item.posterior_probability - second),
            })

        minimum_support = float(getattr(analysis, "minimum_support_probability", 0.5))
        minimum_posterior = float(getattr(analysis, "minimum_posterior", 0.75))
        minimum_margin = float(getattr(analysis, "minimum_margin", 0.20))
        threshold_source = str(getattr(analysis, "threshold_source", "fixed_v19_default"))
        selected_id = getattr(decision, "selected_view_id", None)
        status = str(getattr(analysis, "status", getattr(decision, "status", "abstained")))
        if selected_id is not None:
            if not ranked or selected_id != ranked[0]["candidate_id"]:
                raise ValueError("LSE selected candidate is not the top-ranked candidate")
            top = ranked[0]
            second = ranked[1]["posterior_probability"] if len(ranked) > 1 else 0.0
            if (
                top["support_probability"] < minimum_support
                or top["posterior_probability"] < minimum_posterior
                or top["posterior_probability"] - second < minimum_margin
            ):
                raise ValueError("LSE selection does not satisfy the recorded threshold policy")

        span_values = (surface, start, end)
        if any(value is not None for value in span_values) and not all(
            value is not None for value in span_values
        ):
            raise ValueError("surface, start and end must be supplied together")
        evidence: tuple[SemanticEvidence, ...] = ()
        unresolved: tuple[UnresolvedEvidence, ...] = ()
        confidence = 0.0
        if selected_id is not None:
            selected = ranked[0]
            confidence = selected["posterior_probability"]
            if surface is not None:
                if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                    raise ValueError("meaning target span must satisfy 0 <= start <= end")
                evidence = (SemanticEvidence(
                    surface=surface,
                    label=f"meaning_candidate:{selected_id}",
                    start=start,
                    end=end,
                    confidence=confidence,
                    source=f"{source}:lse_posterior",
                ),)
        elif surface is not None:
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
                raise ValueError("meaning target span must satisfy 0 <= start <= end")
            unresolved = (UnresolvedEvidence(
                surface=surface,
                start=start,
                end=end,
                reason=f"compositional_meaning_{status}",
                source=source,
            ),)

        task = {
            "schema": COMPOSITIONAL_MEANING_PREDICTION_SCHEMA,
            "expression": str(getattr(analysis, "expression", "")),
            "normalized_expression": str(getattr(analysis, "normalized_expression", "")),
            "inflectional_lemma": getattr(analysis, "inflectional_lemma", None),
            "inflectional_rule": getattr(analysis, "inflectional_rule", None),
            "status": status,
            "selected_candidate_id": selected_id,
            "selection_policy": {
                "minimum_support_probability": minimum_support,
                "minimum_posterior_probability": minimum_posterior,
                "minimum_margin": minimum_margin,
                "threshold_source": threshold_source,
            },
            "ranked_candidates": ranked,
            "next_observation": getattr(analysis, "next_observation", None),
        }
        return cls(
            task=task,
            source=source,
            evidence=evidence,
            unresolved=unresolved,
            confidence=confidence,
        )

    @classmethod
    def from_intent_prediction(cls, prediction: Any, source: str) -> "SemanticFrame":
        return cls.from_classification(prediction, source, INTENT_CLASSIFICATION_SCHEMA)

