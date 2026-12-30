"""Example-driven concept and reasoning-operator discovery (WISE v1.4).

Concepts and operators are learned from labeled graph examples, not selected
from a fixed domain vocabulary. Candidate operators remain non-executable
until separate validation data demonstrates both positive coverage and
counterexample rejection. A final held-out set is reported independently.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Sequence

from .robust_induction_v06 import (
    LabeledGraphExample,
    PathPattern,
    PathStep,
    RelationalConcept,
    RelationalConceptInducer,
    path_exists,
)
from .world import World


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


_CONCEPT_PROMOTION_SEAL = object()
_OPERATOR_PROMOTION_SEAL = object()


def _validation_digest(fingerprint: str, metrics: "ClassificationMetrics",
                       accepted: bool, reason: str) -> str:
    return _digest({
        "fingerprint": fingerprint,
        "metrics": {
            "true_positive": metrics.true_positive,
            "false_positive": metrics.false_positive,
            "true_negative": metrics.true_negative,
            "false_negative": metrics.false_negative,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "accuracy": metrics.accuracy,
            "examples": metrics.examples,
        },
        "accepted": accepted,
        "reason": reason,
    })


@dataclass(frozen=True)
class ClassificationMetrics:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    accuracy: float
    examples: int

    @property
    def counterexamples_accepted(self) -> int:
        return self.false_positive


def _metrics(predictions: Sequence[tuple[bool, bool]]) -> ClassificationMetrics:
    if not predictions:
        raise ValueError("evaluation requires at least one labeled example")
    tp = sum(actual and predicted for actual, predicted in predictions)
    fp = sum((not actual) and predicted for actual, predicted in predictions)
    tn = sum((not actual) and (not predicted) for actual, predicted in predictions)
    fn = sum(actual and (not predicted) for actual, predicted in predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / len(predictions)
    return ClassificationMetrics(tp, fp, tn, fn, precision, recall, accuracy, len(predictions))


def _validate_split(examples: Sequence[LabeledGraphExample], name: str) -> None:
    if not examples:
        raise ValueError(f"{name} split cannot be empty")
    labels = {item.positive for item in examples}
    if labels != {False, True}:
        raise ValueError(f"{name} split must contain positive and negative examples")
    for item in examples:
        if not any(node.node_id == item.node_id for node in item.world.nodes):
            raise ValueError(f"{name} example references missing node {item.node_id!r}")


@dataclass(frozen=True)
class ConceptProposal:
    name: str
    rule: RelationalConcept
    train_metrics: ClassificationMetrics
    fingerprint: str


@dataclass(frozen=True)
class ConceptValidation:
    proposal_fingerprint: str
    metrics: ClassificationMetrics
    accepted: bool
    reason: str


@dataclass(frozen=True)
class PromotedConcept:
    name: str
    rule: RelationalConcept
    validation: ConceptValidation
    _promotion_seal: object = field(default=None, repr=False, compare=False)

    @property
    def executable(self) -> bool:
        return self._promotion_seal is _CONCEPT_PROMOTION_SEAL

    def matches(self, world: World, node_id: str) -> bool:
        if not self.executable:
            raise PermissionError("concept has not passed the learner's validation promotion gate")
        return self.rule.matches(world, node_id)


class ExampleConceptLearner:
    """Learn a new relational concept from positive and negative examples.

    The underlying path inducer derives candidate paths from the supplied
    worlds. It does not require domain-specific type, attribute or relation
    names. Promotion requires a separate balanced validation split.
    """

    def __init__(
        self,
        max_depth: int = 3,
        max_predicates: int = 4,
        max_patterns: int = 512,
        require_perfect_validation: bool = True,
    ) -> None:
        self.inducer = RelationalConceptInducer(
            max_depth=max_depth,
            max_predicates=max_predicates,
            max_patterns=max_patterns,
        )
        self.require_perfect_validation = require_perfect_validation
        self._validated_certificates: set[str] = set()

    @staticmethod
    def _fingerprint(rule: RelationalConcept) -> str:
        return _digest(rule.to_dict())

    def propose(
        self,
        name: str,
        training: Sequence[LabeledGraphExample],
    ) -> ConceptProposal:
        _validate_split(training, "training")
        rule = self.inducer.induce(name, training)
        metrics = _metrics([
            (item.positive, rule.matches(item.world, item.node_id))
            for item in training
        ])
        if metrics.false_positive or metrics.false_negative:
            raise AssertionError("inducer returned a rule inconsistent with its training examples")
        return ConceptProposal(name, rule, metrics, self._fingerprint(rule))

    def validate(
        self,
        proposal: ConceptProposal,
        validation: Sequence[LabeledGraphExample],
    ) -> ConceptValidation:
        _validate_split(validation, "validation")
        if proposal.fingerprint != self._fingerprint(proposal.rule):
            raise ValueError("concept proposal fingerprint is invalid")
        metrics = _metrics([
            (item.positive, proposal.rule.matches(item.world, item.node_id))
            for item in validation
        ])
        accepted = (
            metrics.true_positive > 0
            and metrics.true_negative > 0
            and metrics.false_positive == 0
            and (
                not self.require_perfect_validation
                or metrics.false_negative == 0
            )
        )
        reason = (
            "validated without false positives or false negatives"
            if accepted else
            "rejected: validation failed to cover positives or reject counterexamples"
        )
        report = ConceptValidation(proposal.fingerprint, metrics, accepted, reason)
        if accepted:
            self._validated_certificates.add(
                _validation_digest(proposal.fingerprint, metrics, accepted, reason)
            )
        return report

    def promote(
        self,
        proposal: ConceptProposal,
        validation: ConceptValidation,
    ) -> PromotedConcept:
        if validation.proposal_fingerprint != proposal.fingerprint:
            raise ValueError("validation certificate belongs to a different concept proposal")
        if not validation.accepted:
            raise ValueError("concept proposal cannot be promoted without passing validation")
        certificate = _validation_digest(
            validation.proposal_fingerprint, validation.metrics,
            validation.accepted, validation.reason,
        )
        if certificate not in self._validated_certificates:
            raise ValueError("concept validation certificate was not issued by this learner")
        return PromotedConcept(
            proposal.name, proposal.rule, validation, _CONCEPT_PROMOTION_SEAL
        )

    def evaluate_heldout(
        self,
        promoted: PromotedConcept,
        heldout: Sequence[LabeledGraphExample],
    ) -> ClassificationMetrics:
        _validate_split(heldout, "held-out")
        return _metrics([
            (item.positive, promoted.matches(item.world, item.node_id))
            for item in heldout
        ])


@dataclass(frozen=True)
class OperatorExample:
    world: World
    source_id: str
    target_id: str
    positive: bool


def _node_map(world: World):
    nodes = {}
    for node in world.nodes:
        if node.node_id in nodes:
            raise ValueError(f"duplicate node id: {node.node_id}")
        nodes[node.node_id] = node
    for edge in world.edges:
        if edge.source not in nodes or edge.target not in nodes:
            raise ValueError("operator example contains an edge with a missing endpoint")
    return nodes


def _path_connects(
    world: World,
    source_id: str,
    target_id: str,
    pattern: PathPattern,
) -> bool:
    """Check whether this exact typed path terminates at target_id."""
    nodes = _node_map(world)
    if source_id not in nodes or target_id not in nodes:
        return False
    frontier = {source_id}
    outgoing = {}
    for edge in world.edges:
        outgoing.setdefault(edge.source, []).append(edge)
    for index, step in enumerate(pattern.steps):
        reached = set()
        for current in frontier:
            for edge in outgoing.get(current, ()):
                if edge.relation != step.relation:
                    continue
                target = nodes.get(edge.target)
                if (
                    target is None
                    or target.kind != step.target_type
                    or step.target_attribute not in target.attributes
                ):
                    continue
                if index == len(pattern.steps) - 1:
                    if target.node_id == target_id:
                        reached.add(target.node_id)
                else:
                    reached.add(target.node_id)
        frontier = reached
        if not frontier:
            return False
    return target_id in frontier


def _enumerate_pair_paths(
    example: OperatorExample,
    max_depth: int,
) -> set[PathPattern]:
    nodes = _node_map(example.world)
    if example.source_id not in nodes or example.target_id not in nodes:
        raise ValueError("operator example source and target must exist")
    outgoing = {}
    for edge in example.world.edges:
        outgoing.setdefault(edge.source, []).append(edge)
    found: set[PathPattern] = set()

    def walk(current: str, steps: tuple[PathStep, ...], visited: frozenset[str]):
        if len(steps) >= max_depth:
            return
        for edge in outgoing.get(current, ()):
            if edge.target in visited:
                continue
            target = nodes[edge.target]
            for attribute in sorted(target.attributes):
                step = PathStep(edge.relation, target.kind, attribute)
                candidate = steps + (step,)
                if edge.target == example.target_id:
                    found.add(PathPattern(candidate))
                else:
                    walk(edge.target, candidate, visited | {edge.target})

    walk(example.source_id, (), frozenset({example.source_id}))
    return found


def _operator_metrics(
    pattern: PathPattern,
    examples: Sequence[OperatorExample],
) -> ClassificationMetrics:
    return _metrics([
        (item.positive, _path_connects(item.world, item.source_id, item.target_id, pattern))
        for item in examples
    ])


@dataclass(frozen=True)
class OperatorHypothesis:
    name: str
    path: PathPattern
    training_metrics: ClassificationMetrics
    fingerprint: str
    executable: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": self.path.to_dict(),
            "training_metrics": {
                "true_positive": self.training_metrics.true_positive,
                "false_positive": self.training_metrics.false_positive,
                "true_negative": self.training_metrics.true_negative,
                "false_negative": self.training_metrics.false_negative,
            },
            "fingerprint": self.fingerprint,
            "executable": False,
        }


@dataclass(frozen=True)
class OperatorValidation:
    hypothesis_fingerprint: str
    metrics: ClassificationMetrics
    accepted: bool
    reason: str


@dataclass(frozen=True)
class PromotedOperator:
    name: str
    path: PathPattern
    validation: OperatorValidation
    _promotion_seal: object = field(default=None, repr=False, compare=False)

    @property
    def executable(self) -> bool:
        return self._promotion_seal is _OPERATOR_PROMOTION_SEAL

    def apply(self, world: World, source_id: str, target_id: str) -> bool:
        if not self.executable:
            raise PermissionError("operator has not passed the discovery validation promotion gate")
        return _path_connects(world, source_id, target_id, self.path)


class ReasoningOperatorDiscovery:
    """Discover path operators from demonstrations and contrastive examples.

    Each pair states whether a target is the correct output for a source.
    Candidate paths are mined from positive demonstrations, then removed if
    they also explain any training counterexample. Validation is independent.
    A proposal cannot be applied until it passes the validation gate.
    """

    def __init__(self, max_depth: int = 3, require_perfect_validation: bool = True):
        if max_depth < 1:
            raise ValueError("max_depth must be positive")
        self.max_depth = max_depth
        self.require_perfect_validation = require_perfect_validation
        self._validated_certificates: set[str] = set()

    def propose(
        self,
        name: str,
        training: Sequence[OperatorExample],
    ) -> OperatorHypothesis:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("operator name must be non-empty")
        if not training or {item.positive for item in training} != {False, True}:
            raise ValueError("operator training requires positive demonstrations and negative counterexamples")
        for item in training:
            _node_map(item.world)
        positive = [item for item in training if item.positive]
        negative = [item for item in training if not item.positive]
        common: set[PathPattern] | None = None
        for item in positive:
            paths = _enumerate_pair_paths(item, self.max_depth)
            common = paths if common is None else common.intersection(paths)
        candidates = sorted(common or (), key=lambda item: (item.depth, item))
        candidates = [
            pattern for pattern in candidates
            if all(not _path_connects(item.world, item.source_id, item.target_id, pattern)
                   for item in negative)
        ]
        if not candidates:
            raise ValueError("no candidate operator explains demonstrations while rejecting training counterexamples")
        chosen = candidates[0]
        metrics = _operator_metrics(chosen, training)
        fingerprint = _digest({"name": name.strip(), "path": chosen.to_dict()})
        return OperatorHypothesis(name.strip(), chosen, metrics, fingerprint, False)

    def validate(
        self,
        hypothesis: OperatorHypothesis,
        validation: Sequence[OperatorExample],
    ) -> OperatorValidation:
        if not validation or {item.positive for item in validation} != {False, True}:
            raise ValueError("operator validation requires both positive and negative examples")
        for item in validation:
            _node_map(item.world)
        fingerprint = _digest({"name": hypothesis.name, "path": hypothesis.path.to_dict()})
        if fingerprint != hypothesis.fingerprint or hypothesis.executable:
            raise ValueError("operator hypothesis integrity or execution status is invalid")
        metrics = _operator_metrics(hypothesis.path, validation)
        accepted = (
            metrics.true_positive > 0
            and metrics.true_negative > 0
            and metrics.false_positive == 0
            and (
                not self.require_perfect_validation
                or metrics.false_negative == 0
            )
        )
        reason = (
            "passed positive demonstrations and rejected all validation counterexamples"
            if accepted else
            "rejected: validation failed to generalise or accepted a counterexample"
        )
        report = OperatorValidation(hypothesis.fingerprint, metrics, accepted, reason)
        if accepted:
            self._validated_certificates.add(
                _validation_digest(hypothesis.fingerprint, metrics, accepted, reason)
            )
        return report

    def promote(
        self,
        hypothesis: OperatorHypothesis,
        validation: OperatorValidation,
    ) -> PromotedOperator:
        if validation.hypothesis_fingerprint != hypothesis.fingerprint:
            raise ValueError("validation certificate belongs to a different operator")
        if not validation.accepted:
            raise ValueError("operator cannot execute before passing validation")
        certificate = _validation_digest(
            validation.hypothesis_fingerprint, validation.metrics,
            validation.accepted, validation.reason,
        )
        if certificate not in self._validated_certificates:
            raise ValueError("operator validation certificate was not issued by this discovery instance")
        return PromotedOperator(
            hypothesis.name, hypothesis.path, validation, _OPERATOR_PROMOTION_SEAL
        )

    def evaluate_heldout(
        self,
        operator: PromotedOperator,
        heldout: Sequence[OperatorExample],
    ) -> ClassificationMetrics:
        if not heldout or {item.positive for item in heldout} != {False, True}:
            raise ValueError("held-out evaluation requires positive and negative examples")
        return _operator_metrics(operator.path, heldout)
