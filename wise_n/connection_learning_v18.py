"""Example-driven semantic connection learning (WISE v1.8).

This module learns reusable participant-role patterns and bounded two-edge
composition rules from labeled examples. It is deliberately independent of
WordNet: callers may supply category evidence from any grounded source, but
the learner itself never looks up lexical relations or treats spelling as
meaning.

Proposals are non-predictive until a separate, document-disjoint validation
split passes. Composed connections remain hypotheses and retain their premise
evidence; this module does not mutate an observed knowledge graph.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Sequence


CONNECTION_LEARNING_SCHEMA = "WISE.ConnectionLearning.v1"
_CONNECTION_SEAL = object()
_COMPOSITION_SEAL = object()


def _text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _category(value: str) -> str:
    return " ".join(_text(value, "category").casefold().split())


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ConceptProfile:
    """Grounded features for a concept; labels and IDs are never match features."""

    concept_id: str
    label: str
    categories: frozenset[str]
    provenance: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "concept_id", _text(self.concept_id, "concept_id"))
        object.__setattr__(self, "label", _text(self.label, "label"))
        normalized = frozenset(_category(item) for item in self.categories)
        if not normalized:
            raise ValueError("a concept profile needs at least one grounded category")
        object.__setattr__(self, "categories", normalized)
        object.__setattr__(
            self, "provenance",
            tuple(_text(item, "provenance item") for item in self.provenance),
        )


@dataclass(frozen=True)
class ConnectionExample:
    """A labeled subject–relation–object observation from one source document."""

    relation: str
    subject: ConceptProfile
    object: ConceptProfile
    positive: bool
    document_id: str
    evidence_id: str
    context_categories: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "relation", _category(self.relation))
        object.__setattr__(self, "document_id", _text(self.document_id, "document_id"))
        object.__setattr__(self, "evidence_id", _text(self.evidence_id, "evidence_id"))
        object.__setattr__(self, "context_categories", frozenset(
            _category(item) for item in self.context_categories
        ))
        if not isinstance(self.positive, bool):
            raise ValueError("positive must be boolean")


@dataclass(frozen=True, order=True)
class RolePattern:
    """One reusable typed role-pair pattern in a disjunctive relation rule."""

    subject_category: str
    object_category: str
    support_documents: int = field(compare=False)
    support_examples: int = field(compare=False)
    evidence_ids: tuple[str, ...] = field(default=(), compare=False)
    context_category: str = ""

    def matches(
        self, subject: ConceptProfile, object: ConceptProfile,
        context_categories: Sequence[str] = (),
    ) -> bool:
        return (
            self.subject_category in subject.categories
            and self.object_category in object.categories
            and (not self.context_category or self.context_category in context_categories)
        )

    def to_dict(self) -> dict:
        return {
            "subject_category": self.subject_category,
            "object_category": self.object_category,
            "support_documents": self.support_documents,
            "support_examples": self.support_examples,
            "evidence_ids": list(self.evidence_ids),
            "context_category": self.context_category or None,
        }


@dataclass(frozen=True)
class EvaluationMetrics:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    accuracy: float
    examples: int

    @property
    def balanced_accuracy(self) -> float:
        positive_recall = (
            self.true_positive / (self.true_positive + self.false_negative)
            if self.true_positive + self.false_negative else 0.0
        )
        negative_recall = (
            self.true_negative / (self.true_negative + self.false_positive)
            if self.true_negative + self.false_positive else 0.0
        )
        return (positive_recall + negative_recall) / 2.0

    @property
    def prediction_coverage(self) -> float:
        return (
            (self.true_positive + self.false_positive) / self.examples
            if self.examples else 0.0
        )

    @property
    def false_acceptance_rate(self) -> float:
        negatives = self.true_negative + self.false_positive
        return self.false_positive / negatives if negatives else 0.0

    def to_dict(self) -> dict:
        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "true_negative": self.true_negative,
            "false_negative": self.false_negative,
            "precision": self.precision,
            "recall": self.recall,
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "prediction_coverage": self.prediction_coverage,
            "false_acceptance_rate": self.false_acceptance_rate,
            "examples": self.examples,
        }


def _metrics(actual_and_predicted: Sequence[tuple[bool, bool]]) -> EvaluationMetrics:
    if not actual_and_predicted:
        raise ValueError("evaluation split cannot be empty")
    tp = sum(actual and predicted for actual, predicted in actual_and_predicted)
    fp = sum((not actual) and predicted for actual, predicted in actual_and_predicted)
    tn = sum((not actual) and (not predicted) for actual, predicted in actual_and_predicted)
    fn = sum(actual and (not predicted) for actual, predicted in actual_and_predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return EvaluationMetrics(
        tp, fp, tn, fn, precision, recall, (tp + tn) / len(actual_and_predicted),
        len(actual_and_predicted),
    )


def _validate_examples(examples: Sequence, split_name: str) -> None:
    if not examples:
        raise ValueError(f"{split_name} split cannot be empty")
    if {item.positive for item in examples} != {False, True}:
        raise ValueError(f"{split_name} split needs positive and negative examples")
    for item in examples:
        if not item.document_id:
            raise ValueError(f"{split_name} example has no document identifier")


def _document_ids(examples: Sequence) -> tuple[str, ...]:
    return tuple(sorted({item.document_id for item in examples}))


def _assert_disjoint(first: Sequence[str], second: Sequence[str], names: str) -> None:
    overlap = set(first).intersection(second)
    if overlap:
        raise ValueError(f"{names} document leakage: {sorted(overlap)}")


def _pattern_sort_key(pattern):
    return tuple(str(getattr(pattern, name, "")) for name in (
        "first_relation", "second_relation", "subject_category",
        "object_category", "context_category", "source_category", "middle_category", "target_category",
    ))


def _greedy_cover(
    candidates: dict,
    positive_indexes: set[int],
    max_patterns: int,
    *,
    allow_partial: bool = False,
):
    """Select a bounded, deterministic high-coverage subset of safe patterns.

    Partial coverage is preferable to either exploding the rule set or
    manufacturing broad categories to force a perfect training fit. The
    independent validation gates decide whether the bounded proposal is useful.
    """
    uncovered = set(positive_indexes)
    selected = []
    while uncovered and len(selected) < max_patterns:
        ranked = []
        for pattern, covered in candidates.items():
            gain = len(uncovered.intersection(covered))
            if gain:
                ranked.append((-gain, -len(covered), _pattern_sort_key(pattern), pattern, covered))
        if not ranked:
            if allow_partial:
                break
            raise ValueError(
                "no evidence-backed category patterns cover all positive examples; "
                "supply better-grounded categories or more examples"
            )
        ranked.sort(key=lambda item: item[:3])
        pattern, covered = ranked[0][3], ranked[0][4]
        selected.append(pattern)
        uncovered.difference_update(covered)
    if uncovered and not allow_partial:
        raise ValueError("learned rule exceeds the configured pattern limit")
    if not selected:
        raise ValueError("no evidence-backed category patterns passed support and negative screening")
    return tuple(sorted(selected, key=_pattern_sort_key))


@dataclass(frozen=True)
class ConnectionProposal:
    relation: str
    patterns: tuple[RolePattern, ...]
    training_metrics: EvaluationMetrics
    fingerprint: str
    training_document_ids: tuple[str, ...]
    candidate_pattern_count: int = 0

    def to_dict(self) -> dict:
        return {
            "schema": CONNECTION_LEARNING_SCHEMA,
            "relation": self.relation,
            "patterns": [item.to_dict() for item in self.patterns],
            "candidate_pattern_count": self.candidate_pattern_count,
            "selected_pattern_count": len(self.patterns),
            "training_metrics": self.training_metrics.to_dict(),
            "fingerprint": self.fingerprint,
            "training_document_count": len(self.training_document_ids),
        }


@dataclass(frozen=True)
class ConnectionValidation:
    proposal_fingerprint: str
    metrics: EvaluationMetrics
    accepted: bool
    reason: str
    validation_document_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "proposal_fingerprint": self.proposal_fingerprint,
            "metrics": self.metrics.to_dict(),
            "accepted": self.accepted,
            "reason": self.reason,
            "validation_document_count": len(self.validation_document_ids),
        }


@dataclass(frozen=True)
class ConnectionPrediction:
    relation: str
    subject_id: str
    object_id: str
    supported: bool
    disposition: str
    matched_patterns: tuple[str, ...]
    support_evidence_ids: tuple[str, ...]
    validation_precision: float
    rule_fingerprint: str


@dataclass(frozen=True)
class PromotedConnectionRule:
    relation: str
    patterns: tuple[RolePattern, ...]
    validation: ConnectionValidation
    fingerprint: str
    training_document_ids: tuple[str, ...]
    _seal: object = field(default=None, repr=False, compare=False)
    required_context_category: str | None = None

    @property
    def validated(self) -> bool:
        return self._seal is _CONNECTION_SEAL and self.validation.accepted

    def _matching_patterns(
        self, subject: ConceptProfile, object: ConceptProfile,
        context_categories: Sequence[str] = (),
    ) -> tuple[RolePattern, ...]:
        if not self.validated:
            raise PermissionError("connection rule has not passed validation promotion")
        normalized_context = tuple(_category(item) for item in context_categories)
        if self.required_context_category and self.required_context_category not in normalized_context:
            return ()
        return tuple(
            item for item in self.patterns
            if item.matches(subject, object, normalized_context)
        )

    def predict(
        self, subject: ConceptProfile, object: ConceptProfile,
        context_categories: Sequence[str] = (),
    ) -> ConnectionPrediction:
        normalized_context = {_category(item) for item in context_categories}
        matched = self._matching_patterns(subject, object, context_categories)
        supported = bool(matched)
        disposition = (
            "hypothesis" if supported else
            "abstain_missing_required_context"
            if self.required_context_category and self.required_context_category not in normalized_context else
            "abstain_no_matching_role_pattern"
        )
        return ConnectionPrediction(
            relation=self.relation,
            subject_id=subject.concept_id,
            object_id=object.concept_id,
            supported=supported,
            disposition=disposition,
            matched_patterns=tuple(
                f"{item.subject_category}->{item.object_category}"
                + (f"@{item.context_category}" if item.context_category else "")
                for item in matched
            ),
            support_evidence_ids=tuple(sorted({
                evidence_id for item in matched for evidence_id in item.evidence_ids
            })),
            validation_precision=self.validation.metrics.precision,
            rule_fingerprint=self.fingerprint,
        )


class ConnectionPatternLearner:
    """Induce disjunctive subject/object role patterns from contrastive examples.

    The learner sees category evidence, not lexical spellings or entity IDs.
    At least two independent source documents must support each pattern.
    Negative examples eliminate patterns that would overgeneralize in training;
    a document-disjoint validation split is still required before prediction.
    """

    def __init__(
        self,
        *,
        min_pattern_support_documents: int = 2,
        max_patterns: int = 8,
        min_validation_precision: float = 0.90,
        min_validation_recall: float = 0.70,
        min_validation_coverage: float = 0.01,
        max_validation_false_acceptance_rate: float = 0.02,
        required_context_category: str | None = None,
    ) -> None:
        if min_pattern_support_documents < 2:
            raise ValueError("min_pattern_support_documents must be at least two")
        if max_patterns < 1:
            raise ValueError("max_patterns must be positive")
        if not 0.0 <= min_validation_precision <= 1.0:
            raise ValueError("min_validation_precision must be between zero and one")
        if not 0.0 <= min_validation_recall <= 1.0:
            raise ValueError("min_validation_recall must be between zero and one")
        if not 0.0 <= min_validation_coverage <= 1.0:
            raise ValueError("min_validation_coverage must be between zero and one")
        if not 0.0 <= max_validation_false_acceptance_rate <= 1.0:
            raise ValueError("max_validation_false_acceptance_rate must be between zero and one")
        self.min_pattern_support_documents = min_pattern_support_documents
        self.max_patterns = max_patterns
        self.min_validation_precision = min_validation_precision
        self.min_validation_recall = min_validation_recall
        self.min_validation_coverage = min_validation_coverage
        self.max_validation_false_acceptance_rate = max_validation_false_acceptance_rate
        self.required_context_category = _category(required_context_category) if required_context_category else None
        self._issued_certificates: set[str] = set()

    @staticmethod
    def _fingerprint(
        relation: str, patterns: Sequence[RolePattern],
        required_context_category: str | None = None,
    ) -> str:
        return _digest({
            "schema": CONNECTION_LEARNING_SCHEMA,
            "relation": relation,
            "patterns": [item.to_dict() for item in patterns],
            "required_context_category": required_context_category,
        })

    def _matches(self, patterns, subject, object, context_categories=()) -> bool:
        normalized_context = {_category(item) for item in context_categories}
        if self.required_context_category and self.required_context_category not in normalized_context:
            return False
        return any(item.matches(subject, object, normalized_context) for item in patterns)

    def propose(
        self, relation: str, training: Sequence[ConnectionExample]
    ) -> ConnectionProposal:
        normalized_relation = _category(relation)
        _validate_examples(training, "training")
        if any(item.relation != normalized_relation for item in training):
            raise ValueError("all examples in a proposal must use the requested relation")
        positives = [index for index, item in enumerate(training) if item.positive]
        negatives = [item for item in training if not item.positive]
        positive_coverage: dict[tuple[str, str, str], set[int]] = {}
        for index in positives:
            example = training[index]
            if self.required_context_category and self.required_context_category not in example.context_categories:
                continue
            context_options = ("", *sorted(example.context_categories))
            for subject_category in example.subject.categories:
                for object_category in example.object.categories:
                    for context_category in context_options:
                        key = (subject_category, object_category, context_category)
                        positive_coverage.setdefault(key, set()).add(index)

        blocked_patterns: set[tuple[str, str, str]] = set()
        for example in negatives:
            if self.required_context_category and self.required_context_category not in example.context_categories:
                continue
            context_options = ("", *example.context_categories)
            for subject_category in example.subject.categories:
                for object_category in example.object.categories:
                    for context_category in context_options:
                        key = (subject_category, object_category, context_category)
                        if key in positive_coverage:
                            blocked_patterns.add(key)

        candidates: dict[RolePattern, set[int]] = {}
        for (subject_category, object_category, context_category), covered in positive_coverage.items():
            if (subject_category, object_category, context_category) in blocked_patterns:
                continue
            documents = {training[index].document_id for index in covered}
            if len(documents) < self.min_pattern_support_documents:
                continue
            support_ids = tuple(sorted({
                training[index].evidence_id for index in covered
            }))
            pattern = RolePattern(
                subject_category, object_category, len(documents), len(covered),
                support_ids, context_category,
            )
            candidates[pattern] = covered

        patterns = _greedy_cover(
            candidates, set(positives), self.max_patterns, allow_partial=True
        )
        train_metrics = _metrics([
            (item.positive, self._matches(
                patterns, item.subject, item.object, item.context_categories
            ))
            for item in training
        ])
        if train_metrics.false_positive:
            raise AssertionError("negative screening allowed a training false positive")
        fingerprint = self._fingerprint(normalized_relation, patterns, self.required_context_category)
        return ConnectionProposal(
            normalized_relation, patterns, train_metrics, fingerprint,
            _document_ids(training), len(candidates),
        )

    def validate(
        self, proposal: ConnectionProposal, validation: Sequence[ConnectionExample]
    ) -> ConnectionValidation:
        _validate_examples(validation, "validation")
        validation_documents = _document_ids(validation)
        _assert_disjoint(
            proposal.training_document_ids, validation_documents, "training/validation"
        )
        if proposal.fingerprint != self._fingerprint(proposal.relation, proposal.patterns, self.required_context_category):
            raise ValueError("connection proposal fingerprint is invalid")
        if any(item.relation != proposal.relation for item in validation):
            raise ValueError("validation examples contain a different relation")
        metrics = _metrics([
            (item.positive, self._matches(
                proposal.patterns, item.subject, item.object, item.context_categories
            ))
            for item in validation
        ])
        accepted = (
            metrics.true_positive > 0
            and metrics.true_negative > 0
            and metrics.precision >= self.min_validation_precision
            and metrics.recall >= self.min_validation_recall
            and metrics.prediction_coverage >= self.min_validation_coverage
            and metrics.false_acceptance_rate <= self.max_validation_false_acceptance_rate
        )
        reason = (
            "validated: role patterns meet precision, recall, coverage, and false-acceptance gates"
            if accepted else
            "rejected: held-out validation did not meet precision, recall, coverage, and false-acceptance gates"
        )
        report = ConnectionValidation(
            proposal.fingerprint, metrics, accepted, reason, validation_documents
        )
        if accepted:
            self._issued_certificates.add(_digest({
                "fingerprint": report.proposal_fingerprint,
                "metrics": report.metrics.to_dict(),
                "accepted": report.accepted,
                "reason": report.reason,
                "validation_documents": report.validation_document_ids,
            }))
        return report

    def promote(
        self, proposal: ConnectionProposal, validation: ConnectionValidation
    ) -> PromotedConnectionRule:
        if validation.proposal_fingerprint != proposal.fingerprint:
            raise ValueError("validation belongs to a different connection proposal")
        if not validation.accepted:
            raise ValueError("connection proposal cannot be promoted without validation")
        certificate = _digest({
            "fingerprint": validation.proposal_fingerprint,
            "metrics": validation.metrics.to_dict(),
            "accepted": validation.accepted,
            "reason": validation.reason,
            "validation_documents": validation.validation_document_ids,
        })
        if certificate not in self._issued_certificates:
            raise ValueError("validation certificate was not issued by this learner")
        _assert_disjoint(
            proposal.training_document_ids, validation.validation_document_ids,
            "training/validation",
        )
        return PromotedConnectionRule(
            proposal.relation, proposal.patterns, validation, proposal.fingerprint,
            proposal.training_document_ids, _CONNECTION_SEAL,
            self.required_context_category,
        )

    def evaluate_heldout(
        self, rule: PromotedConnectionRule, heldout: Sequence[ConnectionExample]
    ) -> EvaluationMetrics:
        _validate_examples(heldout, "held-out")
        _assert_disjoint(
            (*rule.training_document_ids, *rule.validation.validation_document_ids),
            _document_ids(heldout), "train/validation/held-out",
        )
        if any(item.relation != rule.relation for item in heldout):
            raise ValueError("held-out examples contain a different relation")
        return _metrics([
            (item.positive, self._matches(
                rule.patterns, item.subject, item.object, item.context_categories
            ))
            for item in heldout
        ])


@dataclass(frozen=True)
class RelationPath:
    """A grounded two-edge path available for bounded relation composition."""

    path_id: str
    source_id: str
    middle_id: str
    target_id: str
    first_relation: str
    second_relation: str
    source: ConceptProfile
    middle: ConceptProfile
    target: ConceptProfile
    evidence_ids: tuple[str, str]

    def __post_init__(self) -> None:
        for name in ("path_id", "source_id", "middle_id", "target_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        object.__setattr__(self, "first_relation", _category(self.first_relation))
        object.__setattr__(self, "second_relation", _category(self.second_relation))
        if len(self.evidence_ids) != 2:
            raise ValueError("a two-edge path must cite exactly two premise evidence IDs")
        object.__setattr__(
            self, "evidence_ids",
            tuple(_text(item, "path evidence ID") for item in self.evidence_ids),
        )
        if self.source.concept_id != self.source_id:
            raise ValueError("path source profile ID must match source_id")
        if self.middle.concept_id != self.middle_id:
            raise ValueError("path middle profile ID must match middle_id")
        if self.target.concept_id != self.target_id:
            raise ValueError("path target profile ID must match target_id")


@dataclass(frozen=True)
class CompositionExample:
    """A labeled judgment about whether a path entails an output relation."""

    path: RelationPath
    output_relation: str
    positive: bool
    document_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_relation", _category(self.output_relation))
        object.__setattr__(self, "document_id", _text(self.document_id, "document_id"))
        if not isinstance(self.positive, bool):
            raise ValueError("positive must be boolean")


@dataclass(frozen=True, order=True)
class CompositionPattern:
    first_relation: str
    second_relation: str
    source_category: str
    middle_category: str
    target_category: str
    support_documents: int = field(compare=False)
    support_examples: int = field(compare=False)
    evidence_ids: tuple[str, ...] = field(default=(), compare=False)

    def matches(self, path: RelationPath) -> bool:
        return (
            self.first_relation == path.first_relation
            and self.second_relation == path.second_relation
            and self.source_category in path.source.categories
            and self.middle_category in path.middle.categories
            and self.target_category in path.target.categories
        )

    def to_dict(self) -> dict:
        return {
            "first_relation": self.first_relation,
            "second_relation": self.second_relation,
            "source_category": self.source_category,
            "middle_category": self.middle_category,
            "target_category": self.target_category,
            "support_documents": self.support_documents,
            "support_examples": self.support_examples,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class CompositionProposal:
    output_relation: str
    patterns: tuple[CompositionPattern, ...]
    training_metrics: EvaluationMetrics
    fingerprint: str
    training_document_ids: tuple[str, ...]
    candidate_pattern_count: int = 0

    def to_dict(self) -> dict:
        return {
            "schema": CONNECTION_LEARNING_SCHEMA,
            "output_relation": self.output_relation,
            "patterns": [item.to_dict() for item in self.patterns],
            "candidate_pattern_count": self.candidate_pattern_count,
            "selected_pattern_count": len(self.patterns),
            "training_metrics": self.training_metrics.to_dict(),
            "fingerprint": self.fingerprint,
            "training_document_count": len(self.training_document_ids),
        }


@dataclass(frozen=True)
class CompositionValidation:
    proposal_fingerprint: str
    metrics: EvaluationMetrics
    accepted: bool
    reason: str
    validation_document_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "proposal_fingerprint": self.proposal_fingerprint,
            "metrics": self.metrics.to_dict(),
            "accepted": self.accepted,
            "reason": self.reason,
            "validation_document_count": len(self.validation_document_ids),
        }


@dataclass(frozen=True)
class DerivedConnection:
    subject_id: str
    relation: str
    object_id: str
    disposition: str
    premise_evidence_ids: tuple[str, ...]
    rule_support_evidence_ids: tuple[str, ...]
    validation_precision: float
    rule_fingerprint: str

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "relation": self.relation,
            "object_id": self.object_id,
            "disposition": self.disposition,
            "premise_evidence_ids": list(self.premise_evidence_ids),
            "rule_support_evidence_ids": list(self.rule_support_evidence_ids),
            "validation_precision": self.validation_precision,
            "rule_fingerprint": self.rule_fingerprint,
        }


@dataclass(frozen=True)
class PromotedCompositionRule:
    output_relation: str
    patterns: tuple[CompositionPattern, ...]
    validation: CompositionValidation
    fingerprint: str
    training_document_ids: tuple[str, ...]
    _seal: object = field(default=None, repr=False, compare=False)

    @property
    def validated(self) -> bool:
        return self._seal is _COMPOSITION_SEAL and self.validation.accepted

    def derive(self, paths: Sequence[RelationPath]) -> tuple[DerivedConnection, ...]:
        if not self.validated:
            raise PermissionError("composition rule has not passed validation promotion")
        out = []
        for path in paths:
            matched = tuple(item for item in self.patterns if item.matches(path))
            if not matched:
                continue
            out.append(DerivedConnection(
                subject_id=path.source_id,
                relation=self.output_relation,
                object_id=path.target_id,
                disposition="hypothesis_not_asserted_fact",
                premise_evidence_ids=path.evidence_ids,
                rule_support_evidence_ids=tuple(sorted({
                    evidence_id for item in matched for evidence_id in item.evidence_ids
                })),
                validation_precision=self.validation.metrics.precision,
                rule_fingerprint=self.fingerprint,
            ))
        return tuple(out)


class RelationCompositionLearner:
    """Learn a bounded two-edge composition pattern from positive/negative paths."""

    def __init__(
        self,
        *,
        min_pattern_support_documents: int = 2,
        max_patterns: int = 8,
        min_validation_precision: float = 0.90,
        min_validation_recall: float = 0.70,
        min_validation_coverage: float = 0.01,
        max_validation_false_acceptance_rate: float = 0.02,
    ) -> None:
        if min_pattern_support_documents < 2 or max_patterns < 1:
            raise ValueError("composition search bounds are invalid")
        if not 0.0 <= min_validation_precision <= 1.0:
            raise ValueError("min_validation_precision must be between zero and one")
        if not 0.0 <= min_validation_recall <= 1.0:
            raise ValueError("min_validation_recall must be between zero and one")
        if not 0.0 <= min_validation_coverage <= 1.0:
            raise ValueError("min_validation_coverage must be between zero and one")
        if not 0.0 <= max_validation_false_acceptance_rate <= 1.0:
            raise ValueError("max_validation_false_acceptance_rate must be between zero and one")
        self.min_pattern_support_documents = min_pattern_support_documents
        self.max_patterns = max_patterns
        self.min_validation_precision = min_validation_precision
        self.min_validation_recall = min_validation_recall
        self.min_validation_coverage = min_validation_coverage
        self.max_validation_false_acceptance_rate = max_validation_false_acceptance_rate
        self._issued_certificates: set[str] = set()

    @staticmethod
    def _fingerprint(output_relation, patterns) -> str:
        return _digest({
            "schema": CONNECTION_LEARNING_SCHEMA,
            "output_relation": output_relation,
            "patterns": [item.to_dict() for item in patterns],
        })

    @staticmethod
    def _matches(patterns, path) -> bool:
        return any(item.matches(path) for item in patterns)

    def propose(
        self, output_relation: str, training: Sequence[CompositionExample]
    ) -> CompositionProposal:
        relation = _category(output_relation)
        _validate_examples(training, "composition training")
        if any(item.output_relation != relation for item in training):
            raise ValueError("all composition examples must use the requested output relation")
        positive_indexes = {i for i, item in enumerate(training) if item.positive}
        negatives = [item for item in training if not item.positive]
        positive_coverage: dict[tuple[str, str, str, str, str], set[int]] = {}
        for index in positive_indexes:
            path = training[index].path
            for source_category in path.source.categories:
                for middle_category in path.middle.categories:
                    for target_category in path.target.categories:
                        key = (
                            path.first_relation, path.second_relation,
                            source_category, middle_category, target_category,
                        )
                        positive_coverage.setdefault(key, set()).add(index)

        blocked_patterns: set[tuple[str, str, str, str, str]] = set()
        for example in negatives:
            path = example.path
            for source_category in path.source.categories:
                for middle_category in path.middle.categories:
                    for target_category in path.target.categories:
                        key = (
                            path.first_relation, path.second_relation,
                            source_category, middle_category, target_category,
                        )
                        if key in positive_coverage:
                            blocked_patterns.add(key)

        candidates: dict[CompositionPattern, set[int]] = {}
        for pattern_key, covered in positive_coverage.items():
            if pattern_key in blocked_patterns:
                continue
            documents = {training[item].document_id for item in covered}
            if len(documents) < self.min_pattern_support_documents:
                continue
            evidence_ids = tuple(sorted({
                evidence_id
                for item in covered
                for evidence_id in training[item].path.evidence_ids
            }))
            pattern = CompositionPattern(
                *pattern_key, len(documents), len(covered), evidence_ids
            )
            candidates[pattern] = covered

        patterns = _greedy_cover(
            candidates, positive_indexes, self.max_patterns, allow_partial=True
        )
        metrics = _metrics([
            (item.positive, self._matches(patterns, item.path))
            for item in training
        ])
        if metrics.false_positive:
            raise AssertionError("negative screening allowed a composition training false positive")
        fingerprint = self._fingerprint(relation, patterns)
        return CompositionProposal(
            relation, patterns, metrics, fingerprint, _document_ids(training),
            len(candidates),
        )

    def validate(
        self, proposal: CompositionProposal, validation: Sequence[CompositionExample]
    ) -> CompositionValidation:
        _validate_examples(validation, "composition validation")
        documents = _document_ids(validation)
        _assert_disjoint(
            proposal.training_document_ids, documents, "composition training/validation"
        )
        if proposal.fingerprint != self._fingerprint(proposal.output_relation, proposal.patterns):
            raise ValueError("composition proposal fingerprint is invalid")
        if any(item.output_relation != proposal.output_relation for item in validation):
            raise ValueError("composition validation contains another output relation")
        metrics = _metrics([
            (item.positive, self._matches(proposal.patterns, item.path))
            for item in validation
        ])
        accepted = (
            metrics.true_positive > 0
            and metrics.true_negative > 0
            and metrics.precision >= self.min_validation_precision
            and metrics.recall >= self.min_validation_recall
            and metrics.prediction_coverage >= self.min_validation_coverage
            and metrics.false_acceptance_rate <= self.max_validation_false_acceptance_rate
        )
        reason = (
            "validated: composition meets precision, recall, coverage, and false-acceptance gates"
            if accepted else
            "rejected: composition validation did not meet precision, recall, coverage, and false-acceptance gates"
        )
        report = CompositionValidation(
            proposal.fingerprint, metrics, accepted, reason, documents
        )
        if accepted:
            self._issued_certificates.add(_digest({
                "fingerprint": report.proposal_fingerprint,
                "metrics": report.metrics.to_dict(),
                "accepted": report.accepted,
                "reason": report.reason,
                "validation_documents": report.validation_document_ids,
            }))
        return report

    def promote(
        self, proposal: CompositionProposal, validation: CompositionValidation
    ) -> PromotedCompositionRule:
        if validation.proposal_fingerprint != proposal.fingerprint:
            raise ValueError("composition validation belongs to another proposal")
        if not validation.accepted:
            raise ValueError("composition proposal cannot be promoted without validation")
        certificate = _digest({
            "fingerprint": validation.proposal_fingerprint,
            "metrics": validation.metrics.to_dict(),
            "accepted": validation.accepted,
            "reason": validation.reason,
            "validation_documents": validation.validation_document_ids,
        })
        if certificate not in self._issued_certificates:
            raise ValueError("composition validation certificate was not issued by this learner")
        _assert_disjoint(
            proposal.training_document_ids, validation.validation_document_ids,
            "composition training/validation",
        )
        return PromotedCompositionRule(
            proposal.output_relation, proposal.patterns, validation,
            proposal.fingerprint, proposal.training_document_ids, _COMPOSITION_SEAL,
        )

    def evaluate_heldout(
        self, rule: PromotedCompositionRule, heldout: Sequence[CompositionExample]
    ) -> EvaluationMetrics:
        _validate_examples(heldout, "composition held-out")
        _assert_disjoint(
            (*rule.training_document_ids, *rule.validation.validation_document_ids),
            _document_ids(heldout), "composition train/validation/held-out",
        )
        if any(item.output_relation != rule.output_relation for item in heldout):
            raise ValueError("composition held-out contains another output relation")
        return _metrics([
            (item.positive, self._matches(rule.patterns, item.path))
            for item in heldout
        ])
