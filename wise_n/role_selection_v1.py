"""Fail-closed calibration for predicate-specific semantic-role candidates.

Calibration labels must come from a document-disjoint validation partition.
The selector never maps PropBank labels to generic thematic roles. If the
validation sample cannot support a high-precision operating point, it abstains.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable

SCHEMA = "WISE.CalibratedPredicateRoleSelector.v1"


@dataclass(frozen=True)
class RoleCandidateCalibrationRow:
    """One parser-discovered role candidate and its validation-only gold label."""

    document_id: str
    group_id: str
    candidate_id: str
    roleset: str
    role: str
    support_documents: int
    support_count: int
    match_level: str
    rank: int
    is_correct: bool

    def __post_init__(self) -> None:
        if not all((self.document_id, self.group_id, self.candidate_id, self.roleset, self.role)):
            raise ValueError("role calibration rows require stable non-empty identifiers")
        for name in ("support_documents", "support_count", "rank"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.match_level not in {"exact", "exact_marker", "predicate_relation_backoff"}:
            raise ValueError("unsupported role candidate match level")
        if not isinstance(self.is_correct, bool):
            raise ValueError("is_correct must be boolean")


@dataclass(frozen=True)
class RoleSelectionDecision:
    candidate_id: str
    selected: bool
    status: str
    calibrated_precision_lower_bound: float | None
    evidence_required: bool = True


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denominator)


class CalibratedPredicateRoleSelectorV1:
    """Select only validation-calibrated, uniquely ranked exact role candidates."""

    def __init__(
        self,
        *,
        target_precision: float = 0.95,
        confidence_z: float = 1.96,
        minimum_calibration_examples: int = 20,
        minimum_calibration_documents: int = 10,
    ) -> None:
        if not 0.5 < target_precision < 1.0:
            raise ValueError("target_precision must be between 0.5 and 1")
        if confidence_z <= 0:
            raise ValueError("confidence_z must be positive")
        if (
            isinstance(minimum_calibration_examples, bool)
            or not isinstance(minimum_calibration_examples, int)
            or minimum_calibration_examples < 1
        ):
            raise ValueError("minimum_calibration_examples must be positive")
        self.target_precision = float(target_precision)
        self.confidence_z = float(confidence_z)
        if isinstance(minimum_calibration_documents, bool) or not isinstance(minimum_calibration_documents, int) or minimum_calibration_documents < 2:
            raise ValueError("minimum_calibration_documents must be at least 2")
        self.minimum_calibration_examples = minimum_calibration_examples
        self.minimum_calibration_documents = minimum_calibration_documents
        self.minimum_support_documents: int | None = None
        self.validation_examples = 0
        self.validation_documents = 0
        self.validation_correct = 0
        self.validation_correct_documents = 0
        self.validation_precision_lower_bound = 0.0
        self.calibrated = False
        self.status = "not_fitted"

    @staticmethod
    def _top_rows(rows: Iterable[RoleCandidateCalibrationRow]):
        grouped: dict[str, list[RoleCandidateCalibrationRow]] = {}
        seen: set[str] = set()
        for row in rows:
            if row.candidate_id in seen:
                raise ValueError("duplicate role candidate id in calibration data")
            seen.add(row.candidate_id)
            grouped.setdefault(row.group_id, []).append(row)
        for group in grouped.values():
            ordered = sorted(group, key=lambda row: (
                row.rank, -row.support_documents, -row.support_count,
                row.roleset, row.role, row.candidate_id,
            ))
            best = ordered[0]
            tied = [
                row for row in ordered
                if row.support_documents == best.support_documents
                and row.support_count == best.support_count
            ]
            if len(tied) == 1:
                yield best

    def fit(
        self, validation_rows: Iterable[RoleCandidateCalibrationRow]
    ) -> "CalibratedPredicateRoleSelectorV1":
        rows = tuple(validation_rows)
        if any(not isinstance(row, RoleCandidateCalibrationRow) for row in rows):
            raise TypeError("fit accepts RoleCandidateCalibrationRow values only")
        top = tuple(self._top_rows(rows))
        eligible = tuple(row for row in top if row.match_level in {"exact", "exact_marker"})
        thresholds = sorted({row.support_documents for row in eligible})
        choices = []
        for threshold in thresholds:
            selected = tuple(row for row in eligible if row.support_documents >= threshold)
            if len(selected) < self.minimum_calibration_examples:
                continue
            by_document: dict[str, list[bool]] = {}
            for row in selected:
                by_document.setdefault(row.document_id, []).append(row.is_correct)
            if len(by_document) < self.minimum_calibration_documents:
                continue
            correct = sum(row.is_correct for row in selected)
            correct_documents = sum(all(values) for values in by_document.values())
            lower = _wilson_lower_bound(correct_documents, len(by_document), self.confidence_z)
            if lower >= self.target_precision:
                choices.append((len(selected), threshold, correct, lower, len(by_document), correct_documents))
        if not choices:
            self.minimum_support_documents = None
            self.validation_examples = len(eligible)
            self.validation_correct = sum(row.is_correct for row in eligible)
            docs: dict[str, list[bool]] = {}
            for row in eligible:
                docs.setdefault(row.document_id, []).append(row.is_correct)
            self.validation_documents = len(docs)
            self.validation_correct_documents = sum(all(values) for values in docs.values())
            self.validation_precision_lower_bound = _wilson_lower_bound(
                self.validation_correct_documents, self.validation_documents, self.confidence_z
            )
            self.calibrated = False
            self.status = "insufficient_validation_evidence"
            return self
        count, threshold, correct, lower, document_count, correct_document_count = max(choices, key=lambda item: (item[0], item[1]))
        self.minimum_support_documents = threshold
        self.validation_examples = count
        self.validation_documents = document_count
        self.validation_correct = correct
        self.validation_correct_documents = correct_document_count
        self.validation_precision_lower_bound = lower
        self.calibrated = True
        self.status = "calibrated"
        return self

    def decide(
        self,
        *,
        candidate_id: str,
        support_documents: int,
        match_level: str,
        uniquely_top_ranked: bool,
        evidence_linked: bool,
    ) -> RoleSelectionDecision:
        if not self.calibrated or self.minimum_support_documents is None:
            return RoleSelectionDecision(candidate_id, False, "uncalibrated_abstention", None)
        if not evidence_linked:
            return RoleSelectionDecision(candidate_id, False, "missing_evidence_abstention",
                                         self.validation_precision_lower_bound)
        if match_level not in {"exact", "exact_marker"}:
            return RoleSelectionDecision(candidate_id, False, "backoff_candidate_abstention",
                                         self.validation_precision_lower_bound)
        if not uniquely_top_ranked:
            return RoleSelectionDecision(candidate_id, False, "ambiguous_candidate_abstention",
                                         self.validation_precision_lower_bound)
        if (
            isinstance(support_documents, bool)
            or not isinstance(support_documents, int)
            or support_documents < self.minimum_support_documents
        ):
            return RoleSelectionDecision(candidate_id, False, "insufficient_training_support",
                                         self.validation_precision_lower_bound)
        return RoleSelectionDecision(candidate_id, True, "selected_predicate_specific_role",
                                     self.validation_precision_lower_bound)

    def summary(self) -> dict:
        return {
            "schema": SCHEMA,
            "status": self.status,
            "calibrated": self.calibrated,
            "target_precision": self.target_precision,
            "confidence_z": self.confidence_z,
            "minimum_calibration_examples": self.minimum_calibration_examples,
            "minimum_calibration_documents": self.minimum_calibration_documents,
            "minimum_support_documents": self.minimum_support_documents,
            "validation_examples_at_operating_point": self.validation_examples,
            "validation_documents_at_operating_point": self.validation_documents,
            "validation_correct_at_operating_point": self.validation_correct,
            "validation_correct_documents_at_operating_point": self.validation_correct_documents,
            "validation_precision_lower_bound": self.validation_precision_lower_bound,
            "confidence_bound_unit": "independent source documents; all selected candidates in a document must be correct",
            "selection_policy": (
                "top-ranked exact or marker-exact candidates only; unique top required; "
                "document-support threshold selected on validation; no generic "
                "ARG-to-thematic-role mapping; fail closed when uncalibrated"
            ),
        }
