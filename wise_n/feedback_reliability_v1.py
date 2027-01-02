"""Leak-safe candidate-level evidence features and logistic reliability model.

This module is deliberately independent of SemCor loading and WISE inference.
Callers are responsible for producing document-grouped out-of-fold feature rows;
the model validates numerical inputs but cannot certify the caller's split.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, log, log1p
from typing import Iterable, Sequence

import numpy as np


FEATURE_NAMES = (
    "baseline_probability",
    "log_baseline_probability",
    "rank",
    "normalized_rank",
    "top_probability_margin",
    "candidate_count",
    "is_top_candidate",
    "support_relation_count",
    "contradiction_relation_count",
    "support_max_document_count",
    "contradiction_max_document_count",
    "support_strength",
    "contradiction_strength",
    "syntax_support_count",
    "syntax_contradiction_count",
    "verb_relation_support_count",
    "verb_relation_contradiction_count",
    "phrase_support_count",
    "phrase_contradiction_count",
    "evidence_balance",
)


def document_fold(genre: str, document_id: str, *, n_splits: int = 5,
                  seed: str = "WISE-HI-OOF-v1") -> int:
    """Return a stable fold for a complete source document."""
    if not isinstance(genre, str) or not genre or not isinstance(document_id, str) or not document_id:
        raise ValueError("genre and document_id must be non-empty strings")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")
    if not isinstance(seed, str) or not seed:
        raise ValueError("seed must be a non-empty string")
    payload = "\0".join((seed, genre, document_id)).encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:8], "big") % n_splits


@dataclass(frozen=True)
class CandidateFeatureRow:
    candidate_id: str
    synset_id: str
    rank: int
    features: tuple[float, ...]


def candidate_feature_rows(candidates: Sequence[object],
                           base_scores: dict[str, float],
                           relations: Iterable[object]) -> tuple[CandidateFeatureRow, ...]:
    """Create bounded numerical features; never includes source text or labels."""
    if not candidates:
        return ()
    candidate_ids = [candidate.candidate_id for candidate in candidates]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate IDs must be unique")
    if set(base_scores) != set(candidate_ids):
        raise ValueError("base_scores must contain exactly one score per candidate")
    scores = []
    for candidate_id in candidate_ids:
        score = base_scores[candidate_id]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score) or score < 0:
            raise ValueError("candidate scores must be finite and non-negative")
        scores.append(float(score))
    total = sum(scores)
    if total <= 0:
        raise ValueError("candidate scores must have positive total")
    probabilities = [score / total for score in scores]
    candidate_count = len(candidates)
    top_probability = probabilities[0]
    grouped: dict[str, list[object]] = {candidate_id: [] for candidate_id in candidate_ids}
    for relation in relations:
        candidate_id = getattr(relation, "candidate_id", None)
        if candidate_id in grouped:
            candidate = candidates[candidate_ids.index(candidate_id)]
            if getattr(relation, "synset_id", None) == candidate.synset_id:
                grouped[candidate_id].append(relation)

    output = []
    for rank, candidate in enumerate(candidates, start=1):
        rows = grouped[candidate.candidate_id]
        support = [row for row in rows if row.relation == "supports"]
        contradiction = [row for row in rows if row.relation == "contradicts"]
        syntax_support = [row for row in support if row.feature.startswith("syn:")]
        syntax_contradiction = [row for row in contradiction if row.feature.startswith("syn:")]
        verb_support = [row for row in support if row.feature.startswith("vrel:")]
        verb_contradiction = [row for row in contradiction if row.feature.startswith("vrel:")]
        phrase_support = [row for row in support if row.feature.startswith("p:")]
        phrase_contradiction = [row for row in contradiction if row.feature.startswith("p:")]
        support_docs = [row.document_count for row in support]
        contradiction_docs = [row.document_count for row in contradiction]
        support_strength = sum(log1p(value) for value in support_docs)
        contradiction_strength = sum(log1p(value) for value in contradiction_docs)
        probability = probabilities[rank - 1]
        balance = (support_strength - contradiction_strength) / max(
            1.0, support_strength + contradiction_strength
        )
        features = (
            probability,
            log(max(probability, 1e-12)),
            float(rank),
            rank / candidate_count,
            top_probability - probability,
            float(candidate_count),
            float(rank == 1),
            float(len(support)),
            float(len(contradiction)),
            float(max(support_docs, default=0)),
            float(max(contradiction_docs, default=0)),
            support_strength,
            contradiction_strength,
            float(len(syntax_support)),
            float(len(syntax_contradiction)),
            float(len(verb_support)),
            float(len(verb_contradiction)),
            float(len(phrase_support)),
            float(len(phrase_contradiction)),
            balance,
        )
        if len(features) != len(FEATURE_NAMES) or not all(isfinite(x) for x in features):
            raise ValueError("candidate feature extraction produced invalid values")
        output.append(CandidateFeatureRow(
            candidate.candidate_id, candidate.synset_id, rank, features
        ))
    return tuple(output)


@dataclass(frozen=True)
class LogisticReliabilityModel:
    coefficients: tuple[float, ...]
    intercept: float
    means: tuple[float, ...]
    scales: tuple[float, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def predict_proba(self, features: Sequence[Sequence[float]]) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.coefficients):
            raise ValueError("feature matrix has an invalid shape")
        if not np.isfinite(matrix).all():
            raise ValueError("feature matrix must be finite")
        standardized = (matrix - np.asarray(self.means)) / np.asarray(self.scales)
        logits = standardized @ np.asarray(self.coefficients) + self.intercept
        logits = np.clip(logits, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-logits))


def fit_logistic_reliability_model(
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    l2: float = 1.0,
    max_iterations: int = 60,
    tolerance: float = 1e-8,
) -> LogisticReliabilityModel:
    """Fit deterministic L2-regularized logistic regression using NumPy IRLS."""
    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("features must be a non-empty 2D matrix with the declared feature width")
    if target.ndim != 1 or target.shape[0] != matrix.shape[0]:
        raise ValueError("labels must align with feature rows")
    if not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise ValueError("training data must be finite")
    if not np.isin(target, (0.0, 1.0)).all() or len(np.unique(target)) != 2:
        raise ValueError("labels must contain both binary classes")
    if not isfinite(l2) or l2 <= 0:
        raise ValueError("l2 must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales = np.where(scales < 1e-9, 1.0, scales)
    standardized = (matrix - means) / scales
    design = np.column_stack((np.ones(matrix.shape[0]), standardized))
    beta = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1], dtype=np.float64) * l2
    penalty[0, 0] = 0.0

    for _ in range(max_iterations):
        logits = np.clip(design @ beta, -35.0, 35.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        gradient = design.T @ (probabilities - target) + penalty @ beta
        hessian = (design.T * weights) @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        old_loss = (
            np.logaddexp(0.0, logits).sum()
            - target @ logits
            + 0.5 * beta @ penalty @ beta
        )
        rate = 1.0
        while rate > 1e-6:
            proposal = beta - rate * step
            proposal_logits = np.clip(design @ proposal, -35.0, 35.0)
            new_loss = (
                np.logaddexp(0.0, proposal_logits).sum()
                - target @ proposal_logits
                + 0.5 * proposal @ penalty @ proposal
            )
            if new_loss <= old_loss:
                break
            rate *= 0.5
        if rate <= 1e-6:
            break
        beta = proposal
        if np.max(np.abs(rate * step)) < tolerance:
            break

    return LogisticReliabilityModel(
        coefficients=tuple(float(value) for value in beta[1:]),
        intercept=float(beta[0]),
        means=tuple(float(value) for value in means),
        scales=tuple(float(value) for value in scales),
    )
