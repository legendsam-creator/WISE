"""Conservative contextual disambiguation of PropBank predicate rolesets.

This model predicts predicate-specific PropBank senses from local sentence
context. It is trained on the official training partition and calibrated on
document-disjoint development data. It never maps rolesets to generic thematic
roles and abstains unless a document-level precision gate is met.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, log, sqrt
from typing import Iterable

from .wordnet_semantics_v15 import normalize_lemma

SCHEMA = "WISE.PredicateRolesetDisambiguator.v1"


@dataclass(frozen=True)
class PredicateRolesetPrediction:
    lemma: str
    roleset: str | None
    confidence: float
    ranked_rolesets: tuple[tuple[str, float], ...]
    status: str


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denominator)


def _predicate_features(sentence: object, predicate: object) -> tuple[str, ...]:
    """Extract bounded lexical/POS/dependency context around one predicate."""
    tokens = tuple(sentence.tokens)
    pos = tuple(sentence.pos)
    heads = tuple(sentence.heads)
    relations = tuple(sentence.dependency_relations)
    pivot = int(predicate.token_index)
    if not (len(tokens) == len(pos) == len(heads) == len(relations)):
        raise ValueError("predicate-sense sentence columns have inconsistent lengths")
    if pivot < 0 or pivot >= len(tokens):
        raise ValueError("predicate token index is outside the sentence")
    features = []
    for offset in (-3, -2, -1, 1, 2, 3):
        index = pivot + offset
        if not 0 <= index < len(tokens):
            continue
        word = normalize_lemma(tokens[index])
        tag = str(pos[index]).upper()
        if word:
            features.append(f"word:{offset}:{word}")
        if tag:
            features.append(f"pos:{offset}:{tag[:3]}")
        if heads[index] == pivot:
            features.append(f"child:{relations[index]}:{word or tag}")
        if heads[pivot] == index:
            features.append(f"head:{relations[pivot]}:{word or tag}")
    # Include the predicate's own inflectional surface as a weak cue, while
    # keeping its lemma as the classifier's class namespace.
    surface = normalize_lemma(tokens[pivot])
    lemma = normalize_lemma(predicate.lemma)
    if surface and surface != lemma:
        features.append(f"predicate_form:{surface}")
    return tuple(features)


class PredicateRolesetDisambiguatorV1:
    """Sparse multinomial model for PropBank roleset prediction per lemma."""

    def __init__(self, *, alpha: float = 0.5) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ValueError("alpha must be a positive number")
        self.alpha = float(alpha)
        self._class_counts: Counter[tuple[str, str]] = Counter()
        self._feature_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._feature_totals: Counter[tuple[str, str]] = Counter()
        self._features_by_lemma: dict[str, set[str]] = defaultdict(set)
        self._documents: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.training_documents: set[str] = set()
        self.training_examples = 0
        self.calibrated = False
        self.calibration_threshold: float | None = None
        self.calibration_status = "not_calibrated"
        self.calibration_examples = 0
        self.calibration_documents = 0
        self.calibration_correct_documents = 0
        self.calibration_precision_lower_bound = 0.0
        self.calibration_sweep: list[dict] = []
        self.best_calibration_candidate: dict | None = None

    def fit_gold_sentences(self, sentences: Iterable[object]) -> "PredicateRolesetDisambiguatorV1":
        for sentence in sentences:
            document_id = str(sentence.document_id)
            if not document_id:
                raise ValueError("predicate-sense training requires document IDs")
            self.training_documents.add(document_id)
            for predicate in sentence.predicates:
                lemma = normalize_lemma(predicate.lemma)
                roleset = str(predicate.roleset)
                if not lemma or not roleset:
                    continue
                key = (lemma, roleset)
                self._class_counts[key] += 1
                self._documents[key].add(document_id)
                for feature in _predicate_features(sentence, predicate):
                    self._feature_counts[key][feature] += 1
                    self._feature_totals[key] += 1
                    self._features_by_lemma[lemma].add(feature)
                self.training_examples += 1
        if not self.training_examples:
            raise ValueError("predicate-sense training partition has no predicates")
        return self

    def predict(self, sentence: object, predicate: object) -> PredicateRolesetPrediction:
        lemma = normalize_lemma(predicate.lemma)
        labels = sorted(
            roleset for candidate_lemma, roleset in self._class_counts
            if candidate_lemma == lemma
        )
        if not labels:
            return PredicateRolesetPrediction(lemma, None, 0.0, (), "unseen_predicate")
        features = _predicate_features(sentence, predicate)
        vocabulary_size = max(1, len(self._features_by_lemma[lemma]))
        total_examples = sum(self._class_counts[(lemma, label)] for label in labels)
        scores = []
        for roleset in labels:
            key = (lemma, roleset)
            class_count = self._class_counts[key]
            score = log((class_count + self.alpha) /
                        (total_examples + self.alpha * len(labels)))
            denominator = self._feature_totals[key] + self.alpha * vocabulary_size
            for feature in features:
                count = self._feature_counts[key].get(feature, 0)
                score += log((count + self.alpha) / denominator)
            scores.append((roleset, score))
        maximum = max(score for _label, score in scores)
        weights = [(label, exp(score - maximum)) for label, score in scores]
        total_weight = sum(weight for _label, weight in weights)
        ranked = tuple(sorted(
            ((label, weight / total_weight) for label, weight in weights),
            key=lambda item: (-item[1], item[0]),
        ))
        top_label, confidence = ranked[0]
        return PredicateRolesetPrediction(
            lemma, top_label, confidence, ranked, "candidate"
        )

    def calibrate(
        self,
        validation_sentences: Iterable[object],
        *,
        target_precision: float = 0.95,
        confidence_z: float = 1.96,
        minimum_examples: int = 20,
        minimum_documents: int = 10,
    ) -> "PredicateRolesetDisambiguatorV1":
        if not 0.5 < target_precision < 1.0:
            raise ValueError("target_precision must be between 0.5 and 1")
        if isinstance(minimum_examples, bool) or not isinstance(minimum_examples, int) or minimum_examples < 1:
            raise ValueError("minimum_examples must be positive")
        if isinstance(minimum_documents, bool) or not isinstance(minimum_documents, int) or minimum_documents < 2:
            raise ValueError("minimum_documents must be at least 2")
        rows = []
        validation_documents = set()
        for sentence in validation_sentences:
            document_id = str(sentence.document_id)
            if document_id in self.training_documents:
                raise ValueError("predicate-sense train and calibration documents overlap")
            validation_documents.add(document_id)
            for predicate in sentence.predicates:
                prediction = self.predict(sentence, predicate)
                if prediction.roleset is not None:
                    rows.append((document_id, prediction.confidence,
                                 prediction.roleset == str(predicate.roleset)))
        if not rows:
            self._set_uncalibrated("no_calibration_predictions", 0, len(validation_documents), 0, 0.0)
            return self
        choices = []
        for threshold in sorted({row[1] for row in rows}):
            selected = [row for row in rows if row[1] >= threshold]
            if len(selected) < minimum_examples:
                continue
            by_document: dict[str, list[bool]] = defaultdict(list)
            for document_id, _confidence, correct in selected:
                by_document[document_id].append(correct)
            if len(by_document) < minimum_documents:
                continue
            correct_documents = sum(all(values) for values in by_document.values())
            lower = _wilson_lower_bound(correct_documents, len(by_document), confidence_z)
            self.calibration_sweep.append({
                "confidence_threshold": threshold,
                "selected_examples": len(selected),
                "validation_documents": len(by_document),
                "correct_documents": correct_documents,
                "example_precision": sum(row[2] for row in selected) / len(selected),
                "document_precision_lower_bound": lower,
                "meets_target_precision": lower >= target_precision,
            })
            if lower >= target_precision:
                choices.append((len(selected), threshold, len(by_document),
                                correct_documents, lower))
        self.calibration_sweep.sort(
            key=lambda item: (
                -item["document_precision_lower_bound"],
                -item["selected_examples"],
                -item["confidence_threshold"],
            )
        )
        self.best_calibration_candidate = (
            dict(self.calibration_sweep[0]) if self.calibration_sweep else None
        )
        if not choices:
            by_document: dict[str, list[bool]] = defaultdict(list)
            for document_id, _confidence, correct in rows:
                by_document[document_id].append(correct)
            correct_documents = sum(all(values) for values in by_document.values())
            lower = _wilson_lower_bound(correct_documents, len(by_document), confidence_z)
            self._set_uncalibrated(
                "insufficient_validation_evidence", len(rows), len(by_document),
                correct_documents, lower,
            )
            return self
        count, threshold, documents, correct_documents, lower = max(
            choices, key=lambda item: (item[0], item[1])
        )
        self.calibrated = True
        self.calibration_threshold = threshold
        self.calibration_status = "calibrated"
        self.calibration_examples = count
        self.calibration_documents = documents
        self.calibration_correct_documents = correct_documents
        self.calibration_precision_lower_bound = lower
        return self

    def _set_uncalibrated(self, status, examples, documents, correct_documents, lower):
        self.calibrated = False
        self.calibration_threshold = None
        self.calibration_status = status
        self.calibration_examples = examples
        self.calibration_documents = documents
        self.calibration_correct_documents = correct_documents
        self.calibration_precision_lower_bound = lower

    def selected_roleset(self, sentence: object, predicate: object) -> str | None:
        prediction = self.predict(sentence, predicate)
        if (
            not self.calibrated
            or self.calibration_threshold is None
            or prediction.roleset is None
            or prediction.confidence < self.calibration_threshold
        ):
            return None
        return prediction.roleset

    def summary(self) -> dict:
        return {
            "schema": SCHEMA,
            "calibration_status": self.calibration_status,
            "calibrated": self.calibrated,
            "calibration_threshold": self.calibration_threshold,
            "calibration_examples": self.calibration_examples,
            "calibration_documents": self.calibration_documents,
            "calibration_correct_documents": self.calibration_correct_documents,
            "document_level_precision_lower_bound": self.calibration_precision_lower_bound,
            "best_sample_eligible_threshold": self.best_calibration_candidate,
            "sample_eligible_thresholds": self.calibration_sweep[:10],
            "training_examples": self.training_examples,
            "training_documents": len(self.training_documents),
            "target_precision": 0.95,
            "confidence_bound_unit": "independent source documents; all selected predicates in a document must be correct",
        }
