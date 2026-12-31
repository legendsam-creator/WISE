"""Two-stage non-neural slot boundary and type learning.

Stage one detects contiguous value spans from raw tokens. Stage two classifies
each complete span using its value and surrounding context. Both stages require
validation-only precision gates; failed gates produce unresolved spans rather
than accepted semantic participants.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .sparse_language_v11 import (
    TOKEN_RE,
    SlotMention,
    SparseLabelMemory,
    SparsePrediction,
    extract_slot_mentions,
)


@dataclass(frozen=True)
class TokenSpan:
    surface: str
    start: int
    end: int


@dataclass(frozen=True)
class SlotTaggerResult:
    slots: tuple[tuple[SlotMention, float], ...]
    unresolved: tuple[tuple[int, int, str], ...]


def token_spans(text: str) -> tuple[TokenSpan, ...]:
    return tuple(
        TokenSpan(match.group(0), match.start(), match.end())
        for match in TOKEN_RE.finditer(text)
    )


def _shape(value: str) -> str:
    if value.isdigit():
        return "DIGITS"
    if any(char.isdigit() for char in value):
        return "ALPHANUMERIC"
    if value.isupper():
        return "UPPER"
    if value[:1].isupper():
        return "TITLE"
    return "LOWER"


def _token_context(text: str, tokens: Sequence[TokenSpan], index: int) -> str:
    parts = ["TARGET", tokens[index].surface, "TARGET_SHAPE", _shape(tokens[index].surface)]
    for distance in range(1, 5):
        left_index = index - distance
        right_index = index + distance
        if left_index >= 0:
            word = tokens[left_index].surface
            parts.extend((f"LEFT_{distance}", word, f"LEFT_{distance}_SHAPE", _shape(word)))
        if right_index < len(tokens):
            word = tokens[right_index].surface
            parts.extend((f"RIGHT_{distance}", word, f"RIGHT_{distance}_SHAPE", _shape(word)))
    return " ".join(parts)


def _span_type_context(mention: SlotMention) -> str:
    left_tokens = [match.group(0) for match in TOKEN_RE.finditer(mention.left_context)]
    right_tokens = [match.group(0) for match in TOKEN_RE.finditer(mention.right_context)]
    value_tokens = [match.group(0) for match in TOKEN_RE.finditer(mention.value)]
    parts = ["VALUE", mention.value, "VALUE_TOKEN_COUNT", str(len(value_tokens))]
    for distance, word in enumerate(reversed(left_tokens[-4:]), 1):
        parts.extend((f"LEFT_{distance}", word, f"LEFT_{distance}_SHAPE", _shape(word)))
    for distance, word in enumerate(right_tokens[:4], 1):
        parts.extend((f"RIGHT_{distance}", word, f"RIGHT_{distance}_SHAPE", _shape(word)))
    for distance, word in enumerate(value_tokens, 1):
        parts.extend((f"VALUE_{distance}", word, f"VALUE_{distance}_SHAPE", _shape(word)))
    return " ".join(parts)


def _gold_inside_tags(
    text: str, tokens: Sequence[TokenSpan], annotated: str
) -> tuple[tuple[str, ...], tuple[SlotMention, ...]]:
    inside = [False] * len(tokens)
    mentions = tuple(extract_slot_mentions(text, annotated))
    for mention in mentions:
        covered = [
            index for index, token in enumerate(tokens)
            if token.start < mention.end and token.end > mention.start
        ]
        if not covered:
            continue
        for index in covered:
            inside[index] = True
    return tuple("IN" if value else "O" for value in inside), mentions


def _span_metrics(predicted: set[tuple], gold: set[tuple]) -> dict:
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "true_positive": true_positive,
        "predicted": len(predicted),
        "gold": len(gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


class InstructionSlotTagger:
    """Two-stage slot tagger with independent validation gates."""

    def __init__(
        self,
        *,
        negative_token_ratio: int = 4,
        target_boundary_precision: float = 0.80,
        target_type_accuracy: float = 0.80,
        min_calibration_support: int = 20,
    ) -> None:
        if (
            isinstance(negative_token_ratio, bool)
            or not isinstance(negative_token_ratio, int)
            or negative_token_ratio < 1
        ):
            raise ValueError("negative_token_ratio must be a positive integer")
        if not 0.0 < target_boundary_precision <= 1.0:
            raise ValueError("target_boundary_precision must be in (0, 1]")
        if not 0.0 < target_type_accuracy <= 1.0:
            raise ValueError("target_type_accuracy must be in (0, 1]")
        if (
            isinstance(min_calibration_support, bool)
            or not isinstance(min_calibration_support, int)
            or min_calibration_support < 1
        ):
            raise ValueError("min_calibration_support must be a positive integer")
        self.negative_token_ratio = negative_token_ratio
        self.target_boundary_precision = target_boundary_precision
        self.target_type_accuracy = target_type_accuracy
        self.min_calibration_support = min_calibration_support
        self.boundary_model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
        self.type_model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
        self.boundary_threshold = (0.0, 0.0)
        self.type_threshold = (0.0, 0.0)
        self.boundary_gate_passed = False
        self.type_gate_passed = False
        self.training_token_examples = 0
        self.training_gold_spans = 0
        self.calibration_report: dict = {}
        self.fitted = False

    @property
    def validation_gate_passed(self) -> bool:
        return self.boundary_gate_passed and self.type_gate_passed

    @property
    def serialized_size_bytes(self) -> int:
        return (
            self.boundary_model.serialized_size_bytes
            + self.type_model.serialized_size_bytes
        )

    def fit(self, rows: Iterable[object]) -> "InstructionSlotTagger":
        examples = tuple(rows)
        if not examples:
            raise ValueError("slot tagger training rows cannot be empty")
        boundary_examples: list[tuple[str, str]] = []
        type_examples: list[tuple[str, str]] = []
        positive_tokens = 0
        for row in examples:
            text = str(row.text)
            tokens = token_spans(text)
            tags, mentions = _gold_inside_tags(
                text, tokens, str(row.annotated_text)
            )
            positive_indices = [i for i, tag in enumerate(tags) if tag == "IN"]
            negative_indices = [i for i, tag in enumerate(tags) if tag == "O"]
            positive_tokens += len(positive_indices)
            for index in positive_indices:
                boundary_examples.append((_token_context(text, tokens, index), "IN"))
            for mention in mentions:
                type_examples.append((_span_type_context(mention), mention.label))

            negative_limit = min(
                len(negative_indices),
                max(8, len(positive_indices) * self.negative_token_ratio),
            )
            positive_set = set(positive_indices)
            hard_negatives = [
                index for index in negative_indices
                if any(
                    neighbour in positive_set
                    for neighbour in range(max(0, index - 2), min(len(tags), index + 3))
                )
            ]
            selected_negatives = sorted(set(hard_negatives))
            negative_indices.sort(key=lambda index: hashlib.sha256(
                f"{text}\\0{index}".encode("utf-8")
            ).digest())
            selected_set = set(selected_negatives)
            for index in negative_indices:
                if len(selected_negatives) >= negative_limit:
                    break
                if index not in selected_set:
                    selected_negatives.append(index)
                    selected_set.add(index)
            for index in selected_negatives:
                boundary_examples.append((_token_context(text, tokens, index), "O"))

        if not type_examples:
            raise ValueError("training data contained no usable slot spans")
        if not boundary_examples or positive_tokens == 0:
            raise ValueError("training data contained no positive slot tokens")
        self.boundary_model.fit(boundary_examples)
        self.type_model.fit(type_examples)
        self.training_token_examples = len(boundary_examples)
        self.training_gold_spans = len(type_examples)
        self.fitted = True
        return self

    def _boundary_predictions(
        self, text: str, tokens: Sequence[TokenSpan]
    ) -> tuple[SparsePrediction, ...]:
        return tuple(
            self.boundary_model.predict(_token_context(text, tokens, index))
            for index in range(len(tokens))
        )

    @staticmethod
    def _decode_boundaries(
        text: str,
        tokens: Sequence[TokenSpan],
        predictions: Sequence[SparsePrediction],
        minimum_score: float,
        minimum_margin: float,
    ) -> tuple[tuple[tuple[SlotMention, float], ...], tuple[tuple[int, int, str], ...]]:
        if len(tokens) != len(predictions):
            raise ValueError("token and boundary prediction counts differ")
        spans: list[tuple[SlotMention, float]] = []
        unresolved: list[tuple[int, int, str]] = []
        active: list[int] = []
        active_scores: list[float] = []

        def close_active() -> None:
            nonlocal active, active_scores
            if active:
                start = tokens[active[0]].start
                end = tokens[active[-1]].end
                spans.append((SlotMention(
                    label="candidate",
                    value=text[start:end],
                    start=start,
                    end=end,
                    left_context=text[max(0, start - 72):start].strip(),
                    right_context=text[end:min(len(text), end + 72)].strip(),
                ), sum(active_scores) / len(active_scores)))
            active = []
            active_scores = []

        for index, (token, prediction) in enumerate(zip(tokens, predictions)):
            is_candidate = prediction.candidate == "IN"
            accepted = (
                is_candidate
                and prediction.score >= minimum_score
                and prediction.margin >= minimum_margin
            )
            if accepted:
                if active:
                    previous = tokens[active[-1]]
                    gap = text[previous.end:token.start]
                    if not gap.isspace():
                        close_active()
                active.append(index)
                active_scores.append(prediction.score)
            else:
                close_active()
                if is_candidate and prediction.score >= minimum_score * 0.5:
                    unresolved.append((
                        token.start, token.end,
                        "boundary_candidate_below_validation_threshold",
                    ))
        close_active()

        merged: list[tuple[int, int, str]] = []
        for start, end, reason in sorted(unresolved):
            if merged and merged[-1][2] == reason and start <= merged[-1][1] + 1:
                previous = merged[-1]
                merged[-1] = (previous[0], max(previous[1], end), reason)
            else:
                merged.append((start, end, reason))
        return tuple(spans), tuple(merged)

    def calibrate(self, rows: Iterable[object]) -> dict:
        if not self.fitted:
            raise RuntimeError("slot tagger must be fitted before calibration")
        validation = tuple(rows)
        if not validation:
            raise ValueError("slot tagger validation rows cannot be empty")

        cached = []
        gold_boundaries: set[tuple] = set()
        type_predictions = []
        for row_index, row in enumerate(validation):
            text = str(row.text)
            tokens = token_spans(text)
            boundary_predictions = self._boundary_predictions(text, tokens)
            tags, mentions = _gold_inside_tags(
                text, tokens, str(row.annotated_text)
            )
            cached.append((text, tokens, boundary_predictions))
            gold_boundaries.update(
                (row_index, item.start, item.end) for item in mentions
            )
            for mention in mentions:
                prediction = self.type_model.predict(_span_type_context(mention))
                type_predictions.append((mention.label, prediction))

        best_boundary_passing = None
        best_boundary_fallback = None
        score_grid = (0.0, 0.03, 0.05, 0.08, 0.10, 0.14, 0.18, 0.24,
                      0.30, 0.40, 0.50, 0.65, 0.80)
        margin_grid = (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15, 0.20)
        for minimum_score in score_grid:
            for minimum_margin in margin_grid:
                predicted_boundaries: set[tuple] = set()
                for row_index, (text, tokens, predictions) in enumerate(cached):
                    spans, _ = self._decode_boundaries(
                        text, tokens, predictions,
                        minimum_score, minimum_margin,
                    )
                    predicted_boundaries.update(
                        (row_index, span.start, span.end) for span, _ in spans
                    )
                metrics = _span_metrics(predicted_boundaries, gold_boundaries)
                candidate = (
                    metrics["f1"], metrics["precision"], metrics["recall"],
                    -minimum_score, -minimum_margin,
                    minimum_score, minimum_margin, metrics,
                )
                if (
                    best_boundary_fallback is None
                    or candidate[:5] > best_boundary_fallback[:5]
                ):
                    best_boundary_fallback = candidate
                if (
                    metrics["precision"] >= self.target_boundary_precision
                    and metrics["predicted"] >= self.min_calibration_support
                    and (
                        best_boundary_passing is None
                        or candidate[:5] > best_boundary_passing[:5]
                    )
                ):
                    best_boundary_passing = candidate

        chosen_boundary = best_boundary_passing or best_boundary_fallback
        if chosen_boundary is None:
            self.boundary_threshold = (1.01, 1.01)
            boundary_metrics = _span_metrics(set(), gold_boundaries)
        else:
            self.boundary_threshold = (
                chosen_boundary[5], chosen_boundary[6]
            )
            boundary_metrics = chosen_boundary[7]
        self.boundary_gate_passed = best_boundary_passing is not None

        best_type_passing = None
        best_type_fallback = None
        for minimum_score in score_grid:
            for minimum_margin in margin_grid:
                accepted = [
                    (gold, pred)
                    for gold, pred in type_predictions
                    if pred.candidate is not None
                    and pred.score >= minimum_score
                    and pred.margin >= minimum_margin
                ]
                count = len(accepted)
                correct = sum(gold == pred.candidate for gold, pred in accepted)
                accuracy = correct / count if count else 0.0
                coverage = count / len(type_predictions) if type_predictions else 0.0
                candidate = (
                    coverage, accuracy, -minimum_score, -minimum_margin,
                    minimum_score, minimum_margin, count, correct,
                )
                if (
                    best_type_fallback is None
                    or (accuracy, coverage, -minimum_score, -minimum_margin)
                    > best_type_fallback[:4]
                ):
                    best_type_fallback = (
                        accuracy, coverage, -minimum_score, -minimum_margin,
                        minimum_score, minimum_margin, count, correct,
                    )
                if (
                    accuracy >= self.target_type_accuracy
                    and count >= self.min_calibration_support
                    and (
                        best_type_passing is None
                        or candidate[:4] > best_type_passing[:4]
                    )
                ):
                    best_type_passing = candidate

        self.type_gate_passed = best_type_passing is not None
        if best_type_passing is not None:
            self.type_threshold = (
                best_type_passing[4], best_type_passing[5]
            )
            type_count = best_type_passing[6]
            type_correct = best_type_passing[7]
            type_coverage = best_type_passing[0]
            type_accuracy = best_type_passing[1]
        elif best_type_fallback is not None:
            self.type_threshold = (
                best_type_fallback[4], best_type_fallback[5]
            )
            type_count = best_type_fallback[6]
            type_correct = best_type_fallback[7]
            type_coverage = best_type_fallback[1]
            type_accuracy = best_type_fallback[0]
        else:
            self.type_threshold = (1.01, 1.01)
            type_count = type_correct = 0
            type_coverage = type_accuracy = 0.0

        self.calibration_report = {
            "boundary_spans": {
                **boundary_metrics,
                "minimum_score": self.boundary_threshold[0],
                "minimum_margin": self.boundary_threshold[1],
                "precision_target": self.target_boundary_precision,
                "precision_target_met": self.boundary_gate_passed,
                "minimum_support": self.min_calibration_support,
            },
            "slot_type": {
                "accepted": type_count,
                "correct": type_correct,
                "coverage": type_coverage,
                "selective_accuracy": type_accuracy,
                "minimum_score": self.type_threshold[0],
                "minimum_margin": self.type_threshold[1],
                "accuracy_target": self.target_type_accuracy,
                "accuracy_target_met": self.type_gate_passed,
                "minimum_support": self.min_calibration_support,
            },
            "validation_gate_passed": self.validation_gate_passed,
        }
        return self.calibration_report

    def predict(self, text: str) -> SlotTaggerResult:
        if not self.fitted:
            raise RuntimeError("slot tagger must be fitted before prediction")
        tokens = token_spans(text)
        predictions = self._boundary_predictions(text, tokens)
        spans, unresolved = self._decode_boundaries(
            text, tokens, predictions,
            self.boundary_threshold[0], self.boundary_threshold[1],
        )
        output_slots: list[tuple[SlotMention, float]] = []
        output_unresolved = list(unresolved)

        for span, boundary_confidence in spans:
            if not self.boundary_gate_passed:
                output_unresolved.append((
                    span.start, span.end,
                    "boundary_validation_precision_gate_failed",
                ))
                continue
            type_prediction = self.type_model.predict(_span_type_context(span))
            if not self.type_gate_passed:
                output_unresolved.append((
                    span.start, span.end,
                    "slot_type_validation_accuracy_gate_failed",
                ))
                continue
            accepted = (
                type_prediction.candidate is not None
                and type_prediction.score >= self.type_threshold[0]
                and type_prediction.margin >= self.type_threshold[1]
            )
            if not accepted:
                output_unresolved.append((
                    span.start, span.end,
                    "slot_type_below_validation_threshold",
                ))
                continue
            typed_span = SlotMention(
                label=type_prediction.candidate,
                value=span.value,
                start=span.start,
                end=span.end,
                left_context=span.left_context,
                right_context=span.right_context,
            )
            output_slots.append((
                typed_span, min(boundary_confidence, type_prediction.score)
            ))
        return SlotTaggerResult(
            slots=tuple(output_slots),
            unresolved=tuple(sorted(set(output_unresolved))),
        )
