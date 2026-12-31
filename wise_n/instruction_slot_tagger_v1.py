"""Structured sequence and slot-type learning for human instructions.

A linear-chain averaged perceptron jointly decodes O/B/I span boundaries. A
separate sparse model classifies complete spans. Both stages use independent
validation-only precision gates, and any failed gate forces explicit abstention.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from math import exp
from typing import Iterable, Sequence

from .sparse_language_v11 import (
    TOKEN_RE,
    SlotMention,
    SparseLabelMemory,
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


def _token_features(tokens: Sequence[TokenSpan], index: int) -> tuple[str, ...]:
    word = tokens[index].surface.casefold()
    features = {
        "BIAS",
        "W0=" + word,
        "SHAPE0=" + _shape(tokens[index].surface),
        "LEN0=" + str(min(len(word), 12)),
    }
    padded = "^" + word + "$"
    for size in (2, 3, 4):
        if len(word) >= size:
            features.add("PREF" + str(size) + "=" + word[:size])
            features.add("SUFF" + str(size) + "=" + word[-size:])
        if len(padded) >= size:
            features.update(
                "CHAR" + str(size) + "=" + padded[pos:pos + size]
                for pos in range(len(padded) - size + 1)
            )
    for offset in (-2, -1, 1, 2):
        position = index + offset
        if 0 <= position < len(tokens):
            surface = tokens[position].surface
            features.add(f"W{offset}=" + surface.casefold())
            features.add(f"SHAPE{offset}=" + _shape(surface))
    if index > 0:
        features.add("BIGRAM_L=" + tokens[index - 1].surface.casefold() + "|" + word)
    if index + 1 < len(tokens):
        features.add("BIGRAM_R=" + word + "|" + tokens[index + 1].surface.casefold())
    if index > 0 and index + 1 < len(tokens):
        features.add(
            "TRIGRAM=" + tokens[index - 1].surface.casefold()
            + "|" + word + "|" + tokens[index + 1].surface.casefold()
        )
    return tuple(sorted(features))


def _gold_bio_tags(
    text: str, tokens: Sequence[TokenSpan], annotated: str
) -> tuple[tuple[str, ...], tuple[SlotMention, ...]]:
    tags = ["O"] * len(tokens)
    mentions = tuple(extract_slot_mentions(text, annotated))
    for mention in mentions:
        covered = [
            index for index, token in enumerate(tokens)
            if token.start < mention.end and token.end > mention.start
        ]
        if not covered:
            continue
        if any(tags[index] != "O" for index in covered):
            raise ValueError("overlapping MASSIVE gold slot spans cannot be BIO-tagged")
        tags[covered[0]] = "B"
        for index in covered[1:]:
            tags[index] = "I"
    return tuple(tags), mentions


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


class LinearChainPerceptron:
    """Small structured perceptron with a constrained Viterbi decoder."""

    labels = ("O", "B", "I")

    def __init__(self, epochs: int = 3) -> None:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        self.epochs = epochs
        self.weights: dict[tuple[str, str], float] = defaultdict(float)
        self.transitions: dict[tuple[str, str], float] = defaultdict(float)
        self.fitted = False
        self.training_sequences = 0
        self.training_tokens = 0

    @staticmethod
    def _valid_transition(previous: str, current: str) -> bool:
        return not (current == "I" and previous == "O")

    def _emission(self, features: Sequence[str], label: str) -> float:
        return sum(self.weights.get((feature, label), 0.0) for feature in features)

    def decode(
        self,
        feature_sequence: Sequence[Sequence[str]],
        *,
        outside_bias: float = 0.0,
    ) -> tuple[str, ...]:
        if not feature_sequence:
            return ()
        tags = self.labels
        previous_scores: dict[str, float] = {}
        backpointers: list[dict[str, str | None]] = []
        first_back: dict[str, str | None] = {}
        for tag in tags:
            if tag == "I":
                continue
            emission = self._emission(feature_sequence[0], tag)
            if tag == "O":
                emission += outside_bias
            previous_scores[tag] = (
                self.transitions.get(("<START>", tag), 0.0) + emission
            )
            first_back[tag] = None
        backpointers.append(first_back)

        for position in range(1, len(feature_sequence)):
            current_scores: dict[str, float] = {}
            current_back: dict[str, str | None] = {}
            for current in tags:
                emission = self._emission(feature_sequence[position], current)
                if current == "O":
                    emission += outside_bias
                candidates = [
                    (
                        score + self.transitions.get((previous, current), 0.0)
                        + emission,
                        previous,
                    )
                    for previous, score in previous_scores.items()
                    if self._valid_transition(previous, current)
                ]
                if candidates:
                    best_score, best_previous = max(
                        candidates, key=lambda pair: (pair[0], -tags.index(pair[1]))
                    )
                    current_scores[current] = best_score
                    current_back[current] = best_previous
            previous_scores = current_scores
            backpointers.append(current_back)

        final_tag = max(
            previous_scores,
            key=lambda tag: (previous_scores[tag], -tags.index(tag)),
        )
        result = [final_tag]
        for position in range(len(feature_sequence) - 1, 0, -1):
            previous = backpointers[position][result[-1]]
            if previous is None:
                raise RuntimeError("broken Viterbi backpointer")
            result.append(previous)
        result.reverse()
        return tuple(result)

    def fit(
        self,
        sequences: Iterable[tuple[Sequence[Sequence[str]], Sequence[str]]],
    ) -> "LinearChainPerceptron":
        examples = tuple(
            (tuple(tuple(features) for features in features_by_token), tuple(tags))
            for features_by_token, tags in sequences
        )
        if not examples:
            raise ValueError("perceptron sequences cannot be empty")
        if any(len(features) != len(tags) for features, tags in examples):
            raise ValueError("feature and label sequence lengths must match")
        if any(tag not in self.labels for _, tags in examples for tag in tags):
            raise ValueError("unsupported BIO sequence label")

        for _epoch in range(self.epochs):
            for features_by_token, gold in examples:
                predicted = self.decode(features_by_token)
                if predicted == gold:
                    continue
                previous_gold = "<START>"
                previous_predicted = "<START>"
                for features, gold_tag, predicted_tag in zip(
                    features_by_token, gold, predicted
                ):
                    if gold_tag != predicted_tag:
                        for feature in features:
                            self.weights[(feature, gold_tag)] += 1.0
                            self.weights[(feature, predicted_tag)] -= 1.0
                    if previous_gold != previous_predicted or gold_tag != predicted_tag:
                        self.transitions[(previous_gold, gold_tag)] += 1.0
                        self.transitions[(previous_predicted, predicted_tag)] -= 1.0
                    previous_gold = gold_tag
                    previous_predicted = predicted_tag
        self.training_sequences = len(examples)
        self.training_tokens = sum(len(tags) for _, tags in examples)
        self.fitted = True
        return self

    @property
    def serialized_size_bytes(self) -> int:
        return len(json.dumps({
            "weights": [
                [feature, label, value]
                for (feature, label), value in sorted(self.weights.items())
            ],
            "transitions": [
                [previous, current, value]
                for (previous, current), value in sorted(self.transitions.items())
            ],
        }, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


class InstructionSlotTagger:
    """Structured BIO boundary detection followed by sparse span typing."""

    def __init__(
        self,
        *,
        epochs: int = 3,
        target_boundary_precision: float = 0.80,
        target_type_accuracy: float = 0.80,
        min_calibration_support: int = 20,
    ) -> None:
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
        self.target_boundary_precision = target_boundary_precision
        self.target_type_accuracy = target_type_accuracy
        self.min_calibration_support = min_calibration_support
        self.boundary_model = LinearChainPerceptron(epochs=epochs)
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
        boundary_sequences = []
        type_examples: list[tuple[str, str]] = []
        total_tokens = 0
        for row in examples:
            text = str(row.text)
            tokens = token_spans(text)
            tags, mentions = _gold_bio_tags(
                text, tokens, str(row.annotated_text)
            )
            feature_sequence = tuple(
                _token_features(tokens, index) for index in range(len(tokens))
            )
            if feature_sequence:
                boundary_sequences.append((feature_sequence, tags))
            total_tokens += len(tokens)
            for mention in mentions:
                type_examples.append((_span_type_context(mention), mention.label))
        if not type_examples:
            raise ValueError("training data contained no usable slot spans")
        self.boundary_model.fit(boundary_sequences)
        self.type_model.fit(type_examples)
        self.training_token_examples = total_tokens
        self.training_gold_spans = len(type_examples)
        self.fitted = True
        return self

    @staticmethod
    def _decode_bio(
        text: str,
        tokens: Sequence[TokenSpan],
        tags: Sequence[str],
        outside_bias: float,
    ) -> tuple[tuple[SlotMention, float], ...]:
        if len(tokens) != len(tags):
            raise ValueError("token and BIO tag counts differ")
        spans: list[tuple[SlotMention, float]] = []
        active: list[int] = []

        def close_active() -> None:
            nonlocal active
            if active:
                start = tokens[active[0]].start
                end = tokens[active[-1]].end
                span = SlotMention(
                    label="candidate",
                    value=text[start:end],
                    start=start,
                    end=end,
                    left_context=text[max(0, start - 72):start].strip(),
                    right_context=text[end:min(len(text), end + 72)].strip(),
                )
                spans.append((span, 0.5))
            active = []

        for index, tag in enumerate(tags):
            if tag == "B":
                close_active()
                active = [index]
            elif tag == "I":
                if not active:
                    active = [index]
                else:
                    previous = tokens[active[-1]]
                    gap = text[previous.end:tokens[index].start]
                    if not gap.isspace():
                        close_active()
                        active = [index]
                    else:
                        active.append(index)
            else:
                close_active()
        close_active()
        return tuple(spans)

    def _decode_row(
        self, text: str, outside_bias: float
    ) -> tuple[tuple[TokenSpan, ...], tuple[SlotMention, ...]]:
        tokens = token_spans(text)
        features = tuple(_token_features(tokens, index) for index in range(len(tokens)))
        tags = self.boundary_model.decode(features, outside_bias=outside_bias)
        spans = self._decode_bio(text, tokens, tags, outside_bias)
        return tokens, tuple(span for span, _ in spans)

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
            features = tuple(
                _token_features(tokens, index) for index in range(len(tokens))
            )
            tags, mentions = _gold_bio_tags(
                text, tokens, str(row.annotated_text)
            )
            cached.append((text, tokens, features))
            gold_boundaries.update(
                (row_index, mention.start, mention.end) for mention in mentions
            )
            for mention in mentions:
                type_predictions.append((
                    mention.label,
                    self.type_model.predict(_span_type_context(mention)),
                ))

        threshold_grid = (
            -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0,
            8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 50.0,
            60.0, 70.0, 80.0, 90.0, 100.0, 120.0, 150.0, 200.0,
        )
        threshold_sweep = []
        best_passing = None
        best_fallback = None
        for outside_bias in threshold_grid:
            predicted_boundaries: set[tuple] = set()
            for row_index, (text, tokens, features) in enumerate(cached):
                tags = self.boundary_model.decode(
                    features, outside_bias=outside_bias
                )
                spans = self._decode_bio(text, tokens, tags, outside_bias)
                predicted_boundaries.update(
                    (row_index, span.start, span.end) for span, _ in spans
                )
            metrics = _span_metrics(predicted_boundaries, gold_boundaries)
            threshold_sweep.append({
                "outside_bias": outside_bias,
                **metrics,
            })
            candidate = (
                metrics["f1"], metrics["precision"], metrics["recall"],
                -outside_bias, outside_bias, metrics,
            )
            if best_fallback is None or candidate[:4] > best_fallback[:4]:
                best_fallback = candidate
            if (
                metrics["precision"] >= self.target_boundary_precision
                and metrics["predicted"] >= self.min_calibration_support
                and (
                    best_passing is None
                    or candidate[:4] > best_passing[:4]
                )
            ):
                best_passing = candidate

        chosen = best_passing or best_fallback
        self.boundary_gate_passed = best_passing is not None
        if chosen is None:
            self.boundary_threshold = (8.0, 0.0)
            boundary_metrics = _span_metrics(set(), gold_boundaries)
        else:
            self.boundary_threshold = (chosen[4], 0.0)
            boundary_metrics = chosen[5]

        score_grid = (0.0, 0.03, 0.05, 0.08, 0.10, 0.14, 0.18, 0.24,
                      0.30, 0.40, 0.50, 0.65, 0.80)
        margin_grid = (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15, 0.20)
        best_type_passing = None
        best_type_fallback = None
        for minimum_score in score_grid:
            for minimum_margin in margin_grid:
                accepted = [
                    (gold, prediction)
                    for gold, prediction in type_predictions
                    if prediction.candidate is not None
                    and prediction.score >= minimum_score
                    and prediction.margin >= minimum_margin
                ]
                count = len(accepted)
                correct = sum(gold == prediction.candidate for gold, prediction in accepted)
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
            self.type_threshold = (best_type_passing[4], best_type_passing[5])
            type_count, type_correct = best_type_passing[6], best_type_passing[7]
            type_coverage, type_accuracy = best_type_passing[0], best_type_passing[1]
        elif best_type_fallback is not None:
            self.type_threshold = (best_type_fallback[4], best_type_fallback[5])
            type_count, type_correct = best_type_fallback[6], best_type_fallback[7]
            type_coverage, type_accuracy = best_type_fallback[1], best_type_fallback[0]
        else:
            self.type_threshold = (1.01, 1.01)
            type_count = type_correct = 0
            type_coverage = type_accuracy = 0.0

        self.calibration_report = {
            "boundary_spans": {
                **boundary_metrics,
                "outside_bias": self.boundary_threshold[0],
                "precision_target": self.target_boundary_precision,
                "precision_target_met": self.boundary_gate_passed,
                "minimum_support": self.min_calibration_support,
                "threshold_sweep": threshold_sweep,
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
        tokens, candidate_spans = self._decode_row(text, self.boundary_threshold[0])
        output_slots: list[tuple[SlotMention, float]] = []
        unresolved: list[tuple[int, int, str]] = []
        for span in candidate_spans:
            if not self.boundary_gate_passed:
                unresolved.append((
                    span.start, span.end,
                    "boundary_validation_precision_gate_failed",
                ))
                continue
            type_prediction = self.type_model.predict(_span_type_context(span))
            if not self.type_gate_passed:
                unresolved.append((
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
                unresolved.append((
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
                typed_span, type_prediction.score
            ))
        return SlotTaggerResult(
            slots=tuple(output_slots),
            unresolved=tuple(sorted(set(unresolved))),
        )
