"""Human-written instruction -> evidence-carrying meaning graph (research v1).

This route is deliberately limited to the single-turn assistant-request domain
covered by MASSIVE. It predicts intent and token-level BIO slots from raw text,
then projects only source-grounded predictions into UtteranceMeaning. It never
creates executable TaskIR.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from .sparse_language_v11 import (
    TOKEN_RE,
    SparseLabelMemory,
    SparsePrediction,
    SlotMention,
    extract_slot_mentions,
)
from .utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    MeaningCandidate,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    UnresolvedSpan,
    UtteranceMeaning,
)

NONE_TAG = "O"
SOURCE_INTENT = "WISE.MASSIVEIntentMemory.v1"
SOURCE_SLOT = "WISE.MASSIVESlotTagger.v1"


@dataclass(frozen=True)
class TokenSpan:
    surface: str
    start: int
    end: int


@dataclass(frozen=True)
class InstructionReasoning:
    status: str
    intent: str | None
    present_slots: tuple[str, ...]
    expected_slots: tuple[str, ...]
    missing_expected_slots: tuple[str, ...]
    unresolved_spans: int
    explanation: str

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "intent": self.intent,
            "present_slots": list(self.present_slots),
            "expected_slots": list(self.expected_slots),
            "missing_expected_slots": list(self.missing_expected_slots),
            "unresolved_spans": self.unresolved_spans,
            "explanation": self.explanation,
        }


def token_spans(text: str) -> tuple[TokenSpan, ...]:
    """Tokenize words while retaining original character offsets."""
    return tuple(
        TokenSpan(match.group(0), match.start(), match.end())
        for match in TOKEN_RE.finditer(text)
    )


def _stable_id(kind: str, *parts: object) -> str:
    payload = json.dumps(
        [kind, *parts], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:24]}"


def _token_context(text: str, tokens: Sequence[TokenSpan], index: int) -> str:
    left = " ".join(item.surface for item in tokens[max(0, index - 4):index])
    right = " ".join(item.surface for item in tokens[index + 1:index + 5])
    current = tokens[index].surface
    return f"left_context {left} target {current} right_context {right}"


def _slot_gold_tags(text: str, tokens: Sequence[TokenSpan], annotated: str) -> tuple[str, ...]:
    tags = [NONE_TAG] * len(tokens)
    for mention in extract_slot_mentions(text, annotated):
        covered = [
            index for index, token in enumerate(tokens)
            if token.start < mention.end and token.end > mention.start
        ]
        if not covered:
            continue
        if any(tags[index] != NONE_TAG for index in covered):
            raise ValueError("overlapping MASSIVE gold slot spans cannot be BIO-tagged")
        for position, index in enumerate(covered):
            tags[index] = ("B:" if position == 0 else "I:") + mention.label
    return tuple(tags)


def _decode_slot_predictions(
    text: str,
    tokens: Sequence[TokenSpan],
    predictions: Sequence[SparsePrediction],
    *,
    minimum_score: float,
    minimum_margin: float,
) -> tuple[tuple[tuple[SlotMention, float], ...], tuple[tuple[int, int, str], ...]]:
    """Decode token labels to non-overlapping source spans; retain uncertain candidates."""
    slots: list[tuple[SlotMention, float]] = []
    unresolved: list[tuple[int, int, str]] = []
    active_label: str | None = None
    active_indices: list[int] = []
    active_scores: list[float] = []

    def close_active() -> None:
        nonlocal active_label, active_indices, active_scores
        if active_label is not None and active_indices:
            first = tokens[active_indices[0]]
            last = tokens[active_indices[-1]]
            start, end = first.start, last.end
            slot = SlotMention(
                label=active_label,
                value=text[start:end],
                start=start,
                end=end,
                left_context=text[max(0, start - 72):start].strip(),
                right_context=text[end:min(len(text), end + 72)].strip(),
            )
            slots.append((slot, sum(active_scores) / len(active_scores)))
        active_label = None
        active_indices = []
        active_scores = []

    for index, (token, prediction) in enumerate(zip(tokens, predictions)):
        candidate = prediction.candidate or NONE_TAG
        accepted = (
            candidate == NONE_TAG
            or (
                prediction.score >= minimum_score
                and prediction.margin >= minimum_margin
            )
        )
        tag = candidate if accepted else NONE_TAG
        if not accepted and candidate != NONE_TAG and prediction.score >= minimum_score * 0.5:
            unresolved.append((
                token.start, token.end,
                "slot_tag_below_validation_calibrated_threshold",
            ))

        if tag.startswith("B:"):
            close_active()
            active_label = tag[2:]
            active_indices = [index]
            active_scores = [prediction.score]
        elif tag.startswith("I:"):
            label = tag[2:]
            if active_label == label:
                active_indices.append(index)
                active_scores.append(prediction.score)
            else:
                close_active()
                active_label = label
                active_indices = [index]
                active_scores = [prediction.score]
        else:
            close_active()
    close_active()

    # Coalesce adjacent unresolved token candidates while preserving exact offsets.
    merged: list[tuple[int, int, str]] = []
    for start, end, reason in sorted(unresolved):
        if merged and merged[-1][2] == reason and start <= merged[-1][1] + 1:
            prior = merged[-1]
            merged[-1] = (prior[0], max(prior[1], end), reason)
        else:
            merged.append((start, end, reason))
    return tuple(slots), tuple(merged)


class HumanInstructionMeaningLearner:
    """Non-neural intent + BIO-slot learner that emits non-executable meaning graphs."""

    def __init__(self, *, negative_token_ratio: int = 6) -> None:
        if (
            isinstance(negative_token_ratio, bool)
            or not isinstance(negative_token_ratio, int)
            or negative_token_ratio < 1
        ):
            raise ValueError("negative_token_ratio must be a positive integer")
        self.negative_token_ratio = negative_token_ratio
        self.intent_model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
        self.slot_model = SparseLabelMemory(min_score=0.0, min_margin=0.0)
        self.expected_slots_by_intent: dict[str, tuple[str, ...]] = {}
        self.intent_threshold = (0.0, 0.0)
        self.slot_threshold = (0.0, 0.0)
        self.training_examples = 0
        self.training_slot_tokens = 0
        self.fitted = False
        self.calibration_report: dict = {}

    def fit(self, rows: Iterable[object]) -> "HumanInstructionMeaningLearner":
        examples = tuple(rows)
        if not examples:
            raise ValueError("training rows cannot be empty")
        self.intent_model.fit((str(row.text), str(row.intent)) for row in examples)

        slot_examples: list[tuple[str, str]] = []
        intent_counts: Counter[str] = Counter()
        intent_slot_presence: dict[str, Counter[str]] = defaultdict(Counter)
        for row in examples:
            text = str(row.text)
            intent = str(row.intent)
            tokens = token_spans(text)
            tags = _slot_gold_tags(text, tokens, str(row.annotated_text))
            positive_indices = [i for i, tag in enumerate(tags) if tag != NONE_TAG]
            for label in {tag[2:] for tag in tags if tag != NONE_TAG}:
                intent_slot_presence[intent][label] += 1
            intent_counts[intent] += 1

            for index, tag in enumerate(tags):
                if tag != NONE_TAG:
                    slot_examples.append((_token_context(text, tokens, index), tag))

            negative_indices = [i for i, tag in enumerate(tags) if tag == NONE_TAG]
            limit = min(
                len(negative_indices),
                max(8, len(positive_indices) * self.negative_token_ratio),
            )
            negative_indices.sort(key=lambda index: hashlib.sha256(
                f"{text}\0{index}".encode("utf-8")
            ).digest())
            for index in negative_indices[:limit]:
                slot_examples.append((_token_context(text, tokens, index), NONE_TAG))

        if not slot_examples:
            raise ValueError("training data did not yield any token-level slot examples")
        self.slot_model.fit(slot_examples)
        self.training_examples = len(examples)
        self.training_slot_tokens = len(slot_examples)

        expected: dict[str, tuple[str, ...]] = {}
        for intent, count in intent_counts.items():
            expected[intent] = tuple(sorted(
                label
                for label, support in intent_slot_presence[intent].items()
                if support >= 20 and support / count >= 0.85
            ))
        self.expected_slots_by_intent = expected
        self.fitted = True
        return self

    def _raw(self, text: str) -> tuple[SparsePrediction, tuple[TokenSpan, ...], tuple[SparsePrediction, ...]]:
        if not self.fitted:
            raise RuntimeError("learner must be fitted before prediction")
        tokens = token_spans(text)
        intent = self.intent_model.predict(text)
        slot_predictions = tuple(
            self.slot_model.predict(_token_context(text, tokens, index))
            for index in range(len(tokens))
        )
        return intent, tokens, slot_predictions

    @staticmethod
    def _choose_intent_threshold(
        rows: Sequence[object],
        raw: Sequence[tuple[SparsePrediction, tuple[TokenSpan, ...], tuple[SparsePrediction, ...]]],
        target_accuracy: float = 0.80,
    ) -> tuple[float, float, dict]:
        best_passing = None
        best_fallback = None
        for minimum_score in (0.0, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.30):
            for minimum_margin in (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10):
                accepted = [
                    item[0].candidate is not None
                    and item[0].score >= minimum_score
                    and item[0].margin >= minimum_margin
                    for item in raw
                ]
                count = sum(accepted)
                if not count:
                    continue
                correct = sum(
                    keep and item[0].candidate == str(row.intent)
                    for keep, item, row in zip(accepted, raw, rows)
                )
                accuracy = correct / count
                candidate = (
                    count / len(rows), accuracy,
                    minimum_score, minimum_margin,
                )
                if best_fallback is None or (accuracy, candidate[0]) > (best_fallback[1], best_fallback[0]):
                    best_fallback = candidate
                if accuracy >= target_accuracy and (
                    best_passing is None or candidate > best_passing
                ):
                    best_passing = candidate
        chosen = best_passing or best_fallback
        if chosen is None:
            return 1.0, 1.0, {
                "coverage": 0.0, "selective_accuracy": None,
                "target_accuracy": target_accuracy, "target_met": False,
            }
        coverage, accuracy, score, margin = chosen
        return score, margin, {
            "coverage": coverage,
            "selective_accuracy": accuracy,
            "target_accuracy": target_accuracy,
            "target_met": best_passing is not None,
        }

    @staticmethod
    def _span_metrics(predicted: set[tuple], gold: set[tuple]) -> dict:
        true_positive = len(predicted & gold)
        precision = true_positive / len(predicted) if predicted else 0.0
        recall = true_positive / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positive": true_positive,
            "predicted": len(predicted),
            "gold": len(gold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def calibrate(self, validation_rows: Iterable[object]) -> dict:
        rows = tuple(validation_rows)
        if not rows:
            raise ValueError("validation rows cannot be empty")
        raw = tuple(self._raw(str(row.text)) for row in rows)
        intent_score, intent_margin, intent_metrics = self._choose_intent_threshold(rows, raw)

        gold_by_row = [
            {
                (item.start, item.end, item.label)
                for item in extract_slot_mentions(str(row.text), str(row.annotated_text))
            }
            for row in rows
        ]
        best_passing = None
        best_fallback = None
        for minimum_score in (0.0, 0.03, 0.05, 0.08, 0.10, 0.14, 0.18, 0.24):
            for minimum_margin in (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10):
                predicted_by_row = []
                for row, item in zip(rows, raw):
                    tokens = item[1]
                    decoded, _uncertain = _decode_slot_predictions(
                        str(row.text), tokens, item[2],
                        minimum_score=minimum_score,
                        minimum_margin=minimum_margin,
                    )
                    predicted_by_row.append({
                        (slot.start, slot.end, slot.label) for slot, _score in decoded
                    })
                predicted = {
                    (index, *span)
                    for index, spans in enumerate(predicted_by_row)
                    for span in spans
                }
                gold = {
                    (index, *span)
                    for index, spans in enumerate(gold_by_row)
                    for span in spans
                }
                metrics = self._span_metrics(predicted, gold)
                candidate = (
                    metrics["f1"], metrics["precision"], metrics["recall"],
                    -minimum_score, -minimum_margin,
                    minimum_score, minimum_margin, metrics,
                )
                if best_fallback is None or candidate[:5] > best_fallback[:5]:
                    best_fallback = candidate
                if metrics["precision"] >= 0.80 and (
                    best_passing is None or candidate[:5] > best_passing[:5]
                ):
                    best_passing = candidate
        chosen = best_passing or best_fallback
        if chosen is None:
            slot_score, slot_margin = 1.0, 1.0
            slot_metrics = self._span_metrics(set(), set())
        else:
            slot_score, slot_margin, slot_metrics = chosen[5], chosen[6], chosen[7]
        self.intent_threshold = (intent_score, intent_margin)
        self.slot_threshold = (slot_score, slot_margin)
        self.calibration_report = {
            "intent": {**intent_metrics, "minimum_score": intent_score, "minimum_margin": intent_margin},
            "slot_spans": {
                **slot_metrics,
                "minimum_score": slot_score,
                "minimum_margin": slot_margin,
                "precision_target": 0.80,
                "precision_target_met": best_passing is not None,
            },
            "split": "MASSIVE official validation only",
        }
        return self.calibration_report

    def interpret(self, text: str, *, utterance_id: str | None = None) -> UtteranceMeaning:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("instruction must be non-empty text")
        intent_prediction, tokens, slot_predictions = self._raw(text)
        intent_score, intent_margin = self.intent_threshold
        intent_accepted = (
            intent_prediction.candidate is not None
            and intent_prediction.score >= intent_score
            and intent_prediction.margin >= intent_margin
        )
        slots, uncertain = _decode_slot_predictions(
            text, tokens, slot_predictions,
            minimum_score=self.slot_threshold[0],
            minimum_margin=self.slot_threshold[1],
        )
        uid = utterance_id or _stable_id("massive-utterance", text)
        evidence: dict[str, MeaningEvidence] = {}
        entities: dict[str, EntityNode] = {}
        mentions: dict[str, MeaningMention] = {}
        participants: list[RoleAssignment] = []

        accepted_intent = intent_prediction.candidate if intent_accepted else None
        predicate_id = None
        if accepted_intent is not None:
            evidence_id = _stable_id("intent-evidence", uid, accepted_intent)
            evidence[evidence_id] = MeaningEvidence(
                evidence_id=evidence_id,
                kind="validation_calibrated_intent_candidate",
                value=accepted_intent,
                source=SOURCE_INTENT,
                confidence=intent_prediction.score,
                source_ref=f"intent:{accepted_intent}",
            )
            predicate_id = _stable_id("intent-predicate", uid, accepted_intent)
            candidate = MeaningCandidate(
                candidate_id=_stable_id("intent-candidate", uid, accepted_intent),
                label=accepted_intent,
                kind="assistant_intent_candidate",
                source=SOURCE_INTENT,
                confidence=intent_prediction.score,
                evidence_ids=(evidence_id,),
            )
            predicate = PredicateNode(
                predicate_id=predicate_id,
                lemma=accepted_intent,
                sense_candidates=(candidate,),
                status="unresolved",
                evidence_ids=(evidence_id,),
            )
            predicates = (predicate,)
        else:
            predicates = ()
            reason = (
                "intent_prediction_ambiguous"
                if intent_prediction.candidate is not None
                else "intent_prediction_has_no_candidate"
            )
            unresolved_id = _stable_id("unresolved-intent", uid, 0, len(text), reason)
            unresolved = UnresolvedSpan(
                unresolved_id=unresolved_id,
                surface=text,
                start=0,
                end=len(text),
                reason=reason,
                source=SOURCE_INTENT,
            )
            unresolved_spans = [unresolved]

        for slot, confidence in slots:
            entity_id = _stable_id("slot-entity", uid, slot.start, slot.end, slot.label)
            mention_id = _stable_id("slot-mention", uid, slot.start, slot.end, slot.label)
            evidence_id = _stable_id("slot-evidence", uid, slot.start, slot.end, slot.label)
            evidence[evidence_id] = MeaningEvidence(
                evidence_id=evidence_id,
                kind="validation_calibrated_slot_span",
                value=f"{slot.label}={slot.value}",
                source=SOURCE_SLOT,
                confidence=confidence,
                start=slot.start,
                end=slot.end,
                source_ref=f"slot:{slot.label}",
            )
            entities[entity_id] = EntityNode(
                entity_id=entity_id,
                label=slot.value,
                categories=(f"massive_slot:{slot.label}",),
                evidence_ids=(evidence_id,),
            )
            mentions[mention_id] = MeaningMention(
                mention_id=mention_id,
                surface=slot.value,
                start=slot.start,
                end=slot.end,
                mention_type="entity",
                entity_id=entity_id,
                grounding_status="grounded",
                evidence_ids=(evidence_id,),
            )
            participants.append(RoleAssignment(
                mention_id=mention_id,
                semantic_role=f"slot:{slot.label}",
                confidence=confidence,
                evidence_ids=(evidence_id,),
            ))

        if intent_accepted:
            unresolved_spans = []
        for start, end, reason in uncertain:
            unresolved_id = _stable_id("unresolved-slot", uid, start, end, reason)
            unresolved_spans.append(UnresolvedSpan(
                unresolved_id=unresolved_id,
                surface=text[start:end],
                start=start,
                end=end,
                reason=reason,
                source=SOURCE_SLOT,
            ))

        events = ()
        if predicate_id is not None:
            event_evidence = tuple(sorted({
                *predicates[0].evidence_ids,
                *(evidence_id for role in participants for evidence_id in role.evidence_ids),
            }))
            events = (EventFrame(
                event_id=_stable_id("instruction-event", uid, accepted_intent),
                predicate_id=predicate_id,
                participants=tuple(participants),
                tense="unspecified",
                aspect="unspecified",
                polarity="unknown",
                modality="unknown",
                claim_status="hypothesized",
                status="candidate",
                confidence=intent_prediction.score,
                evidence_ids=event_evidence,
            ),)

        return UtteranceMeaning(
            utterance_id=uid,
            text=text,
            mentions=tuple(sorted(mentions.values(), key=lambda item: (item.start, item.end))),
            entities=tuple(sorted(entities.values(), key=lambda item: item.entity_id)),
            predicates=predicates,
            events=events,
            evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
            unresolved=tuple(sorted(
                unresolved_spans, key=lambda item: (item.start, item.end, item.unresolved_id)
            )),
        )


class InstructionMeaningReasoner:
    """Explain a frame or abstain; never selects a candidate or authorizes execution."""

    def __init__(self, expected_slots_by_intent: dict[str, tuple[str, ...]]) -> None:
        self.expected_slots_by_intent = {
            str(key): tuple(sorted(set(values)))
            for key, values in expected_slots_by_intent.items()
        }

    def reason(self, meaning: UtteranceMeaning) -> InstructionReasoning:
        if not meaning.events or not meaning.predicates:
            return InstructionReasoning(
                status="abstain_no_supported_intent",
                intent=None,
                present_slots=(),
                expected_slots=(),
                missing_expected_slots=(),
                unresolved_spans=len(meaning.unresolved),
                explanation=(
                    "Abstained: no intent candidate passed the validation-calibrated "
                    "evidence and margin thresholds."
                ),
            )
        predicate = meaning.predicates[0]
        intent = predicate.lemma
        event = meaning.events[0]
        present = tuple(sorted({
            participant.semantic_role.removeprefix("slot:")
            for participant in event.participants
            if participant.semantic_role.startswith("slot:")
        }))
        expected = self.expected_slots_by_intent.get(intent, ())
        missing = tuple(sorted(set(expected) - set(present)))
        evidence_ids = {item.evidence_id for item in meaning.evidence}
        unsupported = any(
            not role.evidence_ids or not set(role.evidence_ids) <= evidence_ids
            for role in event.participants
        )
        if unsupported:
            status = "abstain_unsupported_slot_evidence"
            explanation = "Abstained: at least one slot participant lacks traceable source-span evidence."
        elif missing:
            status = "abstain_expected_slot_missing"
            explanation = (
                "Abstained: the training corpus strongly associates this intent with "
                "slot type(s) " + ", ".join(missing)
                + ", but those values were not grounded in the current utterance."
            )
        elif meaning.unresolved:
            status = "abstain_unresolved_spans"
            explanation = (
                f"Abstained: {len(meaning.unresolved)} span(s) remain unresolved; "
                "the interpretation is incomplete."
            )
        else:
            status = "candidate_meaning_complete"
            explanation = (
                f"Candidate meaning: intent '{intent}' with {len(present)} grounded "
                "slot type(s); no high-support training slot pattern is missing and "
                "all accepted slots have source-span evidence. This is not executable."
            )
        return InstructionReasoning(
            status=status,
            intent=intent,
            present_slots=present,
            expected_slots=expected,
            missing_expected_slots=missing,
            unresolved_spans=len(meaning.unresolved),
            explanation=explanation,
        )
