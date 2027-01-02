"""Syntax-grounded answer candidate generation, separate from answer assertion.

Candidates preserve grammatical evidence and source offsets. Dependency relations
are never silently converted into semantic roles. Promotion requires an independent,
human-adjudicated validation certificate with a conservative Wilson lower bound.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import sqrt
import re
from typing import Mapping


@dataclass(frozen=True)
class AnswerCandidateValidation:
    """Aggregate independent validation evidence for one candidate-generation policy."""

    split: str
    independent_of_training: bool
    human_adjudicated: bool
    validation_documents: int
    correct_documents: int
    wilson_lower_bound: float


@dataclass(frozen=True)
class SyntaxAnswerCandidate:
    candidate_id: str
    utterance_id: str
    predicate: str
    text: str
    source_span: tuple[int, int]
    grammatical_relation: str
    syntactic_score: float
    evidence_source: str
    question_focus: str
    question_compatibility: str
    predicate_question_match: bool = False
    semantic_role_hypothesis: str | None = None
    status: str = "candidate"
    validation_documents: int = 0
    validation_wilson_lower_bound: float | None = None


@dataclass(frozen=True)
class SyntaxAnswerCandidateSet:
    schema: str
    question: str
    candidates: tuple[SyntaxAnswerCandidate, ...]
    status: str
    explanation: str


class SyntaxGroundedAnswerCandidateLayerV1:
    """Generate syntactic answer candidates without asserting their meaning."""

    schema = "WISE.SyntaxGroundedAnswerCandidates.v1"

    def __init__(self, *, minimum_validation_documents: int = 20,
                 target_wilson_lower_bound: float = 0.95) -> None:
        if (isinstance(minimum_validation_documents, bool)
                or not isinstance(minimum_validation_documents, int)
                or minimum_validation_documents < 2):
            raise ValueError("minimum_validation_documents must be at least 2")
        if (isinstance(target_wilson_lower_bound, bool)
                or not isinstance(target_wilson_lower_bound, (int, float))
                or not 0.0 < target_wilson_lower_bound <= 1.0):
            raise ValueError("target_wilson_lower_bound must be in (0, 1]")
        self.minimum_validation_documents = minimum_validation_documents
        self.target_wilson_lower_bound = float(target_wilson_lower_bound)

    @staticmethod
    def _tokens(value: str) -> tuple[str, ...]:
        return tuple(re.findall(r"[a-z0-9]+", value.casefold()))

    @staticmethod
    def _stem(value: str) -> str:
        if len(value) > 5 and value.endswith("ing"):
            return value[:-3]
        if len(value) > 4 and value.endswith("ed"):
            return value[:-2]
        if len(value) > 3 and value.endswith("s") and not value.endswith("ss"):
            return value[:-1]
        return value

    @classmethod
    def _predicate_matches(cls, question: str, lemma: str) -> bool:
        q = {cls._stem(token) for token in cls._tokens(question)}
        return cls._stem(lemma.casefold()) in q

    @classmethod
    def _focus(cls, question: str) -> str:
        values = set(cls._tokens(question))
        return next((word for word in ("who", "what", "where", "when", "why", "how")
                     if word in values), "unknown")

    @staticmethod
    def _compatibility(focus: str, upos: str, relation: str) -> str:
        nominal = upos in {"NOUN", "PROPN", "PRON"}
        if focus == "who":
            return "compatible" if nominal else "uncertain"
        if focus == "what":
            return "compatible" if nominal else "uncertain"
        if focus in {"where", "when"}:
            return "compatible" if relation.split(":", 1)[0] in {"obl", "advmod"} else "uncertain"
        if focus in {"why", "how"}:
            return "uncertain"
        return "uncertain"

    @staticmethod
    def _nominal_phrase_span(tokens: tuple, anchor: int, source_text: str) -> tuple[int, int]:
        """Expand a nominal head to its adjacent, punctuation-free phrase."""
        nominal = {"NOUN", "PROPN", "PRON", "NUM"}
        left_modifiers = nominal | {"DET", "ADJ"}
        right_modifiers = nominal | {"ADJ"}
        left = right = anchor
        while left > 0:
            previous = tokens[left - 1]
            current = tokens[left]
            if (previous.upos not in left_modifiers or previous.end > current.start
                    or source_text[previous.end:current.start].strip()):
                break
            left -= 1
        while right + 1 < len(tokens):
            current = tokens[right]
            following = tokens[right + 1]
            if (following.upos not in right_modifiers or current.end > following.start
                    or source_text[current.end:following.start].strip()):
                break
            right += 1
        return tokens[left].start, tokens[right].end

    @classmethod
    def _marked_nominal_phrase_span(
        cls, tokens: tuple, anchor: int, source_text: str, marker: str
    ) -> tuple[int, int] | None:
        """Include a preposition only when the argument arc explicitly supplies it."""
        if not isinstance(marker, str) or not marker.strip():
            return None
        phrase_start, phrase_end = cls._nominal_phrase_span(tokens, anchor, source_text)
        left_index = next(
            (index for index, token in enumerate(tokens) if token.start == phrase_start),
            None,
        )
        if left_index is None:
            return None
        expected = marker.casefold()
        for marker_index in range(left_index - 1, -1, -1):
            token = tokens[marker_index]
            if token.upos == "ADP":
                observed = {str(token.surface).casefold(), str(token.lemma).casefold()}
                if expected not in observed:
                    return None
                previous = token
                phrase_modifiers = {"DET", "ADJ", "NOUN", "PROPN", "PRON", "NUM"}
                for item in tokens[marker_index + 1:left_index + 1]:
                    if (item.upos not in phrase_modifiers
                            or previous.end > item.start
                            or source_text[previous.end:item.start].strip()):
                        return None
                    previous = item
                return token.start, phrase_end
            if token.upos not in {"DET", "ADJ"}:
                return None
        return None

    def generate(self, document: object, analyses: Mapping[str, object],
                 question: str, *, include_nominal_phrase: bool = True,
                 include_marker_phrase: bool = False) -> SyntaxAnswerCandidateSet:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if not isinstance(analyses, Mapping):
            raise TypeError("analyses must map utterance IDs to linguistic analyses")
        focus = self._focus(question)
        found: dict[str, SyntaxAnswerCandidate] = {}
        for utterance in document.utterances:
            analysis = analyses.get(utterance.utterance_id)
            if analysis is None:
                continue
            if getattr(analysis, "text", None) != utterance.text:
                raise ValueError("analysis text must exactly match its source utterance")
            tokens = tuple(analysis.tokens)
            utterance_start, utterance_end = document.source_span_for_utterance(
                utterance.utterance_id
            )
            if document.text[utterance_start:utterance_end] != utterance.text:
                raise ValueError("document utterance offsets do not match source text")
            for arc in analysis.arguments:
                if not (0 <= arc.head_index < len(tokens)
                        and 0 <= arc.child_index < len(tokens)):
                    continue
                predicate_token = tokens[arc.head_index]
                participant_token = tokens[arc.child_index]
                if predicate_token.upos != "VERB":
                    continue
                # Questions commonly paraphrase or omit passage predicates.
                # Predicate matching is retained as metadata, not a generation gate.
                predicate_match = self._predicate_matches(question, predicate_token.lemma)
                spans = {(participant_token.start, participant_token.end)}
                relation = str(arc.relation)
                if participant_token.upos in {"NOUN", "PROPN", "PRON", "NUM"}:
                    nominal_span = self._nominal_phrase_span(
                        tokens, arc.child_index, utterance.text
                    )
                    if include_nominal_phrase:
                        spans.add(nominal_span)
                    marker = getattr(arc, "marker", None)
                    if (include_nominal_phrase and include_marker_phrase
                            and relation.split(":", 1)[0] == "obl" and marker):
                        marked_span = self._marked_nominal_phrase_span(
                            tokens, arc.child_index, utterance.text, marker
                        )
                        if marked_span is not None:
                            spans.add(marked_span)
                for start, end in sorted(spans):
                    if not (0 <= start < end <= len(utterance.text)):
                        continue
                    if utterance.text[start:end] != utterance.text[start:end].strip():
                        continue
                    global_span = (utterance_start + start, utterance_start + end)
                    surface = document.text[slice(*global_span)]
                    if not surface:
                        continue
                    source = str(getattr(arc, "source", "linguistic_transfer"))
                    score = getattr(arc, "confidence", 0.0)
                    if (isinstance(score, bool) or not isinstance(score, (int, float))
                            or not 0.0 <= float(score) <= 1.0):
                        score = 0.0
                    identity = "\x1f".join((
                        utterance.utterance_id, predicate_token.lemma, str(global_span),
                        relation, surface,
                    ))
                    candidate_id = "syntax-answer-" + sha256(identity.encode()).hexdigest()[:20]
                    candidate = SyntaxAnswerCandidate(
                        candidate_id=candidate_id,
                        utterance_id=utterance.utterance_id,
                        predicate=predicate_token.lemma,
                        text=surface,
                        source_span=global_span,
                        grammatical_relation=relation,
                        syntactic_score=float(score),
                        evidence_source=source,
                        question_focus=focus,
                        question_compatibility=self._compatibility(
                            focus, participant_token.upos, relation
                        ),
                        predicate_question_match=predicate_match,
                        semantic_role_hypothesis=None,
                    )
                    found[candidate_id] = candidate
        candidates = tuple(sorted(
            found.values(),
            key=lambda item: (-item.syntactic_score, item.source_span, item.candidate_id),
        ))
        return SyntaxAnswerCandidateSet(
            schema=self.schema,
            question=question.strip(),
            candidates=candidates,
            status="candidates_found" if candidates else "no_syntactic_candidates",
            explanation=(
                "Candidates are source-grounded grammatical hypotheses, not asserted answers. "
                "All alternatives are retained; semantic roles remain unset."
            ),
        )

    @staticmethod
    def wilson_lower_bound(correct: int, total: int, *, z: float = 1.96) -> float:
        if (isinstance(correct, bool) or isinstance(total, bool)
                or not isinstance(correct, int) or not isinstance(total, int)
                or total <= 0 or not 0 <= correct <= total):
            raise ValueError("correct and total must be valid integer counts")
        p = correct / total
        z2 = z * z
        denominator = 1.0 + z2 / total
        centre = p + z2 / (2.0 * total)
        margin = z * sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
        return max(0.0, (centre - margin) / denominator)

    def promote(self, candidate: SyntaxAnswerCandidate,
                validation: AnswerCandidateValidation) -> SyntaxAnswerCandidate:
        """Promote only with independent human adjudication and sufficient evidence."""
        if not isinstance(candidate, SyntaxAnswerCandidate):
            raise TypeError("candidate must be a SyntaxAnswerCandidate")
        if not isinstance(validation, AnswerCandidateValidation):
            raise TypeError("validation must be an AnswerCandidateValidation")
        if validation.split != "validation":
            raise ValueError("promotion requires a reserved validation split")
        if not validation.independent_of_training or not validation.human_adjudicated:
            raise ValueError("promotion requires independent human-adjudicated evidence")
        if (isinstance(validation.validation_documents, bool)
                or not isinstance(validation.validation_documents, int)
                or validation.validation_documents < self.minimum_validation_documents):
            raise ValueError("insufficient independent validation documents")
        lower = self.wilson_lower_bound(
            validation.correct_documents, validation.validation_documents
        )
        if abs(lower - validation.wilson_lower_bound) > 1e-6:
            raise ValueError("validation certificate Wilson bound does not verify")
        if lower < self.target_wilson_lower_bound:
            raise ValueError("independent validation does not meet the promotion threshold")
        return replace(
            candidate, status="validated_supported",
            validation_documents=validation.validation_documents,
            validation_wilson_lower_bound=lower,
        )
