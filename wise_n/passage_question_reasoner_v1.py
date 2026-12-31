"""Evidence-grounded question answering over WISE passage meaning graphs.

This component answers only questions whose answer can be read from a uniquely
selected, evidence-backed event/role in the supplied document. It deliberately
abstains on unsupported inference, unresolved pronouns, cross-sentence links,
and ambiguous event readings.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from .document_meaning_v1 import DocumentMeaning
from .utterance_meaning_v1 import MeaningMention, UtteranceMeaning


@dataclass(frozen=True)
class PassageAnswer:
    schema: str
    status: str
    question: str
    answer: str | None
    explanation: str
    evidence_ids: tuple[str, ...] = ()
    source_utterance_id: str | None = None
    source_span: tuple[int, int] | None = None
    source_quote: str | None = None
    candidate_answers: tuple[str, ...] = ()

    @property
    def supported(self) -> bool:
        return self.status == "answered"

    @property
    def executable(self) -> bool:
        return False


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.casefold()))


def _stem(value: str) -> str:
    # Conservative inflection normalization only; not a general lemmatizer.
    if len(value) > 5 and value.endswith("ing"):
        return value[:-3]
    if len(value) > 4 and value.endswith("ed"):
        return value[:-2]
    if len(value) > 3 and value.endswith("s") and not value.endswith("ss"):
        return value[:-1]
    return value


def _predicate_matches(question: str, lemma: str) -> bool:
    q = {_stem(token) for token in _tokens(question)}
    return _stem(lemma.casefold()) in q


class PassageQuestionReasonerV1:
    """Conservative single-event question answering over a DocumentMeaning."""

    schema = "WISE.PassageAnswer.v1"

    def answer(self, document: DocumentMeaning, question: str) -> PassageAnswer:
        if not isinstance(document, DocumentMeaning):
            raise TypeError("document must be a DocumentMeaning")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        q = question.strip()
        q_tokens = set(_tokens(q))
        focus = next((word for word in ("who", "what", "where", "when", "why", "how")
                      if word in q_tokens), None)
        if focus is None:
            return self._abstain(q, "unsupported_question_form",
                                 "The question type is not recognized.")
        if focus in {"why", "how"}:
            return self._abstain(q, "unsupported_inference",
                                 "This question requires causal or manner inference not yet validated.")
        if focus == "when":
            target_roles = {"time", "temporal", "date", "duration"}
        elif focus == "where":
            target_roles = {"location", "place", "destination", "source_location"}
        elif focus == "who":
            target_roles = {"agent", "patient", "recipient", "experiencer",
                            "beneficiary", "person", "speaker", "addressee"}
        else:
            target_roles = {"theme", "patient", "object", "content", "result"}

        matches = []
        unresolved_pronouns = {"he", "she", "they", "it", "him", "her", "them",
                               "his", "their", "its", "this", "that"}
        if q_tokens & unresolved_pronouns:
            # Even if a candidate antecedent exists, document links remain candidates.
            return self._abstain(q, "unresolved_reference",
                                 "The question contains a reference that requires cross-sentence resolution; candidate links are not treated as facts.")

        for utterance in document.utterances:
            predicates = {p.predicate_id: p for p in utterance.predicates}
            mentions = {m.mention_id: m for m in utterance.mentions}
            evidence_ids = {e.evidence_id for e in utterance.evidence}
            for event in utterance.events:
                predicate = predicates.get(event.predicate_id)
                if predicate is None or not _predicate_matches(q, predicate.lemma):
                    continue
                if event.status != "selected" or predicate.status != "resolved":
                    continue
                if event.claim_status != "asserted":
                    continue
                group = next((g for g in utterance.interpretation_groups
                              if event.event_id in g.event_ids), None)
                if group is not None and group.status != "selected":
                    continue

                mentioned_in_question = []
                for role in event.participants:
                    mention = mentions.get(role.mention_id)
                    if mention is None:
                        continue
                    surface_tokens = set(_tokens(mention.surface))
                    if surface_tokens and surface_tokens <= q_tokens:
                        mentioned_in_question.append(mention.mention_id)

                candidates = []
                event_target_roles = set(target_roles)
                if focus == "who":
                    predicate_tokens = _tokens(predicate.lemma)
                    question_tokens = _tokens(q)
                    predicate_positions = [
                        index for index, token in enumerate(question_tokens)
                        if _stem(token) in {_stem(value) for value in predicate_tokens}
                    ]
                    who_position = question_tokens.index("who")
                    predicate_position = min(predicate_positions) if predicate_positions else len(question_tokens)
                    has_auxiliary_did = "did" in question_tokens[:predicate_position]
                    if not mentioned_in_question and who_position < predicate_position and not has_auxiliary_did:
                        event_target_roles = {"agent", "experiencer", "speaker"}
                    elif mentioned_in_question:
                        event_target_roles = {
                            role.semantic_role.casefold() for role in event.participants
                            if role.mention_id not in mentioned_in_question
                        }
                for role in event.participants:
                    if role.semantic_role.casefold() not in event_target_roles:
                        continue
                    if role.mention_id in mentioned_in_question:
                        continue
                    mention = mentions.get(role.mention_id)
                    if mention is None:
                        continue
                    if mention.start < 0 or mention.end > len(utterance.text):
                        continue
                    if utterance.text[mention.start:mention.end] != mention.surface:
                        continue
                    ids = set(role.evidence_ids) | set(mention.evidence_ids) | set(event.evidence_ids) | set(predicate.evidence_ids)
                    if not ids or not ids <= evidence_ids:
                        continue
                    candidates.append((mention, tuple(sorted(ids)), event.event_id))
                for mention, ids, event_id in candidates:
                    matches.append((utterance, mention, ids, event_id))

        unique = {(item[0].utterance_id, item[1].start, item[1].end, item[1].surface): item
                  for item in matches}
        values = list(unique.values())
        if len(values) > 1:
            return PassageAnswer(
                schema=self.schema, status="ambiguous", question=q, answer=None,
                explanation="More than one evidence-backed answer fits; WISE preserves the candidates instead of guessing.",
                candidate_answers=tuple(sorted({item[1].surface for item in values})),
            )
        if not values:
            return self._abstain(q, "insufficient_passage_evidence",
                                 "No unique answer is licensed by a selected event, a supported semantic role and traceable source evidence.")
        utterance, mention, ids, _ = values[0]
        # Document offsets are deterministic because utterances are joined by one newline.
        offset = 0
        for item in document.utterances:
            if item.utterance_id == utterance.utterance_id:
                break
            offset += len(item.text) + 1
        start, end = offset + mention.start, offset + mention.end
        return PassageAnswer(
            schema=self.schema, status="answered", question=q,
            answer=mention.surface,
            explanation="Answer copied from a source span attached to a selected, asserted event with a resolved semantic role.",
            evidence_ids=ids, source_utterance_id=utterance.utterance_id,
            source_span=(start, end),
            source_quote=document.text[start:end],
        )

    def _abstain(self, question: str, status: str, explanation: str) -> PassageAnswer:
        return PassageAnswer(
            schema=self.schema, status=status, question=question, answer=None,
            explanation=explanation,
        )
