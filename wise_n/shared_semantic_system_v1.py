"""Shared evidence-first semantic orchestration for WISE.

This is the common entry point for raw English utterances and short documents.
It composes existing linguistic transfer, lexical candidates, predicate-role
hypotheses, meaning graphs, document discourse candidates, and MRS/DRS views.
It never converts a candidate interpretation into an executable action.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .document_meaning_v1 import DocumentMeaning, compose_document
from .english_meaning_graph_v2 import (
    PredicateRoleFrameLearner,
    build_utterance_meaning_v2,
)
from .mrs_drs_v1 import DRSRepresentation, MRSRepresentation, build_mrs
from .utterance_meaning_v1 import UtteranceMeaning


@dataclass(frozen=True)
class SemanticFinding:
    """One auditable event-level result, with no unsupported factual upgrade."""

    event_id: str
    predicate: str
    status: str
    explanation: str
    evidence_ids: tuple[str, ...]
    unresolved_participants: tuple[str, ...] = ()


@dataclass(frozen=True)
class SemanticAssessment:
    """A conservative reasoning report over a validated meaning graph."""

    schema: str
    utterance_id: str
    status: str
    explanation: str
    findings: tuple[SemanticFinding, ...]
    alternative_readings: tuple[tuple[str, ...], ...]
    unresolved_spans: tuple[str, ...]
    evidence_count: int

    @property
    def accepted_event_count(self) -> int:
        return sum(item.status == "evidence_supported" for item in self.findings)

    @property
    def executable(self) -> bool:
        return False


@dataclass(frozen=True)
class SharedSemanticResult:
    """The shared graph, projections, and evidence-audited reasoning result."""

    meaning: UtteranceMeaning
    assessment: SemanticAssessment
    mrs: MRSRepresentation

    @property
    def executable(self) -> bool:
        return False


@dataclass(frozen=True)
class SharedDocumentResult:
    document: DocumentMeaning
    assessments: tuple[SemanticAssessment, ...]
    drs: DRSRepresentation

    @property
    def executable(self) -> bool:
        return False


class SharedSemanticSystemV1:
    """Unify WISE's raw-text interpretation routes behind one semantic graph.

    The caller supplies a fitted EnglishLinguisticTransfer model. This keeps
    training provenance explicit and prevents inference from silently fitting
    on the input being interpreted.
    """

    schema = "WISE.SharedSemanticSystem.v1"

    def __init__(
        self,
        analyzer: object,
        *,
        role_frames: PredicateRoleFrameLearner | None = None,
        sense_disambiguator: object | None = None,
        sense_model_parameters: dict | None = None,
        minimum_argument_confidence: float = 0.38,
        max_senses_per_token: int = 8,
    ) -> None:
        if not callable(getattr(analyzer, "analyze", None)):
            raise TypeError("analyzer must expose analyze(text)")
        if not 0.0 <= minimum_argument_confidence <= 1.0:
            raise ValueError("minimum_argument_confidence must be between zero and one")
        if isinstance(max_senses_per_token, bool) or not isinstance(max_senses_per_token, int) or not 1 <= max_senses_per_token <= 32:
            raise ValueError("max_senses_per_token must be between 1 and 32")
        self.analyzer = analyzer
        self.role_frames = role_frames
        self.sense_disambiguator = sense_disambiguator
        if sense_model_parameters is not None and not isinstance(sense_model_parameters, dict):
            raise TypeError("sense_model_parameters must be a mapping")
        self.sense_model_parameters = dict(sense_model_parameters or {})
        self.minimum_argument_confidence = minimum_argument_confidence
        self.max_senses_per_token = max_senses_per_token

    def interpret_utterance(
        self, text: str, *, utterance_id: str | None = None
    ) -> SharedSemanticResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("utterance text must be a non-empty string")
        meaning = build_utterance_meaning_v2(
            text,
            self.analyzer,
            role_frames=self.role_frames,
            minimum_argument_confidence=self.minimum_argument_confidence,
            max_senses_per_token=self.max_senses_per_token,
            utterance_id=utterance_id,
            sense_disambiguator=self.sense_disambiguator,
            sense_model_parameters=self.sense_model_parameters,
        )
        assessment = self.reason(meaning)
        return SharedSemanticResult(
            meaning=meaning,
            assessment=assessment,
            mrs=build_mrs(meaning),
        )

    def interpret_document(
        self,
        utterances: Sequence[str],
        *,
        document_id: str = "document",
        paragraph_breaks: Sequence[int] = (),
        candidate_budget: int = 7,
        source_text: str | None = None,
        utterance_spans: Sequence[tuple[int, int]] | None = None,
    ) -> SharedDocumentResult:
        """Interpret caller-delimited utterances, then compose discourse.

        Sentence/utterance segmentation is deliberately explicit at this API
        boundary. The system will not silently split quoted text or abbreviations
        using a fragile punctuation heuristic.
        """
        items = tuple(utterances)
        if not items or any(not isinstance(item, str) or not item.strip() for item in items):
            raise ValueError("documents require a non-empty sequence of non-empty utterances")
        results = tuple(
            self.interpret_utterance(item, utterance_id=f"{document_id}:u{index}")
            for index, item in enumerate(items)
        )
        document = compose_document(
            tuple(item.meaning for item in results),
            document_id=document_id,
            paragraph_breaks=paragraph_breaks,
            candidate_budget=candidate_budget,
            source_text=source_text,
            utterance_spans=utterance_spans,
        )
        return SharedDocumentResult(
            document=document,
            assessments=tuple(item.assessment for item in results),
            drs=document.to_drs(),
        )

    @staticmethod
    def reason(meaning: UtteranceMeaning) -> SemanticAssessment:
        """Audit whether event readings are supported; never invent missing roles.

        Evidence-linked lexical predicates and dependency attachments are not
        treated as proof of semantic roles. A reading is evidence-supported
        only when it is explicitly selected and every participant role is
        resolved with traceable evidence.
        """
        if not isinstance(meaning, UtteranceMeaning):
            raise TypeError("meaning must be a validated UtteranceMeaning")
        predicates = {item.predicate_id: item for item in meaning.predicates}
        mentions = {item.mention_id: item for item in meaning.mentions}
        evidence_ids = {item.evidence_id for item in meaning.evidence}
        groups_by_event = {
            event_id: group
            for group in meaning.interpretation_groups
            for event_id in group.event_ids
        }
        findings = []
        for event in meaning.events:
            predicate = predicates[event.predicate_id]
            group = groups_by_event.get(event.event_id)
            unresolved = tuple(sorted(
                mentions[role.mention_id].surface
                for role in event.participants
                if role.semantic_role in {"unresolved", "unknown", ""}
                or not role.evidence_ids
                or not set(role.evidence_ids) <= evidence_ids
            ))
            ids = tuple(sorted(set(event.evidence_ids + predicate.evidence_ids + tuple(
                evidence_id
                for role in event.participants
                for evidence_id in role.evidence_ids
            ))))
            if group is not None and group.status != "selected":
                status = "ambiguous_reading"
                explanation = "Competing event readings are preserved; no reading is selected."
            elif event.status != "selected" or predicate.status != "resolved":
                status = "candidate_only"
                explanation = "The predicate or event remains a candidate, not an established interpretation."
            elif unresolved:
                status = "insufficient_role_evidence"
                explanation = "One or more participant roles are unresolved or lack traceable evidence."
            elif event.claim_status != "asserted":
                status = "non_asserted_claim"
                explanation = "The event is not represented as an asserted claim."
            elif not ids or not set(ids) <= evidence_ids:
                status = "insufficient_evidence"
                explanation = "The event does not have a complete evidence chain."
            else:
                status = "evidence_supported"
                explanation = "The selected event and all participant roles have traceable evidence."
            findings.append(SemanticFinding(
                event_id=event.event_id,
                predicate=predicate.lemma,
                status=status,
                explanation=explanation,
                evidence_ids=ids,
                unresolved_participants=unresolved,
            ))

        alternatives = tuple(
            tuple(group.event_ids)
            for group in meaning.interpretation_groups
            if group.status in {"ambiguous", "unresolved"}
        )
        unresolved_spans = tuple(
            item.surface for item in meaning.unresolved
        )
        if alternatives:
            status = "ambiguous"
            explanation = "Multiple readings remain possible; WISE has preserved them without choosing."
        elif unresolved_spans or any(
            item.status not in {"evidence_supported"} for item in findings
        ):
            status = "insufficient_evidence"
            explanation = "The current evidence does not justify a complete interpretation; unresolved material is reported."
        elif findings:
            status = "evidence_supported"
            explanation = "All represented event readings passed the evidence and role checks."
        else:
            status = "no_event_candidate"
            explanation = "No event candidate was established; WISE does not infer one from surface words alone."
        return SemanticAssessment(
            schema="WISE.SemanticAssessment.v1",
            utterance_id=meaning.utterance_id,
            status=status,
            explanation=explanation,
            findings=tuple(findings),
            alternative_readings=alternatives,
            unresolved_spans=unresolved_spans,
            evidence_count=len(meaning.evidence),
        )
