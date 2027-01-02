"""Bidirectional semantic feedback over WISE utterance meaning and rule reasoning.

The reasoner never mutates its input graph. It returns evidence-grounded feedback
for candidate semantic relations; an optional upstream refiner may consume that
feedback and return a new validated graph for another bounded reasoning round.
No candidate is automatically promoted to truth.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Callable

from .utterance_meaning_v1 import SemanticRelation, UtteranceMeaning
from .utterance_rulebook_v1 import (
    DerivedFact,
    UtteranceReasoningResult,
    UtteranceRuleReasoner,
)

HYBRID_REASONING_SCHEMA = "WISE.HybridReasoning.v1"
_TRUTH_STATUSES = frozenset({"asserted", "inferred"})

# Maps supported source labels to (rule predicate, reverse endpoints).
_RELATION_FACTS: dict[str, tuple[str, bool]] = {
    "subclass_of": ("subclass_of", False),
    "hypernym": ("subclass_of", False),
    "hyponym": ("subclass_of", True),
    "instance_of": ("instance_of", False),
    "instantiates": ("instance_of", False),
    "is_instance_of": ("instance_of", False),
    "part_of": ("part_of", False),
    "has_part": ("has_part", False),
    "corefers_with": ("corefers_with", False),
    "coreference": ("corefers_with", False),
    "synonym": ("synonym", False),
    "antonym": ("antonym", False),
    "before": ("before", False),
    "after": ("after", False),
    "entails": ("entails", False),
}


@dataclass(frozen=True)
class SemanticFeedback:
    """Non-authoritative signal returned to an upstream semantic analyzer."""

    candidate_id: str
    source_relation_id: str
    relation: str
    source_id: str
    target_id: str
    polarity: str
    disposition: str
    supporting_fact_ids: tuple[str, ...] = ()
    counterevidence_fact_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class HybridReasoningRound:
    round_index: int
    meaning_fingerprint: str
    reasoning: UtteranceReasoningResult
    feedback: tuple[SemanticFeedback, ...]


@dataclass(frozen=True)
class HybridReasoningResult:
    schema: str
    utterance_id: str
    initial_meaning_fingerprint: str
    final_meaning_fingerprint: str
    final_meaning: UtteranceMeaning
    rounds: tuple[HybridReasoningRound, ...]

    @property
    def executable(self) -> bool:
        return False

    @property
    def final_reasoning(self) -> UtteranceReasoningResult:
        return self.rounds[-1].reasoning

    @property
    def feedback(self) -> tuple[SemanticFeedback, ...]:
        return self.rounds[-1].feedback


FeedbackRefiner = Callable[
    [UtteranceMeaning, tuple[SemanticFeedback, ...]], UtteranceMeaning
]


def _fingerprint(meaning: UtteranceMeaning) -> str:
    payload = json.dumps(
        meaning.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fact_id(fact: DerivedFact) -> str:
    payload = json.dumps(
        {
            "predicate": fact.predicate,
            "arguments": fact.arguments,
            "evidence_ids": fact.evidence_ids,
            "source_ids": fact.source_ids,
            "proof": fact.proof,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "derived-" + hashlib.sha256(payload).hexdigest()[:24]


def _source_fact_id(relation: SemanticRelation) -> str:
    payload = json.dumps(
        {
            "relation_id": relation.relation_id,
            "label": relation.label,
            "source_id": relation.source_id,
            "target_id": relation.target_id,
            "polarity": relation.polarity,
            "evidence_ids": relation.evidence_ids,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "input-" + hashlib.sha256(payload).hexdigest()[:24]


def _normalise_label(label: str) -> str:
    return re.sub(r"[-\s]+", "_", label.strip().casefold())


def _candidate_feedback(
    meaning: UtteranceMeaning,
    reasoning: UtteranceReasoningResult,
) -> tuple[SemanticFeedback, ...]:
    """Compare candidates with independently supported input and derived facts."""
    output: list[SemanticFeedback] = []
    derived = reasoning.derived_facts
    conflicts = reasoning.conflicts
    direct_facts: list[tuple[str, tuple[str, str], SemanticRelation]] = []
    for source_relation in meaning.relations:
        if (
            source_relation.claim_status not in _TRUTH_STATUSES
            or source_relation.polarity == "unknown"
        ):
            continue
        source_policy = _RELATION_FACTS.get(_normalise_label(source_relation.label))
        if source_policy is None:
            continue
        source_predicate, source_reverse = source_policy
        source, target = (
            (source_relation.target_id, source_relation.source_id)
            if source_reverse else (source_relation.source_id, source_relation.target_id)
        )
        signed_predicate = (
            ("-" if source_relation.polarity == "negative" else "")
            + source_predicate
        )
        direct_facts.append((signed_predicate, (source, target), source_relation))

    for candidate in reasoning.candidate_claims:
        relation = candidate.source_relation
        if candidate.kind != "semantic_relation" or relation is None:
            continue

        label = _normalise_label(relation.label)
        policy = _RELATION_FACTS.get(label)
        if policy is None or relation.polarity == "unknown":
            output.append(SemanticFeedback(
                candidate_id=candidate.candidate_id or candidate.source_id,
                source_relation_id=relation.relation_id,
                relation=relation.label,
                source_id=relation.source_id,
                target_id=relation.target_id,
                polarity=relation.polarity,
                disposition="unresolved",
                evidence_ids=candidate.evidence_ids,
                reason=(
                    "no_validated_relation_policy"
                    if policy is None else "unknown_candidate_polarity"
                ),
            ))
            continue

        predicate, reverse = policy
        source_id, target_id = (
            (relation.target_id, relation.source_id)
            if reverse else (relation.source_id, relation.target_id)
        )
        expected = ("-" if relation.polarity == "negative" else "") + predicate
        opposite = ("-" if relation.polarity == "positive" else "") + predicate

        matching = [
            item for item in derived
            if item.predicate == expected
            and item.arguments == (source_id, target_id)
        ]
        opposing = [
            item for item in derived
            if item.predicate == opposite
            and item.arguments == (source_id, target_id)
        ]
        matching_direct = [
            item for signed, args, item in direct_facts
            if signed == expected and args == (source_id, target_id)
        ]
        opposing_direct = [
            item for signed, args, item in direct_facts
            if signed == opposite and args == (source_id, target_id)
        ]
        matching_conflicts = [
            item for item in conflicts
            if item.predicate == predicate
            and item.arguments == (source_id, target_id)
        ]
        direct_conflict = bool(matching_direct and opposing_direct)

        candidate_evidence = set(candidate.evidence_ids)
        independent_derived = [
            item for item in matching
            if item.evidence_ids
            and candidate_evidence.isdisjoint(item.evidence_ids)
        ]
        independent_direct = [
            item for item in matching_direct
            if item.evidence_ids
            and candidate_evidence.isdisjoint(item.evidence_ids)
        ]
        independent = bool(independent_derived or independent_direct)
        support_ids = tuple(sorted(
            {_fact_id(item) for item in independent_derived}
            | {_source_fact_id(item) for item in independent_direct}
        ))
        counter_ids = tuple(sorted(
            {_fact_id(item) for item in opposing}
            | {_source_fact_id(item) for item in opposing_direct}
        ))
        evidence_ids = set(candidate.evidence_ids)
        for item in independent_derived:
            evidence_ids.update(item.evidence_ids)
        for item in independent_direct:
            evidence_ids.update(item.evidence_ids)
        for item in opposing:
            evidence_ids.update(item.evidence_ids)
        for item in opposing_direct:
            evidence_ids.update(item.evidence_ids)
        for item in matching_conflicts:
            evidence_ids.update(item.evidence_ids)

        if matching_conflicts or direct_conflict:
            disposition = "conflicted"
            reason = "positive_and_negative_evidence_conflict"
        elif independent:
            disposition = "corroborated"
            reason = "independent_evidence_supports_candidate_relation"
        elif opposing or opposing_direct:
            disposition = "contradicted"
            reason = "independent_opposite_polarity_evidence"
        elif matching or matching_direct:
            disposition = "unresolved"
            reason = "support_not_independent_of_candidate_evidence"
        else:
            disposition = "unresolved"
            reason = "no_independent_rule_support"

        output.append(SemanticFeedback(
            candidate_id=candidate.candidate_id or candidate.source_id,
            source_relation_id=relation.relation_id,
            relation=relation.label,
            source_id=relation.source_id,
            target_id=relation.target_id,
            polarity=relation.polarity,
            disposition=disposition,
            supporting_fact_ids=support_ids,
            counterevidence_fact_ids=counter_ids,
            evidence_ids=tuple(sorted(evidence_ids)),
            reason=reason,
        ))

    return tuple(sorted(output, key=lambda item: (item.source_relation_id, item.candidate_id)))


def _truth_bearing_events(meaning: UtteranceMeaning) -> dict[str, object]:
    return {
        event.event_id: event
        for event in meaning.events
        if event.status == "selected" and event.claim_status in _TRUTH_STATUSES
    }


def _validate_refinement(
    previous: UtteranceMeaning,
    revised: UtteranceMeaning,
) -> None:
    """Prevent feedback from silently manufacturing new truth-bearing claims."""
    if not isinstance(revised, UtteranceMeaning):
        raise TypeError("feedback refiner must return a validated UtteranceMeaning")
    if revised.utterance_id != previous.utterance_id or revised.text != previous.text:
        raise ValueError("feedback refinement must preserve utterance identity and source text")

    previous_evidence = {item.evidence_id: item for item in previous.evidence}
    revised_evidence = {item.evidence_id: item for item in revised.evidence}
    for evidence_id, item in previous_evidence.items():
        if revised_evidence.get(evidence_id) != item:
            raise ValueError("feedback refinement must preserve all existing evidence unchanged")
    for item in revised.evidence:
        if item.source == "wise_hybrid_reasoner" or item.kind == "hybrid_inference":
            raise ValueError("the reasoner cannot manufacture source evidence")

    previous_relations = {item.relation_id: item for item in previous.relations}
    revised_relations = {item.relation_id: item for item in revised.relations}
    for relation_id, item in previous_relations.items():
        if item.claim_status in _TRUTH_STATUSES:
            if revised_relations.get(relation_id) != item:
                raise ValueError("feedback refinement cannot alter existing truth-bearing relations")
        elif relation_id in revised_relations and revised_relations[relation_id].claim_status in _TRUTH_STATUSES:
            raise ValueError("feedback cannot promote a candidate relation to truth")
    for relation_id, item in revised_relations.items():
        if relation_id not in previous_relations and item.claim_status in _TRUTH_STATUSES:
            raise ValueError("feedback cannot introduce a new truth-bearing relation")

    previous_events = _truth_bearing_events(previous)
    revised_events = _truth_bearing_events(revised)
    for event_id, event in previous_events.items():
        if revised_events.get(event_id) != event:
            raise ValueError("feedback refinement cannot alter accepted event frames")
    if set(revised_events) - set(previous_events):
        raise ValueError("feedback cannot create a new accepted event frame")


class HybridReasoningEngine:
    """Run bounded reasoning/refinement rounds without auto-accepting feedback."""

    def __init__(self, reasoner: UtteranceRuleReasoner | None = None) -> None:
        self.reasoner = reasoner or UtteranceRuleReasoner()

    def run(
        self,
        meaning: UtteranceMeaning,
        *,
        refiner: FeedbackRefiner | None = None,
        max_rounds: int = 1,
    ) -> HybridReasoningResult:
        if not isinstance(meaning, UtteranceMeaning):
            raise TypeError("meaning must be a validated UtteranceMeaning")
        if (
            isinstance(max_rounds, bool) or not isinstance(max_rounds, int)
            or not 1 <= max_rounds <= 8
        ):
            raise ValueError("max_rounds must be an integer from 1 to 8")

        initial_fingerprint = _fingerprint(meaning)
        current = meaning
        seen = {initial_fingerprint}
        rounds: list[HybridReasoningRound] = []

        for index in range(max_rounds):
            current_fingerprint = _fingerprint(current)
            reasoning = self.reasoner.reason(current)
            feedback = _candidate_feedback(current, reasoning)
            rounds.append(HybridReasoningRound(
                round_index=index + 1,
                meaning_fingerprint=current_fingerprint,
                reasoning=reasoning,
                feedback=feedback,
            ))

            if refiner is None or index + 1 >= max_rounds or not feedback:
                break

            revised = refiner(current, feedback)
            _validate_refinement(current, revised)
            revised_fingerprint = _fingerprint(revised)
            if revised_fingerprint in seen:
                break
            seen.add(revised_fingerprint)
            current = revised

        return HybridReasoningResult(
            schema=HYBRID_REASONING_SCHEMA,
            utterance_id=meaning.utterance_id,
            initial_meaning_fingerprint=initial_fingerprint,
            final_meaning_fingerprint=_fingerprint(current),
            final_meaning=current,
            rounds=tuple(rounds),
        )
