"""Evidence-preserving rule reasoning over WISE.UtteranceMeaning.v1.

This module derives only policy-approved consequences from explicitly supported
meaning-graph relations. It never changes the input graph and is never executable.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from .rules_engine import Fact, Rulebook, Store
from .utterance_meaning_v1 import MeaningEvidence, SemanticRelation, UtteranceMeaning

RELATION_SCHEMA = "WISE.EnglishRelationReasoning.v1"
RULEBOOK_VERSION = "WISE.EnglishSemanticsRules.v1"
TRUTH_STATUSES = frozenset({"asserted", "inferred"})

# Each entry maps a surface relation label to (rule predicate, reverse endpoints).
# WordNet-specific meronym subtypes are intentionally not guessed here: their
# direction and lexical semantics must be preserved by a dedicated importer.
_RELATION_POLICY: dict[str, tuple[str, bool]] = {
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

# These categories are inventoried, but no generic inference rule is licensed.
NON_TRANSITIVE_RELATIONS = frozenset({
    "causes", "caused_by", "associated_with", "related_to",
    "derived_from", "inflection_of", "derivation_of",
    "instrument_of", "located_in", "near", "co_occurs_with",
})


def _node_atom(node_id: str) -> str:
    digest = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:24]
    return "node_" + digest


def _label_atom(label: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_") or "unknown"
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:10]
    return f"role_{normalized[:32]}_{digest}"


def _relation_label(label: str) -> str:
    return re.sub(r"[-\s]+", "_", label.strip().casefold())


@dataclass(frozen=True)
class FactProvenance:
    source_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    claim_status: str
    confidence: float | None = None


@dataclass(frozen=True)
class RuleInput:
    facts: frozenset[Fact]
    provenance: dict[Fact, FactProvenance]
    atom_to_node_id: dict[str, str]
    candidate_claims: tuple["CandidateEvidence", ...]
    unresolved_mention_ids: tuple[str, ...]
    grammatical_roles: tuple["RoleEvidence", ...]
    semantic_roles: tuple["RoleEvidence", ...]
    evidence_by_id: dict[str, MeaningEvidence]


@dataclass(frozen=True)
class CandidateEvidence:
    kind: str
    source_id: str
    label: str
    target_id: str | None
    reason: str
    evidence_ids: tuple[str, ...] = ()
    evidence: tuple[MeaningEvidence, ...] = ()
    source_relation: SemanticRelation | None = None
    claim_status: str = "unknown"
    polarity: str = "positive"
    confidence: float | None = None
    candidate_id: str | None = None


@dataclass(frozen=True)
class RoleEvidence:
    event_id: str
    mention_id: str
    role: str
    evidence_ids: tuple[str, ...]
    evidence: tuple[MeaningEvidence, ...] = ()


@dataclass(frozen=True)
class DerivedFact:
    predicate: str
    arguments: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    proof: tuple[str, ...]
    claim_status: str = "inferred"
    evidence: tuple[MeaningEvidence, ...] = ()
    source_relations: tuple[SemanticRelation, ...] = ()
    confidence: float | None = None


@dataclass(frozen=True)
class RelationConflict:
    predicate: str
    arguments: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    evidence: tuple[MeaningEvidence, ...] = ()
    source_relations: tuple[SemanticRelation, ...] = ()


@dataclass(frozen=True)
class EvidenceAudit:
    input_evidence_count: int
    referenced_evidence_count: int
    truth_bearing_fact_count: int
    truth_bearing_evidence_ids: tuple[str, ...]
    derived_fact_count: int
    derived_evidence_ids: tuple[str, ...]
    derived_facts_without_evidence_count: int
    candidate_claim_count: int
    candidate_evidence_ids: tuple[str, ...]
    orphan_evidence_ids: tuple[str, ...]
    orphan_evidence_kinds: tuple[tuple[str, int], ...]
    evidence_kind_counts: tuple[tuple[str, int], ...]
    evidence_source_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class UtteranceReasoningResult:
    schema: str
    utterance_id: str
    rulebook_version: str
    rulebook_fingerprint: str
    derived_facts: tuple[DerivedFact, ...]
    candidate_claims: tuple[CandidateEvidence, ...]
    unresolved_mention_ids: tuple[str, ...]
    grammatical_roles: tuple[RoleEvidence, ...]
    semantic_roles: tuple[RoleEvidence, ...]
    conflicts: tuple[RelationConflict, ...]
    input_fact_count: int
    total_fact_count: int
    evidence: tuple[MeaningEvidence, ...]
    evidence_audit: EvidenceAudit

    @property
    def executable(self) -> bool:
        return False

    @property
    def derived_relations(self) -> tuple[DerivedFact, ...]:
        return tuple(
            item for item in self.derived_facts
            if item.predicate in {
                "subclass_of", "is_a", "instance_of", "part_of", "has_part",
                "corefers_with", "synonym", "antonym", "before", "after",
                "entails", "participant_in",
            }
        )


def meaning_to_rule_facts(meaning: UtteranceMeaning) -> RuleInput:
    """Project evidence-backed claims into the bounded logical fact store.

    Candidate evidence is carried through verbatim. Grammatical structure may
    be reasoned about as syntax, but semantic roles require an explicitly
    asserted/inferred selected event and evidence for both event and role.
    """
    if not isinstance(meaning, UtteranceMeaning):
        raise TypeError("meaning must be a validated UtteranceMeaning")

    evidence_by_id = {item.evidence_id: item for item in meaning.evidence}
    node_ids = (
        {item.entity_id for item in meaning.entities}
        | {item.mention_id for item in meaning.mentions}
        | {item.predicate_id for item in meaning.predicates}
        | {item.event_id for item in meaning.events}
    )
    atoms = {node_id: _node_atom(node_id) for node_id in sorted(node_ids)}
    atom_to_node_id = {atom: node_id for node_id, atom in atoms.items()}
    facts: set[Fact] = set()
    provenance: dict[Fact, FactProvenance] = {}
    candidates: list[CandidateEvidence] = []
    unresolved_ids: list[str] = []
    grammatical_roles: list[RoleEvidence] = []
    semantic_roles: list[RoleEvidence] = []

    def evidence_records(refs: tuple[str, ...]) -> tuple[MeaningEvidence, ...]:
        missing = set(refs) - set(evidence_by_id)
        if missing:
            raise ValueError(f"validated meaning graph has missing evidence: {sorted(missing)}")
        return tuple(evidence_by_id[key] for key in sorted(set(refs)))

    def add_candidate(
        kind: str,
        source_id: str,
        label: str,
        target_id: str | None,
        reason: str,
        evidence_ids: tuple[str, ...] = (),
        *,
        source_relation: SemanticRelation | None = None,
        claim_status: str = "unknown",
        polarity: str = "positive",
        confidence: float | None = None,
        candidate_id: str | None = None,
    ) -> None:
        candidates.append(CandidateEvidence(
            kind=kind,
            source_id=source_id,
            label=label,
            target_id=target_id,
            reason=reason,
            evidence_ids=tuple(sorted(set(evidence_ids))),
            evidence=evidence_records(evidence_ids),
            source_relation=source_relation,
            claim_status=claim_status,
            polarity=polarity,
            confidence=confidence,
            candidate_id=candidate_id,
        ))

    def add(
        fact: Fact,
        source_id: str,
        evidence_ids: tuple[str, ...],
        claim_status: str,
        confidence: float | None = None,
    ) -> None:
        if not evidence_ids:
            raise ValueError(
                f"truth-bearing fact {fact!r} cannot be added without source evidence"
            )
        evidence_records(evidence_ids)  # validates every reference at the trust boundary
        facts.add(fact)
        prior = provenance.get(fact)
        if prior is None:
            provenance[fact] = FactProvenance(
                (source_id,), tuple(sorted(set(evidence_ids))), claim_status, confidence
            )
        else:
            statuses = {prior.claim_status, claim_status}
            status = next(iter(statuses)) if len(statuses) == 1 else "mixed"
            confidences = [v for v in (prior.confidence, confidence) if v is not None]
            provenance[fact] = FactProvenance(
                tuple(sorted(set(prior.source_ids) | {source_id})),
                tuple(sorted(set(prior.evidence_ids) | set(evidence_ids))),
                status,
                min(confidences) if confidences else None,
            )

    for relation in meaning.relations:
        raw_label = _relation_label(relation.label)
        policy = _RELATION_POLICY.get(raw_label)
        reason = ""
        if relation.claim_status not in TRUTH_STATUSES:
            reason = "claim_not_asserted_or_inferred"
        elif relation.polarity == "unknown":
            reason = "unknown_polarity"
        elif not relation.evidence_ids:
            reason = "missing_source_evidence"
        elif policy is None:
            reason = (
                "non_transitive_relation" if raw_label in NON_TRANSITIVE_RELATIONS
                else "no_validated_inference_policy"
            )
        if reason:
            add_candidate(
                "semantic_relation", relation.relation_id, relation.label,
                relation.target_id, reason, relation.evidence_ids,
                source_relation=relation, claim_status=relation.claim_status,
                polarity=relation.polarity, confidence=relation.confidence,
            )
            continue

        predicate, reverse = policy
        source_id, target_id = (
            (relation.target_id, relation.source_id)
            if reverse else (relation.source_id, relation.target_id)
        )
        sign = "-" if relation.polarity == "negative" else ""
        fact = (sign + predicate, atoms[source_id], atoms[target_id])
        add(
            fact, relation.relation_id, relation.evidence_ids,
            relation.claim_status, relation.confidence,
        )

    for mention in meaning.mentions:
        if mention.grounding_status in {"unresolved", "ambiguous"}:
            unresolved_ids.append(mention.mention_id)
            add_candidate(
                "mention_grounding", mention.mention_id, mention.surface,
                mention.entity_id, "mention_not_grounded", mention.evidence_ids,
            )
        for candidate in mention.candidates:
            add_candidate(
                "mention_candidate", mention.mention_id, candidate.label,
                candidate.candidate_id, "candidate_not_selected",
                candidate.evidence_ids or mention.evidence_ids,
                confidence=candidate.confidence,
                candidate_id=candidate.candidate_id,
            )

    for predicate in meaning.predicates:
        if predicate.status != "resolved":
            add_candidate(
                "predicate_sense", predicate.predicate_id, predicate.lemma,
                None, "predicate_sense_not_resolved", predicate.evidence_ids,
            )
        for candidate in predicate.sense_candidates:
            add_candidate(
                "predicate_sense_candidate", predicate.predicate_id,
                candidate.label, candidate.candidate_id, "candidate_not_selected",
                candidate.evidence_ids or predicate.evidence_ids,
                confidence=candidate.confidence,
                candidate_id=candidate.candidate_id,
            )

    for event in meaning.events:
        for participant in event.participants:
            combined_evidence_ids = tuple(sorted(
                set(event.evidence_ids) | set(participant.evidence_ids)
            ))
            participant_evidence = participant.evidence_ids
            if participant.grammatical_role:
                if not participant_evidence:
                    add_candidate(
                        "grammatical_role", event.event_id,
                        participant.grammatical_role, participant.mention_id,
                        "missing_source_evidence", combined_evidence_ids,
                    )
                else:
                    role = RoleEvidence(
                        event.event_id, participant.mention_id,
                        participant.grammatical_role, combined_evidence_ids,
                        evidence_records(combined_evidence_ids),
                    )
                    grammatical_roles.append(role)
                    role_atom = _label_atom(participant.grammatical_role)
                    atom_to_node_id[role_atom] = participant.grammatical_role
                    add(
                        ("grammatical_role", atoms[event.event_id],
                         atoms[participant.mention_id], role_atom),
                        event.event_id, combined_evidence_ids, "observed_syntax",
                        participant.confidence,
                    )

            if participant.semantic_role not in {"", "unresolved", "unknown"}:
                role_reason = ""
                if event.claim_status not in TRUTH_STATUSES:
                    role_reason = "event_claim_not_asserted_or_inferred"
                elif event.status != "selected":
                    role_reason = "event_frame_not_selected"
                elif not event.evidence_ids:
                    role_reason = "missing_event_evidence"
                elif not participant_evidence:
                    role_reason = "missing_role_evidence"

                if role_reason:
                    add_candidate(
                        "semantic_role", event.event_id,
                        participant.semantic_role, participant.mention_id,
                        role_reason, combined_evidence_ids,
                        claim_status=event.claim_status,
                        confidence=participant.confidence,
                    )
                else:
                    role = RoleEvidence(
                        event.event_id, participant.mention_id,
                        participant.semantic_role, combined_evidence_ids,
                        evidence_records(combined_evidence_ids),
                    )
                    semantic_roles.append(role)
                    role_atom = _label_atom(participant.semantic_role)
                    atom_to_node_id[role_atom] = participant.semantic_role
                    add(
                        ("semantic_role", atoms[event.event_id],
                         atoms[participant.mention_id], role_atom),
                        event.event_id, combined_evidence_ids, event.claim_status,
                        participant.confidence,
                    )

    for link in meaning.discourse_links:
        add_candidate(
            "discourse_link", link.link_id, link.relation,
            link.target_mention_id, "discourse_link_not_adjudicated",
            link.evidence_ids,
        )
    for operator in meaning.scope_operators:
        add_candidate(
            "scope_operator", operator.operator_id,
            f"{operator.kind}:{operator.value}", operator.target_id,
            "scope_is_preserved_but_not_generic_rule_inferred",
            operator.evidence_ids,
        )
    for span in meaning.unresolved:
        add_candidate(
            "unresolved_span", span.unresolved_id, span.surface,
            None, span.reason,
        )

    return RuleInput(
        facts=frozenset(facts),
        provenance=provenance,
        atom_to_node_id=atom_to_node_id,
        candidate_claims=tuple(candidates),
        unresolved_mention_ids=tuple(sorted(set(unresolved_ids))),
        grammatical_roles=tuple(sorted(
            grammatical_roles,
            key=lambda item: (item.event_id, item.mention_id, item.role),
        )),
        semantic_roles=tuple(sorted(
            semantic_roles,
            key=lambda item: (item.event_id, item.mention_id, item.role),
        )),
        evidence_by_id=evidence_by_id,
    )


class UtteranceRuleReasoner:
    """Derive reviewable consequences from a meaning graph; never execute."""

    def __init__(self, max_facts: int = 20_000) -> None:
        self.rulebook = Rulebook.load("english_semantics", max_facts=max_facts)
        rule_state = (
            tuple(self.rulebook.rules),
            tuple(self.rulebook.actions),
            tuple(sorted(self.rulebook.facts)),
            tuple(sorted(self.rulebook.closed)),
        )
        self.rulebook_fingerprint = hashlib.sha256(
            repr((RULEBOOK_VERSION, rule_state)).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _trace(
        fact: Fact, store: Store, provenance: dict[Fact, FactProvenance],
        active: set[Fact] | None = None,
    ) -> tuple[set[str], set[str], list[str]]:
        active = set() if active is None else active
        if fact in active:
            return set(), set(), []
        active.add(fact)
        source_ids: set[str] = set()
        evidence_ids: set[str] = set()
        proof_lines: list[str] = []
        direct = provenance.get(fact)
        if direct is not None:
            source_ids.update(direct.source_ids)
            evidence_ids.update(direct.evidence_ids)
        proof = store.proofs.get(fact)
        if proof is not None:
            proof_lines.append(str(proof[0]))
            for support in proof[1]:
                if isinstance(support, tuple) and support and support[0] == "not":
                    proof_lines.append("not " + str(support[1]) + " (NAF support)")
                    continue
                proof_lines.append(
                    f"{support[0]}({', '.join(str(value) for value in support[1:])}) [premise]"
                )
                src, ev, lines = UtteranceRuleReasoner._trace(
                    support, store, provenance, active
                )
                source_ids.update(src)
                evidence_ids.update(ev)
                proof_lines.extend(lines)
        active.remove(fact)
        return source_ids, evidence_ids, proof_lines

    def reason(self, meaning: UtteranceMeaning) -> UtteranceReasoningResult:
        projected = meaning_to_rule_facts(meaning)
        store = self.rulebook.infer(projected.facts)
        relation_by_id = {item.relation_id: item for item in meaning.relations}
        derived: list[DerivedFact] = []

        for fact, _proof in sorted(
            store.proofs.items(),
            key=lambda item: (item[0][0], tuple(str(v) for v in item[0][1:])),
        ):
            source_ids, evidence_ids, proof = self._trace(
                fact, store, projected.provenance
            )
            arguments = tuple(
                projected.atom_to_node_id.get(value, value)
                for value in fact[1:]
            )
            provenance = projected.provenance.get(fact)
            derived_evidence_ids = tuple(sorted(evidence_ids))
            derived.append(DerivedFact(
                predicate=fact[0],
                arguments=arguments,
                evidence_ids=derived_evidence_ids,
                source_ids=tuple(sorted(source_ids)),
                proof=tuple(proof),
                claim_status=(
                    provenance.claim_status if provenance is not None else "inferred"
                ),
                evidence=tuple(
                    projected.evidence_by_id[key]
                    for key in derived_evidence_ids
                    if key in projected.evidence_by_id
                ),
                source_relations=tuple(
                    relation_by_id[key]
                    for key in sorted(source_ids)
                    if key in relation_by_id
                ),
                confidence=provenance.confidence if provenance is not None else None,
            ))

        conflicts: list[RelationConflict] = []
        for fact in sorted(
            store.facts,
            key=lambda item: (item[0], tuple(str(v) for v in item[1:])),
        ):
            if fact[0].startswith("-"):
                positive = (fact[0][1:], *fact[1:])
                if positive in store.facts:
                    positive_sources, positive_evidence, _ = self._trace(
                        positive, store, projected.provenance
                    )
                    negative_sources, negative_evidence, _ = self._trace(
                        fact, store, projected.provenance
                    )
                    conflict_sources = positive_sources | negative_sources
                    conflict_evidence = positive_evidence | negative_evidence
                    conflicts.append(RelationConflict(
                        predicate=fact[0][1:],
                        arguments=tuple(
                            projected.atom_to_node_id.get(value, value)
                            for value in fact[1:]
                        ),
                        evidence_ids=tuple(sorted(conflict_evidence)),
                        source_ids=tuple(sorted(conflict_sources)),
                        evidence=tuple(
                            projected.evidence_by_id[key]
                            for key in sorted(conflict_evidence)
                            if key in projected.evidence_by_id
                        ),
                        source_relations=tuple(
                            relation_by_id[key]
                            for key in sorted(conflict_sources)
                            if key in relation_by_id
                        ),
                    ))

        # Build a complete evidence-reference audit over the original graph.
        referenced_ids: set[str] = set()
        for item in meaning.mentions:
            referenced_ids.update(item.evidence_ids)
            for candidate in item.candidates:
                referenced_ids.update(candidate.evidence_ids)
        for item in meaning.entities:
            referenced_ids.update(item.evidence_ids)
        for item in meaning.predicates:
            referenced_ids.update(item.evidence_ids)
            for candidate in item.sense_candidates:
                referenced_ids.update(candidate.evidence_ids)
        for item in meaning.events:
            referenced_ids.update(item.evidence_ids)
            for participant in item.participants:
                referenced_ids.update(participant.evidence_ids)
        for item in meaning.relations:
            referenced_ids.update(item.evidence_ids)
        for item in meaning.discourse_links:
            referenced_ids.update(item.evidence_ids)
        for item in meaning.scope_operators:
            referenced_ids.update(item.evidence_ids)
        for item in meaning.interpretation_groups:
            referenced_ids.update(item.evidence_ids)

        truth_evidence_ids = {
            evidence_id
            for fact_provenance in projected.provenance.values()
            for evidence_id in fact_provenance.evidence_ids
        }
        candidate_evidence_ids = {
            evidence_id
            for candidate in projected.candidate_claims
            for evidence_id in candidate.evidence_ids
        }
        evidence_kind_counts: dict[str, int] = {}
        evidence_source_counts: dict[str, int] = {}
        for item in meaning.evidence:
            evidence_kind_counts[item.kind] = evidence_kind_counts.get(item.kind, 0) + 1
            evidence_source_counts[item.source] = evidence_source_counts.get(item.source, 0) + 1

        derived_evidence_ids = {
            evidence_id
            for item in derived
            for evidence_id in item.evidence_ids
        }
        orphan_evidence_ids = set(projected.evidence_by_id) - referenced_ids
        orphan_kinds: dict[str, int] = {}
        for evidence_id in orphan_evidence_ids:
            kind = projected.evidence_by_id[evidence_id].kind
            orphan_kinds[kind] = orphan_kinds.get(kind, 0) + 1

        evidence_audit = EvidenceAudit(
            input_evidence_count=len(meaning.evidence),
            referenced_evidence_count=len(referenced_ids & set(projected.evidence_by_id)),
            truth_bearing_fact_count=len(projected.provenance),
            truth_bearing_evidence_ids=tuple(sorted(truth_evidence_ids)),
            derived_fact_count=len(derived),
            derived_evidence_ids=tuple(sorted(derived_evidence_ids)),
            derived_facts_without_evidence_count=sum(
                not item.evidence_ids for item in derived
            ),
            candidate_claim_count=len(projected.candidate_claims),
            candidate_evidence_ids=tuple(sorted(candidate_evidence_ids)),
            orphan_evidence_ids=tuple(sorted(orphan_evidence_ids)),
            orphan_evidence_kinds=tuple(sorted(orphan_kinds.items())),
            evidence_kind_counts=tuple(sorted(evidence_kind_counts.items())),
            evidence_source_counts=tuple(sorted(evidence_source_counts.items())),
        )

        return UtteranceReasoningResult(
            schema=RELATION_SCHEMA,
            utterance_id=meaning.utterance_id,
            rulebook_version=RULEBOOK_VERSION,
            rulebook_fingerprint=self.rulebook_fingerprint,
            derived_facts=tuple(derived),
            candidate_claims=projected.candidate_claims,
            unresolved_mention_ids=projected.unresolved_mention_ids,
            grammatical_roles=projected.grammatical_roles,
            semantic_roles=projected.semantic_roles,
            conflicts=tuple(conflicts),
            input_fact_count=len(projected.facts),
            total_fact_count=len(store.facts),
            evidence=tuple(sorted(
                meaning.evidence, key=lambda item: item.evidence_id
            )),
            evidence_audit=evidence_audit,
        )


@dataclass(frozen=True)
class WordNetRelationCandidate:
    mention_id: str
    lemma: str
    sense_id: str
    relation: str
    target_id: str
    level: str
    target_level: str | None
    source_version: str


def wordnet_relation_candidates(
    meaning: UtteranceMeaning,
    graph: Any,
    *,
    max_senses_per_lemma: int = 8,
    max_relations: int = 256,
) -> tuple[WordNetRelationCandidate, ...]:
    """Fetch bounded, candidate-only OEWN edges for lexical mentions/predicates.

    The helper deliberately does not insert these edges into asserted facts:
    sense selection and edge adoption require a separate contextual validator.
    """
    for value, label, maximum in (
        (max_senses_per_lemma, "max_senses_per_lemma", 64),
        (max_relations, "max_relations", 4096),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"{label} must be an integer from 1 to {maximum}")
    lookups: dict[str, tuple[str, str]] = {}
    for mention in meaning.mentions:
        if mention.surface.strip():
            lookups.setdefault(mention.mention_id, (mention.surface, ""))
    for predicate in meaning.predicates:
        lookups.setdefault(predicate.predicate_id, (predicate.lemma, ""))
    results: list[WordNetRelationCandidate] = []
    seen: set[tuple[str, str, str, str]] = set()
    for mention_id, (lemma, _pos) in sorted(lookups.items()):
        senses = graph.senses_for(lemma)
        for sense in senses[:max_senses_per_lemma]:
            relations = (
                *graph.relations_for_sense(sense.sense_id),
                *graph.relations_for_synset(sense.synset_id),
            )
            for edge in relations:
                key = (mention_id, sense.sense_id, edge.relation, edge.target_id)
                if key in seen:
                    continue
                seen.add(key)
                results.append(WordNetRelationCandidate(
                    mention_id=mention_id,
                    lemma=lemma,
                    sense_id=sense.sense_id,
                    relation=edge.relation,
                    target_id=edge.target_id,
                    level=edge.level,
                    target_level=getattr(edge, "target_level", None),
                    source_version=str(graph.version),
                ))
                if len(results) >= max_relations:
                    return tuple(results)
    return tuple(results)
