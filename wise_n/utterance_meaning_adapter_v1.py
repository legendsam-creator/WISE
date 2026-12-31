"""Conservative syntax-to-meaning adapter for WISE utterance meaning v1.

Consumes v1.8 prepared sentences and optional LSE cases. Dependency labels
remain grammatical roles; they are not silently promoted to semantic roles.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Iterable, Sequence

from .utterance_meaning_v1 import (
    EntityNode,
    EventFrame,
    InterpretationGroup,
    MeaningEvidence,
    MeaningMention,
    PredicateNode,
    RoleAssignment,
    SemanticRelation,
    UtteranceMeaning,
)

DEFAULT_ARGUMENT_CONFIDENCE = 0.42


def _stable_id(kind: str, *parts: object) -> str:
    payload = json.dumps(
        [kind, *parts], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _confidence(value: object, *, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} confidence must be a finite number in [0, 1]")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} confidence must be a finite number in [0, 1]") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} confidence must be a finite number in [0, 1]")
    return result


def _matched_prepared_mention(child_index: int, prepared_mentions: Sequence[object]) -> object | None:
    """Use exact mention heads first, then bounded span overlap; never proximity."""
    exact = [
        item for item in prepared_mentions
        if item.aligned.head_index == child_index
    ]
    matches = exact or [
        item for item in prepared_mentions
        if child_index in item.aligned.token_indices
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: (len(item.aligned.token_indices), item.aligned.char_start),
    )


def _raw_predicate_id(document_id: str, sentence_id: str, head_index: int) -> str:
    # This is the stable anchor format used by LSE build_lenticular_cases.
    return f"{document_id}:{sentence_id}:predicate:{head_index}"


def adapt_prepared_sentence(
    prepared_sentence: object,
    *,
    lenticular_cases: Iterable[object] = (),
    minimum_argument_confidence: float = DEFAULT_ARGUMENT_CONFIDENCE,
) -> UtteranceMeaning:
    """Project one v1.8 PreparedSentence and optional LSE cases into meaning v1.

    The LSE input can be produced by
    wise_n.lenticular_semantic_v19.build_lenticular_cases([prepared_sentence]).
    It is duck-typed so the LSE research branch is not a runtime dependency.

    Relation labels on the source record are not read: they are annotations for
    training/evaluation, not predictions about the meaning of this sentence.
    """
    threshold = _confidence(minimum_argument_confidence, label="minimum argument")
    record = prepared_sentence.record
    analysis = prepared_sentence.analysis
    if analysis.text != record.sentence:
        raise ValueError("prepared analysis text must match the source sentence exactly")

    document_id = str(record.document_id)
    sentence_id = str(record.sentence_id)
    source_text = record.sentence
    utterance_id = _stable_id("utterance", document_id, sentence_id, source_text)
    prepared_mentions = tuple(prepared_sentence.mentions)
    tokens = {item.index: item for item in analysis.tokens}

    evidence: dict[str, MeaningEvidence] = {}
    mentions: dict[str, MeaningMention] = {}
    entities: dict[str, EntityNode] = {}
    mention_by_profile_id: dict[str, str] = {}

    def add_evidence(item: MeaningEvidence) -> str:
        existing = evidence.get(item.evidence_id)
        if existing is not None and existing != item:
            raise ValueError(f"evidence ID collision: {item.evidence_id}")
        evidence[item.evidence_id] = item
        return item.evidence_id

    # Preserve the exact source substring rather than the profile label/lemma.
    for prepared_mention in prepared_mentions:
        aligned = prepared_mention.aligned
        profile = prepared_mention.profile
        start, end = int(aligned.char_start), int(aligned.char_end)
        surface = source_text[start:end]
        if not surface:
            raise ValueError("aligned mention has an empty source span")
        if str(profile.concept_id) in mention_by_profile_id:
            raise ValueError(f"duplicate prepared concept ID: {profile.concept_id}")

        mention_id = _stable_id(
            "mention", document_id, sentence_id, profile.concept_id, start, end
        )
        span_evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-span", mention_id),
            kind="source_span",
            value=surface,
            source="wise_v18_aligned_mention",
            confidence=1.0,
            start=start,
            end=end,
            source_ref=str(profile.concept_id),
        ))

        # POS/morphology alone do not ground an entity concept.
        grounding_categories = tuple(sorted(
            value for value in profile.categories
            if value.startswith(("entity_type:", "wn_taxon:"))
        ))
        entity_id = None
        grounding_status = "unresolved"
        mention_evidence_ids = [span_evidence_id]
        if grounding_categories:
            grounding_status = "grounded"
            entity_id = _stable_id(
                "entity", document_id, sentence_id, profile.concept_id
            )
            grounding_evidence_id = add_evidence(MeaningEvidence(
                evidence_id=_stable_id("evidence-grounding", mention_id),
                kind="entity_grounding",
                value=";".join(grounding_categories),
                source="wise_v18_multisource_grounder",
                confidence=None,
                start=start,
                end=end,
                source_ref=";".join(profile.provenance) or str(profile.concept_id),
            ))
            mention_evidence_ids.append(grounding_evidence_id)
            entities[entity_id] = EntityNode(
                entity_id=entity_id,
                label=str(profile.label),
                categories=grounding_categories,
                evidence_ids=(grounding_evidence_id,),
            )

        mentions[mention_id] = MeaningMention(
            mention_id=mention_id,
            surface=surface,
            start=start,
            end=end,
            mention_type="entity",
            entity_id=entity_id,
            grounding_status=grounding_status,
            evidence_ids=tuple(mention_evidence_ids),
        )
        mention_by_profile_id[str(profile.concept_id)] = mention_id

    # Map dependency children to exact aligned mentions. When annotated spans
    # do not cover a dependency argument, keep its token as unresolved.
    head_arguments: dict[int, list[tuple[object, str, str]]] = defaultdict(list)
    seen_arguments: set[tuple[object, ...]] = set()
    for argument in sorted(
        analysis.arguments,
        key=lambda item: (
            item.head_index, item.child_index, item.relation, item.source,
            item.marker or "", float(item.confidence),
        ),
    ):
        confidence = _confidence(argument.confidence, label="dependency argument")
        if confidence < threshold:
            continue
        token = tokens.get(argument.child_index)
        if token is None:
            continue
        argument_key = (
            argument.head_index, argument.child_index, argument.relation,
            argument.source, argument.marker, confidence,
        )
        if argument_key in seen_arguments:
            continue
        seen_arguments.add(argument_key)

        aligned_match = _matched_prepared_mention(
            argument.child_index, prepared_mentions
        )
        if aligned_match is not None:
            participant_mention_id = mention_by_profile_id[
                str(aligned_match.profile.concept_id)
            ]
        else:
            start, end = int(token.start), int(token.end)
            surface = source_text[start:end]
            if not surface:
                continue
            participant_mention_id = _stable_id(
                "mention-unresolved-argument",
                document_id, sentence_id, token.index, start, end,
            )
            if participant_mention_id not in mentions:
                span_evidence_id = add_evidence(MeaningEvidence(
                    evidence_id=_stable_id(
                        "evidence-unresolved-argument", participant_mention_id
                    ),
                    kind="dependency_argument_span",
                    value=surface,
                    source="wise_v18_dependency_hypothesis",
                    confidence=confidence,
                    start=start,
                    end=end,
                    source_ref=f"{document_id}:{sentence_id}:{token.index}",
                ))
                mentions[participant_mention_id] = MeaningMention(
                    mention_id=participant_mention_id,
                    surface=surface,
                    start=start,
                    end=end,
                    mention_type="entity",
                    entity_id=None,
                    grounding_status="unresolved",
                    evidence_ids=(span_evidence_id,),
                )

        argument_evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-argument", document_id, sentence_id,
                argument.head_index, argument.child_index, argument.relation,
                argument.source, argument.marker, confidence,
            ),
            kind="grammatical_argument",
            value=";".join((
                str(argument.relation), str(argument.source),
                str(argument.marker or "no_marker"),
            )),
            source="wise_v18_dependency_hypothesis",
            confidence=confidence,
            start=int(token.start),
            end=int(token.end),
            source_ref=f"{document_id}:{sentence_id}:head:{argument.head_index}",
        ))
        head_arguments[int(argument.head_index)].append((
            argument, participant_mention_id, argument_evidence_id
        ))

    predicates: dict[str, PredicateNode] = {}
    raw_to_predicate: dict[str, str] = {}
    head_by_raw_id: dict[str, int] = {}
    base_events: dict[int, EventFrame] = {}
    semantic_relations: list[SemanticRelation] = []
    modal_lemmas = {"can", "could", "may", "might", "must", "shall", "should", "will", "would"}

    for head_index in sorted(head_arguments):
        head_token = tokens.get(head_index)
        if head_token is None:
            continue
        rows = head_arguments[head_index]
        complement = next((
            tokens[item.child_index]
            for item, _mention_id, _evidence_id in rows
            if item.relation in {"attr", "acomp"}
            and item.child_index in tokens
            and tokens[item.child_index].upos in {"NOUN", "PROPN", "ADJ"}
        ), None)
        predicate_token = (
            complement if head_token.upos == "AUX" and complement is not None
            else head_token
        )
        predicate_lemma = str(
            predicate_token.lemma or predicate_token.surface
        ).strip().casefold()
        if not predicate_lemma:
            continue

        raw_id = _raw_predicate_id(document_id, sentence_id, head_index)
        predicate_id = _stable_id(
            "predicate", document_id, sentence_id, head_index, predicate_lemma
        )
        start, end = int(predicate_token.start), int(predicate_token.end)
        surface = source_text[start:end]
        if not surface:
            continue
        predicate_mention_id = _stable_id(
            "mention-predicate", document_id, sentence_id,
            head_index, start, end, predicate_lemma,
        )
        predicate_evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-predicate", predicate_id),
            kind="predicate_anchor",
            value=predicate_lemma,
            source="wise_v18_dependency_head",
            confidence=_confidence(
                getattr(predicate_token, "lemma_confidence", 0.0),
                label="predicate lemma",
            ),
            start=start,
            end=end,
            source_ref=raw_id,
        ))
        mentions[predicate_mention_id] = MeaningMention(
            mention_id=predicate_mention_id,
            surface=surface,
            start=start,
            end=end,
            mention_type="predicate",
            grounding_status="not_required",
            evidence_ids=(predicate_evidence_id,),
        )
        predicates[predicate_id] = PredicateNode(
            predicate_id=predicate_id,
            lemma=predicate_lemma,
            mention_id=predicate_mention_id,
            status="unresolved",
            evidence_ids=(predicate_evidence_id,),
        )
        raw_to_predicate[raw_id] = predicate_id
        head_by_raw_id[raw_id] = head_index

        assignments = tuple(sorted((
            RoleAssignment(
                mention_id=mention_id,
                semantic_role="unresolved",
                grammatical_role=str(argument.relation),
                confidence=_confidence(
                    argument.confidence, label="dependency argument"
                ),
                evidence_ids=(argument_evidence_id,),
            )
            for argument, mention_id, argument_evidence_id in rows
        ), key=lambda item: (
            item.mention_id, item.grammatical_role or "", item.evidence_ids,
        )))
        event_evidence_ids = tuple(sorted({
            predicate_evidence_id,
            *(item[2] for item in rows),
        }))
        base_events[head_index] = EventFrame(
            event_id=_stable_id("event", document_id, sentence_id, head_index, "base"),
            predicate_id=predicate_id,
            participants=assignments,
            claim_status="unknown",
            status="candidate",
            confidence=None,
            evidence_ids=event_evidence_ids,
        )

        # A deliberately narrow semantic grammar: an asserted copular clause
        # can express class membership. It is accepted only when both endpoints
        # are grounded aligned mentions, the subject/complement dependencies are
        # explicit, and no local negation, modal auxiliary or conditional marker
        # makes the relation non-asserted. Adjective complements are excluded.
        lemma = str(head_token.lemma or head_token.surface).casefold()
        copular = head_token.upos == "AUX" and lemma in {
            "be", "is", "are", "am", "was", "were", "been", "being",
        }
        subject_rows = [
            row for row in rows
            if str(row[0].relation).casefold().split(":")[0] == "nsubj"
        ]
        complement_rows = [
            row for row in rows
            if str(row[0].relation).casefold() in {"attr", "acomp"}
            and row[0].child_index in tokens
            and tokens[row[0].child_index].upos in {"NOUN", "PROPN"}
        ]
        local_negation = any(
            str(row[0].relation).casefold() == "neg"
            or tokens[row[0].child_index].surface.casefold() in {"not", "n't", "never"}
            for row in rows if row[0].child_index in tokens
        )
        local_modality = any(
            str(row[0].relation).casefold() == "aux"
            and str(tokens[row[0].child_index].lemma or tokens[row[0].child_index].surface).casefold()
            in modal_lemmas
            for row in rows if row[0].child_index in tokens
        )
        conditional_markers = {"if", "unless", "whether"}
        clause_words = {
            source_text[int(token.start):int(token.end)].casefold()
            for token in tokens.values()
        }
        conditional = bool(clause_words & conditional_markers)
        if copular and len(subject_rows) == 1 and len(complement_rows) == 1 and not (
            local_negation or local_modality or conditional
        ):
            subject_argument, subject_mention_id, subject_evidence_id = subject_rows[0]
            complement_argument, complement_mention_id, complement_evidence_id = complement_rows[0]
            subject_token = tokens[subject_argument.child_index]
            complement_token = tokens[complement_argument.child_index]
            subject_mention = mentions[subject_mention_id]
            complement_mention = mentions[complement_mention_id]
            if (
                subject_mention.grounding_status == "grounded"
                and subject_mention.entity_id is not None
                and complement_mention.grounding_status == "grounded"
                and complement_mention.entity_id is not None
                and subject_mention_id != complement_mention_id
                and subject_token.upos in {"NOUN", "PROPN"}
            ):
                relation_label = (
                    "instance_of" if subject_token.upos == "PROPN"
                    else "subclass_of"
                )
                relation_start = min(int(subject_token.start), int(complement_token.start))
                relation_end = max(int(subject_token.end), int(complement_token.end))
                relation_confidence = min(
                    _confidence(subject_argument.confidence, label="copular subject"),
                    _confidence(complement_argument.confidence, label="copular complement"),
                    _confidence(
                        getattr(head_token, "lemma_confidence", 0.0),
                        label="copular predicate",
                    ),
                )
                relation_evidence_id = add_evidence(MeaningEvidence(
                    evidence_id=_stable_id(
                        "evidence-copular-taxonomy", document_id, sentence_id,
                        head_index, subject_mention_id, complement_mention_id,
                    ),
                    kind="dependency_backed_taxonomic_relation",
                    value=source_text[relation_start:relation_end],
                    source="wise_v18_copular_taxonomy_pattern",
                    confidence=relation_confidence,
                    start=relation_start,
                    end=relation_end,
                    source_ref=f"{document_id}:{sentence_id}:copula:{head_index}",
                ))
                semantic_relations.append(SemanticRelation(
                    relation_id=_stable_id(
                        "relation-copular-taxonomy", document_id, sentence_id,
                        head_index, subject_mention_id, complement_mention_id,
                    ),
                    source_id=subject_mention.entity_id,
                    label=relation_label,
                    target_id=complement_mention.entity_id,
                    relation_type="taxonomy",
                    polarity="positive",
                    claim_status="asserted",
                    confidence=relation_confidence,
                    evidence_ids=tuple(sorted({
                        subject_evidence_id, complement_evidence_id,
                        predicate_evidence_id, relation_evidence_id,
                    })),
                ))

    # Canonicalize reversed LSE pair cases. Alternatives are grouped by one
    # predicate and one participant pair, never by sentence proximity or
    # merely shared entity membership.
    views_by_pair: dict[
        tuple[str, tuple[str, str]],
        dict[tuple[tuple[str, str], ...], set[str]],
    ] = defaultdict(lambda: defaultdict(set))
    lse_evidence_by_head: dict[int, set[str]] = defaultdict(set)

    for case in lenticular_cases:
        if str(case.document_id) != document_id:
            raise ValueError("LSE case document_id does not match the prepared sentence")
        for view in case.views:
            if view.predicate_id not in raw_to_predicate:
                raise ValueError(
                    "LSE view predicate anchor is not present in the prepared sentence"
                )
            head_index = head_by_raw_id[view.predicate_id]
            base_event = base_events.get(head_index)
            if base_event is None:
                raise ValueError("LSE view refers to a predicate without an event frame")

            participant_ids = tuple(str(value) for value in view.participant_ids)
            if len(participant_ids) != 2 or participant_ids[0] == participant_ids[1]:
                raise ValueError("LSE view must refer to two distinct participants")
            if any(value not in mention_by_profile_id for value in participant_ids):
                raise ValueError("LSE view refers to a participant absent from the prepared sentence")
            participant_mentions = {
                value: mention_by_profile_id[value] for value in participant_ids
            }
            base_participants = {item.mention_id for item in base_event.participants}
            if not set(participant_mentions.values()).issubset(base_participants):
                raise ValueError("LSE participant pair is not attached to its stated predicate")

            role_map = {
                participant_mentions[participant_ids[0]]: str(view.roles[0]),
                participant_mentions[participant_ids[1]]: str(view.roles[1]),
            }
            signature = tuple(sorted(role_map.items()))
            pair_key = tuple(sorted(participant_mentions.values()))
            variant_evidence_ids: set[str] = set()
            atoms = tuple(view.evidence)
            if not atoms:
                fallback_id = add_evidence(MeaningEvidence(
                    evidence_id=_stable_id("evidence-lse-fallback", case.case_id, view.view_id),
                    kind="candidate_role_view",
                    value=";".join(str(value) for value in view.roles),
                    source="wise_lse_candidate_view",
                    confidence=None,
                    source_ref=f"lse_view:{view.view_id};case:{case.case_id}",
                ))
                variant_evidence_ids.add(fallback_id)
            for atom_index, atom in enumerate(atoms):
                item = MeaningEvidence(
                    evidence_id=_stable_id(
                        "evidence-lse", case.case_id, view.view_id, atom_index,
                        atom.kind, atom.value, atom.source,
                    ),
                    kind=str(atom.kind),
                    value=str(atom.value),
                    source=str(atom.source),
                    confidence=_confidence(atom.confidence, label="LSE evidence"),
                    source_ref=f"lse_view:{view.view_id};case:{case.case_id}",
                )
                variant_evidence_ids.add(add_evidence(item))
            views_by_pair[(view.predicate_id, pair_key)][signature].update(
                variant_evidence_ids
            )
            lse_evidence_by_head[head_index].update(variant_evidence_ids)

    events: list[EventFrame] = []
    groups: list[InterpretationGroup] = []
    for head_index, base_event in sorted(base_events.items()):
        raw_id = _raw_predicate_id(document_id, sentence_id, head_index)
        pair_entries = [
            (pair_key, variants)
            for (predicate_raw, pair_key), variants in views_by_pair.items()
            if predicate_raw == raw_id
        ]
        base_assignments = list(base_event.participants)
        base_evidence_ids = set(base_event.evidence_ids)
        base_evidence_ids.update(lse_evidence_by_head.get(head_index, set()))
        ambiguous_pairs = []

        for pair_key, variants in sorted(pair_entries, key=lambda item: item[0]):
            if len(variants) >= 2:
                ambiguous_pairs.append((pair_key, variants))
            else:
                for signature, evidence_ids in variants.items():
                    base_evidence_ids.update(evidence_ids)
                    for mention_id, grammatical_role in signature:
                        for index, assignment in enumerate(base_assignments):
                            if (
                                assignment.mention_id == mention_id
                                and assignment.grammatical_role == grammatical_role
                            ):
                                base_assignments[index] = RoleAssignment(
                                    mention_id=assignment.mention_id,
                                    semantic_role="unresolved",
                                    grammatical_role=assignment.grammatical_role,
                                    confidence=assignment.confidence,
                                    evidence_ids=tuple(sorted(
                                        set(assignment.evidence_ids) | evidence_ids
                                    )),
                                )

        events.append(EventFrame(
            event_id=base_event.event_id,
            predicate_id=base_event.predicate_id,
            participants=tuple(base_assignments),
            claim_status=base_event.claim_status,
            status=base_event.status,
            evidence_ids=tuple(sorted(base_evidence_ids)),
        ))

        # Each group is local to one participant pair and one predicate.
        # Other participants and other predicates remain co-present.
        for pair_key, variants in ambiguous_pairs:
            replace_roles: dict[str, set[str]] = defaultdict(set)
            for signature in variants:
                for mention_id, grammatical_role in signature:
                    replace_roles[mention_id].add(grammatical_role)

            group_event_ids = []
            for signature, variant_evidence_ids in sorted(variants.items()):
                kept = [
                    assignment for assignment in base_event.participants
                    if not (
                        assignment.mention_id in replace_roles
                        and assignment.grammatical_role
                        in replace_roles[assignment.mention_id]
                    )
                ]
                replacements = []
                for mention_id, grammatical_role in signature:
                    matching = [
                        assignment for assignment in base_event.participants
                        if assignment.mention_id == mention_id
                        and assignment.grammatical_role == grammatical_role
                    ]
                    confidence = max(
                        (item.confidence for item in matching if item.confidence is not None),
                        default=None,
                    )
                    dependency_evidence = {
                        evidence_id for item in matching for evidence_id in item.evidence_ids
                    }
                    replacements.append(RoleAssignment(
                        mention_id=mention_id,
                        semantic_role="unresolved",
                        grammatical_role=grammatical_role,
                        confidence=confidence,
                        evidence_ids=tuple(sorted(
                            dependency_evidence | variant_evidence_ids
                        )),
                    ))
                event_id = _stable_id(
                    "event-lse-alternative",
                    document_id, sentence_id, head_index, pair_key, signature,
                )
                group_event_ids.append(event_id)
                events.append(EventFrame(
                    event_id=event_id,
                    predicate_id=base_event.predicate_id,
                    participants=tuple(sorted(
                        kept + replacements,
                        key=lambda item: (
                            item.mention_id, item.grammatical_role or "",
                            item.evidence_ids,
                        ),
                    )),
                    claim_status="unknown",
                    status="candidate",
                    confidence=None,
                    evidence_ids=tuple(sorted(
                        set(base_event.evidence_ids) | variant_evidence_ids
                    )),
                ))

            groups.append(InterpretationGroup(
                group_id=_stable_id(
                    "interpretation-group", document_id, sentence_id,
                    head_index, pair_key,
                ),
                predicate_id=base_event.predicate_id,
                event_ids=tuple(sorted(group_event_ids)),
                status="ambiguous",
                evidence_ids=tuple(sorted({
                    evidence_id
                    for evidence_ids in variants.values()
                    for evidence_id in evidence_ids
                })),
            ))

    return UtteranceMeaning(
        utterance_id=utterance_id,
        text=source_text,
        mentions=tuple(sorted(
            mentions.values(), key=lambda item: (item.start, item.end, item.mention_id)
        )),
        entities=tuple(sorted(entities.values(), key=lambda item: item.entity_id)),
        predicates=tuple(sorted(predicates.values(), key=lambda item: item.predicate_id)),
        events=tuple(sorted(events, key=lambda item: item.event_id)),
        relations=tuple(sorted(semantic_relations, key=lambda item: item.relation_id)),
        interpretation_groups=tuple(sorted(groups, key=lambda item: item.group_id)),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
    )


def adapt_prepared_sentences(
    prepared_sentences: Sequence[object],
    *,
    lenticular_cases: Iterable[object] = (),
    minimum_argument_confidence: float = DEFAULT_ARGUMENT_CONFIDENCE,
) -> tuple[UtteranceMeaning, ...]:
    """Adapt a batch and associate each LSE case with its exact source sentence."""
    cases_by_sentence: dict[tuple[str, str], list[object]] = defaultdict(list)
    for case in lenticular_cases:
        matches = [
            prepared for prepared in prepared_sentences
            if str(case.document_id) == str(prepared.record.document_id)
            and str(case.case_id).startswith(
                f"{prepared.record.document_id}:{prepared.record.sentence_id}:"
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                "cannot unambiguously associate an LSE case with a prepared sentence"
            )
        record = matches[0].record
        cases_by_sentence[
            (str(record.document_id), str(record.sentence_id))
        ].append(case)

    output = []
    for prepared in prepared_sentences:
        record = prepared.record
        key = (str(record.document_id), str(record.sentence_id))
        output.append(adapt_prepared_sentence(
            prepared,
            lenticular_cases=cases_by_sentence.get(key, ()),
            minimum_argument_confidence=minimum_argument_confidence,
        ))
    return tuple(output)
