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
    ScopeOperator,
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


_MODALITY_BY_LEMMA = {
    "can": "possible", "could": "possible", "may": "possible",
    "might": "possible", "must": "necessary", "should": "necessary",
    "shall": "intended", "will": "intended", "would": "counterfactual",
}

# Prepositions are cues, not determinate role assignments. Each marker may
# propose several readings; every emitted relation stays hypothesized.
_PREPOSITION_ROLE_CANDIDATES = {
    "by": ("agent", "instrument", "means"),
    "with": ("instrument", "comitative"),
    "to": ("recipient", "destination", "goal"),
    "toward": ("destination", "goal"),
    "towards": ("destination", "goal"),
    "from": ("source", "origin"),
    "into": ("destination", "goal"),
    "onto": ("destination", "goal"),
    "through": ("path", "means"),
    "via": ("path", "means"),
    "for": ("beneficiary", "purpose"),
    "about": ("topic",),
    "on": ("location", "time", "topic"),
    "in": ("location", "time"),
    "at": ("location", "time"),
    "during": ("time", "duration"),
    "before": ("time", "temporal_anchor"),
    "after": ("time", "temporal_anchor"),
    "since": ("time", "source"),
    "until": ("time", "endpoint"),
    "under": ("location",),
    "over": ("location",),
    "above": ("location",),
    "below": ("location",),
    "behind": ("location",),
    "between": ("location",),
    "near": ("location",),
    "inside": ("location",),
    "outside": ("location",),
    "because": ("cause",),
}

_CONDITIONAL_MARKERS = frozenset({"if", "unless", "provided", "assuming"})
_NEGATIVE_MARKERS = frozenset({"not", "n't", "never", "neither"})
_HARD_SCOPE_PUNCTUATION = frozenset({".", "!", "?", ";", ":"})


def _event_scope(
    tokens: dict[int, object],
    head_index: int,
    event_id: str,
    source_text: str,
    add_evidence,
) -> tuple[str, str, str, str, str, tuple[ScopeOperator, ...], tuple[str, ...]]:
    """Extract local tense/aspect/polarity/modality without crossing clauses.

    This uses token morphology and nearby auxiliary/scope markers. It is a
    conservative symbolic analysis, not a calibrated probability model.
    """
    ordered = [tokens[index] for index in sorted(tokens)]
    head = tokens[head_index]
    start_index = ordered[0].index if ordered else head_index
    end_index = ordered[-1].index + 1 if ordered else head_index + 1
    for token in ordered:
        if token.index >= head_index:
            break
        surface = source_text[int(token.start):int(token.end)]
        if token.upos == "PUNCT" or (
            token.upos == "CCONJ" and token.lemma.casefold() not in {"so"}
        ) or surface in _HARD_SCOPE_PUNCTUATION:
            start_index = token.index + 1
    for token in ordered:
        if token.index <= head_index:
            continue
        surface = source_text[int(token.start):int(token.end)]
        if token.upos == "PUNCT" or (
            token.upos == "CCONJ" and token.lemma.casefold() not in {"so"}
        ) or surface in _HARD_SCOPE_PUNCTUATION:
            end_index = token.index
            break
    local = [token for token in ordered if start_index <= token.index < end_index]
    prior = [token for token in local if token.index < head_index]
    # A modal only governs this predicate when no separate lexical verb lies
    # between it and the predicate. Auxiliary chains remain intact.
    modal_token = None
    for token in reversed(prior):
        if token.upos == "VERB":
            break
        if token.lemma.casefold() in _MODALITY_BY_LEMMA:
            modal_token = token
            break

    local_words = [
        (token, source_text[int(token.start):int(token.end)].casefold())
        for token in local
    ]
    conditional_tokens = [
        token for token, word in local_words if word in _CONDITIONAL_MARKERS
    ]
    negative_tokens = []
    for position, (token, word) in enumerate(local_words):
        if word not in _NEGATIVE_MARKERS:
            continue
        following = local_words[position + 1][1] if position + 1 < len(local_words) else ""
        if word == "not" and following in {"only", "just", "merely"}:
            continue
        negative_tokens.append(token)

    preceding_aux = [token for token in prior if token.upos == "AUX"]
    auxiliary_lemmas = [token.lemma.casefold() for token in preceding_aux]
    auxiliary_surfaces = [
        source_text[int(token.start):int(token.end)].casefold()
        for token in preceding_aux
    ]
    head_morphology = str(getattr(head, "morphology", "unspecified")).casefold()
    head_surface = source_text[int(head.start):int(head.end)].casefold()
    modal_lemma = modal_token.lemma.casefold() if modal_token is not None else ""

    if modal_lemma in {"will", "shall"}:
        tense = "future"
    elif head_morphology == "past" or any(
        value in {"was", "were", "did", "had"}
        for value in auxiliary_lemmas + auxiliary_surfaces
    ) or (head.upos == "AUX" and head_surface in {"was", "were", "did", "had"}):
        tense = "past"
    elif head_morphology in {"present", "third_person_singular"} or any(
        value in {"am", "is", "are", "do", "does", "has", "have"}
        for value in auxiliary_lemmas
    ) or (head.upos == "AUX" and head.lemma.casefold() in {"am", "is", "are", "do", "does", "has", "have"}):
        tense = "present"
    else:
        tense = "unspecified"

    progressive_form = (
        head_morphology in {"gerund", "present_participle"}
        or head_surface.endswith("ing")
    )
    participle_form = head_morphology in {"participle", "past_participle"}
    has_have_aux = any(value in {"have", "has", "had"} for value in auxiliary_lemmas)
    has_been_aux = "been" in auxiliary_lemmas
    has_be_aux = any(value in {"be", "am", "is", "are", "was", "were", "been", "being"} for value in auxiliary_lemmas)
    if has_have_aux and has_been_aux and progressive_form:
        aspect = "perfect_progressive"
    elif has_have_aux and (participle_form or has_been_aux):
        aspect = "perfect"
    elif has_be_aux and progressive_form:
        aspect = "progressive"
    else:
        aspect = "simple" if tense != "unspecified" else "unspecified"

    polarity = "negative" if negative_tokens else "positive"
    modality = _MODALITY_BY_LEMMA.get(modal_lemma, "unknown")
    if conditional_tokens:
        claim_status = "hypothesized"
    elif modal_token is not None:
        claim_status = "hypothesized"
    else:
        claim_status = "asserted"

    operators: list[ScopeOperator] = []
    cue_evidence_ids: list[str] = []

    def record_operator(token, kind: str, value: str) -> None:
        start, end = int(token.start), int(token.end)
        surface = source_text[start:end]
        confidence = max(0.5, float(getattr(token, "pos_confidence", 0.0)))
        evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-event-scope", event_id, kind, start, end, value
            ),
            kind=f"event_scope_{kind}",
            value=surface,
            source="wise_clause_local_scope_cue",
            confidence=confidence,
            start=start,
            end=end,
            source_ref=f"event:{event_id}",
        ))
        cue_evidence_ids.append(evidence_id)
        operators.append(ScopeOperator(
            operator_id=_stable_id("scope", event_id, kind, start, end, value),
            kind=kind,
            value=value,
            target_id=event_id,
            confidence=confidence,
            evidence_ids=(evidence_id,),
        ))

    for token in negative_tokens:
        record_operator(token, "negation", "negative")
    if modal_token is not None:
        record_operator(modal_token, "modality", modality)
    for token in conditional_tokens:
        record_operator(token, "condition", source_text[int(token.start):int(token.end)].casefold())

    # The finite/auxiliary cue supports tense/aspect, but remain attached to the
    # event evidence record instead of inventing an additional truth assertion.
    tense_cue = modal_token if tense == "future" else next(
        (token for token in preceding_aux if token.lemma.casefold() in {"was", "were", "did", "had", "am", "is", "are", "do", "does", "has", "have"}),
        head if head_morphology not in {"unspecified", "ambiguous"} else None,
    )
    if tense_cue is not None and tense != "unspecified":
        record_operator(tense_cue, "temporal", tense)
    return (
        tense, aspect, polarity, modality, claim_status,
        tuple(operators), tuple(sorted(set(cue_evidence_ids))),
    )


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

        aligned_head = tokens.get(int(aligned.head_index))
        head_start = (
            int(aligned_head.start) if aligned_head is not None else start
        )
        head_end = (
            int(aligned_head.end) if aligned_head is not None else end
        )
        if not (start <= head_start < head_end <= end):
            head_start, head_end = start, end
        mentions[mention_id] = MeaningMention(
            mention_id=mention_id,
            surface=surface,
            start=start,
            end=end,
            mention_type="entity",
            entity_id=entity_id,
            grounding_status=grounding_status,
            evidence_ids=tuple(mention_evidence_ids),
            head_start=head_start,
            head_end=head_end,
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
                    head_start=start,
                    head_end=end,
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

    # Clause relations are kept separate from semantic participants. They
    # retain token-head provenance without making an embedded predicate look
    # like an entity argument of the governing event.
    for clause in getattr(analysis, "clause_relations", ()):
        child_token = tokens.get(int(clause.child_index))
        if child_token is None:
            continue
        add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-clause-dependency",
                document_id, sentence_id,
                clause.head_index, clause.child_index,
                clause.relation, clause.marker,
            ),
            kind="grammatical_clause",
            value=";".join((
                str(clause.relation),
                str(clause.source),
                str(clause.marker or "no_marker"),
            )),
            source="wise_v18_clause_relation_hypothesis",
            confidence=_confidence(clause.confidence, label="clause relation"),
            start=int(child_token.start),
            end=int(child_token.end),
            source_ref=f"{document_id}:{sentence_id}:head:{clause.head_index}",
        ))

    predicates: dict[str, PredicateNode] = {}
    raw_to_predicate: dict[str, str] = {}
    head_by_raw_id: dict[str, int] = {}
    base_events: dict[int, EventFrame] = {}
    semantic_relations: list[SemanticRelation] = []
    scope_operators: list[ScopeOperator] = []

    # Event recognition must not depend on an argument being confidently
    # attached. In particular, infinitival predicates can be argumentless
    # ("They tried to leave") or have arguments that the transfer layer has
    # not yet resolved. Retain a bounded predicate candidate when the lexical
    # POS or explicit verbal morphology supports it; the discourse layer can
    # then rank its attachment without inventing participants.
    event_head_indices = set(head_arguments)
    event_head_indices.update(
        index for index, token in tokens.items()
        if token.upos == "VERB"
        and (
            float(getattr(token, "pos_confidence", 0.0)) >= 0.50
            or str(getattr(token, "morphology", "")).casefold()
            in {"past", "gerund", "participle", "present_participle", "past_participle"}
            or "verbform=" in str(getattr(token, "morphology", "")).casefold()
        )
    )
    for head_index in sorted(event_head_indices):
        head_token = tokens.get(head_index)
        if head_token is None:
            continue
        rows = head_arguments.get(head_index, [])
        complement = next((
            tokens[item.child_index]
            for item, _mention_id, _evidence_id in rows
            if item.relation in {"attr", "acomp"}
            and item.child_index in tokens
            and tokens[item.child_index].upos in {"NOUN", "PROPN", "ADJ"}
        ), None)
        head_lemma = str(head_token.lemma or head_token.surface).casefold()
        copular = head_token.upos == "AUX" and head_lemma in {
            "be", "is", "are", "am", "was", "were", "been", "being",
        }
        predicate_token = (
            head_token if copular else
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
        event_id = _stable_id("event", document_id, sentence_id, head_index, "base")
        tense, aspect, polarity, modality, claim_status, event_operators, scope_evidence_ids = _event_scope(
            tokens, head_index, event_id, source_text, add_evidence
        )
        scope_operators.extend(event_operators)
        event_evidence_ids = tuple(sorted({
            predicate_evidence_id,
            *(item[2] for item in rows),
            *scope_evidence_ids,
        }))
        base_events[head_index] = EventFrame(
            event_id=event_id,
            predicate_id=predicate_id,
            participants=assignments,
            tense=tense,
            aspect=aspect,
            polarity=polarity,
            modality=modality,
            claim_status=claim_status,
            status="candidate",
            confidence=None,
            evidence_ids=event_evidence_ids,
        )

        # Keep oblique/prepositional role readings as hypotheses. A marker can
        # cue several roles (e.g. "by" may mark an agent or an instrument), so
        # none of these candidates is promoted into a selected semantic role.
        for argument, participant_mention_id, argument_evidence_id in rows:
            if str(argument.relation).casefold() not in {"obl", "nmod"}:
                continue
            marker = str(argument.marker or "").casefold().replace("-", "_")
            role_labels = _PREPOSITION_ROLE_CANDIDATES.get(marker, ())
            for role_label in role_labels:
                semantic_relations.append(SemanticRelation(
                    relation_id=_stable_id(
                        "relation-role-hypothesis", document_id, sentence_id,
                        head_index, participant_mention_id, marker, role_label,
                    ),
                    source_id=event_id,
                    label=f"role_candidate:{role_label}",
                    target_id=participant_mention_id,
                    relation_type="semantic_role_hypothesis",
                    polarity="positive",
                    claim_status="hypothesized",
                    confidence=_confidence(argument.confidence, label="oblique role candidate"),
                    evidence_ids=tuple(sorted({argument_evidence_id, predicate_evidence_id})),
                ))

        # A deliberately narrow semantic grammar: an asserted copular clause
        # can express class membership. It is accepted only when both endpoints
        # are grounded aligned mentions, the subject/complement dependencies are
        # explicit, and no local negation, modal auxiliary or conditional marker
        # makes the relation non-asserted. Adjective complements are excluded.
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
        local_negation = polarity == "negative"
        local_modality = modality != "unknown"
        conditional = claim_status == "hypothesized"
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
                if relation_confidence >= threshold:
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
            tense=base_event.tense,
            aspect=base_event.aspect,
            polarity=base_event.polarity,
            modality=base_event.modality,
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
                    tense=base_event.tense,
                    aspect=base_event.aspect,
                    polarity=base_event.polarity,
                    modality=base_event.modality,
                    claim_status=base_event.claim_status,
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
        scope_operators=tuple(sorted(scope_operators, key=lambda item: item.operator_id)),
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
