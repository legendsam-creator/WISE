"""Evidence-conservative clause composition for WISE meaning graphs.

This stage composes predicate anchors using explicit dependency hypotheses.
It does not claim to be a complete English parser: no clause edge is inferred
from token proximity, and unsupported scope remains unresolved.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Iterable

from .linguistic_transfer_v17 import LinguisticTransferAnalysis
from .utterance_meaning_v1 import (
    MeaningEvidence,
    ScopeOperator,
    SemanticRelation,
    UnresolvedSpan,
    UtteranceMeaning,
)

_SCHEMA = "WISE.ClauseComposition.v1"
_CLAUSAL_RELATIONS = {
    "ccomp": "complement_clause",
    "csubj": "subject_clause",
    "xcomp": "open_complement",
    "advcl": "adverbial_subordination",
    "acl:relcl": "relative_clause",
    "conj": "coordination",
    "parataxis": "parataxis",
}
_CAUSAL = {"because"}
_CONDITIONAL = {"if", "unless"}
_CONCESSIVE = {"although", "though", "whereas"}
_TEMPORAL = {"when", "whenever", "after", "before", "until"}
_AMBIGUOUS_SUBORDINATION = {"while", "since", "as"}
_MODAL_CLASS = {
    "can": "possible",
    "could": "possible",
    "may": "possible",
    "might": "possible",
    "must": "necessary",
}
_NEGATORS = {"not", "n't", "never"}
_MODALS = set(_MODAL_CLASS) | {"shall", "should", "will", "would"}
_CLAUSE_BASE_RELATIONS = {
    "ccomp", "xcomp", "csubj", "advcl", "acl", "conj", "parataxis"
}


@dataclass(frozen=True)
class ClauseAttachmentAlternative:
    candidate_id: str
    head_index: int
    child_index: int
    relation: str
    marker: str | None
    confidence: float
    source: str


@dataclass(frozen=True)
class ClauseAttachmentGroup:
    group_id: str
    child_index: int
    alternatives: tuple[ClauseAttachmentAlternative, ...]
    status: str


@dataclass(frozen=True)
class ClauseDependencyForest:
    schema: str
    text: str
    groups: tuple[ClauseAttachmentGroup, ...]


def _stable_id(kind: str, *parts: object) -> str:
    payload = json.dumps(
        [kind, *parts], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _marker_relation(marker: str | None) -> str:
    value = (marker or "").casefold().strip()
    if value in _CAUSAL:
        return "causal"
    if value in _CONDITIONAL:
        return "conditional"
    if value in _CONCESSIVE:
        return "concessive"
    if value in _TEMPORAL:
        return "temporal"
    if value in _AMBIGUOUS_SUBORDINATION:
        return "ambiguous_subordination"
    return "adverbial_subordination"


def _token_predicate_index(meaning: UtteranceMeaning) -> dict[tuple[int, int], str]:
    mentions = {item.mention_id: item for item in meaning.mentions}
    result: dict[tuple[int, int], str] = {}
    ambiguous: set[tuple[int, int]] = set()
    for predicate in meaning.predicates:
        if predicate.mention_id is None:
            continue
        mention = mentions.get(predicate.mention_id)
        if mention is None:
            continue
        key = (mention.start, mention.end)
        # A duplicate span is not silently resolved to one predicate.
        if key in ambiguous:
            continue
        if key in result and result[key] != predicate.predicate_id:
            result.pop(key, None)
            ambiguous.add(key)
            continue
        result[key] = predicate.predicate_id
    return result


def build_clause_dependency_forest(
    analysis: LinguisticTransferAnalysis,
) -> ClauseDependencyForest:
    """Pack competing incoming clause attachments without selecting a winner."""
    grouped: dict[int, dict[tuple[int, str, str | None], ClauseAttachmentAlternative]] = {}
    for item in analysis.arguments:
        relation = item.relation.casefold()
        base_relation = relation.split(":", 1)[0]
        if base_relation not in _CLAUSE_BASE_RELATIONS:
            continue
        key = (item.head_index, relation, item.marker)
        alternatives = grouped.setdefault(item.child_index, {})
        existing = alternatives.get(key)
        if existing is not None and existing.confidence >= float(item.confidence):
            continue
        candidate_id = _stable_id(
            "clause-candidate", item.head_index, item.child_index,
            relation, item.marker, item.source,
        )
        alternatives[key] = ClauseAttachmentAlternative(
            candidate_id=candidate_id,
            head_index=item.head_index,
            child_index=item.child_index,
            relation=relation,
            marker=item.marker,
            confidence=float(item.confidence),
            source=item.source,
        )

    groups = []
    for child_index, by_key in sorted(grouped.items()):
        alternatives = tuple(sorted(
            by_key.values(),
            key=lambda item: (-item.confidence, item.head_index, item.relation, item.marker or ""),
        ))
        group_id = _stable_id(
            "clause-attachment-group", child_index,
            tuple(item.candidate_id for item in alternatives),
        )
        groups.append(ClauseAttachmentGroup(
            group_id=group_id,
            child_index=child_index,
            alternatives=alternatives,
            status="single" if len(alternatives) == 1 else "ambiguous",
        ))
    return ClauseDependencyForest(
        schema="WISE.ClauseDependencyForest.v1",
        text=analysis.text,
        groups=tuple(groups),
    )


def compose_clause_graph_with_forest(
    meaning: UtteranceMeaning,
    analysis: LinguisticTransferAnalysis,
) -> tuple[UtteranceMeaning, ClauseDependencyForest]:
    """Return both the composed graph and the packed attachment alternatives."""
    forest = build_clause_dependency_forest(analysis)
    return compose_clause_graph(meaning, analysis), forest


def compose_clause_graph(
    meaning: UtteranceMeaning,
    analysis: LinguisticTransferAnalysis,
) -> UtteranceMeaning:
    """Add dependency-supported clause links and explicit local scope operators.

    Predicate-to-predicate edges are accepted only when the transfer analysis
    supplies an explicit dependency hypothesis whose child and head both map
    to predicate anchors. Negation and modality require an explicit dependency
    attachment to a predicate (or a one-step auxiliary-to-predicate chain).
    """
    if analysis.text != meaning.text:
        raise ValueError("analysis text must match meaning graph text exactly")

    tokens = {item.index: item for item in analysis.tokens}
    if len(tokens) != len(analysis.tokens):
        raise ValueError("analysis token indices must be unique")
    span_to_predicate = _token_predicate_index(meaning)
    predicate_by_token: dict[int, str] = {}
    mention_by_token: dict[int, str] = {}
    mentions_by_span: dict[tuple[int, int], list[str]] = {}
    for mention in meaning.mentions:
        mentions_by_span.setdefault((int(mention.start), int(mention.end)), []).append(
            mention.mention_id
        )
    for index, token in tokens.items():
        span = (int(token.start), int(token.end))
        predicate_id = span_to_predicate.get(span)
        if predicate_id is not None:
            predicate_by_token[index] = predicate_id
        mention_ids = mentions_by_span.get(span, ())
        if len(mention_ids) == 1:
            mention_by_token[index] = mention_ids[0]

    # Resolve auxiliaries only through explicit aux/copy dependencies.
    auxiliary_parent: dict[int, int] = {}
    for item in analysis.arguments:
        if item.relation.split(":", 1)[0] in {"aux", "cop"}:
            auxiliary_parent[item.child_index] = item.head_index

    def attached_predicate(head_index: int) -> str | None:
        direct = predicate_by_token.get(head_index)
        if direct is not None:
            return direct
        parent_index = auxiliary_parent.get(head_index)
        return predicate_by_token.get(parent_index) if parent_index is not None else None

    evidence = {item.evidence_id: item for item in meaning.evidence}
    relations = {item.relation_id: item for item in meaning.relations}
    operators = {item.operator_id: item for item in meaning.scope_operators}
    unresolved = {item.unresolved_id: item for item in meaning.unresolved}
    attachment_forest = build_clause_dependency_forest(analysis)
    ambiguous_children = {
        group.child_index for group in attachment_forest.groups
        if group.status == "ambiguous"
    }
    for child_index in sorted(ambiguous_children):
        child = tokens.get(child_index)
        if child is None:
            continue
        unresolved_id = _stable_id(
            "unresolved-clause-attachment", meaning.utterance_id, child_index
        )
        unresolved.setdefault(unresolved_id, UnresolvedSpan(
            unresolved_id=unresolved_id,
            surface=child.surface,
            start=int(child.start),
            end=int(child.end),
            reason="ambiguous_clause_attachment",
            source=_SCHEMA,
        ))
    relation_count = 0
    scope_count = 0

    for argument in analysis.arguments:
        head = tokens.get(argument.head_index)
        child = tokens.get(argument.child_index)
        if head is None or child is None:
            continue
        relation = argument.relation.casefold()
        base_relation = relation.split(":", 1)[0]
        parent_predicate = attached_predicate(argument.head_index)

        child_predicate = predicate_by_token.get(argument.child_index)
        if base_relation in _CLAUSE_BASE_RELATIONS and argument.child_index in ambiguous_children:
            continue
        relative_antecedent = (
            mention_by_token.get(argument.head_index)
            if base_relation == "acl" and relation.endswith("relcl")
            else None
        )
        relation_source = parent_predicate or relative_antecedent
        if (
            relation in _CLAUSAL_RELATIONS
            or base_relation in _CLAUSAL_RELATIONS
        ) and relation_source and child_predicate and relation_source != child_predicate:
            if base_relation == "acl" and relation.endswith("relcl"):
                relation_type = "relative_clause"
                label = "relative_clause"
            elif base_relation == "advcl":
                relation_type = _marker_relation(argument.marker)
                label = (argument.marker or "advcl").casefold()
            elif base_relation == "conj":
                relation_type = "coordination"
                label = (argument.marker or "conj").casefold()
            else:
                relation_type = _CLAUSAL_RELATIONS[base_relation]
                label = relation
            evidence_id = _stable_id(
                "evidence-clause", meaning.utterance_id,
                argument.head_index, argument.child_index, relation,
                argument.source, argument.marker,
            )
            evidence.setdefault(evidence_id, MeaningEvidence(
                evidence_id=evidence_id,
                kind="clausal_dependency",
                value=";".join((relation, argument.marker or "no_marker")),
                source=argument.source,
                confidence=float(argument.confidence),
                start=int(child.start),
                end=int(child.end),
                source_ref=f"{_SCHEMA}:{argument.head_index}:{argument.child_index}",
            ))
            relation_id = _stable_id(
                "clause-relation", meaning.utterance_id,
                relation_source, child_predicate, relation, argument.marker,
            )
            relations.setdefault(relation_id, SemanticRelation(
                relation_id=relation_id,
                source_id=relation_source,
                label=label,
                target_id=child_predicate,
                relation_type=relation_type,
                confidence=float(argument.confidence),
                evidence_ids=(evidence_id,),
            ))
            relation_count += 1
            continue

        if parent_predicate is None:
            continue
        surface = child.surface.casefold().replace("’", "'")
        is_negation = surface in _NEGATORS and (
            base_relation == "neg"
            or (surface in {"not", "n't", "never"} and base_relation == "advmod")
        )
        is_modal = surface in _MODALS and base_relation in {"aux", "auxpass"}
        if not (is_negation or is_modal):
            continue

        kind = "negation" if is_negation else "modality"
        operator_id = _stable_id(
            "scope", meaning.utterance_id, parent_predicate,
            kind, surface, argument.child_index, argument.head_index,
        )
        evidence_id = _stable_id(
            "evidence-scope", meaning.utterance_id,
            argument.child_index, argument.head_index, kind, surface,
        )
        evidence.setdefault(evidence_id, MeaningEvidence(
            evidence_id=evidence_id,
            kind="scope_dependency",
            value=f"{kind}:{surface}",
            source=argument.source,
            confidence=float(argument.confidence),
            start=int(child.start),
            end=int(child.end),
            source_ref=f"{_SCHEMA}:{argument.head_index}:{argument.child_index}",
        ))
        operators.setdefault(operator_id, ScopeOperator(
            operator_id=operator_id,
            kind=kind,
            value=surface,
            target_id=parent_predicate,
            confidence=float(argument.confidence),
            evidence_ids=(evidence_id,),
        ))
        scope_count += 1

    negation_by_predicate: dict[str, int] = {}
    modality_by_predicate: dict[str, list[str]] = {}
    for operator in operators.values():
        if operator.kind == "negation":
            negation_by_predicate[operator.target_id] = (
                negation_by_predicate.get(operator.target_id, 0) + 1
            )
        elif operator.kind == "modality":
            modality_by_predicate.setdefault(operator.target_id, []).append(
                operator.value.casefold()
            )

    events = []
    for event in meaning.events:
        polarity = event.polarity
        modality = event.modality
        if negation_by_predicate.get(event.predicate_id) == 1:
            polarity = "negative"
        modal_classes = {
            _MODAL_CLASS[value]
            for value in modality_by_predicate.get(event.predicate_id, ())
            if value in _MODAL_CLASS
        }
        if len(modal_classes) == 1 and len(modality_by_predicate.get(event.predicate_id, ())) == 1:
            modality = next(iter(modal_classes))
        events.append(replace(event, polarity=polarity, modality=modality))

    return replace(
        meaning,
        events=tuple(events),
        relations=tuple(sorted(relations.values(), key=lambda item: item.relation_id)),
        scope_operators=tuple(sorted(operators.values(), key=lambda item: item.operator_id)),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
        unresolved=tuple(sorted(unresolved.values(), key=lambda item: item.unresolved_id)),
    )



def adapt_and_compose_prepared_sentence(
    prepared_sentence: object,
    *,
    lenticular_cases: Iterable[object] = (),
    minimum_argument_confidence: float = 0.42,
) -> UtteranceMeaning:
    """Run the existing prepared-sentence adapter and clause composition together."""
    from .utterance_meaning_adapter_v1 import adapt_prepared_sentence

    meaning = adapt_prepared_sentence(
        prepared_sentence,
        lenticular_cases=lenticular_cases,
        minimum_argument_confidence=minimum_argument_confidence,
    )
    return compose_clause_graph(meaning, prepared_sentence.analysis)


def adapt_and_compose_prepared_sentences(
    prepared_sentences: Iterable[object],
    *,
    lenticular_cases: Iterable[object] = (),
    minimum_argument_confidence: float = 0.42,
) -> tuple[UtteranceMeaning, ...]:
    """Compose a batch while preserving each prepared sentence's own evidence."""
    from .utterance_meaning_adapter_v1 import adapt_prepared_sentences

    prepared = tuple(prepared_sentences)
    meanings = adapt_prepared_sentences(
        prepared,
        lenticular_cases=lenticular_cases,
        minimum_argument_confidence=minimum_argument_confidence,
    )
    return tuple(
        compose_clause_graph(meaning, item.analysis)
        for meaning, item in zip(meanings, prepared)
    )
