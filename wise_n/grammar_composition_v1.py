"""Evidence-conservative composition from WISE packed grammar-chart parses.

The chart is the source of attachment hypotheses. Its relation-marked
nonterminals preserve grammatical functions, and its head indices identify
which lexical token governs a dependent phrase. This module converts those
structures into candidate-only relations over the existing UtteranceMeaning
graph. It never promotes grammar candidates to asserted semantic roles.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .grammar_chart_parser_v1 import POS, Alternative, PackedForest
from .linguistic_transfer_v17 import LinguisticTransferAnalysis
from .utterance_meaning_v1 import (
    MeaningEvidence,
    SemanticRelation,
    UnresolvedSpan,
    UtteranceMeaning,
)

_SCHEMA = "WISE.GrammarComposition.v1"
_CLAUSAL = frozenset({
    "ccomp", "xcomp", "csubj", "advcl", "acl", "acl:relcl", "conj", "parataxis",
})
_ARGUMENTS = frozenset({"nsubj", "nsubj:pass", "obj", "iobj"})
_MARKERS = frozenset({"mark"})
_MODIFIERS = frozenset({"advmod", "obl", "nmod", "amod", "acl"})
_RELATIVE_WORDS = frozenset({
    "who", "whom", "whose", "which", "that", "where", "when",
})
_RELATIVE_ARGUMENTS = frozenset({
    "nsubj", "nsubj:pass", "obj", "iobj", "obl", "nmod", "advmod", "det",
})
_CAUSAL = frozenset({"because", "since"})
_CONDITIONAL = frozenset({"if", "unless", "provided", "assuming"})
_CONCESSIVE = frozenset({"although", "though", "whereas", "even_if"})
_TEMPORAL = frozenset({
    "when", "whenever", "after", "before", "until", "once", "while",
})
_AMBIGUOUS_MARKERS = frozenset({"as", "since", "while"})


def _id(kind: str, *parts: object) -> str:
    payload = json.dumps(
        [kind, *parts], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"grammar-{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _base_relation(value: str) -> str:
    return value.split(":", 1)[0].casefold()


def _marker_class(marker: str | None) -> str:
    value = (marker or "").casefold().replace(" ", "_")
    if value in _AMBIGUOUS_MARKERS:
        return "ambiguous_adverbial_relation"
    if value in _CAUSAL:
        return "causal_adverbial_candidate"
    if value in _CONDITIONAL:
        return "conditional_adverbial_candidate"
    if value in _CONCESSIVE:
        return "concessive_adverbial_candidate"
    if value in _TEMPORAL:
        return "temporal_adverbial_candidate"
    return "adverbial_subordination_candidate"


@dataclass(frozen=True)
class GrammarAttachmentCandidate:
    candidate_id: str
    governor_index: int
    dependent_index: int
    relation: str
    governor_alternative_id: str
    dependent_alternative_id: str
    dependent_start: int
    dependent_end: int
    score: float
    root_ids: tuple[str, ...] = ()
    status: str = "candidate"


@dataclass(frozen=True)
class GrammarAttachmentGroup:
    group_id: str
    dependent_index: int
    relation: str
    candidates: tuple[GrammarAttachmentCandidate, ...]
    status: str


@dataclass(frozen=True)
class GrammarAttachmentForest:
    schema: str
    tokens: tuple[str, ...]
    candidates: tuple[GrammarAttachmentCandidate, ...]
    groups: tuple[GrammarAttachmentGroup, ...]
    complete_parse: bool
    truncated: bool
    top_k_pruned: bool
    budget_exhausted: bool


@dataclass(frozen=True)
class GrammarCompositionResult:
    meaning: UtteranceMeaning
    attachments: GrammarAttachmentForest
    relation_count: int
    control_candidates: int
    shared_argument_candidates: int
    unresolved_attachment_groups: int

    @property
    def executable(self) -> bool:
        return False


@dataclass(frozen=True)
class GrammarParseComposition:
    """One parse forest and its evidence-preserving WISE meaning projection."""

    forest: PackedForest
    composition: GrammarCompositionResult

    @property
    def meaning(self) -> UtteranceMeaning:
        return self.composition.meaning

    @property
    def executable(self) -> bool:
        return False


def build_grammar_attachment_forest(
    forest: PackedForest,
    analysis: LinguisticTransferAnalysis,
) -> GrammarAttachmentForest:
    """Extract relation-marked dependent phrases from all retained parse paths."""
    if tuple(forest.tokens) != tuple(token.surface for token in analysis.tokens):
        raise ValueError("packed-forest tokens must match transfer-analysis tokens")
    if len(analysis.tokens) != len(forest.tokens):
        raise ValueError("chart and transfer tokens must have identical lengths")
    if tuple(token.index for token in analysis.tokens) != tuple(range(len(analysis.tokens))):
        raise ValueError("transfer-analysis token indices must be contiguous from zero")

    available = {item.alternative_id: item for item in forest.alternatives}
    if len(available) != len(forest.alternatives):
        raise ValueError("packed forest contains duplicate alternative IDs")

    # Traverse retained root paths through direct child references as well as
    # the exported flat alternative list. Some compact/synthetic forests retain
    # a child object inline without repeating it in the flat tuple.
    stack = list(forest.alternatives)
    alternatives = {}
    while stack:
        item = stack.pop()
        if item.alternative_id in alternatives:
            continue
        alternatives[item.alternative_id] = item
        left = item.left or available.get(item.left_id)
        right = item.right or available.get(item.right_id)
        if left is not None:
            stack.append(left)
        if right is not None:
            stack.append(right)

    # Map retained alternatives to the complete packed roots in which they
    # occur. Higher-level controller/coordination candidates must be supported
    # by one shared derivation path, not by unrelated chart alternatives.
    roots_by_alternative: dict[str, set[str]] = defaultdict(set)
    for root_id in forest.roots:
        pending = [root_id]
        visited: set[str] = set()
        while pending:
            alternative_id = pending.pop()
            if alternative_id in visited:
                continue
            visited.add(alternative_id)
            item = alternatives.get(alternative_id)
            if item is None:
                continue
            roots_by_alternative[alternative_id].add(root_id)
            if item.left_id is not None:
                pending.append(item.left_id)
            if item.right_id is not None:
                pending.append(item.right_id)

    candidates: dict[
        tuple[int, int, str, str, str], GrammarAttachmentCandidate
    ] = {}

    def record_attachment(
        governor: Alternative,
        dependent: Alternative,
        root_id: str | None,
    ) -> None:
        if (
            governor.head_index is None
            or dependent.head_index is None
            or governor.head_index == dependent.head_index
            or "|" not in dependent.symbol
        ):
            return
        relation = dependent.symbol.split("|", 1)[1].casefold()
        if not relation:
            return
        key = (
            governor.head_index, dependent.head_index, relation,
            governor.alternative_id, dependent.alternative_id,
        )
        old = candidates.get(key)
        root_ids = set(old.root_ids if old is not None else ())
        if root_id is not None:
            root_ids.add(root_id)
        candidate = GrammarAttachmentCandidate(
            candidate_id=_id(
                "attachment", governor.alternative_id,
                dependent.alternative_id, governor.head_index,
                dependent.head_index, relation,
            ),
            governor_index=governor.head_index,
            dependent_index=dependent.head_index,
            relation=relation,
            governor_alternative_id=governor.alternative_id,
            dependent_alternative_id=dependent.alternative_id,
            dependent_start=dependent.start,
            dependent_end=dependent.end,
            score=governor.score + dependent.score,
            root_ids=tuple(sorted(root_ids)),
        )
        if old is None or candidate.score > old.score or root_ids != set(old.root_ids):
            candidates[key] = candidate

    def walk(
        item: Alternative,
        governor: Alternative | None,
        root_id: str | None,
        visited: set[tuple[str, str | None]],
    ) -> None:
        visit_key = (item.alternative_id, governor.alternative_id if governor else None)
        if visit_key in visited:
            return
        visited.add(visit_key)

        if item.symbol.startswith("@"):
            # Binarization nodes are not linguistic heads. Carry the true
            # governor across them so earlier dependent siblings do not
            # become attached to a temporary left-child head.
            next_governor = governor
        elif item.symbol == "START":
            next_governor = governor
        elif "|" in item.symbol:
            if governor is not None:
                record_attachment(governor, item, root_id)
            next_governor = item
        elif item.symbol not in POS:
            next_governor = item
        else:
            return

        left = item.left or alternatives.get(item.left_id or "")
        right = item.right or alternatives.get(item.right_id or "")
        if left is not None:
            walk(left, next_governor, root_id, visited)
        if right is not None:
            walk(right, next_governor, root_id, visited)

    if forest.roots:
        for root_id in forest.roots:
            root = alternatives.get(root_id)
            if root is not None:
                walk(root, None, root_id, set())
    else:
        # Rootless parses expose local candidates only. Without a complete
        # root, no controller or shared-argument hypothesis can be promoted.
        for item in forest.alternatives:
            if item.symbol not in POS and not item.symbol.startswith("@") :
                walk(item, None, None, set())
    ordered = tuple(sorted(
        candidates.values(),
        key=lambda item: (
            item.dependent_index, item.relation, -item.score,
            item.governor_index, item.candidate_id,
        ),
    ))
    grouped: dict[tuple[int, str], list[GrammarAttachmentCandidate]] = defaultdict(list)
    for item in ordered:
        grouped[(item.dependent_index, item.relation)].append(item)
    groups = []
    for (dependent_index, relation), items in sorted(grouped.items()):
        # Preserve every governor alternative. A unique maximum score is still
        # not a calibrated probability and never commits an attachment.
        groups.append(GrammarAttachmentGroup(
            group_id=_id(
                "attachment-group", dependent_index, relation,
                tuple(item.candidate_id for item in items),
            ),
            dependent_index=dependent_index,
            relation=relation,
            candidates=tuple(items),
            status="single" if len(items) == 1 else "ambiguous",
        ))
    return GrammarAttachmentForest(
        schema="WISE.GrammarAttachmentForest.v1",
        tokens=tuple(forest.tokens),
        candidates=ordered,
        groups=tuple(groups),
        complete_parse=forest.complete,
        truncated=forest.truncated,
        top_k_pruned=forest.top_k_pruned,
        budget_exhausted=forest.budget_exhausted,
    )


def _source_indexes(
    meaning: UtteranceMeaning,
    analysis: LinguisticTransferAnalysis,
) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """Align parser token heads to exact or containing source mentions."""
    token_to_mention: dict[int, str] = {}
    token_to_predicate: dict[int, str] = {}
    token_to_entity: dict[int, str] = {}
    mention_by_id = {item.mention_id: item for item in meaning.mentions}
    predicate_by_mention = defaultdict(list)
    for predicate in meaning.predicates:
        if predicate.mention_id is not None:
            predicate_by_mention[predicate.mention_id].append(predicate.predicate_id)

    for token in analysis.tokens:
        exact = [
            item for item in meaning.mentions
            if item.start == token.start and item.end == token.end
        ]
        matches = exact or [
            item for item in meaning.mentions
            if item.start <= token.start and token.end <= item.end
        ]
        # A multiword entity profile may cover its syntactic head. Use it only
        # when exactly one source mention contains that token; never guess among
        # overlapping or nested mentions.
        if len(matches) == 1:
            mention = matches[0]
            token_to_mention[token.index] = mention.mention_id
            if mention.entity_id is not None:
                token_to_entity[token.index] = mention.entity_id
            predicates = predicate_by_mention.get(mention.mention_id, ())
            if len(predicates) == 1:
                token_to_predicate[token.index] = predicates[0]
    return token_to_mention, token_to_predicate, token_to_entity


def _markers_for(
    head_index: int,
    dependent_start: int,
    dependent_end: int,
    attachments: GrammarAttachmentForest,
    analysis: LinguisticTransferAnalysis,
    root_ids: tuple[str, ...],
) -> tuple[tuple[str | None, GrammarAttachmentCandidate], ...]:
    """Return every overt marker alternative; never select by parse score."""
    by_index = {item.index: item for item in analysis.tokens}
    choices = [
        item for item in attachments.candidates
        if item.relation == "mark"
        and item.governor_index == head_index
        and dependent_start <= item.dependent_index < dependent_end
        and bool(set(item.root_ids) & set(root_ids))
    ]
    choices.sort(key=lambda item: (
        item.dependent_index, -item.score, item.candidate_id
    ))
    return tuple(
        (
            by_index[item.dependent_index].lemma.casefold()
            if item.dependent_index in by_index else None,
            item,
        )
        for item in choices
    )


def compose_grammar_meaning(
    meaning: UtteranceMeaning,
    analysis: LinguisticTransferAnalysis,
    forest: PackedForest,
) -> GrammarCompositionResult:
    """Compose chart-derived attachment candidates into an existing meaning graph.

    All generated relations are hypothesized, source-aligned and non-executable.
    Control/raising and shared-coordinate arguments retain all eligible
    antecedent arguments. No semantic roles are inferred from grammatical labels.
    """
    if meaning.text != analysis.text:
        raise ValueError("meaning and transfer-analysis text must match exactly")
    attachments = build_grammar_attachment_forest(forest, analysis)
    token_to_mention, token_to_predicate, _token_to_entity = _source_indexes(
        meaning, analysis
    )
    tokens = {item.index: item for item in analysis.tokens}
    evidence = {item.evidence_id: item for item in meaning.evidence}
    relations = {item.relation_id: item for item in meaning.relations}
    unresolved = {item.unresolved_id: item for item in meaning.unresolved}

    relation_count = control_count = shared_count = 0

    def add_relation(
        source_id: str,
        target_id: str,
        label: str,
        relation_type: str,
        support: Iterable[str],
        token_index: int,
        detail: str,
    ) -> None:
        nonlocal relation_count
        token = tokens[token_index]
        evidence_id = _id(
            "evidence", meaning.utterance_id, source_id, target_id, label,
            tuple(sorted(set(support))), token.start, token.end,
        )
        evidence.setdefault(evidence_id, MeaningEvidence(
            evidence_id=evidence_id,
            kind="grammar_chart_composition_candidate",
            value=f"relation={label};{detail};not_committed",
            source="WISE.GrammarChartParser.v1",
            confidence=None,
            start=token.start,
            end=token.end,
            source_ref=f"utterance:{meaning.utterance_id};token:{token_index}",
        ))
        relation_id = _id(
            "relation", meaning.utterance_id, source_id, label, target_id,
            relation_type, evidence_id,
        )
        relations.setdefault(relation_id, SemanticRelation(
            relation_id=relation_id,
            source_id=source_id,
            label=label,
            target_id=target_id,
            relation_type=relation_type,
            claim_status="hypothesized",
            confidence=None,
            evidence_ids=(evidence_id,),
        ))
        relation_count += 1

    # Index function arcs to support marker, control and coordination proposals.
    by_governor: dict[int, list[GrammarAttachmentCandidate]] = defaultdict(list)
    for candidate in attachments.candidates:
        by_governor[candidate.governor_index].append(candidate)

    clause_candidates: list[GrammarAttachmentCandidate] = []
    for candidate in attachments.candidates:
        relation = candidate.relation
        base = _base_relation(relation)
        governor_predicate = token_to_predicate.get(candidate.governor_index)
        dependent_predicate = token_to_predicate.get(candidate.dependent_index)
        dependent_mention = token_to_mention.get(candidate.dependent_index)
        governor_mention = token_to_mention.get(candidate.governor_index)

        is_clause_relation = (
            relation == "acl:relcl"
            or relation == "parataxis"
            or base in {"ccomp", "xcomp", "csubj", "advcl", "acl", "conj"}
        )
        if is_clause_relation and dependent_predicate is not None:
            clause_candidates.append(candidate)
            if relation == "acl:relcl":
                if governor_mention is not None:
                    add_relation(
                        governor_mention, dependent_predicate, "acl:relcl",
                        "relative_clause_candidate",
                        (candidate.candidate_id,), candidate.dependent_index,
                        "chart_dependency=acl:relcl",
                    )
                # The antecedent is carried by the head of the acl:relcl edge.
                # A relative expression within the dependent clause is a
                # separate candidate ref, never an identity merge.
                # A relative-form token is not enough: require an explicit
                # grammatical-function attachment within the relative clause.
                # This rejects complementizer "that" and other marker-only uses.
                relative_argument_indexes = {
                    item.dependent_index
                    for item in attachments.candidates
                    if (
                        candidate.dependent_start <= item.governor_index < candidate.dependent_end
                        and item.dependent_index != candidate.dependent_index
                        and item.relation in _RELATIVE_ARGUMENTS
                        and candidate.root_ids
                        and bool(set(item.root_ids) & set(candidate.root_ids))
                    )
                }
                for token in analysis.tokens:
                    if (
                        token.index not in relative_argument_indexes
                        or token.lemma.casefold() not in _RELATIVE_WORDS
                    ):
                        continue
                    relative_mention = token_to_mention.get(token.index)
                    if governor_mention is not None and relative_mention is not None:
                        add_relation(
                            governor_mention, relative_mention, "ref",
                            "relative_reference_candidate",
                            (candidate.candidate_id,), token.index,
                            "relative_clause_antecedent_candidate;"
                            "explicit_relative_argument_attachment",
                        )
            elif base == "acl" and governor_mention is not None:
                add_relation(
                    governor_mention, dependent_predicate, relation,
                    "adnominal_clause_candidate",
                    (candidate.candidate_id,), candidate.dependent_index,
                    f"chart_dependency={relation};adnominal_clause=non_relative",
                )
            elif governor_predicate is not None:
                marker_rows = (
                    _markers_for(
                        candidate.dependent_index, candidate.dependent_start,
                        candidate.dependent_end, attachments, analysis,
                        candidate.root_ids,
                    )
                    if base == "advcl" else ()
                )
                if marker_rows:
                    # Every overt marker alternative is retained. Ambiguous
                    # markers such as "as", "since" and "while" are not forced
                    # into one causal/temporal interpretation.
                    for marker, marker_candidate in marker_rows:
                        label = marker.casefold() if marker is not None else relation
                        add_relation(
                            governor_predicate, dependent_predicate, label,
                            _marker_class(marker) if marker is not None
                            else "adverbial_subordination_candidate",
                            (candidate.candidate_id, marker_candidate.candidate_id),
                            candidate.dependent_index,
                            f"chart_dependency={relation};marker={marker or 'unresolved'}",
                        )
                else:
                    relation_type = {
                        "ccomp": "complement_clause_candidate",
                        "xcomp": "open_complement_candidate",
                        "csubj": "subject_clause_candidate",
                        "advcl": "adverbial_subordination_candidate",
                        "conj": "coordination_candidate",
                        "parataxis": "parataxis_candidate",
                    }.get(base, "clause_attachment_candidate")
                    add_relation(
                        governor_predicate, dependent_predicate, relation,
                        relation_type, (candidate.candidate_id,),
                        candidate.dependent_index,
                        f"chart_dependency={relation};marker=unresolved",
                    )

        elif relation in _MODIFIERS and governor_predicate is not None:
            if dependent_mention is not None:
                add_relation(
                    governor_predicate, dependent_mention, relation,
                    "grammatical_modifier_candidate",
                    (candidate.candidate_id,), candidate.dependent_index,
                    f"chart_dependency={relation}",
                )

    # Candidate-only control/raising subjects: xcomp dependent predicates can
    # inherit an eligible matrix subject/object, but the grammar alone cannot
    # tell subject-control from object-control or raising.
    for xcomp in (
        item for item in clause_candidates if _base_relation(item.relation) == "xcomp"
    ):
        embedded_predicate = token_to_predicate.get(xcomp.dependent_index)
        if embedded_predicate is None or not xcomp.root_ids:
            # Partial forests have no complete derivation path on which matrix
            # arguments may safely be paired with an open complement.
            continue
        for root_id in xcomp.root_ids:
            child_has_subject = any(
                item.governor_index == xcomp.dependent_index
                and _base_relation(item.relation) == "nsubj"
                and root_id in item.root_ids
                for item in attachments.candidates
            )
            if child_has_subject:
                continue
            controllers = [
                item for item in by_governor.get(xcomp.governor_index, ())
                if _base_relation(item.relation) in _ARGUMENTS
                and root_id in item.root_ids
            ]
            for controller in controllers:
                controller_mention = token_to_mention.get(controller.dependent_index)
                if controller_mention is None:
                    continue
                add_relation(
                    controller_mention, embedded_predicate, "nsubj:xsubj",
                    "control_or_raising_subject_candidate",
                    (xcomp.candidate_id, controller.candidate_id, root_id),
                    xcomp.dependent_index,
                    f"matrix_controller_relation={controller.relation};"
                    "control_vs_raising=unresolved",
                )
                control_count += 1

    # Shared argument hypotheses for coordinated predicates. If the conjunct
    # has an overt argument of the same grammatical function, retain that
    # reading and do not duplicate the parent's argument as inherited.
    for conjunct in (
        item for item in clause_candidates if _base_relation(item.relation) == "conj"
    ):
        child_predicate = token_to_predicate.get(conjunct.dependent_index)
        if child_predicate is None or not conjunct.root_ids:
            continue
        for root_id in conjunct.root_ids:
            for argument in by_governor.get(conjunct.governor_index, ()):
                inherited_role = _base_relation(argument.relation)
                if inherited_role not in _ARGUMENTS or root_id not in argument.root_ids:
                    continue
                child_has_role = any(
                    item.governor_index == conjunct.dependent_index
                    and _base_relation(item.relation) == inherited_role
                    and root_id in item.root_ids
                    for item in attachments.candidates
                )
                if child_has_role:
                    continue
                source_mention = token_to_mention.get(argument.dependent_index)
                if source_mention is None:
                    continue
                add_relation(
                    source_mention, child_predicate, f"{inherited_role}:shared",
                    "coordination_shared_argument_candidate",
                    (conjunct.candidate_id, argument.candidate_id, root_id),
                    conjunct.dependent_index,
                    f"coordination=conj;inherited_grammatical_relation={inherited_role}",
                )
                shared_count += 1

    # Preserve ambiguity as unresolved information while retaining all graph
    # edges. A highest-scoring chart path is not treated as a commitment.
    unresolved_count = 0
    for group in attachments.groups:
        if group.status != "ambiguous":
            continue
        token = tokens.get(group.dependent_index)
        if token is None:
            continue
        unresolved_id = _id(
            "unresolved-attachment", meaning.utterance_id,
            group.dependent_index, group.relation,
        )
        unresolved.setdefault(unresolved_id, UnresolvedSpan(
            unresolved_id=unresolved_id,
            surface=token.surface,
            start=token.start,
            end=token.end,
            reason=f"multiple_chart_attachment_candidates:{group.relation}",
            source=_SCHEMA,
        ))
        unresolved_count += 1

    composed = UtteranceMeaning(
        utterance_id=meaning.utterance_id,
        text=meaning.text,
        mentions=meaning.mentions,
        entities=meaning.entities,
        predicates=meaning.predicates,
        events=meaning.events,
        relations=tuple(sorted(relations.values(), key=lambda item: item.relation_id)),
        discourse_links=meaning.discourse_links,
        scope_operators=meaning.scope_operators,
        interpretation_groups=meaning.interpretation_groups,
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
        unresolved=tuple(sorted(unresolved.values(), key=lambda item: item.unresolved_id)),
    )
    return GrammarCompositionResult(
        meaning=composed,
        attachments=attachments,
        relation_count=relation_count,
        control_candidates=control_count,
        shared_argument_candidates=shared_count,
        unresolved_attachment_groups=unresolved_count,
    )



def parse_and_compose_grammar_meaning(
    parser,
    meaning: UtteranceMeaning,
    analysis: LinguisticTransferAnalysis,
) -> GrammarParseComposition:
    """Run the WISE chart parser and project its packed alternatives to meaning.

    This is the public end-to-end grammar-composition entry point. The parser
    must already be fitted on training data only. The resulting graph remains
    non-executable and candidate-only.
    """
    if meaning.text != analysis.text:
        raise ValueError("meaning and transfer-analysis text must match exactly")
    parse_transfer = getattr(parser, "parse_transfer", None)
    if not callable(parse_transfer):
        raise TypeError("parser must expose parse_transfer(analysis)")
    forest = parse_transfer(analysis)
    if not isinstance(forest, PackedForest):
        raise TypeError("parser.parse_transfer must return a PackedForest")
    composition = compose_grammar_meaning(meaning, analysis, forest)
    return GrammarParseComposition(forest=forest, composition=composition)
