"""Evidence-preserving MRS/DRS projections over WISE's shared meaning graphs.

This module borrows the structural principles of Minimal Recursion Semantics
(flat elementary predications with variables and explicit, underspecified
scope) and Discourse Representation Theory (referents, conditions, boxes and
accessibility). It is deliberately not an ERG MRS parser or a complete DRT
interpreter. It projects only supported WISE nodes and marks surface-derived
composition as candidate evidence.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Iterable

from .utterance_meaning_v1 import (
    MeaningEvidence,
    UtteranceMeaning,
)
from .document_meaning_v1 import DocumentMeaning

MRS_SCHEMA = "WISE.MRSProjection.v1"
DRS_SCHEMA = "WISE.DRSProjection.v1"

_CONNECTIVES = {
    "and": "coordination",
    "or": "disjunction",
    "but": "contrast",
    "because": "cause",
    "since": "cause",
    "although": "concession",
    "though": "concession",
    "if": "condition",
    "unless": "condition",
    "when": "temporal",
    "while": "temporal",
    "before": "temporal",
    "after": "temporal",
    "that": "complement",
    "who": "relative",
    "whom": "relative",
    "which": "relative",
    "whose": "relative",
}
_QUANTIFIERS = frozenset({
    "all", "every", "each", "some", "any", "no", "none", "most",
    "many", "few", "several", "both", "either", "neither",
})


def _id(kind: str, *parts: object) -> str:
    payload = "\x1f".join((kind, *(str(part) for part in parts))).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _unique(values: Iterable[str], field: str) -> tuple[str, ...]:
    result = tuple(values)
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{field} values must be non-empty strings")
    if len(result) != len(set(result)):
        raise ValueError(f"{field} values must be unique")
    return result


@dataclass(frozen=True)
class MRSVariable:
    variable_id: str
    sort: str
    source_id: str
    properties: tuple[tuple[str, str], ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.sort not in {"x", "e", "p", "h"}:
            raise ValueError("MRS variable sort must be x, e, p, or h")
        for field in ("variable_id", "source_id"):
            if not getattr(self, field).strip():
                raise ValueError(f"{field} cannot be empty")
        keys = [key for key, _ in self.properties]
        if len(keys) != len(set(keys)):
            raise ValueError("MRS variable properties must have unique names")
        object.__setattr__(self, "evidence_ids", _unique(self.evidence_ids, "variable evidence"))


@dataclass(frozen=True)
class MRSArgument:
    role: str
    value: str
    value_type: str = "variable"
    semantic_role: str | None = None
    grammatical_role: str | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.value_type not in {"variable", "handle"}:
            raise ValueError("MRS argument value_type must be variable or handle")
        if not self.role.strip() or not self.value.strip():
            raise ValueError("MRS argument role and value cannot be empty")
        object.__setattr__(self, "evidence_ids", _unique(self.evidence_ids, "argument evidence"))


@dataclass(frozen=True)
class ElementaryPredication:
    predication_id: str
    predicate: str
    label: str
    arguments: tuple[MRSArgument, ...]
    source_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    status: str = "candidate"
    claim_status: str = "unknown"

    def __post_init__(self) -> None:
        for field in ("predication_id", "predicate", "label"):
            if not getattr(self, field).strip():
                raise ValueError(f"{field} cannot be empty")
        roles = [argument.role for argument in self.arguments]
        if len(roles) != len(set(roles)):
            raise ValueError("an elementary predication cannot repeat an argument role")
        object.__setattr__(self, "source_ids", _unique(self.source_ids, "predication source"))
        object.__setattr__(self, "evidence_ids", _unique(self.evidence_ids, "predication evidence"))


@dataclass(frozen=True)
class MRSScopeCandidate:
    scope_id: str
    kind: str
    value: str
    target_id: str
    target_variable_id: str | None
    parent_scope_id: str | None
    source: str
    evidence_ids: tuple[str, ...]
    status: str = "candidate"


@dataclass(frozen=True)
class MRSCompositionLink:
    link_id: str
    relation: str
    connective: str
    left_event_id: str
    right_event_id: str
    start: int
    end: int
    evidence_ids: tuple[str, ...]
    status: str = "candidate"


@dataclass(frozen=True)
class MRSHandleConstraint:
    """A real handle constraint; none is invented by this projection."""

    constraint_id: str
    relation: str
    high_handle: str
    low_handle: str
    evidence_ids: tuple[str, ...]
    status: str = "candidate"


@dataclass(frozen=True)
class MRSRepresentation:
    utterance_id: str
    top_handle_id: str
    index_variable_id: str | None
    variables: tuple[MRSVariable, ...]
    predications: tuple[ElementaryPredication, ...]
    handle_constraints: tuple[MRSHandleConstraint, ...]
    scope_candidates: tuple[MRSScopeCandidate, ...]
    composition_links: tuple[MRSCompositionLink, ...]
    evidence: tuple[MeaningEvidence, ...]
    unresolved_ids: tuple[str, ...]
    completeness: str = "partial"
    schema: str = MRS_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MRS_SCHEMA or self.completeness != "partial":
            raise ValueError("unsupported MRS projection schema or completeness")
        variable_map = {item.variable_id: item for item in self.variables}
        variable_ids = set(variable_map)
        if len(variable_ids) != len(self.variables):
            raise ValueError("MRS variable IDs must be unique")
        evidence_ids = {item.evidence_id for item in self.evidence}
        if len(evidence_ids) != len(self.evidence):
            raise ValueError("MRS evidence IDs must be unique")
        if self.top_handle_id not in variable_ids or variable_map[self.top_handle_id].sort != "h":
            raise ValueError("MRS top handle must reference an h variable")
        if self.index_variable_id is not None and self.index_variable_id not in variable_ids:
            raise ValueError("MRS index must reference a variable")
        handles = {item.label for item in self.predications}
        for item in self.predications:
            if item.label not in variable_ids or variable_map[item.label].sort != "h":
                raise ValueError("predication label must reference an h variable")
            if set(item.evidence_ids) - evidence_ids:
                raise ValueError("predication references missing evidence")
            for argument in item.arguments:
                known = variable_ids if argument.value_type == "variable" else handles | variable_ids
                if argument.value not in known:
                    raise ValueError("predication argument references an unknown value")
                if argument.value_type == "handle" and (
                    argument.value not in variable_ids
                    or variable_map[argument.value].sort != "h"
                ):
                    raise ValueError("handle-valued arguments must reference h variables")
                if argument.value_type == "variable" and (
                    argument.value not in variable_ids
                    or variable_map[argument.value].sort == "h"
                ):
                    raise ValueError("variable-valued arguments must not reference h variables")
                if set(argument.evidence_ids) - evidence_ids:
                    raise ValueError("argument references missing evidence")
        for item in self.handle_constraints:
            if item.high_handle not in variable_ids or item.low_handle not in variable_ids:
                raise ValueError("handle constraint references an unknown handle")
            if set(item.evidence_ids) - evidence_ids:
                raise ValueError("handle constraint references missing evidence")
        scope_ids = {item.scope_id for item in self.scope_candidates}
        if len(scope_ids) != len(self.scope_candidates):
            raise ValueError("MRS scope candidate IDs must be unique")
        for item in self.scope_candidates:
            if item.target_variable_id is not None and item.target_variable_id not in variable_ids:
                raise ValueError("scope candidate references an unknown variable")
            if item.parent_scope_id is not None and item.parent_scope_id not in scope_ids:
                raise ValueError("scope candidate references an unknown parent scope")
            if set(item.evidence_ids) - evidence_ids:
                raise ValueError("scope candidate references missing evidence")
            if item.status != "candidate":
                raise ValueError("MRS scope candidates cannot be auto-selected")
        for scope_id in scope_ids:
            visited = set()
            current = scope_id
            while current is not None:
                if current in visited:
                    raise ValueError("MRS scope candidate hierarchy contains a cycle")
                visited.add(current)
                parent = next((
                    item.parent_scope_id for item in self.scope_candidates
                    if item.scope_id == current
                ), None)
                current = parent
        for item in self.composition_links:
            if set(item.evidence_ids) - evidence_ids:
                raise ValueError("composition link references missing evidence")
            if item.status != "candidate":
                raise ValueError("MRS composition links must remain candidates")

    @property
    def executable(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DRSBox:
    box_id: str
    parent_box_id: str | None
    kind: str
    source_utterance_id: str | None
    source_id: str
    status: str = "candidate"


@dataclass(frozen=True)
class DRSReferent:
    referent_id: str
    variable_id: str
    referent_type: str
    box_id: str
    source_utterance_id: str
    source_ids: tuple[str, ...]
    canonical_entity_id: str | None
    status: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class DRSCondition:
    condition_id: str
    kind: str
    box_id: str
    source_ids: tuple[str, ...]
    referent_ids: tuple[str, ...] = ()
    relation: str | None = None
    value: str | None = None
    target_box_id: str | None = None
    evidence_ids: tuple[str, ...] = ()
    status: str = "candidate"


@dataclass(frozen=True)
class DRSAccessibility:
    box_id: str
    accessible_referent_ids: tuple[str, ...]
    basis: str = "ancestor_and_prior_main_context_candidates"


@dataclass(frozen=True)
class DRSRepresentation:
    document_id: str
    root_box_id: str
    boxes: tuple[DRSBox, ...]
    referents: tuple[DRSReferent, ...]
    conditions: tuple[DRSCondition, ...]
    accessibility: tuple[DRSAccessibility, ...]
    evidence: tuple[MeaningEvidence, ...]
    schema: str = DRS_SCHEMA
    identity_resolution_enabled: bool = False

    def __post_init__(self) -> None:
        if self.schema != DRS_SCHEMA or self.identity_resolution_enabled:
            raise ValueError("unsupported DRS schema or identity-resolution policy")
        boxes = {item.box_id: item for item in self.boxes}
        refs = {item.referent_id: item for item in self.referents}
        evidence = {item.evidence_id for item in self.evidence}
        if len(boxes) != len(self.boxes) or len(refs) != len(self.referents):
            raise ValueError("DRS box and referent IDs must be unique")
        if len(evidence) != len(self.evidence):
            raise ValueError("DRS evidence IDs must be unique")
        if self.root_box_id not in boxes or boxes[self.root_box_id].parent_box_id is not None:
            raise ValueError("DRS root must be the unique parentless box")
        if sum(item.parent_box_id is None for item in self.boxes) != 1:
            raise ValueError("DRS must have exactly one root box")
        for box in self.boxes:
            if box.parent_box_id is not None and box.parent_box_id not in boxes:
                raise ValueError("DRS box references an unknown parent")
            seen = {box.box_id}
            parent = box.parent_box_id
            while parent is not None:
                if parent in seen:
                    raise ValueError("DRS box hierarchy contains a cycle")
                seen.add(parent)
                parent = boxes[parent].parent_box_id
        for ref in self.referents:
            if ref.box_id not in boxes or ref.status not in {
                "grounded", "ambiguous", "unresolved", "candidate"
            }:
                raise ValueError("DRS referent has an invalid box or status")
            if set(ref.evidence_ids) - evidence:
                raise ValueError("DRS referent references missing evidence")
        for condition in self.conditions:
            if condition.box_id not in boxes:
                raise ValueError("DRS condition references an unknown box")
            if set(condition.referent_ids) - set(refs):
                raise ValueError("DRS condition references an unknown referent")
            if condition.target_box_id is not None and condition.target_box_id not in boxes:
                raise ValueError("DRS condition references an unknown subordinate box")
            if set(condition.evidence_ids) - evidence:
                raise ValueError("DRS condition references missing evidence")
            if condition.status != "candidate":
                raise ValueError("DRS conditions must remain candidates")
        access_boxes = {item.box_id for item in self.accessibility}
        if access_boxes != set(boxes) or len(access_boxes) != len(self.accessibility):
            raise ValueError("DRS accessibility must be defined exactly once per box")
        for item in self.accessibility:
            if set(item.accessible_referent_ids) - set(refs):
                raise ValueError("DRS accessibility references an unknown referent")

    @property
    def executable(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return asdict(self)


def build_mrs(meaning: UtteranceMeaning) -> MRSRepresentation:
    """Project one WISE utterance graph into a partial MRS-style flat structure.

    Existing WISE nodes are the source of truth. Surface quantifiers and overt
    connectives add only span-backed candidate records. No RSTR/BODY handles,
    qeq constraints, lexical senses, or semantic roles are fabricated.
    """
    if not isinstance(meaning, UtteranceMeaning):
        raise TypeError("build_mrs requires an UtteranceMeaning")
    variables: dict[str, MRSVariable] = {}
    node_variables: dict[str, str] = {}
    evidence: dict[str, MeaningEvidence] = {
        item.evidence_id: item for item in meaning.evidence
    }
    predications: list[ElementaryPredication] = []
    scope_candidates: list[MRSScopeCandidate] = []
    composition_links: list[MRSCompositionLink] = []
    handle_for_source: dict[str, str] = {}

    def add_variable(source_id: str, sort: str, evidence_ids=(), properties=()) -> str:
        variable_id = _id(f"mrs-{sort}", source_id)
        candidate = MRSVariable(
            variable_id, sort, source_id, tuple(properties), tuple(sorted(set(evidence_ids)))
        )
        previous = variables.get(variable_id)
        if previous is not None and previous != candidate:
            raise ValueError("MRS variable ID collision")
        variables[variable_id] = candidate
        node_variables[source_id] = variable_id
        return variable_id

    top_handle = add_variable(meaning.utterance_id + ":top", "h")
    for entity in meaning.entities:
        add_variable(entity.entity_id, "x", entity.evidence_ids)
    for mention in meaning.mentions:
        if mention.mention_type == "predicate":
            continue
        # Only entity-like mentions receive individual variables. Adjectival,
        # adverbial, and other lexical mentions remain property-like variables.
        sort = "x" if mention.mention_type in {"entity", "pronoun", "individual"} else "p"
        if mention.entity_id is not None and sort == "x":
            node_variables[mention.mention_id] = node_variables.get(
                mention.entity_id
            ) or add_variable(mention.entity_id, "x")
        else:
            add_variable(mention.mention_id, sort, mention.evidence_ids)
    for predicate in meaning.predicates:
        add_variable(predicate.predicate_id, "p", predicate.evidence_ids)
    for event in meaning.events:
        properties = (
            ("TENSE", event.tense), ("ASPECT", event.aspect),
            ("POLARITY", event.polarity), ("MODALITY", event.modality),
            ("CLAIM_STATUS", event.claim_status),
        )
        add_variable(event.event_id, "e", event.evidence_ids, properties)

    def add_ep(
        source_id: str, predicate: str, arguments: tuple[MRSArgument, ...],
        evidence_ids=(), status="candidate", claim_status="unknown",
        label_variable_id: str | None = None,
    ) -> str:
        label = label_variable_id or add_variable(source_id + ":label", "h", evidence_ids)
        handle_for_source[source_id] = label
        ep = ElementaryPredication(
            _id("mrs-ep", source_id, predicate), predicate, label, arguments,
            (source_id,), tuple(sorted(set(evidence_ids))), status, claim_status,
        )
        predications.append(ep)
        return label

    predicates_by_id = {item.predicate_id: item for item in meaning.predicates}
    for predicate in meaning.predicates:
        pred_var = node_variables[predicate.predicate_id]
        if predicate.mention_id is not None:
            # Predicate mentions can also be clausal participants in another event.
            # Give the source mention an explicit lexical-variable mapping; event-role
            # projection below prefers its event variable when one is available.
            node_variables[predicate.mention_id] = pred_var
        add_ep(
            predicate.predicate_id, "predicate:" + predicate.lemma.casefold(),
            (MRSArgument("ARG0", pred_var),), predicate.evidence_ids,
            status=predicate.status,
        )

    event_variable_by_id = {
        item.event_id: node_variables[item.event_id] for item in meaning.events
    }
    event_by_predicate_id = {item.predicate_id: item for item in meaning.events}
    predicate_by_mention_id = {
        item.mention_id: item for item in meaning.predicates if item.mention_id is not None
    }
    for event in meaning.events:
        predicate = predicates_by_id[event.predicate_id]
        arguments = [
            MRSArgument("ARG0", event_variable_by_id[event.event_id]),
            MRSArgument("PREDICATE", node_variables[event.predicate_id]),
        ]
        for index, participant in enumerate(event.participants, 1):
            variable_id = node_variables.get(participant.mention_id)
            predicate_mention = predicate_by_mention_id.get(participant.mention_id)
            if predicate_mention is not None:
                nested_event = event_by_predicate_id.get(predicate_mention.predicate_id)
                if nested_event is not None:
                    # A clausal participant denotes the embedded event, not merely
                    # the lexical predicate token that anchors that event.
                    variable_id = event_variable_by_id[nested_event.event_id]
            if variable_id is None:
                raise ValueError("event participant has no MRS variable")
            arguments.append(MRSArgument(
                f"PARTICIPANT_{index}", variable_id,
                semantic_role=participant.semantic_role,
                grammatical_role=participant.grammatical_role,
                evidence_ids=participant.evidence_ids,
            ))
        add_ep(
            event.event_id, "event:" + predicate.lemma.casefold(),
            tuple(arguments),
            (*event.evidence_ids, *(e for p in event.participants for e in p.evidence_ids)),
            status=event.status, claim_status=event.claim_status,
        )

    for relation in meaning.relations:
        source_var = node_variables.get(relation.source_id)
        target_var = node_variables.get(relation.target_id)
        if source_var is None or target_var is None:
            continue
        add_ep(
            relation.relation_id, "relation:" + relation.label.casefold(),
            (MRSArgument("ARG0", source_var), MRSArgument("ARG1", target_var)),
            relation.evidence_ids, claim_status=relation.claim_status,
        )

    # Register every scope handle before emitting any operator EP so parent
    # handles are available regardless of source tuple ordering.
    for operator in meaning.scope_operators:
        scope_handle = add_variable(operator.operator_id + ":label", "h", operator.evidence_ids)
        node_variables[operator.operator_id] = scope_handle

    for operator in meaning.scope_operators:
        target_var = handle_for_source.get(operator.target_id)
        if target_var is None:
            target_var = node_variables.get(operator.target_id)
        parent_var = node_variables.get(operator.scope_operator_id or "")
        arguments = []
        if target_var is not None:
            arguments.append(MRSArgument(
                "SCOPE_TARGET", target_var,
                value_type="handle" if target_var in {
                    item.label for item in predications
                } else "variable",
            ))
        if parent_var is not None:
            arguments.append(MRSArgument("PARENT_SCOPE", parent_var, value_type="handle"))
        scope_predication_id = add_ep(
            operator.operator_id,
            f"scope:{operator.kind}:{operator.value.casefold()}",
            tuple(arguments), operator.evidence_ids,
            label_variable_id=node_variables[operator.operator_id],
        )
        scope_candidates.append(MRSScopeCandidate(
            scope_id=operator.operator_id, kind=operator.kind, value=operator.value,
            target_id=operator.target_id, target_variable_id=target_var,
            parent_scope_id=operator.scope_operator_id,
            source="WISE.UtteranceMeaning.v1",
            evidence_ids=operator.evidence_ids,
        ))

    # A very narrow determiner cue: the quantifier must be immediately adjacent
    # to an entity mention. It remains a candidate and is not a quantifier EP.
    seen_quantifier_targets = {
        (item.kind, item.target_id) for item in scope_candidates
    }
    entity_mentions = [item for item in meaning.mentions if item.mention_type == "entity"]
    for match in re.finditer(
        r"\b(" + "|".join(sorted(_QUANTIFIERS, key=len, reverse=True)) + r")\b",
        meaning.text, flags=re.IGNORECASE,
    ):
        cue = match.group(1).casefold()
        target = next((
            item for item in sorted(entity_mentions, key=lambda m: m.start)
            if item.start >= match.end() and not meaning.text[match.end():item.start].strip()
        ), None)
        if target is None or ("quantifier", target.mention_id) in seen_quantifier_targets:
            continue
        evidence_id = _id("mrs-quantifier-evidence", meaning.utterance_id, match.start(), match.end(), target.mention_id)
        evidence[evidence_id] = MeaningEvidence(
            evidence_id=evidence_id, kind="surface_quantifier_scope_candidate",
            value=f"quantifier={cue};target_mention={target.mention_id};not_resolved",
            source="WISE.MRSProjection.v1", confidence=None,
            start=match.start(), end=match.end(),
            source_ref=f"mention:{target.mention_id}",
        )
        scope_candidates.append(MRSScopeCandidate(
            scope_id=_id("mrs-quantifier", meaning.utterance_id, match.start(), target.mention_id),
            kind="quantifier", value=cue, target_id=target.mention_id,
            target_variable_id=node_variables.get(target.mention_id),
            parent_scope_id=None, source="surface_adjacent_quantifier_candidate",
            evidence_ids=(evidence_id,),
        ))

    # Connective-based event composition is retained only where exactly one
    # overt cue lies between two adjacent predicate anchors.
    mentions = {item.mention_id: item for item in meaning.mentions}
    ordered_events = []
    for event in meaning.events:
        predicate = predicates_by_id[event.predicate_id]
        mention = mentions.get(predicate.mention_id) if predicate.mention_id else None
        if mention is not None:
            ordered_events.append((mention.start, mention.end, event))
    ordered_events.sort(key=lambda row: (row[0], row[1], row[2].event_id))
    for left, right in zip(ordered_events, ordered_events[1:]):
        between = meaning.text[left[1]:right[0]]
        cues = list(re.finditer(
            r"\b(" + "|".join(sorted(_CONNECTIVES, key=len, reverse=True)) + r")\b",
            between, flags=re.IGNORECASE,
        ))
        if len(cues) != 1:
            continue
        cue_match = cues[0]
        cue = cue_match.group(1).casefold()
        start, end = left[1] + cue_match.start(), left[1] + cue_match.end()
        evidence_id = _id("mrs-connective-evidence", meaning.utterance_id, start, end, left[2].event_id, right[2].event_id)
        evidence[evidence_id] = MeaningEvidence(
            evidence_id=evidence_id, kind="overt_connective_composition_candidate",
            value=f"relation={_CONNECTIVES[cue]};connective={cue};not_asserted",
            source="WISE.MRSProjection.v1", confidence=None,
            start=start, end=end,
            source_ref=f"events:{left[2].event_id},{right[2].event_id}",
        )
        composition_links.append(MRSCompositionLink(
            link_id=_id("mrs-composition", left[2].event_id, right[2].event_id, cue),
            relation=_CONNECTIVES[cue], connective=cue,
            left_event_id=left[2].event_id, right_event_id=right[2].event_id,
            start=start, end=end, evidence_ids=(evidence_id,),
        ))

    index_variable = event_variable_by_id[next(iter(event_variable_by_id))] if len(event_variable_by_id) == 1 else None
    return MRSRepresentation(
        utterance_id=meaning.utterance_id, top_handle_id=top_handle,
        index_variable_id=index_variable,
        variables=tuple(sorted(variables.values(), key=lambda item: item.variable_id)),
        predications=tuple(predications), handle_constraints=(),
        scope_candidates=tuple(scope_candidates),
        composition_links=tuple(composition_links),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
        unresolved_ids=tuple(item.unresolved_id for item in meaning.unresolved),
    )


def _innermost_scope_operator(operators):
    """Return one unambiguous deepest operator in a target's scope chain."""
    items = tuple(operators)
    if not items:
        return None
    referenced_parents = {
        item.scope_operator_id for item in items
        if item.scope_operator_id is not None
    }
    leaves = [item for item in items if item.operator_id not in referenced_parents]
    return leaves[0] if len(leaves) == 1 else None


def _scope_target_span(utterance, target_id: str):
    """Resolve only the source span of an explicit operator target."""
    mention = next((item for item in utterance.mentions if item.mention_id == target_id), None)
    if mention is not None:
        return (mention.start, mention.end)
    event = next((item for item in utterance.events if item.event_id == target_id), None)
    if event is not None:
        predicate = next(
            (item for item in utterance.predicates if item.predicate_id == event.predicate_id),
            None,
        )
        mention = next((
            item for item in utterance.mentions
            if predicate is not None and predicate.mention_id == item.mention_id
        ), None)
        if mention is not None:
            return (mention.start, mention.end)
    predicate = next((item for item in utterance.predicates if item.predicate_id == target_id), None)
    if predicate is not None:
        mention = next((
            item for item in utterance.mentions
            if predicate.mention_id is not None and predicate.mention_id == item.mention_id
        ), None)
        if mention is not None:
            return (mention.start, mention.end)
    return None


def build_drs(document: DocumentMeaning) -> DRSRepresentation:
    """Build an append-only, candidate-only DRS over one WISE document graph.

    Explicitly grounded entity identities may share a variable. Unresolved and
    ambiguous mentions stay separate. Referents under quote, negation, modality,
    or quantifier candidate boxes are not exported to later utterance contexts.
    Prior main-context referents remain accessible as candidates, never as
    automatically selected antecedents.
    """
    if not isinstance(document, DocumentMeaning):
        raise TypeError("build_drs requires a DocumentMeaning")

    evidence: dict[str, MeaningEvidence] = {}
    for item in document.evidence:
        evidence[item.evidence_id] = item
    for utterance in document.utterances:
        for item in utterance.evidence:
            previous = evidence.get(item.evidence_id)
            if previous is not None and previous != item:
                raise ValueError("document and utterance evidence IDs conflict")
            evidence[item.evidence_id] = item

    boxes: dict[str, DRSBox] = {}
    conditions: list[DRSCondition] = []
    referents: dict[str, DRSReferent] = {}
    mention_ref: dict[tuple[str, str], str] = {}
    event_ref: dict[tuple[str, str], str] = {}
    paragraph_boxes: dict[str, str] = {}
    utterance_boxes: dict[str, str] = {}
    utterance_paragraphs: dict[str, str] = {}
    scope_boxes: dict[tuple[str, str], str] = {}
    scope_target_boxes: dict[tuple[str, str], str] = {}
    quote_boxes: dict[tuple[str, int, int], str] = {}
    document_offsets: dict[str, int] = {}
    cursor = 0

    root_id = _id("drs-root", document.document_id)
    boxes[root_id] = DRSBox(root_id, None, "document", None, document.document_id)
    # Paragraphs remain explicit DRS contexts, with each utterance nested
    # under its source paragraph instead of flattening document structure.
    for paragraph in document.paragraphs:
        paragraph_box_id = _id("drs-paragraph", paragraph.paragraph_id)
        paragraph_boxes[paragraph.paragraph_id] = paragraph_box_id
        boxes[paragraph_box_id] = DRSBox(
            paragraph_box_id, root_id, "paragraph_context",
            None, paragraph.paragraph_id,
        )
        for uid in paragraph.utterance_ids:
            utterance_paragraphs[uid] = paragraph.paragraph_id

    for utterance in document.utterances:
        document_offsets[utterance.utterance_id] = cursor
        box_id = _id("drs-utterance", utterance.utterance_id)
        utterance_boxes[utterance.utterance_id] = box_id
        paragraph_id = utterance_paragraphs[utterance.utterance_id]
        boxes[box_id] = DRSBox(
            box_id, paragraph_boxes[paragraph_id], "main_utterance_candidate",
            utterance.utterance_id, utterance.utterance_id,
        )
        cursor += len(utterance.text) + 1

    # Quoted speech is an embedded context, not automatically merged with the
    # narrator's discourse referents.
    for quote in document.quote_boundaries:
        offset = document_offsets[quote.utterance_id]
        local_start, local_end = quote.start - offset, quote.end - offset
        box_id = _id("drs-quote", quote.utterance_id, quote.start, quote.end)
        quote_boxes[(quote.utterance_id, local_start, local_end)] = box_id
        parent = utterance_boxes[quote.utterance_id]
        boxes[box_id] = DRSBox(
            box_id, parent, "reported_speech_scope_candidate",
            quote.utterance_id, f"quote:{quote.start}:{quote.end}",
        )
        conditions.append(DRSCondition(
            _id("drs-quote-condition", box_id), "quoted_speech_candidate",
            parent, (quote.utterance_id,), target_box_id=box_id,
            evidence_ids=quote.evidence_ids,
        ))

    # Convert both first-class WISE scope operators and narrow MRS-derived
    # determiner candidates into subordinate DRS boxes.
    operator_records: dict[tuple[str, str], tuple[str, str, str, tuple[str, ...]]] = {}
    for utterance in document.utterances:
        mrs = build_mrs(utterance)
        for item in mrs.evidence:
            evidence.setdefault(item.evidence_id, item)
        for operator in utterance.scope_operators:
            operator_records[(utterance.utterance_id, operator.operator_id)] = (
                operator.kind, operator.value, operator.target_id, operator.evidence_ids
            )
        # Surface-derived quantifier cues stay in the MRS candidate layer.
        # DRS box placement requires an explicit WISE ScopeOperator, because
        # guessing quantifier scope would incorrectly affect accessibility.

    for utterance in document.utterances:
        parent_by_scope: dict[str, str] = {}
        pending = [
            (scope_id, record) for (uid, scope_id), record in operator_records.items()
            if uid == utterance.utterance_id
        ]
        while pending:
            progressed = False
            for entry in pending[:]:
                scope_id, (kind, value, target_id, refs) = entry
                # For nested scopes, attach the child to its declared parent
                # only when that parent is already represented.
                source_operator = next((
                    item for item in utterance.scope_operators if item.operator_id == scope_id
                ), None)
                parent_operator = source_operator.scope_operator_id if source_operator else None
                if parent_operator and parent_operator not in parent_by_scope:
                    continue
                parent = parent_by_scope.get(parent_operator)
                if parent is None:
                    target_span = _scope_target_span(utterance, target_id)
                    if target_span is not None:
                        offset = document_offsets[utterance.utterance_id]
                        parent = next((
                            quote_box
                            for (uid, start, end), quote_box in quote_boxes.items()
                            if uid == utterance.utterance_id
                            and start <= target_span[0] and target_span[1] <= end
                        ), None)
                if parent is None:
                    parent = utterance_boxes[utterance.utterance_id]
                box_id = _id("drs-scope", utterance.utterance_id, scope_id)
                boxes[box_id] = DRSBox(
                    box_id, parent, f"{kind}_scope_candidate",
                    utterance.utterance_id, scope_id,
                )
                parent_by_scope[scope_id] = box_id
                scope_boxes[(utterance.utterance_id, scope_id)] = box_id
                conditions.append(DRSCondition(
                    _id("drs-scope-condition", scope_id), "scope_candidate",
                    parent, (scope_id,), relation=kind, value=value,
                    target_box_id=box_id, evidence_ids=refs,
                ))
                pending.remove(entry)
                progressed = True
            if not progressed:
                # Invalid parent chains should not deadlock the projection.
                raise ValueError("scope operator parent chain cannot be represented")

    # Resolve direct target ownership only when the operator chain has a
    # single deepest member. Independent competing scopes do not get guessed.
    for utterance in document.utterances:
        grouped_targets: dict[str, list] = {}
        for operator in utterance.scope_operators:
            grouped_targets.setdefault(operator.target_id, []).append(operator)
        for target_id, operators in grouped_targets.items():
            deepest = _innermost_scope_operator(operators)
            if deepest is not None:
                scope_target_boxes[(utterance.utterance_id, target_id)] = (
                    scope_boxes[(utterance.utterance_id, deepest.operator_id)]
                )

    # Build referents with a separate variable for every unresolved/ambiguous
    # mention. Only explicit base-graph grounding can share an entity variable.
    for utterance in document.utterances:
        offset = document_offsets[utterance.utterance_id]
        quote_ranges = [
            (start, end, box_id)
            for (uid, start, end), box_id in quote_boxes.items()
            if uid == utterance.utterance_id
        ]
        scoped_event_mentions: dict[str, list[str]] = {}
        unscoped_event_mentions: set[str] = set()
        for event in utterance.events:
            scope_ops = [
                item for item in utterance.scope_operators
                if item.target_id == event.event_id
            ]
            deepest = _innermost_scope_operator(scope_ops)
            if deepest is not None:
                for participant in event.participants:
                    scoped_event_mentions.setdefault(participant.mention_id, []).append(
                        deepest.operator_id
                    )
            else:
                unscoped_event_mentions.update(
                    participant.mention_id for participant in event.participants
                )

        for mention in utterance.mentions:
            if mention.mention_type == "predicate" or mention.mention_type == "lexical":
                continue
            quote_box = next((
                box_id for start, end, box_id in quote_ranges
                if start <= mention.start and mention.end <= end
            ), None)
            if mention.mention_id in scoped_event_mentions and mention.mention_id not in unscoped_event_mentions:
                scope_ids = tuple(dict.fromkeys(scoped_event_mentions[mention.mention_id]))
                owner_box = (
                    scope_boxes[(utterance.utterance_id, scope_ids[0])]
                    if len(scope_ids) == 1 else
                    (quote_box or utterance_boxes[utterance.utterance_id])
                )
            elif quote_box is not None:
                owner_box = quote_box
            else:
                direct_scope = scope_target_boxes.get(
                    (utterance.utterance_id, mention.mention_id)
                )
                owner_box = direct_scope or utterance_boxes[utterance.utterance_id]

            variable_id = (
                _id("drs-entity", mention.entity_id)
                if mention.entity_id is not None
                else _id("drs-mention", utterance.utterance_id, mention.mention_id)
            )
            referent_id = _id("drs-referent", utterance.utterance_id, mention.mention_id)
            status = (
                "grounded" if mention.grounding_status == "grounded"
                else "ambiguous" if mention.grounding_status == "ambiguous"
                else "unresolved" if mention.grounding_status == "unresolved"
                else "candidate"
            )
            referents[referent_id] = DRSReferent(
                referent_id, variable_id, "individual", owner_box,
                utterance.utterance_id, (mention.mention_id,),
                mention.entity_id, status, mention.evidence_ids,
            )
            mention_ref[(utterance.utterance_id, mention.mention_id)] = referent_id

        # Event variables live in the event's scope box, if any.
        for event in utterance.events:
            operators = [
                item for item in utterance.scope_operators
                if item.target_id == event.event_id
            ]
            deepest_operator = _innermost_scope_operator(operators)
            owner_box = (
                scope_boxes[(utterance.utterance_id, deepest_operator.operator_id)]
                if deepest_operator is not None else utterance_boxes[utterance.utterance_id]
            )
            predicate = next(item for item in utterance.predicates if item.predicate_id == event.predicate_id)
            predicate_mention = next((
                item for item in utterance.mentions
                if predicate.mention_id is not None and item.mention_id == predicate.mention_id
            ), None)
            if predicate_mention is not None:
                quote_box = next((
                    box_id for start, end, box_id in quote_ranges
                    if start <= predicate_mention.start and predicate_mention.end <= end
                ), None)
                if quote_box is not None and deepest_operator is None:
                    owner_box = quote_box
            ref_id = _id("drs-event-referent", utterance.utterance_id, event.event_id)
            referents[ref_id] = DRSReferent(
                ref_id, _id("drs-event", utterance.utterance_id, event.event_id),
                "event", owner_box, utterance.utterance_id, (event.event_id,),
                None, "candidate", event.evidence_ids,
            )
            event_ref[(utterance.utterance_id, event.event_id)] = ref_id

    def mention_ref_ids(uid: str, mention_ids: Iterable[str]) -> tuple[str, ...]:
        return tuple(sorted({
            mention_ref[(uid, mention_id)]
            for mention_id in mention_ids if (uid, mention_id) in mention_ref
        }))

    # Event and relation conditions preserve the existing evidence and role
    # labels. They do not turn grammatical functions into semantic roles.
    for utterance in document.utterances:
        for event in utterance.events:
            operators = [
                item for item in utterance.scope_operators
                if item.target_id == event.event_id
            ]
            operator = _innermost_scope_operator(operators)
            owner_box = (
                scope_boxes[(utterance.utterance_id, operator.operator_id)]
                if operator is not None else utterance_boxes[utterance.utterance_id]
            )
            predicate = next(item for item in utterance.predicates if item.predicate_id == event.predicate_id)
            predicate_mention = next((
                item for item in utterance.mentions
                if predicate.mention_id is not None and item.mention_id == predicate.mention_id
            ), None)
            if predicate_mention is not None and operator is None:
                offset = document_offsets[utterance.utterance_id]
                quote_box = next((
                    box_id for (uid, start, end), box_id in quote_boxes.items()
                    if uid == utterance.utterance_id
                    and start <= predicate_mention.start and predicate_mention.end <= end
                ), None)
                if quote_box is not None:
                    owner_box = quote_box
            participant_refs = mention_ref_ids(
                utterance.utterance_id,
                (item.mention_id for item in event.participants),
            )
            event_id_ref = event_ref[(utterance.utterance_id, event.event_id)]
            conditions.append(DRSCondition(
                _id("drs-event-condition", utterance.utterance_id, event.event_id),
                "event_candidate", owner_box, (event.event_id, event.predicate_id),
                (event_id_ref, *participant_refs),
                value=f"tense={event.tense};aspect={event.aspect};polarity={event.polarity};"
                      f"modality={event.modality};claim={event.claim_status}",
                evidence_ids=tuple(sorted(set(
                    (*event.evidence_ids, *(e for p in event.participants for e in p.evidence_ids))
                ))),
            ))
        for relation in utterance.relations:
            refs = mention_ref_ids(
                utterance.utterance_id,
                (relation.source_id, relation.target_id),
            )
            conditions.append(DRSCondition(
                _id("drs-relation-condition", relation.relation_id),
                "semantic_relation_candidate", utterance_boxes[utterance.utterance_id],
                (relation.relation_id, relation.source_id, relation.target_id),
                refs, relation=relation.label, value=relation.claim_status,
                evidence_ids=relation.evidence_ids,
            ))
        for unresolved in utterance.unresolved:
            conditions.append(DRSCondition(
                _id("drs-unresolved-condition", unresolved.unresolved_id),
                "unresolved_span", utterance_boxes[utterance.utterance_id],
                (unresolved.unresolved_id,), value=unresolved.reason,
            ))

    utterance_by_id = {item.utterance_id: item for item in document.utterances}
    for link in document.discourse_references:
        refs = mention_ref_ids(link.source_utterance_id, (link.source_mention_id,))
        target_refs = mention_ref_ids(link.target_utterance_id, (link.target_mention_id,))
        conditions.append(DRSCondition(
            _id("drs-discourse-link", link.link_id), "discourse_reference_candidate",
            utterance_boxes[link.source_utterance_id],
            (link.link_id, link.source_mention_id, link.target_mention_id),
            (*refs, *target_refs), relation=link.relation,
            value=f"rank={link.rank};confidence_is_heuristic={link.confidence:.6f}",
            evidence_ids=link.evidence_ids,
        ))

    clause_by_id = {item.clause_id: item for item in document.clauses}
    for clause in document.clauses:
        parent = clause_by_id.get(clause.parent_clause_id) if clause.parent_clause_id else None
        event_refs = [event_ref[(clause.utterance_id, clause.event_id)]]
        source_ids = [clause.clause_id, clause.event_id]
        if parent is not None:
            event_refs.append(event_ref[(parent.utterance_id, parent.event_id)])
            source_ids.append(parent.clause_id)
        conditions.append(DRSCondition(
            _id("drs-clause-condition", clause.clause_id),
            "clause_composition_candidate", utterance_boxes[clause.utterance_id],
            tuple(source_ids), tuple(event_refs), relation=clause.relation,
            value=f"connective={clause.connective or 'none'};not_asserted",
            evidence_ids=clause.evidence_ids,
        ))

    for act in document.speech_acts:
        conditions.append(DRSCondition(
            _id("drs-speech-act", act.utterance_id),
            "speech_act_candidate", utterance_boxes[act.utterance_id],
            (act.utterance_id,), value=act.act, evidence_ids=act.evidence_ids,
        ))

    # Classical DRT accessibility is directional: an ancestor is accessible
    # in a subordinate box, but not vice versa. Across top-level assertions,
    # only referents assigned to a prior main box enter later candidate memory.
    refs_by_box: dict[str, list[str]] = {}
    for item in referents.values():
        refs_by_box.setdefault(item.box_id, []).append(item.referent_id)
    box_by_id = boxes
    accessibility: list[DRSAccessibility] = []
    prior_main_refs: list[str] = []
    utterance_by_id = {item.utterance_id: item for item in document.utterances}
    for paragraph in document.paragraphs:
        paragraph_box = paragraph_boxes[paragraph.paragraph_id]
        accessibility.append(DRSAccessibility(
            paragraph_box, tuple(prior_main_refs),
            basis="earlier_main_context_candidates",
        ))
        for uid in paragraph.utterance_ids:
            utterance_box = utterance_boxes[uid]
            relevant_boxes = [
                item for item in boxes.values()
                if item.source_utterance_id == uid
            ]
            for box in relevant_boxes:
                ancestors = []
                parent = box.box_id
                while parent is not None:
                    ancestors.extend(refs_by_box.get(parent, ()))
                    parent = box_by_id[parent].parent_box_id
                accessible = tuple(dict.fromkeys((*prior_main_refs, *ancestors)))
                accessibility.append(DRSAccessibility(box.box_id, accessible))
            prior_main_refs.extend(refs_by_box.get(utterance_box, ()))

    accessibility.append(DRSAccessibility(root_id, ()))
    return DRSRepresentation(
        document_id=document.document_id, root_box_id=root_id,
        boxes=tuple(boxes.values()),
        referents=tuple(referents.values()),
        conditions=tuple(conditions),
        accessibility=tuple(accessibility),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
    )
