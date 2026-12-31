"""Versioned, non-executable meaning graphs for WISE.

This contract represents what an utterance says before any task-planning or
execution decision. It preserves evidence, competing event readings, scope,
discourse links, and unresolved spans rather than forcing one parse.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Iterable

UTTERANCE_MEANING_SCHEMA = "WISE.UtteranceMeaning.v1"

_POLARITIES = frozenset({"positive", "negative", "unknown"})
_MODALITIES = frozenset({
    "asserted", "possible", "necessary", "intended", "counterfactual", "unknown",
})
_TENSES = frozenset({"past", "present", "future", "unspecified"})
_ASPECTS = frozenset({
    "simple", "progressive", "perfect", "perfect_progressive", "unspecified",
})
_MENTION_STATUSES = frozenset({
    "grounded", "ambiguous", "unresolved", "not_required",
})
_PREDICATE_STATUSES = frozenset({"resolved", "ambiguous", "unresolved"})
_EVENT_STATUSES = frozenset({"candidate", "selected", "unresolved"})
_GROUP_STATUSES = frozenset({"selected", "ambiguous", "unresolved"})
_OPERATOR_KINDS = frozenset({
    "negation", "modality", "quantifier", "condition", "causal",
    "temporal", "reported_speech", "focus",
})
_CLAIM_STATUSES = frozenset({"asserted", "inferred", "hypothesized", "unknown"})


def _text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _confidence(value: float | None, field: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number between 0 and 1")
    number = float(value)
    if not isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be a finite number between 0 and 1")


def _span(start: int, end: int, text: str, field: str) -> None:
    if (
        not isinstance(start, int) or isinstance(start, bool)
        or not isinstance(end, int) or isinstance(end, bool)
        or start < 0 or end < start or end > len(text)
    ):
        raise ValueError(f"{field} must satisfy 0 <= start <= end <= len(text)")


def _strings(values: Iterable[str], field: str) -> tuple[str, ...]:
    result = tuple(_text(value, field) for value in values)
    if len(set(result)) != len(result):
        raise ValueError(f"{field} values must be unique")
    return result


def _unique_by_id(values: Iterable[Any], field: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values:
        identifier = getattr(item, field)
        if identifier in result:
            raise ValueError(f"duplicate {field}: {identifier}")
        result[identifier] = item
    return result


@dataclass(frozen=True)
class MeaningEvidence:
    """Traceable support for a grounding, role, relation, or scope decision."""

    evidence_id: str
    kind: str
    value: str
    source: str
    confidence: float = 1.0
    start: int | None = None
    end: int | None = None
    source_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_id", _text(self.evidence_id, "evidence_id"))
        object.__setattr__(self, "kind", _text(self.kind, "evidence.kind"))
        object.__setattr__(self, "value", _text(self.value, "evidence.value"))
        object.__setattr__(self, "source", _text(self.source, "evidence.source"))
        _confidence(self.confidence, "evidence.confidence")
        if (self.start is None) != (self.end is None):
            raise ValueError("evidence start and end must either both be set or both be absent")
        if self.start is not None and self.end is not None:
            if (
                not isinstance(self.start, int) or isinstance(self.start, bool)
                or not isinstance(self.end, int) or isinstance(self.end, bool)
                or self.start < 0 or self.end < self.start
            ):
                raise ValueError("evidence span must satisfy 0 <= start <= end")
        if self.source_ref is not None:
            object.__setattr__(self, "source_ref", _text(self.source_ref, "evidence.source_ref"))


@dataclass(frozen=True)
class MeaningCandidate:
    """One candidate grounding or lexical interpretation."""

    candidate_id: str
    label: str
    kind: str
    source: str
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("candidate_id", "label", "kind", "source"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"candidate.{field_name}")
            )
        _confidence(self.confidence, "candidate.confidence")
        object.__setattr__(
            self, "evidence_ids", _strings(self.evidence_ids, "candidate.evidence_id")
        )


@dataclass(frozen=True)
class EntityNode:
    """A discourse entity or concept independent of any one surface mention."""

    entity_id: str
    label: str
    categories: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_id", _text(self.entity_id, "entity_id"))
        object.__setattr__(self, "label", _text(self.label, "entity.label"))
        object.__setattr__(self, "categories", _strings(self.categories, "entity.category"))
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "entity.evidence_id"))


@dataclass(frozen=True)
class MeaningMention:
    """A source span that may refer to an entity, predicate, or other expression."""

    mention_id: str
    surface: str
    start: int
    end: int
    mention_type: str = "entity"
    entity_id: str | None = None
    grounding_status: str = "unresolved"
    candidates: tuple[MeaningCandidate, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mention_id", _text(self.mention_id, "mention_id"))
        object.__setattr__(self, "surface", _text(self.surface, "mention.surface"))
        object.__setattr__(self, "mention_type", _text(self.mention_type, "mention.mention_type"))
        if self.entity_id is not None:
            object.__setattr__(self, "entity_id", _text(self.entity_id, "mention.entity_id"))
        if self.grounding_status not in _MENTION_STATUSES:
            raise ValueError("unsupported mention grounding_status")
        if self.grounding_status == "grounded" and self.entity_id is None:
            raise ValueError("grounded mentions must reference an entity")
        if self.grounding_status == "ambiguous" and len(self.candidates) < 2:
            raise ValueError("ambiguous mentions need at least two candidates")
        if self.grounding_status == "unresolved" and self.entity_id is not None:
            raise ValueError("unresolved mentions cannot assert an entity identity")
        candidate_ids = [item.candidate_id for item in self.candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("mention candidate IDs must be unique")
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "mention.evidence_id"))


@dataclass(frozen=True)
class PredicateNode:
    """A predicate anchor with its own lexical-sense uncertainty."""

    predicate_id: str
    lemma: str
    mention_id: str | None = None
    sense_candidates: tuple[MeaningCandidate, ...] = ()
    selected_sense_id: str | None = None
    status: str = "unresolved"
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicate_id", _text(self.predicate_id, "predicate_id"))
        object.__setattr__(self, "lemma", _text(self.lemma, "predicate.lemma"))
        if self.mention_id is not None:
            object.__setattr__(self, "mention_id", _text(self.mention_id, "predicate.mention_id"))
        if self.selected_sense_id is not None:
            object.__setattr__(
                self, "selected_sense_id",
                _text(self.selected_sense_id, "predicate.selected_sense_id"),
            )
        if self.status not in _PREDICATE_STATUSES:
            raise ValueError("unsupported predicate status")
        ids = [item.candidate_id for item in self.sense_candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("predicate sense candidate IDs must be unique")
        if self.selected_sense_id is not None and self.selected_sense_id not in ids:
            raise ValueError("selected sense must be present in sense_candidates")
        if self.status == "resolved" and self.selected_sense_id is None:
            raise ValueError("resolved predicates need a selected sense")
        if self.status != "resolved" and self.selected_sense_id is not None:
            raise ValueError("only resolved predicates may select a sense")
        object.__setattr__(self, "sense_candidates", tuple(self.sense_candidates))
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "predicate.evidence_id"))


@dataclass(frozen=True)
class RoleAssignment:
    """One participant's semantic role in one specific predicate event."""

    mention_id: str
    semantic_role: str
    grammatical_role: str | None = None
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mention_id", _text(self.mention_id, "role.mention_id"))
        object.__setattr__(self, "semantic_role", _text(self.semantic_role, "role.semantic_role"))
        if self.grammatical_role is not None:
            object.__setattr__(
                self, "grammatical_role",
                _text(self.grammatical_role, "role.grammatical_role"),
            )
        _confidence(self.confidence, "role.confidence")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "role.evidence_id"))


@dataclass(frozen=True)
class EventFrame:
    """A predicate with its participants and local grammatical/semantic scope."""

    event_id: str
    predicate_id: str
    participants: tuple[RoleAssignment, ...]
    tense: str = "unspecified"
    aspect: str = "unspecified"
    polarity: str = "unknown"
    modality: str = "unknown"
    claim_status: str = "unknown"
    status: str = "candidate"
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _text(self.event_id, "event_id"))
        object.__setattr__(self, "predicate_id", _text(self.predicate_id, "event.predicate_id"))
        if self.tense not in _TENSES:
            raise ValueError("unsupported event tense")
        if self.aspect not in _ASPECTS:
            raise ValueError("unsupported event aspect")
        if self.polarity not in _POLARITIES:
            raise ValueError("unsupported event polarity")
        if self.modality not in _MODALITIES:
            raise ValueError("unsupported event modality")
        if self.claim_status not in _CLAIM_STATUSES:
            raise ValueError("unsupported event claim_status")
        if self.status not in _EVENT_STATUSES:
            raise ValueError("unsupported event status")
        _confidence(self.confidence, "event.confidence")
        object.__setattr__(self, "participants", tuple(self.participants))
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "event.evidence_id"))


@dataclass(frozen=True)
class SemanticRelation:
    """A typed relation between any two meaning-graph nodes."""

    relation_id: str
    source_id: str
    label: str
    target_id: str
    relation_type: str = "semantic"
    polarity: str = "positive"
    claim_status: str = "unknown"
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("relation_id", "source_id", "label", "target_id", "relation_type"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"relation.{field_name}")
            )
        if self.polarity not in _POLARITIES:
            raise ValueError("unsupported relation polarity")
        if self.claim_status not in _CLAIM_STATUSES:
            raise ValueError("unsupported relation claim_status")
        _confidence(self.confidence, "relation.confidence")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "relation.evidence_id"))


@dataclass(frozen=True)
class DiscourseLink:
    """A cross-mention reference such as coreference or anaphora."""

    link_id: str
    source_mention_id: str
    target_mention_id: str
    relation: str = "coreference"
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("link_id", "source_mention_id", "target_mention_id", "relation"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"discourse.{field_name}")
            )
        if self.source_mention_id == self.target_mention_id:
            raise ValueError("a discourse link cannot point a mention to itself")
        _confidence(self.confidence, "discourse.confidence")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "discourse.evidence_id"))


@dataclass(frozen=True)
class ScopeOperator:
    """An operator whose scope is explicit instead of being implied by proximity."""

    operator_id: str
    kind: str
    value: str
    target_id: str
    scope_operator_id: str | None = None
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("operator_id", "kind", "value", "target_id"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"scope.{field_name}")
            )
        if self.kind not in _OPERATOR_KINDS:
            raise ValueError("unsupported scope operator kind")
        if self.scope_operator_id is not None:
            object.__setattr__(
                self, "scope_operator_id",
                _text(self.scope_operator_id, "scope.scope_operator_id"),
            )
        _confidence(self.confidence, "scope.confidence")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "scope.evidence_id"))


@dataclass(frozen=True)
class InterpretationGroup:
    """Alternative event frames for one predicate; alternatives are not collapsed."""

    group_id: str
    predicate_id: str
    event_ids: tuple[str, ...]
    status: str = "ambiguous"
    selected_event_id: str | None = None
    confidence: float | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("group_id", "predicate_id"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"group.{field_name}")
            )
        object.__setattr__(self, "event_ids", _strings(self.event_ids, "group.event_id"))
        if not self.event_ids:
            raise ValueError("interpretation groups need at least one event")
        if self.status == "ambiguous" and len(self.event_ids) < 2:
            raise ValueError("ambiguous interpretation groups need at least two events")
        if self.status not in _GROUP_STATUSES:
            raise ValueError("unsupported interpretation group status")
        if self.status == "selected":
            if self.selected_event_id not in self.event_ids:
                raise ValueError("selected groups must select one of their event_ids")
        elif self.selected_event_id is not None:
            raise ValueError("ambiguous or unresolved groups cannot select an event")
        _confidence(self.confidence, "group.confidence")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "group.evidence_id"))


@dataclass(frozen=True)
class UnresolvedSpan:
    """A text span intentionally left uninterpreted."""

    unresolved_id: str
    surface: str
    start: int
    end: int
    reason: str
    source: str = "wise"

    def __post_init__(self) -> None:
        for field_name in ("unresolved_id", "surface", "reason", "source"):
            object.__setattr__(
                self, field_name, _text(getattr(self, field_name), f"unresolved.{field_name}")
            )


@dataclass(frozen=True)
class UtteranceMeaning:
    """Complete, evidence-carrying and explicitly non-executable utterance meaning."""

    utterance_id: str
    text: str
    mentions: tuple[MeaningMention, ...] = ()
    entities: tuple[EntityNode, ...] = ()
    predicates: tuple[PredicateNode, ...] = ()
    events: tuple[EventFrame, ...] = ()
    relations: tuple[SemanticRelation, ...] = ()
    discourse_links: tuple[DiscourseLink, ...] = ()
    scope_operators: tuple[ScopeOperator, ...] = ()
    interpretation_groups: tuple[InterpretationGroup, ...] = ()
    evidence: tuple[MeaningEvidence, ...] = ()
    unresolved: tuple[UnresolvedSpan, ...] = ()
    schema: str = UTTERANCE_MEANING_SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "utterance_id", _text(self.utterance_id, "utterance_id"))
        if not isinstance(self.text, str):
            raise ValueError("utterance text must be a string")
        if self.schema != UTTERANCE_MEANING_SCHEMA:
            raise ValueError(f"unsupported utterance meaning schema: {self.schema!r}")

        collections = {
            "mentions": tuple(self.mentions),
            "entities": tuple(self.entities),
            "predicates": tuple(self.predicates),
            "events": tuple(self.events),
            "relations": tuple(self.relations),
            "discourse_links": tuple(self.discourse_links),
            "scope_operators": tuple(self.scope_operators),
            "interpretation_groups": tuple(self.interpretation_groups),
            "evidence": tuple(self.evidence),
            "unresolved": tuple(self.unresolved),
        }
        for field_name, values in collections.items():
            object.__setattr__(self, field_name, values)

        mentions = _unique_by_id(self.mentions, "mention_id")
        entities = _unique_by_id(self.entities, "entity_id")
        predicates = _unique_by_id(self.predicates, "predicate_id")
        events = _unique_by_id(self.events, "event_id")
        relations = _unique_by_id(self.relations, "relation_id")
        discourse = _unique_by_id(self.discourse_links, "link_id")
        operators = _unique_by_id(self.scope_operators, "operator_id")
        groups = _unique_by_id(self.interpretation_groups, "group_id")
        evidence = _unique_by_id(self.evidence, "evidence_id")
        unresolved = _unique_by_id(self.unresolved, "unresolved_id")

        all_ids = (
            set(mentions) | set(entities) | set(predicates) | set(events)
            | set(relations) | set(discourse) | set(operators) | set(groups)
            | set(evidence) | set(unresolved)
        )
        id_sets = [
            set(mentions), set(entities), set(predicates), set(events),
            set(relations), set(discourse), set(operators), set(groups),
            set(evidence), set(unresolved),
        ]
        if sum(map(len, id_sets)) != len(all_ids):
            raise ValueError("all meaning-graph IDs must be globally unique")

        def check_evidence_refs(owner: str, refs: Iterable[str]) -> None:
            missing = set(refs) - set(evidence)
            if missing:
                raise ValueError(f"{owner} references missing evidence IDs: {sorted(missing)}")

        for item in self.evidence:
            if item.start is not None and item.end is not None:
                _span(item.start, item.end, self.text, f"evidence[{item.evidence_id}]")
        for item in self.unresolved:
            _span(item.start, item.end, self.text, f"unresolved[{item.unresolved_id}]")
            if self.text[item.start:item.end] != item.surface:
                raise ValueError(
                    f"unresolved span {item.unresolved_id} surface does not match its source span"
                )
        for item in self.mentions:
            _span(item.start, item.end, self.text, f"mention[{item.mention_id}]")
            if self.text[item.start:item.end] != item.surface:
                raise ValueError(f"mention {item.mention_id} surface does not match its source span")
            if item.entity_id is not None and item.entity_id not in entities:
                raise ValueError(f"mention {item.mention_id} references a missing entity")
            check_evidence_refs(f"mention {item.mention_id}", item.evidence_ids)
            for candidate in item.candidates:
                check_evidence_refs(
                    f"mention candidate {candidate.candidate_id}",
                    candidate.evidence_ids,
                )
        for item in self.entities:
            check_evidence_refs(f"entity {item.entity_id}", item.evidence_ids)
        for item in self.predicates:
            if item.mention_id is not None:
                mention = mentions.get(item.mention_id)
                if mention is None:
                    raise ValueError(f"predicate {item.predicate_id} references a missing mention")
                if mention.mention_type != "predicate":
                    raise ValueError("predicate mention references must have mention_type='predicate'")
            check_evidence_refs(f"predicate {item.predicate_id}", item.evidence_ids)
            for candidate in item.sense_candidates:
                check_evidence_refs(
                    f"predicate sense candidate {candidate.candidate_id}",
                    candidate.evidence_ids,
                )
        for item in self.events:
            if item.predicate_id not in predicates:
                raise ValueError(f"event {item.event_id} references a missing predicate")
            for participant in item.participants:
                if participant.mention_id not in mentions:
                    raise ValueError(
                        f"event {item.event_id} references a missing participant mention"
                    )
                check_evidence_refs(
                    f"role {participant.semantic_role}", participant.evidence_ids
                )
            check_evidence_refs(f"event {item.event_id}", item.evidence_ids)
        meaning_node_ids = set(mentions) | set(entities) | set(predicates) | set(events)
        for item in self.relations:
            if item.source_id not in meaning_node_ids or item.target_id not in meaning_node_ids:
                raise ValueError(f"relation {item.relation_id} has an unresolved endpoint")
            check_evidence_refs(f"relation {item.relation_id}", item.evidence_ids)
        for item in self.discourse_links:
            if (
                item.source_mention_id not in mentions
                or item.target_mention_id not in mentions
            ):
                raise ValueError(f"discourse link {item.link_id} has an unresolved mention")
            check_evidence_refs(f"discourse {item.link_id}", item.evidence_ids)
        for item in self.scope_operators:
            if item.target_id not in meaning_node_ids and item.target_id not in relations:
                raise ValueError(f"scope operator {item.operator_id} has an unresolved target")
            if (
                item.scope_operator_id is not None
                and item.scope_operator_id not in operators
            ):
                raise ValueError(f"scope operator {item.operator_id} has an unresolved parent scope")
            if item.scope_operator_id == item.operator_id:
                raise ValueError("scope operator cycle detected")
            check_evidence_refs(f"scope operator {item.operator_id}", item.evidence_ids)
        for start_id in operators:
            visited: set[str] = set()
            current_id: str | None = start_id
            while current_id is not None:
                if current_id in visited:
                    raise ValueError("scope operator cycle detected")
                visited.add(current_id)
                current_id = operators[current_id].scope_operator_id
        grouped_event_ids: set[str] = set()
        for item in self.interpretation_groups:
            overlap = grouped_event_ids.intersection(item.event_ids)
            if overlap:
                raise ValueError(
                    f"event frames cannot belong to multiple interpretation groups: {sorted(overlap)}"
                )
            grouped_event_ids.update(item.event_ids)
            if item.predicate_id not in predicates:
                raise ValueError(f"interpretation group {item.group_id} has a missing predicate")
            if any(event_id not in events for event_id in item.event_ids):
                raise ValueError(f"interpretation group {item.group_id} has a missing event")
            if any(events[event_id].predicate_id != item.predicate_id for event_id in item.event_ids):
                raise ValueError("all alternatives in a group must belong to the same predicate")
            if item.status == "selected":
                chosen = events[item.selected_event_id]  # checked by InterpretationGroup
                if chosen.status != "selected":
                    raise ValueError("the selected event frame must have status='selected'")
            elif any(events[event_id].status == "selected" for event_id in item.event_ids):
                raise ValueError("unselected groups cannot contain a selected event frame")
            check_evidence_refs(f"group {item.group_id}", item.evidence_ids)
        for item in self.evidence:
            if item.start is not None and item.end is not None:
                _span(item.start, item.end, self.text, f"evidence[{item.evidence_id}]")

    @property
    def executable(self) -> bool:
        """Meaning graphs never authorize execution; a separate validated adapter is required."""
        return False

    def to_mrs(self):
        """Return an MRS-inspired projection over this graph without losing evidence."""
        from .mrs_drs_v1 import build_mrs
        return build_mrs(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready representation with tuples converted to arrays."""
        def convert(value: Any) -> Any:
            if hasattr(value, "__dataclass_fields__"):
                return convert(asdict(value))
            if isinstance(value, dict):
                return {key: convert(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [convert(item) for item in value]
            return value
        return convert(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "UtteranceMeaning":
        """Reconstruct and revalidate a meaning graph from its serialized form."""
        if not isinstance(value, dict):
            raise ValueError("utterance meaning payload must be an object")

        def candidates(items: Iterable[dict[str, Any]]) -> tuple[MeaningCandidate, ...]:
            return tuple(MeaningCandidate(**item) for item in items)

        evidence = tuple(MeaningEvidence(**item) for item in value.get("evidence", ()))
        entities = tuple(EntityNode(**item) for item in value.get("entities", ()))
        mentions = tuple(
            MeaningMention(
                **{
                    **{key: item[key] for key in (
                        "mention_id", "surface", "start", "end", "mention_type",
                        "entity_id", "grounding_status", "evidence_ids",
                    ) if key in item},
                    "candidates": candidates(item.get("candidates", ())),
                }
            )
            for item in value.get("mentions", ())
        )
        predicates = tuple(
            PredicateNode(
                **{
                    **{key: item[key] for key in (
                        "predicate_id", "lemma", "mention_id", "selected_sense_id",
                        "status", "evidence_ids",
                    ) if key in item},
                    "sense_candidates": candidates(item.get("sense_candidates", ())),
                }
            )
            for item in value.get("predicates", ())
        )
        events = tuple(
            EventFrame(
                **{
                    **{key: item[key] for key in (
                        "event_id", "predicate_id", "tense", "aspect", "polarity",
                        "modality", "claim_status", "status", "confidence", "evidence_ids",
                    ) if key in item},
                    "participants": tuple(RoleAssignment(**role) for role in item.get("participants", ())),
                }
            )
            for item in value.get("events", ())
        )
        return cls(
            utterance_id=value["utterance_id"],
            text=value["text"],
            mentions=mentions,
            entities=entities,
            predicates=predicates,
            events=events,
            relations=tuple(SemanticRelation(**item) for item in value.get("relations", ())),
            discourse_links=tuple(DiscourseLink(**item) for item in value.get("discourse_links", ())),
            scope_operators=tuple(ScopeOperator(**item) for item in value.get("scope_operators", ())),
            interpretation_groups=tuple(
                InterpretationGroup(**item)
                for item in value.get("interpretation_groups", ())
            ),
            evidence=evidence,
            unresolved=tuple(UnresolvedSpan(**item) for item in value.get("unresolved", ())),
            schema=value.get("schema", UTTERANCE_MEANING_SCHEMA),
        )
