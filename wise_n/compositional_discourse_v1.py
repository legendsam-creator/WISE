"""Compact clause composition, discourse reference, and speech-act analysis.

The document layer joins independently validated UtteranceMeaning.v1 graphs.
It records evidence-backed *candidates* rather than treating ambiguous clause
attachments or pronoun antecedents as facts. Nothing in this module is
executable or grants permission to act.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
import re
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Iterable, Sequence

from .utterance_meaning_v1 import (
    MeaningEvidence,
    UtteranceMeaning,
)
from .utterance_meaning_adapter_v1 import adapt_prepared_sentences

COMPOSITIONAL_DISCOURSE_SCHEMA = "WISE.CompositionalDiscourse.v1"

_CONDITIONAL = frozenset({"if", "unless", "provided", "assuming", "suppose", "supposing"})
_CAUSAL = frozenset({"because", "since", "as"})
_CONCESSIVE = frozenset({"although", "though", "whereas"})
_TEMPORAL = frozenset({"when", "while", "before", "after", "until", "once", "whenever"})
_COMPLEMENT = frozenset({"that", "whether", "if"})
_QUESTION_COMPLEMENT_TAKERS = frozenset({
    "ask", "wonder", "know", "consider", "determine", "examine", "investigate",
    "evaluate", "assess", "verify", "check", "discover", "learn", "question",
    "test", "see", "decide", "establish", "find", "understand", "remember",
})
_BARE_COMPLEMENT_TAKERS = frozenset({
    "say", "tell", "claim", "report", "reply", "explain", "argue",
    "announce", "state", "write", "believe", "think", "know", "hope",
    "expect", "hear", "remember", "forget", "insist", "admit", "deny",
})
_GERUND_COMPLEMENT_TAKERS = frozenset({
    "begin", "start", "continue", "stop", "keep", "finish", "avoid",
    "enjoy", "consider", "practice", "resume", "quit", "admit", "deny",
    "recommend", "suggest", "like", "love", "prefer", "spend", "waste",
})
_COMPLEMENT_TAKERS = _BARE_COMPLEMENT_TAKERS | frozenset({
    "suggest", "show", "indicate", "demonstrate", "reveal", "prove",
    "imply", "ensure", "confirm", "predict", "conclude", "estimate",
    "assume", "propose", "specify", "note", "observe", "find",
    "wish", "want", "need",
})
_REPORTING = frozenset({
    "say", "tell", "ask", "wonder", "claim", "report", "reply", "explain", "argue",
    "announce", "state", "write", "believe", "think", "know", "hope", "expect",
    "hear", "see", "notice", "realize", "remember", "forget", "want", "need",
    "remark", "whisper", "shout", "yell", "mutter", "reply", "respond",
    "promise", "warn", "order", "command", "insist", "admit", "deny",
    "question", "request", "invite", "call", "name", "cite", "quote", "mention",
})
_PRONOUNS = frozenset({
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "who", "whom", "whose", "which",
    "i", "me", "my", "mine", "we", "us", "our", "ours", "you", "your", "yours",
})
_FIRST_SECOND_PERSON = frozenset({
    "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours",
})
_PERSON_PRONOUNS = frozenset({"he", "him", "his", "himself", "she", "her", "hers", "herself", "who", "whom", "whose"})
_NONPERSON_PRONOUNS = frozenset({"it", "its", "itself", "which"})
_PLURAL_PRONOUNS = frozenset({"they", "them", "their", "theirs", "themselves", "these", "those"})
_REFLEXIVE_PRONOUNS = frozenset({"himself", "herself", "itself", "themselves"})
_WH_WORDS = frozenset({"who", "whom", "whose", "what", "which", "when", "where", "why", "how"})
_AUX_QUESTION_START = frozenset({
    "am", "is", "are", "was", "were", "do", "does", "did", "have", "has",
    "had", "can", "could", "may", "might", "must", "shall", "should", "will", "would",
})
_QUOTE_PAIRS = (("\"", "\""), ("“", "”"), ("‘", "’"))
_HARD_BOUNDARIES = frozenset({".", "!", "?", ";", ":"})


def _stable_id(kind: str, *parts: object) -> str:
    payload = json.dumps(
        [kind, *parts], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"{kind}-{hashlib.sha256(payload).hexdigest()[:20]}"


def _surface(token: object, text: str) -> str:
    start, end = int(getattr(token, "start")), int(getattr(token, "end"))
    return text[start:end]


def _token_rows(tokens: Iterable[object]) -> list[object]:
    return sorted(tuple(tokens), key=lambda item: (int(item.start), int(item.index)))


def _event_token_map(meaning: UtteranceMeaning, tokens: Sequence[object]) -> dict[str, object]:
    """Map base events to their predicate token by exact source-span overlap."""
    by_id = {item.mention_id: item for item in meaning.mentions}
    predicate_by_id = {item.predicate_id: item for item in meaning.predicates}
    grouped = {event_id for group in meaning.interpretation_groups for event_id in group.event_ids}
    result: dict[str, object] = {}
    for event in meaning.events:
        if event.event_id in grouped:
            continue
        predicate = predicate_by_id.get(event.predicate_id)
        mention = by_id.get(predicate.mention_id) if predicate and predicate.mention_id else None
        if mention is None:
            continue
        matches = [
            token for token in tokens
            if int(token.start) < mention.end and int(token.end) > mention.start
        ]
        verbal_matches = [
            token for token in matches
            if str(getattr(token, "upos", "")).upper() in {"VERB", "AUX"}
        ]
        if verbal_matches:
            matches = verbal_matches
        else:
            # Clause attachments are event-to-event links. A nominal or
            # adjectival predicate span may still represent a copular meaning,
            # but it must not be used as a clause endpoint in the UD event-edge
            # benchmark.
            matches = []
        if not matches:
            # A predicate mention can occasionally be shifted by upstream
            # mention alignment or tokenization. Recover only from an exact
            # lemma match on a verbal token, and abstain when two occurrences
            # are equally plausible. This is a span-recovery path, not a
            # nearest-word guess.
            lemma = str(predicate.lemma or "").casefold()
            candidates = [
                token for token in tokens
                if str(getattr(token, "upos", "")).upper() in {"VERB", "AUX"}
                and str(getattr(token, "lemma", "")).casefold() == lemma
            ]
            if candidates:
                ranked = sorted(
                    candidates,
                    key=lambda token: (
                        abs(int(token.start) - mention.start),
                        abs(int(token.end) - mention.end),
                        int(token.index),
                    ),
                )
                if len(ranked) == 1:
                    matches = ranked
                else:
                    first_distance = abs(int(ranked[0].start) - mention.start)
                    second_distance = abs(int(ranked[1].start) - mention.start)
                    if second_distance - first_distance >= 2:
                        matches = ranked[:1]
        if matches:
            result[event.event_id] = min(
                matches,
                key=lambda token: (
                    abs(int(token.start) - mention.start) + abs(int(token.end) - mention.end),
                    int(token.index),
                ),
            )
    return result


@dataclass(frozen=True)
class ClauseLink:
    """A candidate relation between a matrix event and an embedded event."""

    link_id: str
    source_event_id: str
    target_event_id: str
    relation: str
    marker: str
    status: str = "hypothesized"
    confidence: float = 0.60
    evidence_ids: tuple[str, ...] = ()
    source_mention_id: str | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (
            self.link_id, self.source_event_id, self.target_event_id, self.relation,
        )):
            raise ValueError("clause-link identifiers and relation must be non-empty")
        if self.source_mention_id is not None and (
            not isinstance(self.source_mention_id, str)
            or not self.source_mention_id.strip()
        ):
            raise ValueError("clause-link source_mention_id must be non-empty when set")
        if self.status not in {"hypothesized", "candidate", "selected", "unresolved"}:
            raise ValueError("unsupported clause-link status")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not isfinite(float(self.confidence)) or not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("clause-link confidence must be finite and between 0 and 1")
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))


@dataclass(frozen=True)
class CoreferenceCandidate:
    """One possible antecedent for an anaphoric mention."""

    source_mention_id: str
    target_mention_id: str
    status: str
    confidence: float
    reason: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"selected", "ambiguous", "candidate", "unresolved"}:
            raise ValueError("unsupported coreference status")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not isfinite(float(self.confidence)) or not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("coreference confidence must be finite and between 0 and 1")
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))


@dataclass(frozen=True)
class SpeechActFrame:
    """Illocutionary force and epistemic status for a source or quoted span."""

    frame_id: str
    utterance_id: str
    act_type: str
    scope: str
    claim_status: str
    start: int
    end: int
    speaker_mention_id: str | None = None
    event_ids: tuple[str, ...] = ()
    confidence: float = 0.70
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.act_type not in {"statement", "question", "command", "exclamation", "unknown"}:
            raise ValueError("unsupported speech-act type")
        if self.scope not in {"outer", "quoted"}:
            raise ValueError("unsupported speech-act scope")
        if self.claim_status not in {"asserted", "hypothesized", "reported", "unknown"}:
            raise ValueError("unsupported speech-act claim status")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not isfinite(float(self.confidence)) or not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("speech-act confidence must be finite and between 0 and 1")
        object.__setattr__(self, "event_ids", tuple(self.event_ids))
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))


@dataclass(frozen=True)
class DocumentMeaning:
    """A bounded discourse graph over several utterance meaning graphs."""

    document_id: str
    utterances: tuple[UtteranceMeaning, ...]
    clause_links: tuple[ClauseLink, ...] = ()
    coreference_candidates: tuple[CoreferenceCandidate, ...] = ()
    speech_acts: tuple[SpeechActFrame, ...] = ()
    evidence: tuple[MeaningEvidence, ...] = ()
    schema: str = COMPOSITIONAL_DISCOURSE_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("document_id must be a non-empty string")
        if self.schema != COMPOSITIONAL_DISCOURSE_SCHEMA:
            raise ValueError("unsupported compositional discourse schema")
        object.__setattr__(self, "utterances", tuple(self.utterances))
        object.__setattr__(self, "clause_links", tuple(self.clause_links))
        object.__setattr__(self, "coreference_candidates", tuple(self.coreference_candidates))
        object.__setattr__(self, "speech_acts", tuple(self.speech_acts))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        utterance_ids = {item.utterance_id for item in self.utterances}
        if len(utterance_ids) != len(self.utterances):
            raise ValueError("document utterance IDs must be unique")
        event_ids = {event.event_id for item in self.utterances for event in item.events}
        mention_ids = {mention.mention_id for item in self.utterances for mention in item.mentions}
        if len(event_ids) != sum(len(item.events) for item in self.utterances):
            raise ValueError("document event IDs must be globally unique")
        if len(mention_ids) != sum(len(item.mentions) for item in self.utterances):
            raise ValueError("document mention IDs must be globally unique")
        for link in self.clause_links:
            if link.source_event_id not in event_ids or link.target_event_id not in event_ids:
                raise ValueError("clause link references an unknown event")
            if link.source_event_id == link.target_event_id:
                raise ValueError("clause link cannot connect an event to itself")
            if link.source_mention_id is not None and link.source_mention_id not in mention_ids:
                raise ValueError("clause link references an unknown nominal head mention")
        for candidate in self.coreference_candidates:
            if candidate.source_mention_id not in mention_ids or candidate.target_mention_id not in mention_ids:
                raise ValueError("coreference candidate references an unknown mention")
            if candidate.source_mention_id == candidate.target_mention_id:
                raise ValueError("coreference candidate cannot point to itself")
        all_evidence_ids = {item.evidence_id for item in self.evidence} | {
            item.evidence_id for utterance in self.utterances for item in utterance.evidence
        }
        for link in self.clause_links:
            if set(link.evidence_ids) - all_evidence_ids:
                raise ValueError("clause link references missing evidence")
        for candidate in self.coreference_candidates:
            if set(candidate.evidence_ids) - all_evidence_ids:
                raise ValueError("coreference candidate references missing evidence")
        for frame in self.speech_acts:
            if frame.utterance_id not in utterance_ids:
                raise ValueError("speech act references an unknown utterance")
            if set(frame.evidence_ids) - all_evidence_ids:
                raise ValueError("speech act references missing evidence")
            if set(frame.event_ids) - event_ids:
                raise ValueError("speech act references an unknown event")
            if not 0 <= frame.start <= frame.end <= len(
                next(item.text for item in self.utterances if item.utterance_id == frame.utterance_id)
            ):
                raise ValueError("speech-act span is outside its utterance")
            if frame.speaker_mention_id is not None and frame.speaker_mention_id not in mention_ids:
                raise ValueError("speech-act speaker references an unknown mention")

    @property
    def executable(self) -> bool:
        return False

    def to_dict(self) -> dict:
        return asdict(self)


def _entity_categories(meaning: UtteranceMeaning, mention_id: str) -> set[str]:
    mention = next(item for item in meaning.mentions if item.mention_id == mention_id)
    if mention.entity_id is None:
        return set()
    entity = next((item for item in meaning.entities if item.entity_id == mention.entity_id), None)
    if entity is None:
        return set()
    return {item.casefold() for item in entity.categories}


def _is_plural_mention(mention: object, categories: set[str]) -> bool:
    if categories.intersection({"entity_type:group", "entity_type:organisation", "entity_type:organization", "entity_type:collection"}):
        return True
    label = str(getattr(mention, "surface", "")).casefold()
    return label.endswith("s") and not label.endswith(("ss", "us", "is"))


def _compatible_antecedent(
    pronoun: str,
    antecedent: object,
    categories: set[str],
) -> tuple[bool, float, str]:
    person = any(value in categories for value in {
        "entity_type:person", "entity_type:human", "entity_type:people",
    })
    collective = any(value in categories for value in {
        "entity_type:group", "entity_type:organisation", "entity_type:organization",
        "entity_type:company", "entity_type:team", "entity_type:collection",
    })
    if pronoun in _REFLEXIVE_PRONOUNS:
        return True, 0.16, "reflexive_candidate_requires_local_binding_check"
    if pronoun in _PERSON_PRONOUNS:
        if not person:
            return False, 0.0, "person_pronoun_requires_person_evidence"
        gender = "gender:male" if pronoun in {"he", "him", "his", "himself"} else (
            "gender:female" if pronoun in {"she", "her", "hers", "herself"} else None
        )
        if gender and gender not in categories:
            return True, 0.0, "person_type_matches_but_gender_is_unverified"
        return True, 0.17, "person_category_match"
    if pronoun in _NONPERSON_PRONOUNS:
        if person:
            return False, 0.0, "it_pronoun_not_linked_to_person_without_context"
        return True, 0.23, "non_person_candidate"
    if pronoun in _PLURAL_PRONOUNS:
        if collective or _is_plural_mention(antecedent, categories):
            return True, 0.17, "plural_or_collective_candidate"
        if person:
            return True, 0.04, "person_candidate_number_unverified"
        return False, 0.0, "plural_pronoun_requires_plural_or_collective_candidate"
    if pronoun in {"this", "that", "these", "those", "which"}:
        if pronoun in {"these", "those"} and not (
            collective or _is_plural_mention(antecedent, categories)
        ):
            return False, 0.0, "plural_demonstrative_requires_plural_candidate"
        return True, 0.10, "demonstrative_reference_candidate"
    if pronoun in {"who", "whom", "whose"}:
        return person, 0.16 if person else 0.0, "relative_person_candidate"
    return False, 0.0, "not_a_resolvable_third_person_reference"


def _mention_role_families(
    meaning: UtteranceMeaning,
    mention_id: str,
) -> set[str]:
    """Summarize observed grammatical role without converting it to semantics."""
    roles = {
        (participant.grammatical_role or "").split(":", 1)[0]
        for event in meaning.events
        for participant in event.participants
        if participant.mention_id == mention_id
    }
    families = set()
    if roles.intersection({"nsubj", "csubj"}):
        families.add("subject")
    if roles.intersection({"obj", "iobj", "obl", "nmod"}):
        families.add("non_subject_argument")
    return families


def _candidate_coreference(
    utterances: Sequence[UtteranceMeaning],
) -> tuple[CoreferenceCandidate, ...]:
    rows: list[tuple[int, int, object, UtteranceMeaning]] = []
    mention_owner: dict[str, UtteranceMeaning] = {}
    for sentence_index, meaning in enumerate(utterances):
        for mention in meaning.mentions:
            rows.append((sentence_index, mention.start, mention, meaning))
            mention_owner[mention.mention_id] = meaning
    rows.sort(key=lambda item: (item[0], item[1], item[2].end, item[2].mention_id))
    candidates: list[CoreferenceCandidate] = []
    for source_position, (sentence_index, _start, pronoun_mention, source_meaning) in enumerate(rows):
        pronoun = pronoun_mention.surface.casefold().strip(".,!?;:()[]{}\"'“”‘’")
        if pronoun not in _PRONOUNS or pronoun in _FIRST_SECOND_PERSON:
            continue
        eligible = []
        source_role_families = _mention_role_families(
            source_meaning, pronoun_mention.mention_id
        )
        for prior_index, (prior_sentence, _prior_start, antecedent, antecedent_meaning) in enumerate(rows[:source_position]):
            if antecedent.mention_type == "predicate":
                continue
            antecedent_surface = antecedent.surface.casefold().strip(".,!?;:()[]{}\"'“”‘’")
            if antecedent_surface in _PRONOUNS:
                continue
            distance = sentence_index - prior_sentence
            # Keep a wider discourse candidate window to avoid turning the
            # previous three-sentence limit into a hidden recall ceiling.
            # Long-distance links remain candidates; automatic selection is
            # still restricted to recent, uniquely typed antecedents below.
            if distance > 20:
                continue
            if pronoun in _REFLEXIVE_PRONOUNS and distance != 0:
                continue
            typed_antecedent = (
                antecedent.grounding_status == "grounded"
                and antecedent.entity_id is not None
            )
            categories = (
                _entity_categories(antecedent_meaning, antecedent.mention_id)
                if typed_antecedent else set()
            )
            if typed_antecedent:
                compatible, type_bonus, reason = _compatible_antecedent(
                    pronoun, antecedent, categories
                )
                if not compatible:
                    continue
            else:
                # A corpus-aligned entity mention with no trustworthy type is
                # still a possible antecedent. Preserve it as a low-evidence
                # candidate rather than dropping it or pretending its type is
                # known. It can never trigger automatic coreference selection.
                type_bonus = 0.0
                reason = "untyped_entity_mention_candidate"
            # Recency remains useful, but a global "was once a subject"
            # bonus over-ranks unrelated discourse topics. Prefer candidates
            # whose observed grammatical argument family matches the current
            # pronoun's argument family. This is only a ranking cue: grammatical
            # roles are not semantic roles and never force a coreference link.
            recency_bonus = 0.08 if distance == 0 else (0.045 / distance)
            antecedent_role_families = _mention_role_families(
                antecedent_meaning, antecedent.mention_id
            )
            if source_role_families and antecedent_role_families:
                role_bonus = (
                    0.06
                    if source_role_families.intersection(antecedent_role_families)
                    else 0.0
                )
            else:
                # Missing role evidence stays neutral. Do not assume that an
                # unparsed mention is a subject or object.
                role_bonus = 0.0
            score = min(0.95, 0.55 + recency_bonus + role_bonus + type_bonus)
            eligible.append((
                score, antecedent, antecedent_meaning, reason, distance, prior_sentence
            ))
        if not eligible:
            continue
        # Character offsets restart at each sentence. Across a document, use
        # sentence order first, then the within-sentence position, for ties.
        eligible.sort(key=lambda item: (
            -item[0], -item[5], -item[1].start, item[1].mention_id
        ))
        best_score = eligible[0][0]
        near = [item for item in eligible if best_score - item[0] < 0.18]
        best = eligible[0]
        categories = _entity_categories(best[2], best[1].mention_id)
        gender_verified = (
            ("gender:male" in categories and pronoun in {"he", "him", "his", "himself"})
            or ("gender:female" in categories and pronoun in {"she", "her", "hers", "herself"})
        )
        safe_single_resolution = (
            best[1].grounding_status == "grounded"
            and best[1].entity_id is not None
            and best[4] <= 3
            and len(near) == 1
            and best_score >= 0.78
            and (
                pronoun in {"it", "its"}
                or gender_verified
            )
        )
        status = "selected" if safe_single_resolution else (
            "ambiguous" if len(near) > 1 else "candidate"
        )
        for score, antecedent, _owner, reason, distance, _prior_sentence in eligible[:4]:
            is_best = antecedent.mention_id == best[1].mention_id
            if safe_single_resolution:
                # Selection applies to exactly one antecedent. More distant
                # alternatives remain candidates, never inherit the selected
                # state merely because the source mention had a unique best.
                candidate_status = "selected" if is_best else "candidate"
            else:
                if status == "ambiguous" and best_score - score >= 0.18:
                    continue
                candidate_status = status
            candidates.append(CoreferenceCandidate(
                source_mention_id=pronoun_mention.mention_id,
                target_mention_id=antecedent.mention_id,
                status=candidate_status,
                confidence=round(score, 4),
                reason=(
                    "unique_typed_antecedent" if candidate_status == "selected"
                    else f"{reason};sentence_distance={distance}"
                ),
                evidence_ids=tuple(sorted(set(pronoun_mention.evidence_ids) | set(antecedent.evidence_ids))),
            ))
    return tuple(sorted(
        candidates,
        key=lambda item: (item.source_mention_id, item.status, -item.confidence, item.target_mention_id),
    ))


def _nearest_event(
    token: object,
    event_tokens: dict[str, object],
    *,
    left: bool,
) -> tuple[str, object] | None:
    token_index = int(token.index)
    matches = [
        (event_id, event_token)
        for event_id, event_token in event_tokens.items()
        if (int(event_token.index) < token_index if left else int(event_token.index) > token_index)
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: abs(int(item[1].index) - token_index),
    )


def _clause_links(
    meaning: UtteranceMeaning,
    tokens: Sequence[object],
    event_tokens: dict[str, object],
    add_evidence,
) -> list[ClauseLink]:
    links: list[ClauseLink] = []
    rows = _token_rows(tokens)
    mention_by_id = {item.mention_id: item for item in meaning.mentions}
    event_by_id = {item.event_id: item for item in meaning.events}

    token_by_index = {
        int(item.index): item for item in rows
    }
    token_by_span = {
        (int(item.start), int(item.end)): item for item in rows
    }
    incoming_dependencies: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
    for item in meaning.evidence:
        if item.kind not in {"grammatical_argument", "grammatical_clause"}:
            continue
        relation = str(item.value or "").split(";", 1)[0].casefold()
        reference = str(item.source_ref or "")
        prefix, separator, head_index_text = reference.rpartition(":head:")
        if not separator:
            continue
        try:
            governor_index = int(head_index_text)
        except ValueError:
            continue
        child_token = token_by_span.get((int(item.start), int(item.end)))
        if child_token is None or governor_index not in token_by_index:
            continue
        incoming_dependencies[int(child_token.index)].append((
            governor_index, relation, float(item.confidence or 0.0),
        ))

    verbal_events_by_token_index: dict[int, list[str]] = defaultdict(list)
    for event_id, event_token in event_tokens.items():
        if str(getattr(event_token, "upos", "")).upper() in {"VERB", "AUX"}:
            verbal_events_by_token_index[int(event_token.index)].append(event_id)

    def event_has_finite_support(event_token: object) -> bool:
        morphology = str(
            getattr(event_token, "morphology", "")
        ).casefold()
        if (
            "verbform=fin" in morphology
            or morphology in {"finite", "present", "past", "third_person_singular"}
        ):
            return True
        # A nonfinite lexical verb can still head a finite predicate phrase
        # when it is governed by a nearby auxiliary/modal ("could spend").
        # Do not cross another lexical verb, a clause marker, or punctuation.
        preceding = [
            item for item in rows
            if 0 < int(event_token.index) - int(item.index) <= 3
        ]
        for auxiliary in reversed(preceding):
            if str(getattr(auxiliary, "upos", "")).upper() == "VERB":
                break
            if str(getattr(auxiliary, "upos", "")).upper() == "AUX":
                auxiliary_morphology = str(
                    getattr(auxiliary, "morphology", "")
                ).casefold()
                auxiliary_lemma = str(
                    getattr(auxiliary, "lemma", "")
                ).casefold()
                # A modal auxiliary licenses a finite clause even when its
                # lexical complement is VerbForm=Inf. Other auxiliaries count
                # only when their morphology is finite or unspecified; an
                # explicitly infinitival AUX does not by itself prove finiteness.
                return (
                    auxiliary_lemma in {
                        "can", "could", "may", "might", "must", "shall",
                        "should", "will", "would",
                    }
                    or "verbform=fin" in auxiliary_morphology
                    or auxiliary_morphology in {
                        "unspecified", "present", "past",
                        "third_person_singular",
                    }
                )
            if str(getattr(auxiliary, "upos", "")).upper() in {
                "PUNCT", "CCONJ", "SCONJ",
            }:
                break
        return False

    def canonical_matrix_event(
        nominal_head_index: int,
        target_event_id: str,
    ) -> tuple[str, tuple[int, ...], float] | None:
        queue: list[tuple[int, tuple[int, ...], float]] = [
            (nominal_head_index, (nominal_head_index,), 1.0)
        ]
        visited: set[int] = set()
        while queue:
            current_index, path, path_confidence = queue.pop(0)
            if current_index in visited:
                continue
            visited.add(current_index)
            for event_id in sorted(verbal_events_by_token_index.get(current_index, ())):
                if event_id == target_event_id:
                    continue
                event_token = event_tokens.get(event_id)
                # Nominal ACLs are canonicalized to an event only when the
                # nominal governor reaches a lexical predicate. An auxiliary
                # without a lexical predicate (e.g. copular "are aware") is
                # not sufficient evidence for an event-to-event edge.
                if (
                    event_token is not None
                    and str(getattr(event_token, "upos", "")).upper() == "VERB"
                    and event_has_finite_support(event_token)
                ):
                    return event_id, path, path_confidence
            parents = sorted(
                incoming_dependencies.get(current_index, ()),
                key=lambda item: (-item[2], item[0], item[1]),
            )
            for parent_index, relation, confidence in parents:
                if parent_index not in visited and relation not in {"acl", "acl:relcl"}:
                    queue.append((
                        parent_index, path + (parent_index,),
                        min(path_confidence, confidence),
                    ))
        return None


    # Use explicit dependency arcs for clause relations whenever both endpoints
    # are verbal events. These links are hypotheses, but they carry stronger
    # structural evidence than proximity-only marker heuristics.
    direct_relation_map = {
        "advcl": ("adverbial_dependency_candidate", "advcl"),
        "parataxis": ("paratactic_dependency_candidate", "parataxis"),
        "csubj": ("clausal_subject_candidate", "csubj"),
    }
    direct_dependency_seen: set[tuple[str, str, str]] = set()
    for child_index, parents in incoming_dependencies.items():
        child_event_ids = verbal_events_by_token_index.get(child_index, ())
        if not child_event_ids:
            continue
        for parent_index, dependency_relation, dependency_confidence in parents:
            mapped = direct_relation_map.get(
                dependency_relation.split(":", 1)[0]
            )
            if mapped is None:
                continue
            relation_name, expected_dependency = mapped
            child_attachment_relations = {
                relation.split(":", 1)[0]
                for _head_index, relation, _confidence
                in incoming_dependencies.get(child_index, ())
            }
            # The dependent token must be the child of the same UD clause
            # relation. A VERB-looking token that is actually a case-marked
            # preposition, nominal argument, ACL modifier, xcomp or conjunct
            # is not accepted as an advcl/parataxis/csubj predicate.
            conflicting_clause_relations = {
                "acl", "advcl", "ccomp", "csubj", "parataxis", "xcomp",
            } - {expected_dependency}
            non_clause_child_roles = {
                "case", "nsubj", "obj", "iobj", "obl", "nmod",
                "amod", "advmod", "det", "compound", "conj",
            }
            if (
                expected_dependency not in child_attachment_relations
                or child_attachment_relations.intersection(
                    non_clause_child_roles | conflicting_clause_relations
                )
            ):
                continue
            parent_event_ids = verbal_events_by_token_index.get(parent_index, ())
            for parent_event_id in parent_event_ids:
                for child_event_id in child_event_ids:
                    if parent_event_id == child_event_id:
                        continue
                    key = (parent_event_id, child_event_id, relation_name)
                    if key in direct_dependency_seen or any(
                        item.source_event_id == parent_event_id
                        and item.target_event_id == child_event_id
                        and item.relation in {
                            relation_name,
                            "adverbial_clause_candidate",
                            "controlled_adverbial_participle_candidate",
                            "infinitival_complement_candidate",
                            "adverbial_infinitive_candidate",
                            "paratactic_clause_candidate",
                            "clausal_subject_candidate",
                        }
                        for item in links
                    ):
                        continue
                    child_token = token_by_index.get(child_index)
                    parent_token = token_by_index.get(parent_index)
                    if child_token is None or parent_token is None:
                        continue
                    evidence_id = add_evidence(MeaningEvidence(
                        evidence_id=_stable_id(
                            "evidence-direct-clause-dependency",
                            meaning.utterance_id,
                            parent_event_id,
                            child_event_id,
                            dependency_relation,
                            parent_index,
                            child_index,
                        ),
                        kind="direct_clause_dependency",
                        value=dependency_relation,
                        source="wise_v18_dependency_hypothesis",
                        confidence=dependency_confidence,
                        start=int(child_token.start),
                        end=int(child_token.end),
                        source_ref=f"utterance:{meaning.utterance_id}:head:{parent_index}",
                    ))
                    links.append(ClauseLink(
                        link_id=_stable_id(
                            "clause-link-direct-dependency",
                            meaning.utterance_id,
                            parent_event_id,
                            child_event_id,
                            dependency_relation,
                        ),
                        source_event_id=parent_event_id,
                        target_event_id=child_event_id,
                        relation=relation_name,
                        marker="",
                        confidence=dependency_confidence,
                        evidence_ids=(evidence_id,),
                    ))
                    direct_dependency_seen.add(key)

    def canonical_lexical_event(
        event_id: str,
    ) -> tuple[str, object] | None:
        token = event_tokens.get(event_id)
        if token is None:
            return None
        token_surface = _surface(token, meaning.text).casefold()
        token_lemma = str(getattr(token, "lemma", "")).casefold()
        auxiliary_lexemes = {
            "am", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did",
            "can", "could", "may", "might", "must", "shall", "should",
            "will", "would",
        }
        if (
            str(getattr(token, "upos", "")).upper() != "AUX"
            and token_surface not in auxiliary_lexemes
            and token_lemma not in auxiliary_lexemes
        ):
            return event_id, token
        # Auxiliary event frames are not independent clause predicates when
        # the dependency evidence links them to a lexical VERB head.
        lexical_parents = [
            (parent_index, confidence)
            for parent_index, relation, confidence
            in incoming_dependencies.get(int(token.index), ())
            if relation.split(":", 1)[0] in {"aux", "cop"}
            and str(getattr(token_by_index.get(parent_index), "upos", "")).upper()
            == "VERB"
        ]
        for parent_index, _confidence in sorted(
            lexical_parents, key=lambda item: (-item[1], item[0])
        ):
            candidates = verbal_events_by_token_index.get(parent_index, ())
            if candidates:
                return sorted(candidates)[0], token_by_index[parent_index]
        return event_id, token



    def event_has_subject_after(event_id: str, cue_token: object) -> bool | None:
        event = event_by_id.get(event_id)
        if event is None:
            return None
        subjects = [
            participant for participant in event.participants
            if (participant.grammatical_role or "").split(":", 1)[0] in {"nsubj", "csubj"}
        ]
        # No subject annotation means unavailable evidence, not evidence
        # against the clause. The caller preserves only a low-confidence
        # hypothesis in that case.
        if not subjects:
            return None
        cue_end = int(cue_token.end)
        aligned_subjects = [
            mention_by_id.get(participant.mention_id) for participant in subjects
        ]
        aligned_subjects = [item for item in aligned_subjects if item is not None]
        if not aligned_subjects:
            return None
        return any(item.start >= cue_end for item in aligned_subjects)

    def event_uses_relative_marker(event_id: str, cue_token: object) -> bool | None:
        event = event_by_id.get(event_id)
        if event is None or not event.participants:
            return None
        cue_start, cue_end = int(cue_token.start), int(cue_token.end)
        aligned_mentions = [
            mention_by_id.get(participant.mention_id)
            for participant in event.participants
        ]
        aligned_mentions = [item for item in aligned_mentions if item is not None]
        if not aligned_mentions:
            return None
        return any(
            item.start == cue_start and item.end == cue_end
            for item in aligned_mentions
        )

    def event_has_clause_initial_subject_after(event_id: str, cue_token: object) -> bool:
        event = event_by_id.get(event_id)
        if event is None:
            return False
        cue_end = int(cue_token.end)
        subjects = [
            mention_by_id.get(participant.mention_id)
            for participant in event.participants
            if (participant.grammatical_role or "").split(":", 1)[0]
            in {"nsubj", "csubj"}
        ]
        for subject in (item for item in subjects if item is not None and item.start >= cue_end):
            prefix = [
                item for item in rows
                if cue_end <= int(item.start) < subject.start
            ]
            if len(prefix) <= 6 and all(
                str(getattr(item, "upos", "")).upper()
                in {"DET", "ADJ", "NUM", "NOUN", "PROPN"}
                for item in prefix
            ):
                return True
        return False

    def event_has_subject_between(event_id: str, start: int, end: int) -> bool:
        event = event_by_id.get(event_id)
        if event is None:
            return False
        return any(
            mention is not None and start <= mention.start < end
            for mention in (
                mention_by_id.get(participant.mention_id)
                for participant in event.participants
                if (participant.grammatical_role or "").split(":", 1)[0]
                in {"nsubj", "csubj"}
            )
        )

    def event_subject_mentions(event_id: str) -> dict[str, object]:
        event = event_by_id.get(event_id)
        return {
            participant.mention_id: mention_by_id[participant.mention_id]
            for participant in (event.participants if event else ())
            if (participant.grammatical_role or "").split(":", 1)[0]
            in {"nsubj", "csubj"}
            and participant.mention_id in mention_by_id
        }

    def event_subject_ids(event_id: str) -> set[str]:
        return set(event_subject_mentions(event_id))

    for position, token in enumerate(rows):
        marker = _surface(token, meaning.text).casefold()
        upos = str(getattr(token, "upos", "")).upper()
        relation = None
        confidence = 0.60
        if marker in {"if", "unless", "provided"} and upos == "SCONJ":
            relation = "conditional_clause_candidate"
            confidence = 0.68
        elif marker in _CAUSAL and (
            upos == "SCONJ" or (marker == "as" and upos == "ADP")
        ):
            relation = "causal_clause_candidate"
        elif marker in _CONCESSIVE and upos == "SCONJ":
            relation = "concessive_clause_candidate"
        elif marker in _TEMPORAL and (
            upos == "SCONJ" or (marker in {"before", "after", "until"} and upos == "ADP")
        ):
            relation = "temporal_clause_candidate"
        elif (
            marker == "that"
            and upos in {"PRON", "DET", "SCONJ"}
            and position + 1 < len(rows)
            and _surface(rows[position + 1], meaning.text).casefold() == "is"
            and position > 0
            and _surface(rows[position - 1], meaning.text) == ":"
        ):
            # "That is" after a colon introduces a reformulation rather than
            # a nominal relative clause. Keep the relation as a hypothesis.
            relation = "paratactic_clause_candidate"
            confidence = 0.58
        elif marker == "that" and upos in {"PRON", "DET"}:
            left_for_that = _nearest_event(token, event_tokens, left=True)
            left_event_for_that = event_by_id.get(left_for_that[0]) if left_for_that else None
            left_predicate_for_that = next(
                (item for item in meaning.predicates
                 if left_event_for_that is not None
                 and item.predicate_id == left_event_for_that.predicate_id),
                None,
            )
            if (
                left_predicate_for_that is not None
                and left_predicate_for_that.lemma.casefold() in _COMPLEMENT_TAKERS
            ):
                relation = "complement_clause_candidate"
            else:
                relation = "relative_clause_candidate"
        elif marker in {"who", "whom", "whose", "which"} and upos in {"PRON", "DET"}:
            relation = "relative_clause_candidate"
        elif marker in _COMPLEMENT and upos == "SCONJ":
            relation = "complement_clause_candidate"
        elif marker in {"with", "by", "for", "in", "from", "without", "despite"} and upos == "ADP":
            following_word = next(
                (
                    _surface(item, meaning.text).casefold()
                    for item in rows[position + 1:]
                    if str(getattr(item, "upos", "")).upper() != "PUNCT"
                ),
                "",
            )
            if marker == "in" and following_word in {
                "fact", "essence", "general", "particular", "addition",
                "contrast", "terms", "short",
            }:
                continue
            relation = "adverbial_clause_candidate"
        elif marker in {"and", "but", "or", "nor", "yet"} and upos == "CCONJ":
            relation = "coordinate_clause_candidate"
        elif marker == "to" and upos in {"ADP", "PART"} and position + 1 < len(rows):
            next_position = position + 1
            while (
                next_position < len(rows)
                and str(getattr(rows[next_position], "upos", "")).upper() in {"ADV", "AUX"}
            ):
                next_position += 1
            previous_position = position - 1
            while (
                previous_position >= 0
                and str(getattr(rows[previous_position], "upos", "")).upper()
                in {"ADV", "AUX", "PART"}
            ):
                previous_position -= 1
            if (
                next_position < len(rows)
                and str(getattr(rows[next_position], "upos", "")).upper() == "VERB"
                and previous_position >= 0
                and str(getattr(rows[previous_position], "upos", "")).upper() == "VERB"
            ):
                matrix_morphology = str(
                    getattr(rows[previous_position], "morphology", "")
                ).casefold()
                matrix_is_passive_participle = (
                    "verbform=part" in matrix_morphology
                    and "voice=pass" in matrix_morphology
                )
                relation = (
                    "adverbial_infinitive_candidate"
                    if matrix_is_passive_participle
                    else "infinitival_complement_candidate"
                )
        if relation is None:
            continue

        left = _nearest_event(token, event_tokens, left=True)
        right = _nearest_event(token, event_tokens, left=False)

        # Dependency evidence distinguishes infinitival adverbial clauses
        # from open complements. When the parser explicitly labels the child
        # as advcl, do not also emit a competing xcomp hypothesis.
        if right is not None and relation in {
            "conditional_clause_candidate",
            "causal_clause_candidate",
            "concessive_clause_candidate",
            "temporal_clause_candidate",
            "adverbial_clause_candidate",
            "adverbial_infinitive_candidate",
            "infinitival_complement_candidate",
            "complement_clause_candidate",
        }:
            target_attachment_relations = {
                dependency_relation.split(":", 1)[0]
                for _parent_index, dependency_relation, _confidence
                in incoming_dependencies.get(int(right[1].index), ())
            }
            expected_target_relation = {
                "conditional_clause_candidate": "advcl",
                "causal_clause_candidate": "advcl",
                "concessive_clause_candidate": "advcl",
                "temporal_clause_candidate": "advcl",
                "adverbial_clause_candidate": "advcl",
                "adverbial_infinitive_candidate": "advcl",
                "infinitival_complement_candidate": "xcomp",
                "complement_clause_candidate": "ccomp",
            }[relation]
            conflicting_clause_relations = {
                "acl", "advcl", "ccomp", "csubj", "parataxis", "xcomp",
            } - {expected_target_relation}
            non_clause_target_roles = {
                "case", "nsubj", "obj", "iobj", "obl", "nmod",
                "amod", "advmod", "det", "compound", "conj",
            }
            if (
                target_attachment_relations
                and expected_target_relation not in target_attachment_relations
            ) or target_attachment_relations.intersection(
                non_clause_target_roles | conflicting_clause_relations
            ):
                continue
        if (
            relation == "infinitival_complement_candidate"
            and left is not None and right is not None
            and any(
                parent_index == int(left[1].index)
                and dependency_relation.split(":", 1)[0] == "advcl"
                for parent_index, dependency_relation, _confidence
                in incoming_dependencies.get(int(right[1].index), ())
            )
        ):
            continue

        # Relative clauses attach to the event that actually carries the
        # antecedent mention. The governing predicate may precede or follow
        # the relative clause ("students who arrived were examined").
        # Do not require the upstream adapter to duplicate the antecedent as
        # an argument of the embedded predicate.
        relative_antecedent_id = None
        if relation == "relative_clause_candidate" and right is not None:
            lexical_target = canonical_lexical_event(right[0])
            if lexical_target is None:
                continue
            right = lexical_target
            antecedents = [
                mention for mention in meaning.mentions
                if mention.mention_type != "predicate"
                and mention.end <= int(token.start)
                and token.start - mention.end <= 20
                and mention.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’") not in _PRONOUNS
            ]
            antecedent_events = []
            for antecedent in antecedents:
                head_start = (
                    antecedent.head_start
                    if antecedent.head_start is not None else antecedent.start
                )
                head_end = (
                    antecedent.head_end
                    if antecedent.head_end is not None else antecedent.end
                )
                head_token = token_by_span.get((int(head_start), int(head_end)))
                if head_token is None:
                    continue
                canonical = canonical_matrix_event(
                    int(head_token.index), right[0]
                )
                if canonical is not None:
                    matrix_id, _path, path_confidence = canonical
                    matrix_token = event_tokens[matrix_id]
                else:
                    # Overt relative markers can still be anchored by an
                    # explicit event participant projection when dependency
                    # governor evidence is unavailable. This is not a
                    # proximity-only fallback: the exact nominal antecedent
                    # must be a recorded argument of the candidate matrix
                    # event, and the event predicate cannot lie inside the NP.
                    supported = []
                    for candidate_id, candidate_token in event_tokens.items():
                        candidate_event = event_by_id.get(candidate_id)
                        if (
                            candidate_id == right[0]
                            or candidate_event is None
                            or str(getattr(candidate_token, "upos", "")).upper() == "AUX"
                            or int(antecedent.start) <= int(candidate_token.start) < int(antecedent.end)
                        ):
                            continue
                        roles = [
                            (participant.grammatical_role or "").split(":", 1)[0]
                            for participant in candidate_event.participants
                            if participant.mention_id == antecedent.mention_id
                        ]
                        if not roles:
                            continue
                        role_priority = min(
                            0 if role in {"nsubj", "csubj", "obj"} else
                            1 if role in {"iobj", "nmod"} else 2
                            for role in roles
                        )
                        supported.append((
                            role_priority,
                            abs(int(candidate_token.start) - int(antecedent.start)),
                            int(candidate_token.index),
                            candidate_id,
                            candidate_token,
                        ))
                    if not supported:
                        continue
                    (
                        _role_priority, _distance, _index,
                        matrix_id, matrix_token,
                    ) = min(supported, key=lambda item: item[:3])
                    path_confidence = 0.56
                if (
                    int(antecedent.start) <= int(matrix_token.start)
                    and int(matrix_token.end) <= int(antecedent.end)
                ):
                    continue
                antecedent_events.append((
                    -path_confidence,
                    int(token.start) - int(antecedent.end),
                    abs(int(matrix_token.start) - int(antecedent.start)),
                    int(matrix_token.index),
                    matrix_id,
                    matrix_token,
                    antecedent.mention_id,
                ))
            if antecedent_events:
                (
                    _path_score, _marker_distance, _predicate_distance, _index,
                    matrix_id, matrix_token, relative_antecedent_id,
                ) = min(antecedent_events, key=lambda item: item[:4])
                left = (matrix_id, matrix_token)
            else:
                # Without a recoverable nominal-governor path, do not invent
                # an event endpoint from simple left/right proximity.
                continue
        if relation == "complement_clause_candidate" and right is not None:
            if event_has_subject_after(right[0], token) is not True:
                later = sorted(
                    (
                        (event_id, event_token)
                        for event_id, event_token in event_tokens.items()
                        if int(event_token.index) > int(token.index)
                        and event_id != right[0]
                        and event_has_subject_after(event_id, token) is True
                    ),
                    key=lambda item: int(item[1].index),
                )
                if later:
                    right = later[0]
        if marker == "if" and left is not None:
            left_event = next((event for event in meaning.events if event.event_id == left[0]), None)
            left_predicate = next(
                (item for item in meaning.predicates if left_event and item.predicate_id == left_event.predicate_id),
                None,
            )
            if left_predicate is not None and left_predicate.lemma.casefold() in _REPORTING:
                relation = "embedded_polar_question_candidate"
        if left is None or right is None:
            # Fronted adverbial and relative clauses can precede the matrix
            # predicate. For prepositional clauses, use an overt matrix subject
            # after the subordinate predicate or after its closing comma;
            # do not assume the next event is necessarily the matrix event.
            if relation == "relative_clause_candidate" or marker in _CONDITIONAL | _CAUSAL | _CONCESSIVE | _TEMPORAL:
                following = sorted(
                    [
                        (event_id, event_token)
                        for event_id, event_token in event_tokens.items()
                        if int(event_token.index) > int(token.index)
                    ],
                    key=lambda item: int(item[1].index),
                )
                if len(following) >= 2:
                    target, source = following[0], following[1]
                    left, right = source, target
            elif relation == "adverbial_clause_candidate":
                following = sorted(
                    [
                        (event_id, event_token)
                        for event_id, event_token in event_tokens.items()
                        if int(event_token.index) > int(token.index)
                    ],
                    key=lambda item: int(item[1].index),
                )
                if len(following) >= 2:
                    target = following[0]
                    source = None
                    commas = [
                        item for item in rows
                        if int(item.start) >= int(target[1].end)
                        and _surface(item, meaning.text) == ","
                    ]
                    if commas:
                        comma = min(commas, key=lambda item: int(item.start))
                        source = next(
                            (
                                candidate for candidate in following[1:]
                                if int(candidate[1].start) > int(comma.end)
                                and event_has_subject_between(
                                    candidate[0], int(comma.end), int(candidate[1].start)
                                )
                            ),
                            None,
                        )
                    if source is None:
                        source = next(
                            (
                                candidate for candidate in following[1:]
                                if event_has_subject_between(
                                    candidate[0], int(target[1].end), int(candidate[1].start)
                                )
                            ),
                            None,
                        )
                    if source is not None:
                        left, right = source, target
        if left is None or right is None:
            continue

        participant_evidence_kind = None
        participant_evidence_value = ""
        if relation in {
            "infinitival_complement_candidate",
            "adverbial_infinitive_candidate",
        }:
            target_upos = str(getattr(right[1], "upos", "")).upper()
            target_morphology = str(getattr(right[1], "morphology", "")).casefold()
            target_surface = _surface(right[1], meaning.text).casefold()
            has_participial_form = (
                "verbform=part" in target_morphology
                or "part" in target_morphology
                or "gerund" in target_morphology
                or (
                    target_surface.endswith(("ed", "ing", "en"))
                    and "verbform=inf" not in target_morphology
                )
            )
            has_auxiliary_support = any(
                str(getattr(item, "upos", "")).upper() == "AUX"
                and _surface(item, meaning.text).casefold() in {"be", "been", "being", "have", "has", "had"}
                and int(token.index) < int(item.index) < int(right[1].index)
                for item in rows
            )
            if target_upos not in {"VERB", "AUX"} or (
                has_participial_form and not has_auxiliary_support
            ):
                continue
            if relation == "adverbial_infinitive_candidate":
                matrix_event = event_by_id.get(left[0])
                target_event = event_by_id.get(right[0])
                matrix_roles = {
                    (item.grammatical_role or "").split(":", 1)[0]
                    for item in (matrix_event.participants if matrix_event else ())
                }
                target_roles = {
                    (item.grammatical_role or "").split(":", 1)[0]
                    for item in (target_event.participants if target_event else ())
                }
                if "nsubj" not in matrix_roles or not target_roles.intersection({"obj", "iobj"}):
                    continue
                participant_evidence_kind = "passive_matrix_purpose_infinitive"
                participant_evidence_value = "matrix-subject-and-embedded-object"

        if marker == "as" and upos == "ADP":
            if not event_has_clause_initial_subject_after(right[0], token):
                continue

        if relation == "adverbial_clause_candidate" and marker in {
            "with", "by", "for", "in", "from", "without", "despite"
        }:
            target_surface = _surface(right[1], meaning.text).casefold()
            target_morphology = str(
                getattr(right[1], "morphology", "")
            ).casefold()
            explicit_finite_or_infinitive = (
                "verbform=fin" in target_morphology
                or "verbform=inf" in target_morphology
                or target_morphology in {
                    "finite", "present", "past", "third_person_singular",
                }
            )
            gerund_or_participle = (
                str(getattr(right[1], "upos", "")).upper() == "VERB"
                and (
                    "verbform=part" in target_morphology
                    or "verbform=ger" in target_morphology
                    or "gerund" in target_morphology
                    or (
                        not explicit_finite_or_infinitive
                        and target_morphology in {"", "unspecified"}
                        and target_surface.endswith("ing")
                    )
                )
            )
            # A nominal inside a prepositional noun phrase is not an
            # embedded clause subject ("in the absence of continued practice").
            # Accept a local token subject only when it directly precedes the
            # predicate and no second preposition intervenes.
            local_subject_tokens = [
                item for item in rows
                if int(token.end) <= int(item.start) < int(right[1].start)
                and str(getattr(item, "upos", "")).upper() in {"NOUN", "PROPN", "PRON"}
                and _surface(item, meaning.text).casefold()
                not in {"who", "whom", "whose", "which", "that"}
                and sum(
                    1 for other in rows
                    if int(item.index) < int(other.index) < int(right[1].index)
                ) <= 3
                and any(
                    str(getattr(prefix, "upos", "")).upper() in {"DET", "ADJ", "NUM"}
                    for prefix in rows
                    if int(token.index) < int(prefix.index) < int(item.index)
                )
                and not any(
                    str(getattr(other, "upos", "")).upper() == "ADP"
                    for other in rows
                    if int(item.index) < int(other.index) < int(right[1].index)
                )
            ]
            local_subject_token = bool(local_subject_tokens)
            purpose_infinitive = (
                marker == "in"
                and any(
                    _surface(item, meaning.text).casefold() == "order"
                    and int(item.start) >= int(token.end)
                    and int(item.end) < int(right[1].start)
                    for item in rows
                )
                and any(
                    _surface(item, meaning.text).casefold() == "to"
                    and int(item.start) >= int(token.end)
                    and int(item.end) < int(right[1].start)
                    for item in rows
                )
            )
            target_subject_mentions = {
                mention_id: mention
                for mention_id, mention in event_subject_mentions(right[0]).items()
                if int(token.end) <= mention.start < int(right[1].start)
            }
            inherited_subject_ids = (
                event_subject_ids(left[0]).intersection(event_subject_ids(right[0]))
            )
            inherited_subject = bool(inherited_subject_ids)
            controlled_matrix_subject = (
                int(left[1].index) > int(right[1].index)
                and event_has_subject_between(
                    left[0], int(right[1].end), int(left[1].start)
                )
            )
            postposed_controlled_gerund = (
                marker in {"by", "without"}
                and int(left[1].index) < int(token.index) < int(right[1].index)
                and bool(event_subject_ids(left[0]))
                and not event_subject_ids(right[0])
            )
            if not (gerund_or_participle or purpose_infinitive) or not (
                target_subject_mentions or local_subject_token or inherited_subject
                or controlled_matrix_subject or postposed_controlled_gerund
            ):
                continue
            if target_subject_mentions:
                participant_evidence_kind = "explicit_embedded_subject"
                participant_evidence_value = ",".join(sorted(target_subject_mentions))
                confidence = min(0.64, max(confidence, 0.54))
            elif inherited_subject:
                participant_evidence_kind = "shared_subject_control"
                participant_evidence_value = ",".join(sorted(inherited_subject_ids))
                confidence = min(0.56, max(confidence, 0.50))
            elif controlled_matrix_subject or postposed_controlled_gerund:
                participant_evidence_kind = "controlled_matrix_subject"
                participant_evidence_value = "matrix-subject-control"
                confidence = min(confidence, 0.46)
            else:
                participant_evidence_kind = "local_nominal_subject_candidate"
                participant_evidence_value = "unresolved-local-subject"
                confidence = min(confidence, 0.44)

        if marker == "whether":
            left_event = event_by_id.get(left[0])
            left_predicate = next(
                (
                    item for item in meaning.predicates
                    if left_event is not None and item.predicate_id == left_event.predicate_id
                ),
                None,
            )
            if (
                left_predicate is None
                or left_predicate.lemma.casefold() not in _QUESTION_COMPLEMENT_TAKERS
            ):
                continue

        if relation == "relative_clause_candidate":
            if left is None or right is None or left[0] == right[0]:
                continue
            antecedent = mention_by_id.get(relative_antecedent_id or "")
            embedded_event = event_by_id.get(right[0])
            has_antecedent_gap = bool(
                antecedent is not None and embedded_event is not None
                and any(
                    participant.mention_id == antecedent.mention_id
                    for participant in embedded_event.participants
                )
            )
            marker_is_argument = event_uses_relative_marker(right[0], token) is True
            matrix_anchors_antecedent = bool(
                antecedent is not None
                and any(
                    participant.mention_id == antecedent.mention_id
                    for participant in (event_by_id.get(left[0]).participants if event_by_id.get(left[0]) else ())
                )
            )
            if not (has_antecedent_gap or marker_is_argument or matrix_anchors_antecedent):
                continue
            confidence = min(confidence, 0.56 if matrix_anchors_antecedent else 0.58)
        elif relation not in {
            "coordinate_clause_candidate",
            "infinitival_complement_candidate",
            "adverbial_infinitive_candidate",
        }:
            # A causal/temporal/complement clause should have a subject after
            # its connector. This rejects nominal phrases such as "because of
            # the storm" and "after the meeting" when a later matrix event is
            # the only event to the right.
            subordinate_subject = event_has_subject_after(right[0], token)
            if subordinate_subject is not True:
                continue

        # Coordination markers also link clauses, not just objects. Require
        # explicit subjects or a documented shared-subject inheritance.
        if relation == "complement_clause_candidate":
            # A finite complement needs its own recoverable subject. This
            # prevents "suggest that, despite the difficulties in acquiring…"
            # from binding the matrix verb to an ACL participle inside the
            # intervening prepositional phrase.
            if event_has_subject_after(right[0], token) is not True:
                continue

        if relation == "coordinate_clause_candidate":
            # Both endpoints must be event predicates with at least one
            # clause-level argument. Keep the gate permissive enough to cover
            # adjunct-fronted coordination ("and in August 1799 entered"),
            # but reject nominal lists followed by an infinitival modifier
            # ("students and specialists to discuss").
            if (
                str(getattr(left[1], "upos", "")).upper() not in {"VERB", "AUX"}
                or str(getattr(right[1], "upos", "")).upper() not in {"VERB", "AUX"}
            ):
                continue
            between_right = [
                item for item in rows
                if int(token.index) < int(item.index) < int(right[1].index)
            ]
            # A subordinate marker after the coordinator starts a new clause;
            # the nearest event on its far side must not be linked to the
            # unrelated event on the near side.
            if any(
                str(getattr(item, "upos", "")).upper() == "SCONJ"
                for item in between_right
            ):
                continue
            if any(
                str(getattr(item, "upos", "")).upper() == "ADP"
                and _surface(item, meaning.text).casefold() == "to"
                for item in between_right
            ):
                continue
            # A participial modifier inside the final noun phrase of an
            # "A, B, or Noun + PP + participle" list is not a coordinated
            # clause. Require explicit participial morphology and the local
            # noun-phrase shape; do not apply this to ordinary finite clauses
            # or fronted adjuncts such as "and in August left".
            target_morphology = str(getattr(right[1], "morphology", "")).casefold()
            target_surface = _surface(right[1], meaning.text).casefold()
            has_participial_form = (
                "verbform=part" in target_morphology
                or target_surface.endswith(("ed", "ing", "en"))
            )
            if has_participial_form:
                after_marker = [
                    item for item in between_right
                    if str(getattr(item, "upos", "")).upper() not in {"DET", "ADV", "NUM"}
                ]
                first_after_marker = after_marker[0] if after_marker else None
                first_is_nominal = (
                    first_after_marker is not None
                    and str(getattr(first_after_marker, "upos", "")).upper()
                    in {"NOUN", "PROPN"}
                )
                adpositions_after_head = [
                    item for item in after_marker[1:]
                    if str(getattr(item, "upos", "")).upper() == "ADP"
                ] if first_is_nominal else []
                has_prior_list_comma = any(
                    str(getattr(item, "upos", "")).upper() == "PUNCT"
                    and _surface(item, meaning.text) == ","
                    and int(left[1].index) < int(item.index) < int(token.index)
                    for item in rows
                )
                if (
                    has_prior_list_comma
                    and first_is_nominal
                    and adpositions_after_head
                ):
                    continue
            left_subject_mentions = event_subject_mentions(left[0])
            right_subject_mentions = event_subject_mentions(right[0])
            left_subjects = set(left_subject_mentions)
            right_subjects = set(right_subject_mentions)
            shared_subjects = left_subjects.intersection(right_subjects)
            shared_subject_supported = any(
                mention.start < int(token.start)
                and mention.end <= int(right[1].start)
                for mention_id, mention in left_subject_mentions.items()
                if mention_id in shared_subjects
            )
            independent_subject_supported = (
                any(
                    mention.end <= int(token.start)
                    for mention in left_subject_mentions.values()
                )
                and any(
                    int(token.end) <= mention.start < int(right[1].start)
                    for mention in right_subject_mentions.values()
                )
            )
            # A subordinate marker between the left event and coordinator
            # means the nearest left event may belong to a different clause.
            # Do not coordinate across that boundary merely because two event
            # frames happen to be nearest in token order.
            between_left = [
                item for item in rows
                if int(left[1].end) <= int(item.start) < int(token.start)
            ]
            if any(
                str(getattr(item, "upos", "")).upper() == "SCONJ"
                for item in between_left
            ):
                continue
            def has_clause_argument(event_id: str) -> bool:
                event = event_by_id.get(event_id)
                return bool(event and any(
                    (participant.grammatical_role or "").split(":", 1)[0]
                    in {"nsubj", "csubj", "obj"}
                    for participant in event.participants
                ))
            # Distinct overt subjects are strong clause evidence even when
            # local morphology is uncertain. Shared-subject coordination is
            # more ambiguous, so require finite support on both predicates.
            # With no recoverable subject pattern, retain only a low-confidence
            # hypothesis when both event endpoints are finite.
            left_finite = event_has_finite_support(left[1])
            right_finite = event_has_finite_support(right[1])
            if not (has_clause_argument(left[0]) and has_clause_argument(right[0])):
                continue
            if independent_subject_supported:
                confidence = min(0.82, confidence + 0.12)
            elif shared_subject_supported:
                if not (left_finite and right_finite):
                    continue
                confidence = min(0.88, confidence + 0.18)
            elif left_finite and right_finite:
                confidence = min(confidence, 0.42)
            else:
                continue

        # Do not create an attachment across a hard punctuation boundary.
        lo, hi = sorted((int(left[1].index), int(right[1].index)))
        between = rows[
            next((i for i, item in enumerate(rows) if int(item.index) == lo), 0):
            next((i for i, item in enumerate(rows) if int(item.index) == hi), len(rows))
        ]
        if any(
            str(getattr(item, "upos", "")).upper() == "PUNCT"
            and _surface(item, meaning.text) in _HARD_BOUNDARIES
            for item in between
        ):
            continue
        source_event, target_event = left[0], right[0]
        if source_event == target_event:
            continue
        if relation in {"conditional_clause_candidate", "causal_clause_candidate", "concessive_clause_candidate", "temporal_clause_candidate"}:
            # In fronted order, subordinate is first and matrix second.
            if int(left[1].index) < int(token.index):
                source_event, target_event = left[0], right[0]
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-clause-marker", meaning.utterance_id, token.index, marker, relation),
            kind="clause_connector",
            value=marker,
            source="wise_document_clause_composer",
            confidence=confidence,
            start=int(token.start),
            end=int(token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        link_evidence_ids = [evidence]
        if participant_evidence_kind is not None:
            participant_evidence_id = add_evidence(MeaningEvidence(
                evidence_id=_stable_id(
                    "evidence-adverbial-participants",
                    meaning.utterance_id, source_event, target_event,
                    token.index, participant_evidence_kind, participant_evidence_value,
                ),
                kind=participant_evidence_kind,
                value=participant_evidence_value,
                source="wise_document_clause_composer",
                confidence=confidence,
                start=min(int(left[1].start), int(right[1].start)),
                end=max(int(left[1].end), int(right[1].end)),
                source_ref=f"utterance:{meaning.utterance_id}",
            ))
            link_evidence_ids.append(participant_evidence_id)
        if relation == "coordinate_clause_candidate":
            subject_evidence_kind = (
                "shared_subject_inheritance" if shared_subject_supported
                else "independent_clause_subjects" if independent_subject_supported
                else "subject_evidence_incomplete"
            )
            subject_evidence_value = ",".join(sorted(
                shared_subjects or (left_subjects | right_subjects)
                or (
                    event_subject_ids(left[0]) | event_subject_ids(right[0])
                )
            )) or "no-aligned-subject-mentions"
            link_evidence_ids.append(add_evidence(MeaningEvidence(
                evidence_id=_stable_id(
                    "evidence-coordination-subjects", meaning.utterance_id,
                    source_event, target_event, token.index, subject_evidence_kind,
                ),
                kind=subject_evidence_kind,
                value=subject_evidence_value,
                source="wise_document_clause_composer",
                confidence=min(0.82, confidence + 0.12),
                start=min(int(left[1].start), int(right[1].start)),
                end=max(int(left[1].end), int(right[1].end)),
                source_ref=f"utterance:{meaning.utterance_id}",
            )))
        links.append(ClauseLink(
            link_id=_stable_id("clause-link", meaning.utterance_id, source_event, target_event, relation, token.index),
            source_event_id=source_event,
            target_event_id=target_event,
            relation=relation,
            marker=marker,
            confidence=confidence,
            evidence_ids=tuple(link_evidence_ids),
            source_mention_id=(
                relative_antecedent_id
                if relation == "relative_clause_candidate"
                else None
            ),
        ))

    # Reduced relative clauses have no overt relative marker ("students
    # arriving early", "studies designed to investigate"). Keep these as
    # low-confidence hypotheses only when a nearby antecedent is carried by a
    # separate matrix event, the embedded event has no competing subject, and
    # no adposition/coordination/complement marker intervenes.
    for target_id, target_token in sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    ):
        target_event = event_by_id.get(target_id)
        target_surface = _surface(target_token, meaning.text).casefold()
        target_morphology = str(getattr(target_token, "morphology", "")).casefold()
        explicitly_finite = (
            "verbform=fin" in target_morphology
            or target_morphology in {
                "finite", "present", "past", "third_person_singular",
            }
        )
        following_finite_auxiliary = any(
            str(getattr(item, "upos", "")).upper() == "AUX"
            and (
                "verbform=fin" in str(getattr(item, "morphology", "")).casefold()
                or str(getattr(item, "morphology", "")).casefold()
                in {"finite", "present", "past", "third_person_singular"}
            )
            and 0 < int(item.index) - int(target_token.index) <= 5
            and not any(
                str(getattr(between, "upos", "")).upper()
                in {"VERB", "PUNCT", "CCONJ", "SCONJ"}
                for between in rows
                if int(target_token.index) < int(between.index) < int(item.index)
            )
            for item in rows
        )
        is_participial = (
            str(getattr(target_token, "upos", "")).upper() == "VERB"
            and not explicitly_finite
            and (
                "verbform=part" in target_morphology
                or "verbform=ger" in target_morphology
                or "part" in target_morphology
                or "gerund" in target_morphology
                or (
                    target_morphology in {"", "unspecified"}
                    and (
                        target_surface.endswith("ing")
                        or (
                            target_surface.endswith(("ed", "en"))
                            and following_finite_auxiliary
                        )
                    )
                )
            )
        )
        if not is_participial or target_event is None:
            continue
        target_subjects = event_subject_ids(target_id)
        antecedents = [
            mention for mention in meaning.mentions
            if mention.mention_type != "predicate"
            and mention.end <= int(target_token.start)
            and int(target_token.start) - mention.end <= 35
            and mention.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’") not in _PRONOUNS
        ]
        if not antecedents:
            continue
        antecedent_options = []
        for antecedent in antecedents:
            intervening = [
                item for item in rows
                if int(item.start) >= int(antecedent.end)
                and int(item.end) <= int(target_token.start)
            ]
            if any(
                _surface(item, meaning.text).casefold() in {
                    ",", ".", "!", "?", ";", ":", "who", "whom", "whose",
                    "which", "that",
                }
                or str(getattr(item, "upos", "")).upper()
                in {"ADP", "CCONJ", "SCONJ"}
                for item in intervening
            ):
                continue
            if any(
                str(getattr(item, "upos", "")).upper()
                not in {"DET", "ADJ", "ADV", "NUM"}
                for item in intervening
            ):
                continue
            if target_subjects and target_subjects != {antecedent.mention_id}:
                # A noisy argument projection can assign the matrix subject
                # to a reduced participle. Treat that as conflicting evidence
                # only when a different nominal is overtly introduced between
                # the candidate antecedent and the participial predicate.
                # A subject mention wholly before the antecedent is not a
                # plausible local subject for this reduced relative.
                overt_competing_subject = any(
                    mention_by_id.get(subject_id) is not None
                    and int(antecedent.end)
                    <= int(mention_by_id[subject_id].start)
                    < int(target_token.start)
                    for subject_id in target_subjects
                )
                if overt_competing_subject:
                    continue
            for matrix_id, matrix_token in event_tokens.items():
                matrix_event = event_by_id.get(matrix_id)
                if matrix_id == target_id or matrix_event is None:
                    continue
                # Do not let a predicate token inside the nominal antecedent
                # itself act as the matrix governor ("mixed classroom training").
                # A copular auxiliary alone is also too weak to anchor an ACL
                # event-to-event link.
                matrix_morphology = str(
                    getattr(matrix_token, "morphology", "")
                ).casefold()
                matrix_explicitly_nonfinite = (
                    "verbform=part" in matrix_morphology
                    or "verbform=ger" in matrix_morphology
                    or "verbform=inf" in matrix_morphology
                    or matrix_morphology in {
                        "gerund", "participle", "past_participle",
                        "present_participle", "infinitive",
                    }
                )
                if (
                    int(antecedent.start) <= int(matrix_token.start) < int(antecedent.end)
                    or str(getattr(matrix_token, "upos", "")).upper() == "AUX"
                    or (
                        matrix_explicitly_nonfinite
                        and not event_has_finite_support(matrix_token)
                    )
                ):
                    continue
                target_event_for_relative = event_by_id.get(target_id)
                target_argument_mentions = [
                    mention_by_id.get(participant.mention_id)
                    for participant in (
                        target_event_for_relative.participants
                        if target_event_for_relative is not None else ()
                    )
                ]
                if any(
                    mention is not None
                    and mention.mention_type != "predicate"
                    and mention.start <= int(target_token.start) < mention.end
                    for mention in target_argument_mentions
                ):
                    continue
                antecedent_roles = [
                    (participant.grammatical_role or "").split(":", 1)[0]
                    for participant in matrix_event.participants
                    if participant.mention_id == antecedent.mention_id
                ]
                if not antecedent_roles:
                    continue
                # Prefer a nominal head functioning as a core argument of
                # the matrix event over a nearby oblique or incidental mention.
                # Distance breaks ties only after syntactic role evidence.
                role_priority = min(
                    0 if role in {"nsubj", "csubj", "obj"} else
                    1 if role in {"iobj", "nmod"} else 2
                    for role in antecedent_roles
                )
                matrix_predicate = next(
                    (
                        item for item in meaning.predicates
                        if item.predicate_id == matrix_event.predicate_id
                    ),
                    None,
                )
                # A gerund-taking matrix predicate blocks a reduced-relative
                # hypothesis only when it precedes and can govern the participial
                # event ("enjoys testing"). A later matrix predicate ("students
                # arriving were admitted") cannot license that complement reading.
                if (
                    matrix_predicate is not None
                    and matrix_predicate.lemma.casefold() in _GERUND_COMPLEMENT_TAKERS
                    and int(matrix_token.index) < int(target_token.index)
                ):
                    continue
                lo, hi = sorted((int(matrix_token.index), int(target_token.index)))
                between_events = [
                    item for item in rows
                    if lo < int(item.index) < hi
                ]
                if any(
                    str(getattr(item, "upos", "")).upper() == "PUNCT"
                    and _surface(item, meaning.text) in _HARD_BOUNDARIES
                    for item in between_events
                ):
                    continue
                antecedent_options.append((
                    role_priority,
                    int(target_token.start) - int(antecedent.end),
                    abs(int(matrix_token.start) - int(antecedent.start)),
                    int(matrix_token.index),
                    matrix_id,
                    matrix_token,
                    antecedent.mention_id,
                ))
        if not antecedent_options:
            continue
        (
            _role_priority, _antecedent_gap, _predicate_gap, _matrix_index,
            matrix_id, matrix_token, antecedent_id,
        ) = min(antecedent_options, key=lambda item: item[:4])
        if any(
            item.source_event_id == matrix_id
            and item.target_event_id == target_id
            and item.relation == "relative_clause_candidate"
            for item in links
        ):
            continue
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-reduced-relative",
                meaning.utterance_id,
                matrix_id,
                target_id,
                antecedent_id,
            ),
            kind="reduced_relative_clause_hypothesis",
            value=target_surface,
            source="wise_document_clause_composer",
            confidence=0.42,
            start=int(target_token.start),
            end=int(target_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-reduced-relative",
                meaning.utterance_id,
                matrix_id,
                target_id,
                antecedent_id,
            ),
            source_event_id=matrix_id,
            target_event_id=target_id,
            relation="relative_clause_candidate",
            marker="",
            confidence=0.42,
            evidence_ids=(evidence,),
            source_mention_id=antecedent_id,
        ))

    def fallback_nominal_acl_governor(
        nominal_head_index: int,
        target_event_id: str,
        nominal_mention: object | None,
    ) -> tuple[str, tuple[int, ...], float] | None:
        """Recover a nominal ACL governor from bounded subject/PP evidence.

        This is used only when the explicit nominal dependency chain is absent.
        It requires a nearby prepositional nominal context, a finite lexical
        matrix event, and an overt matrix subject in the correct position.
        """
        target_token = event_tokens.get(target_event_id)
        if target_token is None:
            return None
        target_index = int(target_token.index)
        nominal_span_start = (
            int(nominal_mention.start)
            if nominal_mention is not None
            else int(token_by_index[nominal_head_index].start)
        )
        nominal_span_end = (
            int(nominal_mention.end)
            if nominal_mention is not None
            else int(token_by_index[nominal_head_index].end)
        )
        preposition_surfaces = {
            "in", "of", "on", "into", "by", "with", "for",
            "from", "despite", "under", "over", "after", "before",
        }
        local_preposition = any(
            str(getattr(item, "upos", "")).upper() == "ADP"
            and _surface(item, meaning.text).casefold() in preposition_surfaces
            and (
                abs(int(item.end) - nominal_span_start) <= 24
                or nominal_span_start <= int(item.start) < nominal_span_end
                or nominal_span_end <= int(item.start) <= int(target_token.start)
            )
            for item in rows
        )
        candidates: list[tuple[int, int, int, str, tuple[int, ...], float]] = []
        for matrix_id, matrix_token in event_tokens.items():
            if matrix_id == target_event_id:
                continue
            if (
                str(getattr(matrix_token, "upos", "")).upper() != "VERB"
                or not event_has_finite_support(matrix_token)
            ):
                continue
            matrix_index = int(matrix_token.index)
            if matrix_index == target_index:
                continue
            matrix_subjects = event_subject_mentions(matrix_id)
            if not matrix_subjects:
                continue
            matrix_event = event_by_id.get(matrix_id)
            has_nominal_argument = bool(
                nominal_mention is not None
                and matrix_event is not None
                and any(
                    participant.mention_id == nominal_mention.mention_id
                    for participant in matrix_event.participants
                )
            )
            if not has_nominal_argument and not local_preposition:
                continue
            if matrix_index < nominal_head_index:
                subject_support = any(
                    int(mention.end) <= int(matrix_token.start)
                    for mention in matrix_subjects.values()
                )
            elif matrix_index > target_index:
                subject_support = any(
                    int(target_token.end) <= int(mention.start)
                    and int(mention.end) < int(matrix_token.start)
                    for mention in matrix_subjects.values()
                )
            else:
                subject_support = False
            if not subject_support:
                continue
            lower, upper = sorted((matrix_index, target_index))
            intervening_events = [
                (other_id, other_token)
                for other_id, other_token in event_tokens.items()
                if other_id not in {matrix_id, target_event_id}
                and lower < int(other_token.index) < upper
                and str(getattr(other_token, "upos", "")).upper() == "VERB"
                and event_has_finite_support(other_token)
            ]
            if intervening_events:
                continue
            score = 0 if has_nominal_argument else 1
            distance = abs(matrix_index - nominal_head_index)
            candidates.append((
                score, distance, matrix_index, matrix_id,
                (nominal_head_index, matrix_index), 0.56 if has_nominal_argument else 0.52,
            ))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        best = candidates[0]
        if len(candidates) > 1 and candidates[1][:2] == best[:2]:
            return None
        return best[3], best[4], best[5]

    # Nominal-headed ACLs are generated from explicit dependency evidence,
    # not from proximity between a noun and a participial-looking predicate.
    # The adapter preserves each dependency arc as a grammatical_argument
    # evidence item: the child token is its source span, while source_ref holds
    # the governor token index. Follow the governor chain to the nearest
    # verbal event, matching the benchmark's noun-head canonicalization.
    emitted_nominal_acl: set[tuple[str, str]] = set()
    for target_id, target_token in sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    ):
        if str(getattr(target_token, "upos", "")).upper() not in {"VERB", "AUX"}:
            continue
        target_index = int(target_token.index)
        acl_edges = [
            (governor_index, confidence)
            for governor_index, relation, confidence
            in incoming_dependencies.get(target_index, ())
            if relation.split(":", 1)[0] == "acl"
        ]
        for nominal_head_index, edge_confidence in acl_edges:
            nominal_head_token = token_by_index.get(nominal_head_index)
            if nominal_head_token is None or str(
                getattr(nominal_head_token, "upos", "")
            ).upper() not in {"NOUN", "PROPN", "PRON"}:
                continue
            head_start, head_end = (
                int(nominal_head_token.start), int(nominal_head_token.end)
            )
            head_mentions = [
                mention for mention in meaning.mentions
                if mention.mention_type != "predicate"
                and mention.start <= head_start
                and head_end <= mention.end
                and mention.surface.casefold().strip(
                    ".,!?;:()[]{}\\\"'“”‘’"
                ) not in _PRONOUNS
            ]
            if head_mentions:
                head_mentions.sort(key=lambda mention: (
                    0 if (
                        getattr(mention, "head_start", None) == head_start
                        and getattr(mention, "head_end", None) == head_end
                    ) else 1,
                    mention.end - mention.start,
                    mention.mention_id,
                ))
                nominal_mention = head_mentions[0]
            else:
                # Named-entity recognition is not a prerequisite for a
                # syntactic nominal head. The explicit ACL edge and a
                # governor path to a finite lexical predicate are sufficient.
                nominal_mention = None
            canonical = canonical_matrix_event(nominal_head_index, target_id)
            evidence_kind = "nominal_acl_dependency_path"
            if canonical is None:
                canonical = fallback_nominal_acl_governor(
                    nominal_head_index, target_id, nominal_mention
                )
                evidence_kind = "nominal_acl_bounded_subject_path"
            if canonical is None:
                continue
            matrix_event_id, dependency_path, path_confidence = canonical
            if (matrix_event_id, target_id) in emitted_nominal_acl:
                continue
            confidence = min(0.72, edge_confidence, path_confidence)
            if confidence < 0.50:
                continue
            nominal_anchor_id = (
                nominal_mention.mention_id
                if nominal_mention is not None
                else f"token:{nominal_head_index}"
            )
            evidence_id = add_evidence(MeaningEvidence(
                evidence_id=_stable_id(
                    "evidence-nominal-acl-dependency-path",
                    meaning.utterance_id, nominal_anchor_id,
                    target_id, dependency_path,
                ),
                kind=evidence_kind,
                value="->".join(str(index) for index in dependency_path),
                source=(
                    "wise_document_clause_composer"
                    if evidence_kind == "nominal_acl_dependency_path"
                    else "wise_document_clause_composer_bounded_subject_fallback"
                ),
                confidence=confidence,
                start=head_start,
                end=head_end,
                source_ref=f"utterance:{meaning.utterance_id}",
            ))
            links.append(ClauseLink(
                link_id=_stable_id(
                    "clause-link-nominal-acl-dependency-path",
                    meaning.utterance_id, matrix_event_id,
                    target_id, nominal_anchor_id,
                ),
                source_event_id=matrix_event_id,
                target_event_id=target_id,
                relation="nominal_acl_candidate",
                marker="",
                confidence=confidence,
                evidence_ids=(evidence_id,),
                source_mention_id=(
                    nominal_mention.mention_id
                    if nominal_mention is not None else None
                ),
            ))
            emitted_nominal_acl.add((matrix_event_id, target_id))

    # Complement-taking predicates can embed a clause without an overt
    # complementizer ("She said he left"). Keep this as a weaker hypothesis.
    ordered_events = sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    )
    predicate_by_event = {event.event_id: event.predicate_id for event in meaning.events}
    predicate_lookup = {item.predicate_id: item for item in meaning.predicates}
    for (left_id, left_token), (right_id, right_token) in zip(ordered_events, ordered_events[1:]):
        lemma = predicate_lookup[predicate_by_event[left_id]].lemma.casefold()
        if lemma not in _BARE_COMPLEMENT_TAKERS:
            continue
        between = [
            item for item in rows
            if int(left_token.index) < int(item.index) < int(right_token.index)
        ]
        if any(_surface(item, meaning.text) in _HARD_BOUNDARIES for item in between):
            continue
        if any(item.source_event_id == left_id and item.target_event_id == right_id for item in links):
            continue
        if any(str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"} for item in between):
            continue
        target_event = next(item for item in meaning.events if item.event_id == right_id)
        # Require an independently represented subject for the embedded
        # finite clause, located between the selector and the predicate.
        # An arbitrary nearby event (or an object-only event frame) is not
        # enough evidence to attach a zero-marker complement.
        target_subjects = [
            mention_by_id.get(participant.mention_id)
            for participant in target_event.participants
            if (participant.grammatical_role or "").split(":", 1)[0]
            in {"nsubj", "csubj"}
        ]
        target_subjects = [
            item for item in target_subjects
            if item is not None
            and int(left_token.end) <= item.start < int(right_token.start)
        ]
        has_subject_role = any(
            (participant.grammatical_role or "").split(":", 1)[0]
            in {"nsubj", "csubj"}
            for participant in target_event.participants
        )
        if not target_subjects and not (
            has_subject_role and any(
                str(getattr(item, "upos", "")).upper() in {"PRON", "PROPN", "NOUN"}
                and not _surface(item, meaning.text).casefold().endswith("ly")
                for item in between
            )
        ):
            continue
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-bare-complement", meaning.utterance_id, left_id, right_id),
            kind="bare_clause_complement_hypothesis",
            value=lemma,
            source="wise_document_clause_composer",
            confidence=0.48,
            start=int(left_token.start),
            end=int(right_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id("clause-link-bare", meaning.utterance_id, left_id, right_id),
            source_event_id=left_id,
            target_event_id=right_id,
            relation="bare_complement_clause_candidate",
            marker="",
            confidence=0.55,
            evidence_ids=(evidence,),
        ))

    # Implicit finite relative clauses: require a shared, overt nominal
    # argument of both events. Pronouns and subjectless event pairs are
    # excluded so ordinary controlled complements do not become ACL links.
    predicate_mention_ids = {
        item.mention_id for item in meaning.mentions
        if item.mention_type == "predicate"
    }
    ordered_event_tokens = sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    )
    for target_id, target_token in ordered_event_tokens:
        target_morphology = str(
            getattr(target_token, "morphology", "")
        ).casefold()
        finite_target = (
            "verbform=fin" in target_morphology
            or target_morphology in {"finite", "present", "past", "third_person_singular"}
        )
        if not finite_target:
            continue
        target_event = event_by_id.get(target_id)
        if target_event is None:
            continue
        target_arguments = {
            participant.mention_id: (participant.grammatical_role or "").split(":", 1)[0]
            for participant in target_event.participants
            if (participant.grammatical_role or "").split(":", 1)[0]
            in {"nsubj", "csubj", "obj", "iobj"}
        }
        if not target_arguments:
            continue
        options = []
        for matrix_id, matrix_token in ordered_event_tokens:
            if matrix_id == target_id:
                continue
            matrix_event = event_by_id.get(matrix_id)
            if matrix_event is None:
                continue
            matrix_arguments = {
                participant.mention_id: (participant.grammatical_role or "").split(":", 1)[0]
                for participant in matrix_event.participants
                if (participant.grammatical_role or "").split(":", 1)[0]
                in {"nsubj", "csubj", "obj", "iobj"}
            }
            for mention_id in set(matrix_arguments).intersection(target_arguments):
                mention = mention_by_id.get(mention_id)
                if (
                    mention is None or mention_id in predicate_mention_ids
                    or mention.mention_type == "predicate"
                    or mention.surface.casefold().strip(".,!?;:()[]{}\\\"'“”‘’") in _PRONOUNS
                    or mention.end > min(int(target_token.start), int(matrix_token.start))
                    or mention.start >= min(int(target_token.start), int(matrix_token.start))
                    or int(target_token.start) - mention.end > 40
                ):
                    continue
                lo, hi = sorted((int(matrix_token.index), int(target_token.index)))
                between = [
                    item for item in rows if lo < int(item.index) < hi
                ]
                if any(
                    _surface(item, meaning.text) in _HARD_BOUNDARIES
                    or str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
                    for item in between
                ):
                    continue
                options.append((
                    int(target_token.start) - mention.end,
                    abs(int(matrix_token.index) - int(target_token.index)),
                    matrix_id,
                    mention_id,
                ))
        if not options:
            continue
        options.sort()
        if len(options) > 1 and options[0][:2] == options[1][:2]:
            continue
        _mention_gap, _event_gap, matrix_id, mention_id = options[0]
        if any(
            item.source_event_id == matrix_id
            and item.target_event_id == target_id
            and item.relation in {
                "relative_clause_candidate", "implicit_relative_clause_candidate",
            }
            for item in links
        ):
            continue
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-implicit-finite-relative",
                meaning.utterance_id, matrix_id, target_id, mention_id,
            ),
            kind="shared_nominal_relative_gap",
            value=mention_by_id[mention_id].surface,
            source="wise_document_clause_composer",
            confidence=0.46,
            start=mention_by_id[mention_id].start,
            end=int(target_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-implicit-finite-relative",
                meaning.utterance_id, matrix_id, target_id, mention_id,
            ),
            source_event_id=matrix_id,
            target_event_id=target_id,
            relation="implicit_relative_clause_candidate",
            marker="",
            confidence=0.46,
            evidence_ids=(evidence,),
        ))



    # A fronted infinitival/gerund clause can function as a clausal
    # subject when its object/subject is independently reused as the matrix
    # subject. This is argument-structure evidence, not a positional guess.
    if ordered_event_tokens:
        first_id, first_token = ordered_event_tokens[0]
        first_surface = _surface(first_token, meaning.text).casefold()
        first_morphology = str(
            getattr(first_token, "morphology", "")
        ).casefold()
        fronted_to = (
            "verbform=inf" in first_morphology
            and any(
                _surface(item, meaning.text).casefold() == "to"
                and int(item.start) <= 4
                and int(item.end) <= int(first_token.start)
                and not any(
                    str(getattr(other, "upos", "")).upper() == "VERB"
                    and int(other.start) < int(first_token.start)
                    for other in rows
                )
                for item in rows
            )
        )
        fronted_gerund = (
            int(first_token.start) <= 1
            and (
                first_surface.endswith("ing")
                or "verbform=ger" in first_morphology
            )
        )
        if fronted_to or fronted_gerund:
            for matrix_id, matrix_token in ordered_event_tokens[1:]:
                if int(matrix_token.index) <= int(first_token.index):
                    continue
                between = [
                    item for item in rows
                    if int(first_token.end) <= int(item.start)
                    and int(item.end) <= int(matrix_token.start)
                ]
                if any(
                    _surface(item, meaning.text) in _HARD_BOUNDARIES
                    or str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
                    for item in between
                ):
                    continue
                first_event = event_by_id.get(first_id)
                matrix_event = event_by_id.get(matrix_id)
                if first_event is None or matrix_event is None:
                    continue
                first_roles = {
                    item.mention_id: (item.grammatical_role or "").split(":", 1)[0]
                    for item in first_event.participants
                }
                matrix_roles = {
                    item.mention_id: (item.grammatical_role or "").split(":", 1)[0]
                    for item in matrix_event.participants
                }
                shared_subjects = [
                    mention_id for mention_id in set(first_roles).intersection(matrix_roles)
                    if matrix_roles[mention_id] == "nsubj"
                    and first_roles[mention_id] in {"nsubj", "obj", "iobj"}
                ]
                if len(shared_subjects) != 1:
                    continue
                mention_id = shared_subjects[0]
                evidence = add_evidence(MeaningEvidence(
                    evidence_id=_stable_id(
                        "evidence-shared-argument-csubj",
                        meaning.utterance_id, matrix_id, first_id, mention_id,
                    ),
                    kind="fronted_clause_shared_matrix_subject",
                    value=mention_by_id[mention_id].surface,
                    source="wise_document_clause_composer",
                    confidence=0.56,
                    start=int(first_token.start),
                    end=int(matrix_token.end),
                    source_ref=f"utterance:{meaning.utterance_id}",
                ))
                links.append(ClauseLink(
                    link_id=_stable_id(
                        "clause-link-shared-argument-csubj",
                        meaning.utterance_id, matrix_id, first_id, mention_id,
                    ),
                    source_event_id=matrix_id,
                    target_event_id=first_id,
                    relation="clausal_subject_candidate",
                    marker="to" if fronted_to else "",
                    confidence=0.56,
                    evidence_ids=(evidence,),
                ))
                break

    def add_clausal_subject_candidate(
        matrix_id: str,
        target_id: str,
        marker: str,
        confidence: float,
        evidence_kind: str,
        start: int,
        end: int,
    ) -> None:
        if matrix_id == target_id or any(
            item.source_event_id == matrix_id
            and item.target_event_id == target_id
            and item.relation == "clausal_subject_candidate"
            for item in links
        ):
            return
        evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-clausal-subject-pattern",
                meaning.utterance_id, matrix_id, target_id,
                marker, evidence_kind, start, end,
            ),
            kind=evidence_kind,
            value=marker or "implicit_clausal_subject",
            source="wise_document_clause_composer",
            confidence=confidence,
            start=max(0, start),
            end=max(max(0, start), end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-clausal-subject-pattern",
                meaning.utterance_id, matrix_id, target_id,
                marker, evidence_kind,
            ),
            source_event_id=matrix_id,
            target_event_id=target_id,
            relation="clausal_subject_candidate",
            marker=marker,
            confidence=confidence,
            evidence_ids=(evidence_id,),
        ))

    # Nominal gerund subjects sometimes arrive without an object-role
    # projection ("Ending inflation means ..."). Recover only when a
    # sentence-initial gerund is followed by a nominal matrix subject before
    # the finite predicate, with no punctuation or clause-boundary marker.
    if ordered_event_tokens:
        first_id, first_token = ordered_event_tokens[0]
        first_surface = _surface(first_token, meaning.text).casefold()
        first_morphology = str(
            getattr(first_token, "morphology", "")
        ).casefold()
        is_fronted_gerund = (
            int(first_token.start) <= 1
            and str(getattr(first_token, "upos", "")).upper() == "VERB"
            and (
                "verbform=ger" in first_morphology
                or first_surface.endswith("ing")
            )
        )
        if is_fronted_gerund:
            for matrix_id, matrix_token in ordered_event_tokens[1:]:
                if not event_has_finite_support(matrix_token):
                    continue
                matrix_event = event_by_id.get(matrix_id)
                if matrix_event is None:
                    continue
                matrix_subject_mentions = [
                    mention_by_id.get(item.mention_id)
                    for item in matrix_event.participants
                    if (item.grammatical_role or "").split(":", 1)[0] == "nsubj"
                ]
                matrix_subject_mentions = [
                    mention for mention in matrix_subject_mentions
                    if mention is not None
                    and int(first_token.end) <= mention.start
                    and mention.end <= int(matrix_token.start)
                    and mention.surface.casefold() not in _PRONOUNS
                ]
                between = [
                    item for item in rows
                    if int(first_token.end) <= int(item.start)
                    and int(item.end) <= int(matrix_token.start)
                ]
                if not matrix_subject_mentions or any(
                    _surface(item, meaning.text) in _HARD_BOUNDARIES
                    or str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
                    for item in between
                ):
                    continue
                subject = matrix_subject_mentions[0]
                add_clausal_subject_candidate(
                    matrix_id, first_id, "", 0.54,
                    "fronted_gerund_with_postverbal_matrix_predicate_subject",
                    int(first_token.start), int(matrix_token.end),
                )
                break

    # Fronted infinitival subjects: "To apply ... would deny ...".
    # Require a sentence-initial infinitive, a finite matrix predicate governed
    # by a nearby auxiliary/modal, and an argument that is object-like in an
    # intervening infinitive but projected as the matrix subject. This avoids
    # converting ordinary purpose adjuncts ("To save money, they ...") into
    # subjects.
    if ordered_event_tokens:
        first_id, first_token = ordered_event_tokens[0]
        first_morphology = str(
            getattr(first_token, "morphology", "")
        ).casefold()
        leading_to = next((
            item for item in rows
            if _surface(item, meaning.text).casefold() == "to"
            and 0 <= int(item.start) <= 4
            and int(item.end) <= int(first_token.start)
        ), None)
        if leading_to is not None and "verbform=inf" in first_morphology:
            first_event = event_by_id.get(first_id)
            first_arguments = {
                item.mention_id: (item.grammatical_role or "").split(":", 1)[0]
                for item in (first_event.participants if first_event else ())
            }
            for matrix_id, matrix_token in ordered_event_tokens[1:]:
                if not event_has_finite_support(matrix_token):
                    continue
                between = [
                    item for item in rows
                    if int(first_token.end) <= int(item.start)
                    and int(item.end) <= int(matrix_token.start)
                ]
                def is_clause_boundary(item: object) -> bool:
                    surface = _surface(item, meaning.text).casefold()
                    item_upos = str(getattr(item, "upos", "")).upper()
                    if surface in _HARD_BOUNDARIES or item_upos == "CCONJ":
                        return True
                    if item_upos == "SCONJ":
                        # "that clear text" is a determiner phrase, not a
                        # subordinate-clause boundary, even if the shallow
                        # tagger has labelled "that" as SCONJ.
                        following = next((
                            other for other in rows
                            if int(other.index) > int(item.index)
                            and str(getattr(other, "upos", "")).upper() != "PUNCT"
                        ), None)
                        if surface == "that" and following is not None and (
                            str(getattr(following, "upos", "")).upper()
                            in {"ADJ", "NOUN", "PROPN", "NUM"}
                        ):
                            return False
                        return True
                    return False
                if any(is_clause_boundary(item) for item in between):
                    continue
                matrix_event = event_by_id.get(matrix_id)
                matrix_subjects = {
                    item.mention_id
                    for item in (matrix_event.participants if matrix_event else ())
                    if (item.grammatical_role or "").split(":", 1)[0] == "nsubj"
                }
                embedded_object_ids = {
                    item.mention_id
                    for other_id, _other_token in ordered_event_tokens
                    if other_id != matrix_id and int(other_id != first_id)
                    and int(first_token.index) < int(_other_token.index) < int(matrix_token.index)
                    for item in (
                        event_by_id[other_id].participants
                        if other_id in event_by_id else ()
                    )
                    if (item.grammatical_role or "").split(":", 1)[0]
                    in {"obj", "iobj", "obl"}
                }
                postverbal_matrix_subject = any(
                    mention_by_id.get(mention_id) is not None
                    and mention_by_id[mention_id].start >= int(matrix_token.end)
                    for mention_id in matrix_subjects
                )
                if not (
                    matrix_subjects.intersection(embedded_object_ids)
                    or postverbal_matrix_subject
                ):
                    continue
                add_clausal_subject_candidate(
                    matrix_id, first_id, "to", 0.58,
                    "fronted_infinitival_subject_with_argument_reuse",
                    int(leading_to.start), int(matrix_token.end),
                )
                break

    # Postposed "for NP to VP" subjects, especially with impersonal
    # predicates ("It takes ... for evolutionary change to happen").
    for position, token in enumerate(rows):
        if _surface(token, meaning.text).casefold() != "for":
            continue
        following_to = next((
            item for item in rows[position + 1:]
            if _surface(item, meaning.text).casefold() == "to"
            and int(item.start) - int(token.end) <= 45
        ), None)
        if following_to is None:
            continue
        target = _nearest_event(following_to, event_tokens, left=False)
        matrix = _nearest_event(token, event_tokens, left=True)
        if target is None or matrix is None or target[0] == matrix[0]:
            continue
        target_event = event_by_id.get(target[0])
        matrix_event = event_by_id.get(matrix[0])
        target_subjects = [
            mention_by_id.get(item.mention_id)
            for item in (target_event.participants if target_event else ())
            if (item.grammatical_role or "").split(":", 1)[0] in {"nsubj", "csubj"}
        ]
        target_subjects = [
            item for item in target_subjects
            if item is not None and int(token.end) <= item.start < int(following_to.start)
        ]
        matrix_subjects = [
            mention_by_id.get(item.mention_id)
            for item in (matrix_event.participants if matrix_event else ())
            if (item.grammatical_role or "").split(":", 1)[0] == "nsubj"
        ]
        matrix_subjects = [item for item in matrix_subjects if item is not None]
        matrix_lemma = next(
            (item.lemma.casefold() for item in meaning.predicates
             if matrix_event is not None and item.predicate_id == matrix_event.predicate_id),
            "",
        )
        if (
            not target_subjects
            or matrix_lemma not in {"take", "require", "cost", "remain", "seem"}
            or not matrix_subjects
            or not any(item.surface.casefold() == "it" for item in matrix_subjects)
        ):
            continue
        add_clausal_subject_candidate(
            matrix[0], target[0], "for", 0.60,
            "for_np_to_infinitive_subject",
            int(token.start), int(target[1].end),
        )

    # A whether-clause can be the subject complement of an impersonal
    # "remain/be an open question" construction rather than a ccomp.
    for position, token in enumerate(rows):
        if _surface(token, meaning.text).casefold() != "whether":
            continue
        matrix = _nearest_event(token, event_tokens, left=True)
        target = _nearest_event(token, event_tokens, left=False)
        if matrix is None or target is None or matrix[0] == target[0]:
            continue
        matrix_event = event_by_id.get(matrix[0])
        matrix_lemma = next(
            (item.lemma.casefold() for item in meaning.predicates
             if matrix_event is not None and item.predicate_id == matrix_event.predicate_id),
            "",
        )
        question_mentions = [
            item for item in meaning.mentions
            if item.mention_type != "predicate"
            and item.end <= int(token.start)
            and "question" in item.surface.casefold()
            and int(token.start) - item.end <= 28
        ]
        if matrix_lemma not in {"remain", "be", "seem"} or not question_mentions:
            continue
        if event_has_subject_after(target[0], token) is False:
            continue
        add_clausal_subject_candidate(
            matrix[0], target[0], "whether", 0.60,
            "whether_clause_after_open_question",
            int(token.start), int(target[1].end),
        )

    # Passive assertion/reporting predicates can take a that-clause subject:
    # "it is asserted by X that ...". Require passive morphology and an
    # overt subject in the following clause.
    for position, token in enumerate(rows):
        if _surface(token, meaning.text).casefold() != "that":
            continue
        if str(getattr(token, "upos", "")).upper() != "SCONJ":
            continue
        matrix = _nearest_event(token, event_tokens, left=True)
        target = _nearest_event(token, event_tokens, left=False)
        if matrix is None or target is None or matrix[0] == target[0]:
            continue
        matrix_event = event_by_id.get(matrix[0])
        matrix_predicate = next(
            (item for item in meaning.predicates
             if matrix_event is not None and item.predicate_id == matrix_event.predicate_id),
            None,
        )
        morphology = str(getattr(matrix[1], "morphology", "")).casefold()
        if (
            matrix_predicate is None
            or matrix_predicate.lemma.casefold() not in {"assert", "claim", "report", "say"}
            or "voice=pass" not in morphology
            or event_has_subject_after(target[0], token) is not True
        ):
            continue
        add_clausal_subject_candidate(
            matrix[0], target[0], "that", 0.60,
            "that_clause_subject_of_passive_reporting_predicate",
            int(token.start), int(target[1].end),
        )

    # Adjectival-complement infinitives can be clausal subjects of an
    # impersonal "seem/appear" predicate ("it would seem possible to design").
    for position, token in enumerate(rows):
        if (
            _surface(token, meaning.text).casefold() != "to"
            or str(getattr(token, "upos", "")).upper() not in {"ADP", "PART"}
        ):
            continue
        matrix = _nearest_event(token, event_tokens, left=True)
        target = _nearest_event(token, event_tokens, left=False)
        if matrix is None or target is None or matrix[0] == target[0]:
            continue
        matrix_event = event_by_id.get(matrix[0])
        matrix_lemma = next(
            (item.lemma.casefold() for item in meaning.predicates
             if matrix_event is not None and item.predicate_id == matrix_event.predicate_id),
            "",
        )
        preceding_adjective = next(
            (
                _surface(item, meaning.text).casefold()
                for item in reversed(rows[:position])
                if str(getattr(item, "upos", "")).upper() not in {"AUX", "PART", "ADV"}
            ),
            "",
        )
        matrix_subjects = event_subject_mentions(matrix[0])
        if (
            matrix_lemma not in {"seem", "appear"}
            or preceding_adjective not in {"possible", "easy", "hard", "difficult"}
            or not matrix_subjects
            or not any(mention.surface.casefold() == "it"
                       for mention in matrix_subjects.values())
            or "verbform=inf" not in str(getattr(target[1], "morphology", "")).casefold()
        ):
            continue
        add_clausal_subject_candidate(
            matrix[0], target[0], "to", 0.58,
            "adjective_complement_infinitival_subject",
            int(token.start), int(target[1].end),
        )

    # Clausal subjects are linked only when the matrix event explicitly
    # assigns csubj to a mention span containing a separately aligned event.
    for matrix_id, matrix_token in ordered_event_tokens:
        matrix_event = event_by_id.get(matrix_id)
        if matrix_event is None:
            continue
        for participant in matrix_event.participants:
            if (participant.grammatical_role or "").split(":", 1)[0] != "csubj":
                continue
            clause_mention = mention_by_id.get(participant.mention_id)
            if clause_mention is None:
                continue
            targets = [
                (event_id, event_token)
                for event_id, event_token in ordered_event_tokens
                if event_id != matrix_id
                and clause_mention.start <= int(event_token.start)
                and int(event_token.end) <= clause_mention.end
            ]
            if len(targets) != 1:
                continue
            target_id, target_token = targets[0]
            evidence = add_evidence(MeaningEvidence(
                evidence_id=_stable_id(
                    "evidence-clausal-subject",
                    meaning.utterance_id, matrix_id, target_id, clause_mention.mention_id,
                ),
                kind="explicit_csubj_dependency",
                value=clause_mention.surface,
                source="wise_document_clause_composer",
                confidence=0.72,
                start=clause_mention.start,
                end=clause_mention.end,
                source_ref=f"utterance:{meaning.utterance_id}",
            ))
            links.append(ClauseLink(
                link_id=_stable_id(
                    "clause-link-csubj",
                    meaning.utterance_id, matrix_id, target_id, clause_mention.mention_id,
                ),
                source_event_id=matrix_id,
                target_event_id=target_id,
                relation="clausal_subject_candidate",
                marker="to" if clause_mention.surface.casefold().startswith("to ") else "",
                confidence=0.72,
                evidence_ids=(evidence,),
            ))

    # Parataxis requires two distinct overt clause subjects and a punctuation
    # boundary without a coordinator or subordinator between the predicates.
    for (left_id, left_token), (right_id, right_token) in zip(
        ordered_event_tokens, ordered_event_tokens[1:]
    ):
        left_event = event_by_id.get(left_id)
        right_event = event_by_id.get(right_id)
        if left_event is None or right_event is None:
            continue
        left_subjects = event_subject_mentions(left_id)
        right_subjects = event_subject_mentions(right_id)
        if not left_subjects or not right_subjects:
            continue
        left_subject_ids = {
            mention_id for mention_id, mention in left_subjects.items()
            if mention.end <= int(left_token.start)
        }
        right_subject_ids = {
            mention_id for mention_id, mention in right_subjects.items()
            if int(left_token.end) <= mention.start
            and mention.end <= int(right_token.start)
        }
        if not left_subject_ids or not right_subject_ids:
            continue
        if left_subject_ids.intersection(right_subject_ids):
            continue
        between = [
            item for item in rows
            if int(left_token.end) <= int(item.start)
            and int(item.end) <= int(right_token.start)
        ]
        separators = [
            item for item in between
            if _surface(item, meaning.text) in {",", ";", ":", "—", "–"}
        ]
        if len(separators) != 1:
            continue
        if any(
            str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
            for item in between
        ):
            continue
        separator = separators[0]
        if any(
            item.start < separator.start and item.end > separator.end
            for item in between
        ):
            continue
        if not (
            event_has_finite_support(left_token)
            and event_has_finite_support(right_token)
        ):
            continue
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-parataxis", meaning.utterance_id,
                left_id, right_id, separator.start,
            ),
            kind="independent_subject_punctuation_boundary",
            value=_surface(separator, meaning.text),
            source="wise_document_clause_composer",
            confidence=0.64,
            start=int(left_token.start),
            end=int(right_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-parataxis", meaning.utterance_id,
                left_id, right_id, separator.start,
            ),
            source_event_id=left_id,
            target_event_id=right_id,
            relation="paratactic_clause_candidate",
            marker=_surface(separator, meaning.text),
            confidence=0.64,
            evidence_ids=(evidence,),
        ))

    # Punctuation-linked parataxis is anchored on the separator itself,
    # not only on adjacent event frames. This handles an event inventory that
    # contains intervening non-clause predicates while keeping both clause
    # subjects and finite predicate evidence mandatory.
    for separator in rows:
        separator_surface = _surface(separator, meaning.text)
        if separator_surface not in {",", ";", ":", "—", "–"}:
            continue
        left_candidates = [
            (event_id, event_token)
            for event_id, event_token in ordered_event_tokens
            if int(event_token.end) <= int(separator.start)
        ]
        right_candidates = [
            (event_id, event_token)
            for event_id, event_token in ordered_event_tokens
            if int(event_token.start) >= int(separator.end)
        ]
        if not left_candidates or not right_candidates:
            continue
        left_id, left_token = max(
            left_candidates, key=lambda item: int(item[1].index)
        )
        right_id, right_token = min(
            right_candidates, key=lambda item: int(item[1].index)
        )
        if left_id == right_id:
            continue
        if any(
            item.source_event_id == left_id
            and item.target_event_id == right_id
            and item.relation == "paratactic_clause_candidate"
            for item in links
        ):
            continue
        left_subjects = event_subject_mentions(left_id)
        right_subjects = event_subject_mentions(right_id)
        if not any(
            mention.end <= int(left_token.start)
            for mention in left_subjects.values()
        ):
            continue
        if not any(
            int(separator.end) <= mention.start
            and mention.end <= int(right_token.start)
            for mention in right_subjects.values()
        ):
            continue
        between = [
            item for item in rows
            if int(left_token.end) <= int(item.start)
            and int(item.end) <= int(right_token.start)
        ]
        punctuation = [
            item for item in between
            if _surface(item, meaning.text) in {",", ";", ":", "—", "–"}
        ]
        if len(punctuation) != 1 or punctuation[0].index != separator.index:
            continue
        if any(
            str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
            for item in between
        ):
            continue
        if not (
            event_has_finite_support(left_token)
            and event_has_finite_support(right_token)
        ):
            continue
        evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-parataxis-separator",
                meaning.utterance_id, left_id, right_id, int(separator.start),
            ),
            kind="independent_subjects_finite_predicates_punctuation",
            value=separator_surface,
            source="wise_document_clause_composer",
            confidence=0.66,
            start=int(left_token.start),
            end=int(right_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-parataxis-separator",
                meaning.utterance_id, left_id, right_id, int(separator.start),
            ),
            source_event_id=left_id,
            target_event_id=right_id,
            relation="paratactic_clause_candidate",
            marker=separator_surface,
            confidence=0.66,
            evidence_ids=(evidence_id,),
        ))

    # Explicit "that is," reformulations: the discourse marker follows a
    # colon, is followed by a comma, and introduces a clause with its own
    # overt subject. Use finite predicates rather than the nearest event
    # frame, which may be anchored to a noun with erroneous VERB POS.
    for position, token in enumerate(rows):
        if _surface(token, meaning.text) != ":":
            continue
        if position + 3 >= len(rows):
            continue
        that_token, is_token, comma_token = rows[position + 1:position + 4]
        if not (
            _surface(that_token, meaning.text).casefold() == "that"
            and _surface(is_token, meaning.text).casefold() == "is"
            and _surface(comma_token, meaning.text) == ","
        ):
            continue
        left_events = [
            (event_id, event_token) for event_id, event_token in event_tokens.items()
            if int(event_token.end) <= int(token.start)
            and event_has_finite_support(event_token)
        ]
        right_events = [
            (event_id, event_token) for event_id, event_token in event_tokens.items()
            if int(event_token.start) >= int(comma_token.end)
            and event_has_finite_support(event_token)
        ]
        if not left_events or not right_events:
            continue
        left_id, left_token = max(left_events, key=lambda item: int(item[1].index))
        right_id, right_token = min(right_events, key=lambda item: int(item[1].index))
        if left_id == right_id:
            continue
        left_subjects = event_subject_mentions(left_id)
        right_subjects = event_subject_mentions(right_id)
        overt_left = any(
            mention.end <= int(left_token.start)
            for mention in left_subjects.values()
        )
        overt_right = any(
            int(comma_token.end) <= mention.start < int(right_token.start)
            for mention in right_subjects.values()
        )
        if not (overt_left and overt_right):
            continue
        evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id(
                "evidence-that-is-parataxis",
                meaning.utterance_id, left_id, right_id, int(that_token.start),
            ),
            kind="colon_led_that_is_reformulation",
            value="that is,",
            source="wise_document_clause_composer",
            confidence=0.62,
            start=int(token.start),
            end=int(comma_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        if any(
            item.source_event_id == left_id
            and item.target_event_id == right_id
            and item.relation == "paratactic_clause_candidate"
            for item in links
        ):
            continue
        links.append(ClauseLink(
            link_id=_stable_id(
                "clause-link-that-is-parataxis",
                meaning.utterance_id, left_id, right_id, int(that_token.start),
            ),
            source_event_id=left_id,
            target_event_id=right_id,
            relation="paratactic_clause_candidate",
            marker="that",
            confidence=0.62,
            evidence_ids=(evidence_id,),
        ))

    return links


def _quote_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for opening, closing in _QUOTE_PAIRS:
        if opening == closing:
            cursor = 0
            while True:
                start = text.find(opening, cursor)
                if start < 0:
                    break
                end = text.find(closing, start + 1)
                if end < 0:
                    break
                if end > start + 1:
                    spans.append((start + 1, end))
                cursor = end + 1
        else:
            cursor = 0
            while True:
                start = text.find(opening, cursor)
                if start < 0:
                    break
                end = text.find(closing, start + 1)
                if end < 0:
                    break
                if end > start + 1:
                    spans.append((start + 1, end))
                cursor = end + 1
    return sorted(set(spans))


def _classify_text_act(
    text: str,
    tokens: Sequence[object],
    *,
    source_text: str | None = None,
) -> tuple[str, float]:
    stripped = text.strip()
    if not stripped:
        return "unknown", 0.40
    if stripped.endswith("?"):
        return "question", 0.96
    rows = _token_rows(tokens)
    first = rows[0] if rows else None
    token_source = text if source_text is None else source_text
    first_word = _surface(first, token_source).casefold() if first is not None else ""
    if first_word in _WH_WORDS or first_word in _AUX_QUESTION_START:
        if first_word in _WH_WORDS or len(rows) >= 2:
            return "question", 0.72
    if stripped.endswith("!") and first_word not in {"stop"}:
        if first is not None and str(getattr(first, "upos", "")).upper() == "VERB":
            return "command", 0.76
        return "exclamation", 0.76
    if first_word == "please" and len(rows) > 1:
        return "command", 0.82
    if first is not None and str(getattr(first, "upos", "")).upper() == "VERB":
        # Initial bare verbs are moderate-confidence command candidates. The
        # upstream transfer representation does not expose imperative mood.
        return "command", 0.62
    return "statement", 0.78


def _speech_acts(
    meaning: UtteranceMeaning,
    tokens: Sequence[object],
    event_tokens: dict[str, object],
    add_evidence,
) -> list[SpeechActFrame]:
    text = meaning.text
    quote_spans = _quote_spans(text)
    outer_act, outer_confidence = _classify_text_act(text, tokens)
    lower = text.casefold()
    conditional = any(
        re.search(r"\b" + re.escape(word) + r"\b", lower)
        for word in _CONDITIONAL
    )
    claim_status = "hypothesized" if conditional or any(
        event.claim_status == "hypothesized" for event in meaning.events
    ) else "asserted"
    outer_evidence = []
    if text.strip():
        start = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        outer_evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-speech-act", meaning.utterance_id, outer_act, start, end),
            kind="speech_act_cue",
            value=outer_act,
            source="wise_document_speech_act_classifier",
            confidence=outer_confidence,
            start=start,
            end=end,
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        outer_evidence.append(outer_evidence_id)
    frames = [SpeechActFrame(
        frame_id=_stable_id("speech-act", meaning.utterance_id, "outer", outer_act),
        utterance_id=meaning.utterance_id,
        act_type=outer_act,
        scope="outer",
        claim_status=claim_status,
        start=0,
        end=len(text),
        event_ids=tuple(sorted(event_tokens)),
        confidence=outer_confidence,
        evidence_ids=tuple(outer_evidence),
    )]

    by_event = {event.event_id: event for event in meaning.events}
    predicate_by_id = {item.predicate_id: item for item in meaning.predicates}
    mention_by_id = {item.mention_id: item for item in meaning.mentions}
    for quote_index, (start, end) in enumerate(quote_spans):
        quote_text = text[start:end]
        quote_tokens = [
            token for token in tokens
            if int(token.start) >= start and int(token.end) <= end
        ]
        quote_act, quote_confidence = _classify_text_act(
            quote_text, quote_tokens, source_text=text
        )
        contained_events = tuple(sorted(
            event_id for event_id, token in event_tokens.items()
            if int(token.start) >= start and int(token.end) <= end
        ))
        reporting_events = [
            event for event in meaning.events
            if predicate_by_id[event.predicate_id].lemma.casefold() in _REPORTING
        ]
        # Matched quotation marks are common around terms and titles. Treat a
        # span as quoted discourse only when it has an internal predicate or a
        # reporting/attitude predicate in its sentence. This removes a large
        # class of scare-quote false positives without changing the raw text.
        if not reporting_events and not contained_events:
            continue
        speaker_id = None
        if reporting_events:
            reporting = min(
                reporting_events,
                key=lambda event: min(
                    (abs(int(event_tokens[event.event_id].start) - start) for _ in [0]),
                    default=10**9,
                ) if event.event_id in event_tokens else 10**9,
            )
            speaker_id = next((
                item.mention_id for item in reporting.participants
                if item.grammatical_role in {"nsubj", "nsubj:pass"}
            ), None)
        evidence_id = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-quotation", meaning.utterance_id, quote_index, start, end),
            kind="quoted_content_span",
            value=quote_text,
            source="wise_document_quote_detector",
            confidence=0.96,
            start=start,
            end=end,
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        frames.append(SpeechActFrame(
            frame_id=_stable_id("speech-act", meaning.utterance_id, "quoted", quote_index, quote_act),
            utterance_id=meaning.utterance_id,
            act_type=quote_act,
            scope="quoted",
            claim_status="reported",
            start=start,
            end=end,
            speaker_mention_id=speaker_id,
            event_ids=contained_events,
            confidence=quote_confidence,
            evidence_ids=(evidence_id,),
        ))
    return frames


def compose_document(
    utterances: Sequence[UtteranceMeaning],
    *,
    token_sequences: Sequence[Sequence[object]] | None = None,
    document_id: str | None = None,
) -> DocumentMeaning:
    """Compose sentence meaning graphs into a bounded, evidence-carrying document graph."""
    utterances = tuple(utterances)
    if not utterances:
        raise ValueError("at least one utterance meaning is required")
    if any(not isinstance(item, UtteranceMeaning) for item in utterances):
        raise TypeError("all utterances must be validated UtteranceMeaning objects")
    if token_sequences is None:
        token_sequences = tuple(() for _ in utterances)
    if len(token_sequences) != len(utterances):
        raise ValueError("token_sequences must align one-to-one with utterances")
    document_id = document_id or utterances[0].utterance_id
    evidence: dict[str, MeaningEvidence] = {}
    clause_links: list[ClauseLink] = []
    speech_acts: list[SpeechActFrame] = []

    def add_evidence(item: MeaningEvidence) -> str:
        previous = evidence.get(item.evidence_id)
        if previous is not None and previous != item:
            raise ValueError("document evidence ID collision")
        evidence[item.evidence_id] = item
        return item.evidence_id

    for meaning, tokens in zip(utterances, token_sequences):
        event_tokens = _event_token_map(meaning, tokens)
        clause_links.extend(_clause_links(meaning, tokens, event_tokens, add_evidence))
        speech_acts.extend(_speech_acts(meaning, tokens, event_tokens, add_evidence))
    coreference = _candidate_coreference(utterances)
    return DocumentMeaning(
        document_id=document_id,
        utterances=utterances,
        clause_links=tuple(sorted(
            clause_links,
            key=lambda item: (item.source_event_id, item.target_event_id, item.relation, item.link_id),
        )),
        coreference_candidates=coreference,
        speech_acts=tuple(sorted(
            speech_acts,
            key=lambda item: (item.utterance_id, item.start, item.scope, item.frame_id),
        )),
        evidence=tuple(sorted(evidence.values(), key=lambda item: item.evidence_id)),
    )


def analyse_prepared_document(
    prepared_sentences: Sequence[object],
    *,
    minimum_argument_confidence: float = 0.42,
) -> DocumentMeaning:
    """Adapt and compose several prepared sentences from one source document."""
    prepared_sentences = tuple(prepared_sentences)
    if not prepared_sentences:
        raise ValueError("at least one prepared sentence is required")
    document_ids = {str(item.record.document_id) for item in prepared_sentences}
    if len(document_ids) != 1:
        raise ValueError("all prepared sentences must belong to the same document")
    utterances = adapt_prepared_sentences(
        prepared_sentences,
        minimum_argument_confidence=minimum_argument_confidence,
    )
    tokens = tuple(item.analysis.tokens for item in prepared_sentences)
    return compose_document(
        utterances,
        token_sequences=tokens,
        document_id=next(iter(document_ids)),
    )
