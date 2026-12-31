"""Compact clause composition, discourse reference, and speech-act analysis.

The document layer joins independently validated UtteranceMeaning.v1 graphs.
It records evidence-backed *candidates* rather than treating ambiguous clause
attachments or pronoun antecedents as facts. Nothing in this module is
executable or grants permission to act.
"""
from __future__ import annotations

import hashlib
import json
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
_REDUCED_ADVERBIAL_LEMMAS = frozenset({"based", "given", "considering", "compared", "assuming", "provided", "depending", "resulting", "using", "involving", "excluding", "placed", "place"})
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
_COMPLEMENT_TAKERS = _BARE_COMPLEMENT_TAKERS | frozenset({
    "suggest", "show", "indicate", "demonstrate", "reveal", "prove",
    "imply", "ensure", "confirm", "predict", "conclude", "estimate",
    "assume", "propose", "specify", "note", "observe", "find",
    "wish", "express", "state",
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

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip() for value in (
            self.link_id, self.source_event_id, self.target_event_id, self.relation,
        )):
            raise ValueError("clause-link identifiers and relation must be non-empty")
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

    def event_has_subject_after(event_id: str, cue_token: object) -> bool | None:
        event = event_by_id.get(event_id)
        if event is None:
            return None
        subjects = [
            participant for participant in event.participants
            if (participant.grammatical_role or "").split(":", 1)[0] in {"nsubj", "csubj"}
        ]
        if not subjects:
            return None
        cue_end = int(cue_token.end)
        aligned_subjects = [
            mention_by_id.get(participant.mention_id) for participant in subjects
        ]
        aligned_subjects = [item for item in aligned_subjects if item is not None]
        if not aligned_subjects:
            return None
        predicate_token = event_tokens.get(event_id)
        if predicate_token is None:
            return None
        return any(
            item.start >= cue_end and item.end <= int(predicate_token.start)
            for item in aligned_subjects
        )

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
            if len(prefix) <= 3 and all(
                str(getattr(item, "upos", "")).upper() in {"DET", "ADJ", "NUM"}
                for item in prefix
            ):
                return True
        return False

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
        elif marker in {"who", "whom", "whose", "which", "that"} and upos in {"PRON", "DET"}:
            relation = "relative_clause_candidate"
        elif marker in _COMPLEMENT and (
            upos == "SCONJ" or marker == "that"
        ):
            relation = "complement_clause_candidate"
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
                relation = "infinitival_complement_candidate"
            elif (
                next_position < len(rows)
                and str(getattr(rows[next_position], "upos", "")).upper() == "VERB"
                and previous_position >= 1
                and _surface(rows[previous_position], meaning.text).casefold() == "order"
                and _surface(rows[previous_position - 1], meaning.text).casefold() == "in"
            ):
                relation = "purpose_clause_candidate"
        if relation is None:
            continue

        left = _nearest_event(token, event_tokens, left=True)
        right = _nearest_event(token, event_tokens, left=False)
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
            # predicate. The first following event is subordinate; the second
            # is the matrix event in these bounded surface patterns.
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
        if left is None or right is None:
            continue

        # Embedded clauses can contain intervening nominal/adverbial
        # modifiers. Prefer the first following event whose own subject is
        # aligned after the connector and before its predicate.
        if relation in {
            "complement_clause_candidate",
            "conditional_clause_candidate",
            "causal_clause_candidate",
            "concessive_clause_candidate",
            "temporal_clause_candidate",
        } and event_has_subject_after(right[0], token) is not True:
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

        if relation == "complement_clause_candidate" and marker == "that":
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
                or left_predicate.lemma.casefold() not in (
                    _COMPLEMENT_TAKERS | _QUESTION_COMPLEMENT_TAKERS
                )
            ):
                continue

        if relation in {"infinitival_complement_candidate", "purpose_clause_candidate"} and (
            str(getattr(right[1], "upos", "")).upper() not in {"VERB", "AUX"}
        ):
            continue

        if marker == "as" and upos == "ADP":
            # ADP "as" often introduces a nominal supplement ("as a result"),
            # not a clause. Require the right event's subject to begin directly
            # after the marker, with only a short determiner/adjective prefix.
            if not event_has_clause_initial_subject_after(right[0], token):
                continue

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
                or left_predicate.lemma.casefold() not in (
                    _QUESTION_COMPLEMENT_TAKERS | _COMPLEMENT_TAKERS
                )
            ):
                continue

        if relation == "relative_clause_candidate":
            # Do not confuse complementizers/demonstratives with relative
            # pronouns. The cue must be attached to the subordinate event.
            relative_attachment = event_uses_relative_marker(right[0], token)
            if relative_attachment is False:
                continue
            if relative_attachment is None:
                confidence = min(confidence, 0.45)
        elif relation not in {
            "coordinate_clause_candidate",
            "infinitival_complement_candidate",
            "purpose_clause_candidate",
        }:
            # A causal/temporal/complement clause should have a subject after
            # its connector. This rejects nominal phrases such as "because of
            # the storm" and "after the meeting" when a later matrix event is
            # the only event to the right.
            subordinate_subject = event_has_subject_after(right[0], token)
            if subordinate_subject is False:
                continue
            if subordinate_subject is None:
                confidence = min(confidence, 0.45)

        # Coordination markers also link clauses, not just objects. Require
        # explicit subjects or a documented shared-subject inheritance.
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
            if any(
                _surface(item, meaning.text).casefold() == "to"
                for item in between_right
            ):
                continue
            def subject_mentions(event_id: str) -> set[str]:
                event = event_by_id.get(event_id)
                return {
                    participant.mention_id for participant in (event.participants if event else ())
                    if (participant.grammatical_role or "").split(":", 1)[0]
                    in {"nsubj", "csubj"}
                }
            left_subjects = subject_mentions(left[0])
            right_subjects = subject_mentions(right[0])
            # A conjunct must have its own subject or a subject explicitly
            # shared with the matrix event. Object-only event frames are not
            # sufficient evidence for clause coordination.
            if not right_subjects or not (
                left_subjects.intersection(right_subjects)
                or any(
                    mention_by_id.get(item) is not None
                    for item in right_subjects
                )
            ):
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
        if relation in {"conditional_clause_candidate", "causal_clause_candidate", "concessive_clause_candidate", "temporal_clause_candidate"}:
            # In fronted order, subordinate is first and matrix second.
            if int(left[1].index) < int(token.index):
                source_event, target_event = left[0], right[0]
        if source_event == target_event:
            continue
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
        links.append(ClauseLink(
            link_id=_stable_id("clause-link", meaning.utterance_id, source_event, target_event, relation, token.index),
            source_event_id=source_event,
            target_event_id=target_event,
            relation=relation,
            marker=marker,
            confidence=confidence,
            evidence_ids=(evidence,),
        ))

    # Reduced participial adverbials can be attached without a subordinator:
    # "The team built a system, based on earlier research" and "Placed under
    # care, he was encouraged...". Require a comma boundary and a known
    # participial predicate; retain the relation as a low-confidence hypothesis.
    for reduced_id, reduced_token in sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    ):
        reduced_lemma = next(
            (
                item.lemma.casefold() for item in meaning.predicates
                if item.predicate_id == event_by_id[reduced_id].predicate_id
            ),
            "",
        )
        if reduced_lemma not in _REDUCED_ADVERBIAL_LEMMAS:
            continue
        if str(getattr(reduced_token, "upos", "")).upper() != "VERB":
            continue
        token_position = next(
            (index for index, item in enumerate(rows) if int(item.index) == int(reduced_token.index)),
            None,
        )
        if token_position is None:
            continue
        other_events = sorted(
            (
                (event_id, event_token) for event_id, event_token in event_tokens.items()
                if event_id != reduced_id
            ),
            key=lambda item: abs(int(item[1].index) - int(reduced_token.index)),
        )
        if not other_events:
            continue
        matrix_id, matrix_token = other_events[0]
        between_clause = [
            item for item in rows
            if min(int(matrix_token.index), int(reduced_token.index))
            < int(item.index) < max(int(matrix_token.index), int(reduced_token.index))
        ]
        if not any(_surface(item, meaning.text) == "," for item in between_clause):
            continue
        if any(
            str(getattr(item, "upos", "")).upper() == "PUNCT"
            and _surface(item, meaning.text) in _HARD_BOUNDARIES
            for item in rows
            if min(int(matrix_token.index), int(reduced_token.index)) < int(item.index)
            < max(int(matrix_token.index), int(reduced_token.index))
        ):
            continue
        evidence = add_evidence(MeaningEvidence(
            evidence_id=_stable_id("evidence-reduced-adverbial", meaning.utterance_id, matrix_id, reduced_id),
            kind="reduced_adverbial_clause_hypothesis",
            value=reduced_lemma,
            source="wise_document_clause_composer",
            confidence=0.36,
            start=int(reduced_token.start),
            end=int(reduced_token.end),
            source_ref=f"utterance:{meaning.utterance_id}",
        ))
        links.append(ClauseLink(
            link_id=_stable_id("clause-link-reduced-adverbial", meaning.utterance_id, matrix_id, reduced_id),
            source_event_id=matrix_id,
            target_event_id=reduced_id,
            relation="adverbial_clause_candidate",
            marker=reduced_lemma,
            confidence=0.36,
            evidence_ids=(evidence,),
        ))

    # Zero-marker object relatives ("I read the book I bought") have no
    # relative pronoun for the marker pass above. Recover only a narrow,
    # evidence-backed pattern: a nominal argument of an earlier matrix event
    # is followed by an embedded event with its own overt subject, and there
    # is no coordinator, subordinator, or hard punctuation between the
    # antecedent and embedded predicate. Subject-gap relatives and ambiguous
    # attachments remain unresolved.
    ordered_events = sorted(
        event_tokens.items(), key=lambda item: int(item[1].index)
    )
    existing_relative_pairs = {
        (item.source_event_id, item.target_event_id)
        for item in links if item.relation == "relative_clause_candidate"
    }
    for matrix_id, matrix_token in ordered_events:
        matrix_event = event_by_id.get(matrix_id)
        if matrix_event is None:
            continue
        for participant in matrix_event.participants:
            role = (participant.grammatical_role or "").split(":", 1)[0]
            if role not in {"obj", "obl", "nmod", "nsubj"}:
                continue
            antecedent = mention_by_id.get(participant.mention_id)
            if antecedent is None or antecedent.mention_type == "predicate":
                continue
            if antecedent.surface.casefold().strip() in _PRONOUNS:
                continue
            for embedded_id, embedded_token in ordered_events:
                if embedded_id == matrix_id or int(embedded_token.start) < int(antecedent.end):
                    continue
                if (matrix_id, embedded_id) in existing_relative_pairs:
                    continue
                embedded_event = event_by_id.get(embedded_id)
                if embedded_event is None:
                    continue
                # Relative clauses require an actual verbal predicate. The
                # event extractor can occasionally promote nominal/adjectival
                # tokens (for example "moderation" or "graduate") to events;
                # do not turn those into clause attachments.
                if str(getattr(embedded_token, "upos", "")).upper() != "VERB":
                    continue
                subject_participants = [
                    item for item in embedded_event.participants
                    if (item.grammatical_role or "").split(":", 1)[0]
                    in {"nsubj", "csubj"}
                ]
                subject_mentions = [
                    mention_by_id.get(item.mention_id) for item in subject_participants
                ]
                subject_mentions = [item for item in subject_mentions if item is not None]
                shared_head_subject = any(
                    item.mention_id == antecedent.mention_id
                    for item in subject_participants
                )
                # A matrix subject is not a relative-clause head merely
                # because another clause follows it ("Alice said he left").
                # Permit non-shared heads only in object/oblique positions.
                if not shared_head_subject and role not in {"obj", "obl", "nmod"}:
                    continue
                embedded_gap_roles = {
                    (item.grammatical_role or "").split(":", 1)[0]
                    for item in embedded_event.participants
                    if item.mention_id == antecedent.mention_id
                }
                overt_object_gap = bool(
                    embedded_gap_roles.intersection({"obj", "obl", "nmod"})
                )
                following_subjects = [
                    item for item in subject_mentions
                    if item.start >= antecedent.end
                    and item.end <= int(embedded_token.start)
                ]
                # A reduced participial relative may have an unexpressed
                # subject controlled by its nominal head: "mechanisms
                # underlying learning". Require immediate adjacency and a
                # participial surface form; otherwise leave the attachment open.
                intervening = [
                    item for item in rows
                    if int(antecedent.end) <= int(item.start)
                    < int(embedded_token.start)
                ]
                reduced_head_relative = (
                    not following_subjects
                    and role in {"obj", "obl", "nmod", "nsubj"}
                    and str(getattr(embedded_token, "upos", "")).upper() == "VERB"
                    and _surface(embedded_token, meaning.text).casefold().endswith(("ing", "ed", "en"))
                    and len(intervening) <= 1
                    and all(
                        str(getattr(item, "upos", "")).upper() in {"DET", "ADJ"}
                        for item in intervening
                    )
                )
                # An object-gap relative requires an independently
                # expressed embedded subject ("the book Bob bought"). A
                # repeated object-role assignment by itself is too noisy in
                # WISE event frames and can span unrelated coordinated clauses.
                if overt_object_gap and not following_subjects:
                    overt_object_gap = False
                if not (
                    (shared_head_subject and reduced_head_relative)
                    or overt_object_gap
                    or following_subjects
                    or reduced_head_relative
                ):
                    continue
                subject = (
                    min(following_subjects, key=lambda item: item.start)
                    if following_subjects else antecedent
                )
                between = [
                    item for item in rows
                    if int(antecedent.end) <= int(item.start) < (
                        int(subject.start) if not shared_head_subject else int(embedded_token.start)
                    )
                ]
                if len(between) > 3 or any(
                    str(getattr(item, "upos", "")).upper() in {"CCONJ", "SCONJ"}
                    or (
                        str(getattr(item, "upos", "")).upper() == "PUNCT"
                        and _surface(item, meaning.text) in (_HARD_BOUNDARIES | {","})
                    )
                    for item in between
                ):
                    continue
                # Do not cross another event predicate between the nominal
                # head and the candidate relative-clause subject.
                if any(
                    int(antecedent.end) <= int(other_token.start) < int(subject.start)
                    and other_id not in {matrix_id, embedded_id}
                    for other_id, other_token in ordered_events
                ):
                    continue
                evidence = add_evidence(MeaningEvidence(
                    evidence_id=_stable_id(
                        "evidence-implicit-relative", meaning.utterance_id,
                        matrix_id, embedded_id, antecedent.mention_id,
                    ),
                    kind="implicit_relative_clause_hypothesis",
                    value=antecedent.surface,
                    source="wise_document_clause_composer",
                    confidence=(
                        0.42 if shared_head_subject else
                        0.40 if overt_object_gap else
                        0.32 if reduced_head_relative else 0.36
                    ),
                    start=int(antecedent.start),
                    end=int(subject.end),
                    source_ref=f"utterance:{meaning.utterance_id}",
                ))
                links.append(ClauseLink(
                    link_id=_stable_id(
                        "clause-link-implicit-relative", meaning.utterance_id,
                        matrix_id, embedded_id, antecedent.mention_id,
                    ),
                    source_event_id=matrix_id,
                    target_event_id=embedded_id,
                    relation="relative_clause_candidate",
                    marker="",
                    confidence=(
                        0.42 if shared_head_subject else
                        0.40 if overt_object_gap else
                        0.32 if reduced_head_relative else 0.36
                    ),
                    evidence_ids=(evidence,),
                ))
                existing_relative_pairs.add((matrix_id, embedded_id))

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
        # Some adapters preserve the nsubj role but fail to align its mention
        # span. In that case require a nominal/pronominal token in the
        # selector-to-predicate interval as independent surface evidence.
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
