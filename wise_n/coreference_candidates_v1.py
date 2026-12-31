"""High-recall document coreference candidate generation.

This module proposes ranked antecedents but never emits a resolved DiscourseLink.
Its scores are ranking heuristics, not calibrated probabilities or human gold.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Sequence

_THIRD_PERSON = frozenset({
    "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs",
})
_FIRST_SECOND_PERSON = frozenset({"i", "me", "my", "we", "us", "our", "you", "your"})


def _stable(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class CoreferenceSentence:
    tokens: tuple[str, ...]
    token_spans: tuple[tuple[int, int], ...]
    forest: object
    quote_id: str | None = None

    def __post_init__(self):
        if len(self.tokens) != len(self.token_spans):
            raise ValueError("token spans must align with sentence tokens")
        if any(start < 0 or end < start for start, end in self.token_spans):
            raise ValueError("invalid token span")


@dataclass(frozen=True)
class EntityMentionCandidate:
    mention_id: str
    sentence_index: int
    start: int
    end: int
    head_index: int
    surface: str
    quote_id: str | None
    is_pronoun: bool


@dataclass(frozen=True)
class AntecedentCandidate:
    anaphor_id: str
    antecedent_id: str
    ranking_score: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class CoreferenceCandidateSet:
    anaphor: EntityMentionCandidate
    candidates: tuple[AntecedentCandidate, ...]
    status: str
    selected_antecedent_id: None = None


@dataclass(frozen=True)
class CoreferenceDocumentCandidates:
    schema: str
    mentions: tuple[EntityMentionCandidate, ...]
    candidate_sets: tuple[CoreferenceCandidateSet, ...]
    automatic_resolution_performed: bool = False


def build_coreference_candidates(
    document_id: str,
    sentences: Sequence[CoreferenceSentence],
    *,
    subject_mention_ids: frozenset[str] = frozenset(),
    max_antecedents: int = 8,
) -> CoreferenceDocumentCandidates:
    """Build broad antecedent lists; preserve all candidates and resolve none."""
    if not document_id:
        raise ValueError("document_id is required")
    if not 1 <= max_antecedents <= 32:
        raise ValueError("max_antecedents must be between 1 and 32")

    mentions = []
    pronouns = []
    for sentence_index, sentence in enumerate(sentences):
        forest = sentence.forest
        if callable(getattr(forest, "spans", None)):
            raw_spans = forest.spans()
        elif callable(getattr(forest, "best_spans", None)):
            raw_spans = forest.best_spans()
        else:
            raw_spans = (
                (item.start, item.end, item.symbol)
                for item in forest.alternatives
                if item.symbol not in {"NOUN", "PROPN", "PRON", "VERB", "AUX",
                                       "ADJ", "ADV", "ADP", "DET", "CCONJ",
                                       "SCONJ", "NUM", "PART", "INTJ", "PUNCT"}
                and not item.symbol.startswith("@")
            )
        np_spans = sorted(
            (start, end) for start, end, label in raw_spans
            if label == "NP" and end > start
        )
        pos_by_index = {}
        for item in forest.alternatives:
            if item.end == item.start + 1 and item.symbol in {
                "NOUN", "PROPN", "PRON", "VERB", "ADJ", "ADV", "DET"
            }:
                previous = pos_by_index.get(item.start)
                if previous is None or item.score > previous[1]:
                    pos_by_index[item.start] = (item.symbol, item.score)

        covered_pronouns = set()
        for start, end in np_spans:
            nominal_indices = [
                index for index in range(start, end)
                if pos_by_index.get(index, (None, 0.0))[0] in {"NOUN", "PROPN"}
            ]
            head_index = nominal_indices[-1] if nominal_indices else end - 1
            surface = " ".join(sentence.tokens[start:end])
            char_start = sentence.token_spans[start][0]
            char_end = sentence.token_spans[end - 1][1]
            mention_id = "m-" + _stable(document_id, sentence_index, start, end, surface)
            is_pronoun = pos_by_index.get(head_index, (None, 0.0))[0] == "PRON"
            mention = EntityMentionCandidate(
                mention_id, sentence_index, char_start, char_end, head_index,
                surface, sentence.quote_id, is_pronoun,
            )
            mentions.append(mention)
            if is_pronoun and sentence.tokens[head_index].casefold() in _THIRD_PERSON:
                pronouns.append(mention)
            for index in range(start, end):
                if sentence.tokens[index].casefold() in _THIRD_PERSON:
                    covered_pronouns.add(index)

        for index, token in enumerate(sentence.tokens):
            value = token.casefold()
            if value not in _THIRD_PERSON or index in covered_pronouns:
                continue
            char_start, char_end = sentence.token_spans[index]
            mention_id = "m-" + _stable(document_id, sentence_index, index, index + 1, value)
            pronoun = EntityMentionCandidate(
                mention_id, sentence_index, char_start, char_end, index,
                token, sentence.quote_id, True,
            )
            mentions.append(pronoun)
            pronouns.append(pronoun)

    mentions.sort(key=lambda item: (item.sentence_index, item.start, item.end, item.mention_id))
    candidate_sets = []
    for anaphor in pronouns:
        eligible = [
            mention for mention in mentions
            if (mention.sentence_index < anaphor.sentence_index
                 or (mention.sentence_index == anaphor.sentence_index
                     and mention.end <= anaphor.start))
            and mention.quote_id == anaphor.quote_id
        ]
        ranked = []
        for antecedent in eligible:
            sentence_distance = anaphor.sentence_index - antecedent.sentence_index
            recency = 1.0 / (1.0 + sentence_distance)
            subject_bonus = 0.25 if antecedent.mention_id in subject_mention_ids else 0.0
            same_sentence_bonus = 0.10 if sentence_distance == 0 else 0.0
            score = recency + subject_bonus + same_sentence_bonus
            evidence = ["preceding_mention", "recency_heuristic"]
            if subject_bonus:
                evidence.append("subject_salience")
            if same_sentence_bonus:
                evidence.append("same_sentence")
            ranked.append(AntecedentCandidate(
                anaphor.mention_id, antecedent.mention_id, score, tuple(evidence)
            ))
        ranked.sort(key=lambda item: (-item.ranking_score, item.antecedent_id))
        retained = tuple(ranked[:max_antecedents])
        candidate_sets.append(CoreferenceCandidateSet(
            anaphor, retained, "candidate_set" if retained else "no_antecedent_candidate"
        ))

    return CoreferenceDocumentCandidates(
        "WISE.CoreferenceCandidates.v1", tuple(mentions),
        tuple(candidate_sets), False,
    )
