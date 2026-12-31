"""High-recall chart-derived predicate/argument attachment candidates.

Candidates are alternatives, not asserted dependencies. Ranking scores are
heuristics, not calibrated probabilities; downstream composition must retain
the set unless separate evidence resolves it.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from typing import Sequence


def _id(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class AttachmentCandidate:
    candidate_id: str
    predicate_index: int
    argument_start: int
    argument_end: int
    argument_head: int
    phrase_type: str
    relation_candidates: tuple[str, ...]
    ranking_score: float
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class AttachmentCandidateSet:
    predicate_index: int
    candidates: tuple[AttachmentCandidate, ...]
    status: str
    selected_candidate_id: None = None


@dataclass(frozen=True)
class ChartAttachmentCandidates:
    schema: str
    candidate_sets: tuple[AttachmentCandidateSet, ...]
    alternatives_retained: bool = True
    automatic_attachment_performed: bool = False


def build_chart_attachment_candidates(
    tokens: Sequence[str],
    forest,
    *,
    max_candidates: int = 16,
) -> ChartAttachmentCandidates:
    """Generate broad NP/PP/complement candidates inside chart clause spans."""
    if not 1 <= max_candidates <= 64:
        raise ValueError("max_candidates must be between 1 and 64")
    words = tuple(tokens)
    pos_by_index = {}
    for item in forest.alternatives:
        if item.end != item.start + 1:
            continue
        if item.symbol not in {"NOUN", "PROPN", "PRON", "VERB", "AUX", "ADJ", "ADP"}:
            continue
        pos_by_index.setdefault(item.start, set()).add(item.symbol)

    predicate_indices = sorted(
        index for index, tags in pos_by_index.items()
        if "VERB" in tags or "AUX" in tags
    )
    phrase_by_span = {}
    for start, end, label in forest.spans():
        if label not in {"NP", "PP", "ADJP", "ADVP"} or end <= start or end > len(words):
            continue
        current = phrase_by_span.get((start, end))
        priority = {"NP": 0, "PP": 1, "ADJP": 2, "ADVP": 3}
        if current is None or priority[label] < priority[current]:
            phrase_by_span[(start, end)] = label
    phrases = sorted(
        ((start, end, label) for (start, end), label in phrase_by_span.items()),
        key=lambda item: (item[0], item[1], item[2]),
    )
    clause_spans = sorted(
        ((start, end) for start, end, label in forest.spans()
         if label == "S" and end > start),
        key=lambda item: (item[1] - item[0], item[0]),
    )

    candidate_sets = []
    for predicate_index in predicate_indices:
        containing = [
            (start, end) for start, end in clause_spans
            if start <= predicate_index < end
        ]
        clause = containing[0] if containing else (0, len(words))
        candidates = []
        for start, end, label in phrases:
            if start < clause[0] or end > clause[1]:
                continue
            if start <= predicate_index < end:
                continue
            nominal_heads = [
                index for index in range(start, end)
                if pos_by_index.get(index, set()) & {"NOUN", "PROPN", "PRON"}
            ]
            adjectival_heads = [
                index for index in range(start, end)
                if "ADJ" in pos_by_index.get(index, set())
            ]
            head = (nominal_heads or adjectival_heads or [end - 1])[-1]
            preceded_by_adposition = start > 0 and "ADP" in pos_by_index.get(start - 1, set())
            if label == "PP" or preceded_by_adposition:
                relations = ("obl", "obj")
                relation_evidence = "preposition_or_PP"
            elif end <= predicate_index:
                relations = ("nsubj", "obj")
                relation_evidence = "preverbal_phrase"
            else:
                relations = ("obj", "obl")
                relation_evidence = "postverbal_phrase"
            distance = abs(head - predicate_index)
            phrase_bonus = {"NP": 0.20, "PP": 0.12, "ADJP": 0.08, "ADVP": 0.04}[label]
            score = 1.0 / (1.0 + distance) + phrase_bonus
            evidence = ("chart_phrase_span", "same_clause_candidate", relation_evidence)
            candidate_id = "att-" + _id(
                predicate_index, start, end, head, label, relations
            )
            candidates.append(AttachmentCandidate(
                candidate_id, predicate_index, start, end, head, label,
                relations, score, evidence,
            ))
        candidates.sort(key=lambda item: (
            -item.ranking_score, item.argument_start, item.argument_end,
            item.relation_candidates,
        ))
        retained = tuple(candidates[:max_candidates])
        candidate_sets.append(AttachmentCandidateSet(
            predicate_index, retained,
            "candidate_set" if retained else "no_chart_phrase_candidate",
        ))

    return ChartAttachmentCandidates(
        "WISE.ChartAttachmentCandidates.v1", tuple(candidate_sets), True, False
    )
