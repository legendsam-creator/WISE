"""Evidence-backed contextual feedback for lexical sense candidates.

The module is deliberately separate from semantic-relation feedback. It keeps
WordNet/SemCor candidates provisional, uses training-document provenance for
contextual support and counterevidence, and returns an advisory ranking only. The feedback index is fitted from training documents and never
uses development or test annotations to generate evidence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import exp, isfinite, log, sqrt
from typing import Iterable, Mapping, Sequence

from .utterance_meaning_v1 import MeaningMention


@dataclass(frozen=True)
class LexicalSenseCandidate:
    candidate_id: str
    synset_id: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id.strip() or not self.synset_id.startswith("oewn-"):
            raise ValueError("candidate_id and a valid OEWN synset_id are required")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("candidate evidence IDs must be unique")


@dataclass(frozen=True)
class ContextualSenseRelation:
    relation_id: str
    candidate_id: str
    synset_id: str
    feature: str
    relation: str
    document_count: int
    evidence_ids: tuple[str, ...]
    source: str = "SemCor-training-context"

    def __post_init__(self) -> None:
        if not all((self.relation_id, self.candidate_id, self.synset_id, self.feature)):
            raise ValueError("contextual relation identifiers and feature are required")
        if self.relation not in {"supports", "contradicts"}:
            raise ValueError("relation must be supports or contradicts")
        if (
            isinstance(self.document_count, bool)
            or not isinstance(self.document_count, int)
            or self.document_count < 1
            or not self.evidence_ids
        ):
            raise ValueError("contextual relations require positive document-backed evidence")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("relation evidence IDs must be unique")


@dataclass(frozen=True)
class LexicalCandidateFeedback:
    candidate_id: str
    synset_id: str
    disposition: str
    supporting_relation_ids: tuple[str, ...]
    contradicting_relation_ids: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    contradicting_evidence_ids: tuple[str, ...]
    support_score: float
    contradiction_score: float
    score_adjustment: float
    base_score: float
    adjusted_score: float
    reason: str


@dataclass(frozen=True)
class LexicalFeedbackResult:
    mention_id: str
    feedback: tuple[LexicalCandidateFeedback, ...]
    ranked_candidates: tuple[tuple[str, str, float], ...]
    executable: bool = False
    selected_candidate_id: None = None


def candidates_from_mention(mention: MeaningMention) -> tuple[LexicalSenseCandidate, ...]:
    """Extract stable OEWN candidates without selecting or promoting one."""
    output = []
    for candidate in mention.candidates:
        if candidate.kind not in {
            "wordnet_synset_candidate",
            "semcor_contextual_sense_candidate",
        }:
            continue
        synset_id = candidate.label.split(":", 1)[0].strip()
        if synset_id.startswith("oewn-"):
            output.append(LexicalSenseCandidate(
                candidate.candidate_id, synset_id, tuple(candidate.evidence_ids)
            ))
    return tuple(output)


class ContextRelationIndex:
    """Compact document-frequency index fitted on training documents only.

    A relation is emitted only when a context term has been observed with a
    candidate sense in at least min_documents distinct training documents.
    Counterevidence is the same term's occurrence with competing senses of the
    same lemma/POS. Document references are hashed; source text is not retained.
    """

    def __init__(
        self, *, max_evidence_refs: int = 8, feature_mode: str = "lexical"
    ) -> None:
        if isinstance(max_evidence_refs, bool) or not isinstance(max_evidence_refs, int) or max_evidence_refs < 1:
            raise ValueError("max_evidence_refs must be positive")
        if feature_mode not in {"lexical", "structural"}:
            raise ValueError("feature_mode must be lexical or structural")
        self.max_evidence_refs = max_evidence_refs
        self.feature_mode = feature_mode
        self._sense_counts: Counter[tuple[str, str, str, str]] = Counter()
        self._sense_refs: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
        self._term_counts: Counter[tuple[str, str, str]] = Counter()
        self._sense_keys_by_term: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        self.training_documents: set[str] = set()
        self.fitted = False

    @staticmethod
    def _document_ref(example: object) -> str:
        key = f"{example.genre}/{example.document_id}"
        return "semcor-doc:" + sha256(key.encode("utf-8")).hexdigest()[:24]

    def _features(self, example: object) -> tuple[str, ...]:
        if self.feature_mode == "structural":
            values = getattr(example, "context_features", ())
            prefixes = ("syn:", "vrel:", "p:")
            return tuple(sorted({
                str(value) for value in values
                if isinstance(value, str) and value.startswith(prefixes)
            }))
        return tuple(sorted({
            str(value) for value in getattr(example, "context_terms", ())
            if isinstance(value, str) and value
        }))

    def fit(self, examples: Iterable[object]) -> "ContextRelationIndex":
        # Re-fitting is deterministic and replaces the previous index rather
        # than silently double-counting the same training documents. Input is
        # consumed in document order: sorting a full SemCor partition here
        # duplicates a large list of references and defeats bounded-memory fit.
        self._sense_counts = Counter()
        self._sense_refs = defaultdict(list)
        self._term_counts = Counter()
        self._sense_keys_by_term = defaultdict(set)
        self.training_documents = set()
        self.fitted = False
        current_document: tuple[str, str] | None = None
        document_ref = ""
        sense_keys: set[tuple[str, str, str, str]] = set()
        term_keys: set[tuple[str, str, str]] = set()

        def flush() -> None:
            if current_document is None:
                return
            self.training_documents.add(document_ref)
            for key in sense_keys:
                self._sense_counts[key] += 1
                refs = self._sense_refs[key]
                if len(refs) < self.max_evidence_refs:
                    refs.append(document_ref)
                lemma, pos, feature, synset = key
                self._sense_keys_by_term[(lemma, pos, feature)].add(synset)
            for key in term_keys:
                self._term_counts[key] += 1

        for example in examples:
            document_key = (str(example.genre), str(example.document_id))
            if document_key != current_document:
                if current_document is not None and document_key < current_document:
                    raise ValueError(
                        "examples must be ordered by genre and document_id for bounded-memory fitting"
                    )
                flush()
                current_document = document_key
                document_ref = self._document_ref(example)
                sense_keys = set()
                term_keys = set()
            synset_id = str(example.gold_synset_id)
            for feature in self._features(example):
                if not feature:
                    continue
                sense_keys.add((
                    str(example.lemma), str(example.part_of_speech),
                    str(feature), synset_id,
                ))
                term_keys.add((
                    str(example.lemma), str(example.part_of_speech), str(feature),
                ))
        flush()
        self.fitted = True
        return self

    def relations_for(
        self,
        example: object,
        candidates: Sequence[LexicalSenseCandidate],
        *,
        min_documents: int = 2,
    ) -> tuple[ContextualSenseRelation, ...]:
        if not self.fitted:
            raise RuntimeError("ContextRelationIndex must be fitted before use")
        if isinstance(min_documents, bool) or not isinstance(min_documents, int) or min_documents < 1:
            raise ValueError("min_documents must be positive")
        output: list[ContextualSenseRelation] = []
        features = self._features(example)
        for candidate in candidates:
            for feature in features:
                term_key = (example.lemma, example.part_of_speech, feature)
                sense_key = (*term_key, candidate.synset_id)
                support_count = self._sense_counts.get(sense_key, 0)
                total_count = self._term_counts.get(term_key, 0)
                contradiction_count = max(0, total_count - support_count)
                support_refs = tuple(self._sense_refs.get(sense_key, ()))
                competing_refs: list[str] = []
                # If candidate support refs were truncated, we cannot prove that
                # a competing-sense document is disjoint from candidate support.
                # In that case omit counterevidence rather than risk a false
                # contradiction. This keeps the index bounded and conservative.
                if support_count <= self.max_evidence_refs:
                    for other_synset in sorted(self._sense_keys_by_term.get(term_key, ())):
                        if other_synset == candidate.synset_id:
                            continue
                        competing_refs.extend(self._sense_refs.get((*term_key, other_synset), ()))
                support_set = set(support_refs)
                contradiction_refs = tuple(
                    ref for ref in dict.fromkeys(competing_refs)
                    if ref not in support_set
                )[: self.max_evidence_refs]

                for relation, count, refs in (
                    ("supports", support_count, support_refs),
                    ("contradicts", contradiction_count, contradiction_refs),
                ):
                    if count < min_documents or not refs:
                        continue
                    payload = "\0".join((
                        example.lemma, example.part_of_speech, feature,
                        candidate.candidate_id, relation, *refs,
                    ))
                    relation_id = "ctxrel-" + sha256(payload.encode("utf-8")).hexdigest()[:24]
                    output.append(ContextualSenseRelation(
                        relation_id=relation_id,
                        candidate_id=candidate.candidate_id,
                        synset_id=candidate.synset_id,
                        feature=feature,
                        relation=relation,
                        document_count=count,
                        evidence_ids=tuple(refs),
                    ))
        return tuple(sorted(output, key=lambda row: (
            row.candidate_id, row.feature, row.relation, row.relation_id
        )))


class LexicalSenseFeedbackEngine:
    """Apply bounded, evidence-traceable adjustments to an existing ranking."""

    def __init__(self, *, max_abs_adjustment: float = 1.0) -> None:
        if not isfinite(max_abs_adjustment) or max_abs_adjustment <= 0:
            raise ValueError("max_abs_adjustment must be finite and positive")
        self.max_abs_adjustment = float(max_abs_adjustment)

    def rerank(
        self,
        mention_id: str,
        candidates: Sequence[LexicalSenseCandidate],
        base_scores: Mapping[str, float],
        relations: Iterable[ContextualSenseRelation],
        *,
        weight: float = 0.1,
    ) -> LexicalFeedbackResult:
        if not mention_id:
            raise ValueError("mention_id is required")
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and non-negative")
        candidate_by_id = {item.candidate_id: item for item in candidates}
        if len(candidate_by_id) != len(candidates):
            raise ValueError("candidate IDs must be unique")
        if not candidate_by_id:
            return LexicalFeedbackResult(mention_id, (), ())
        if set(base_scores) - set(candidate_by_id):
            raise ValueError("base scores contain unknown candidate IDs")
        for value in base_scores.values():
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError("base scores must be finite and non-negative")

        grouped: dict[str, list[ContextualSenseRelation]] = defaultdict(list)
        for relation in relations:
            candidate = candidate_by_id.get(relation.candidate_id)
            if candidate is None or candidate.synset_id != relation.synset_id:
                continue
            # Candidate-origin evidence cannot corroborate that same candidate.
            # The stored document_count covers the complete relation, whereas
            # evidence_ids are a bounded provenance sample. If any sampled
            # source overlaps candidate-origin evidence, exclude the entire
            # relation rather than applying an inflated count to a partial set.
            if set(relation.evidence_ids).isdisjoint(candidate.evidence_ids):
                grouped[relation.candidate_id].append(relation)

        interim = []
        for candidate in candidates:
            rows = grouped.get(candidate.candidate_id, [])
            support = [row for row in rows if row.relation == "supports"]
            contradiction = [row for row in rows if row.relation == "contradicts"]
            support_score = sum(log(1.0 + row.document_count) for row in support)
            contradiction_score = sum(log(1.0 + row.document_count) for row in contradiction)
            feature_count = max(1, len({row.feature for row in rows}))
            raw_adjustment = weight * (
                support_score - contradiction_score
            ) / sqrt(feature_count)
            adjustment = max(
                -self.max_abs_adjustment,
                min(self.max_abs_adjustment, raw_adjustment),
            )
            if support and contradiction:
                disposition, reason = "conflicted", "independent_support_and_counterevidence"
            elif support:
                disposition, reason = "corroborated", "independent_contextual_support"
            elif contradiction:
                disposition, reason = "contradicted", "independent_contextual_counterevidence"
            else:
                disposition, reason = "unresolved", "insufficient_independent_document_evidence"
            base = float(base_scores.get(candidate.candidate_id, 0.0))
            adjusted_log = log(max(base, 1e-300)) + adjustment
            interim.append((
                candidate,
                disposition,
                reason,
                tuple(row.relation_id for row in support),
                tuple(row.relation_id for row in contradiction),
                tuple(sorted({ref for row in support for ref in row.evidence_ids})),
                tuple(sorted({ref for row in contradiction for ref in row.evidence_ids})),
                support_score,
                contradiction_score,
                adjustment,
                base,
                adjusted_log,
            ))

        maximum = max((row[-1] for row in interim), default=0.0)
        exponentials = [exp(max(-700.0, row[-1] - maximum)) for row in interim]
        total = sum(exponentials) or 1.0
        feedback = []
        ranked = []
        for row, probability in zip(interim, exponentials):
            candidate = row[0]
            adjusted = probability / total
            feedback.append(LexicalCandidateFeedback(
                candidate_id=candidate.candidate_id,
                synset_id=candidate.synset_id,
                disposition=row[1],
                supporting_relation_ids=row[3],
                contradicting_relation_ids=row[4],
                supporting_evidence_ids=row[5],
                contradicting_evidence_ids=row[6],
                support_score=row[7],
                contradiction_score=row[8],
                score_adjustment=row[9],
                base_score=row[10],
                adjusted_score=adjusted,
                reason=row[2],
            ))
            ranked.append((candidate.candidate_id, candidate.synset_id, adjusted))
        ranked.sort(key=lambda item: (-item[2], item[1], item[0]))
        feedback.sort(key=lambda item: item.candidate_id)
        return LexicalFeedbackResult(mention_id, tuple(feedback), tuple(ranked))
