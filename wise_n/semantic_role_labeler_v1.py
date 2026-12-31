"""Supervised semantic-role classification for WISE (research v1).

This model predicts PropBank/NomBank role labels conditional on a supplied
predicate and dependency-attached argument candidate. It does not discover
predicates or argument boundaries, and its scores are uncalibrated. Predictions
remain candidates; callers must not silently promote them into accepted meaning.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, log
from typing import Iterable, Sequence

NO_ROLE = "__NO_ROLE__"
SCHEMA = "WISE.SemanticRoleLabeler.v1"


@dataclass(frozen=True)
class RoleCandidate:
    predicate_lemma: str
    predicate_pos: str
    argument_lemma: str
    argument_pos: str
    grammatical_relation: str
    token_distance: int = 0
    direction: str = "unknown"
    marker: str | None = None


@dataclass(frozen=True)
class RolePrediction:
    ranked_roles: tuple[tuple[str, float], ...]
    status: str
    score_kind: str = "uncalibrated_softmax"
    
    @property
    def top_role(self) -> str | None:
        return self.ranked_roles[0][0] if self.ranked_roles else None

    @property
    def score(self) -> float:
        return self.ranked_roles[0][1] if self.ranked_roles else 0.0

    @property
    def margin(self) -> float:
        if len(self.ranked_roles) < 2:
            return self.score
        return self.ranked_roles[0][1] - self.ranked_roles[1][1]


def _relation_family(relation: str) -> str:
    value = str(relation or "").casefold().split(":", 1)[0]
    mapping = {
        "sbj": "subject", "su": "subject", "nsubj": "subject",
        "csubj": "subject", "obj": "object", "dobj": "object",
        "iobj": "indirect_object", "dtv": "indirect_object",
        "bnf": "beneficiary", "obl": "oblique", "nmod": "oblique",
        "pmod": "oblique", "adv": "oblique", "tmp": "oblique",
        "loc": "oblique", "mnr": "oblique", "lgs": "oblique",
        "p": "oblique", "amod": "modifier", "nmod": "modifier",
        "root": "root", "dep": "other",
    }
    return mapping.get(value, value or "unknown")


def _distance_bucket(distance: int) -> str:
    magnitude = abs(int(distance))
    if magnitude <= 1:
        return "adjacent"
    if magnitude <= 3:
        return "near"
    if magnitude <= 7:
        return "medium"
    return "far"


def candidate_features(candidate: RoleCandidate) -> tuple[str, ...]:
    pred = candidate.predicate_lemma.casefold()
    arg = candidate.argument_lemma.casefold()
    ppos = candidate.predicate_pos.upper()
    apos = candidate.argument_pos.upper()
    rel = _relation_family(candidate.grammatical_relation)
    direction = candidate.direction.casefold()
    marker = (candidate.marker or "none").casefold()
    distance = _distance_bucket(candidate.token_distance)
    return (
        "bias",
        f"pred={pred}",
        f"pred_pos={ppos}",
        f"arg={arg}",
        f"arg_pos={apos}",
        f"rel={rel}",
        f"direction={direction}",
        f"distance={distance}",
        f"marker={marker}",
        f"pred_rel={pred}|{rel}",
        f"rel_argpos={rel}|{apos}",
        f"pred_argpos={pred}|{apos}",
        f"arg_rel={arg}|{rel}",
        f"pred_pos_rel={ppos}|{rel}",
    )


def _argument_head(start: int, end: int, heads: Sequence[int]) -> int | None:
    roots = [
        index for index in range(start, end + 1)
        if heads[index] < start or heads[index] > end
    ]
    return roots[0] if len(roots) == 1 else None


class SemanticRoleLabeler:
    """Multinomial Naive Bayes role candidate ranker trained on MASC-CONLL."""

    def __init__(self, *, smoothing: float = 0.5) -> None:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.smoothing = float(smoothing)
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.feature_totals: Counter[str] = Counter()
        self.vocabulary: set[str] = set()
        self.training_documents: frozenset[str] = frozenset()
        self.training_sentences = 0
        self.training_candidates = 0
        self.unaligned_gold_arguments = 0
        self.conflicting_gold_candidates = 0

    @staticmethod
    def _candidate(sentence: object, predicate_index: int, child_index: int) -> RoleCandidate:
        relation = sentence.dependency_relations[child_index]
        return RoleCandidate(
            predicate_lemma=sentence.predicates_by_index[predicate_index].lemma,
            predicate_pos=sentence.pos[predicate_index],
            argument_lemma=sentence.tokens[child_index].casefold(),
            argument_pos=sentence.pos[child_index],
            grammatical_relation=relation,
            token_distance=child_index - predicate_index,
            direction="left" if child_index < predicate_index else "right",
        )

    def fit(self, sentences: Sequence[object]) -> "SemanticRoleLabeler":
        if not sentences:
            raise ValueError("training sentences are required")
        if any(getattr(row, "split", None) != "train" for row in sentences):
            raise ValueError("fit accepts training-split sentences only")
        documents = {str(row.document_id) for row in sentences}
        if len(documents) != len(sentences) and not documents:
            raise ValueError("training document identities are required")
        if any(not getattr(row, "document_id", None) for row in sentences):
            raise ValueError("every training sentence needs a document_id")

        self.class_counts.clear()
        self.feature_counts.clear()
        self.feature_totals.clear()
        self.vocabulary.clear()
        self.training_documents = frozenset(documents)
        self.training_sentences = len(sentences)
        self.training_candidates = 0
        self.unaligned_gold_arguments = 0
        self.conflicting_gold_candidates = 0

        for sentence in sentences:
            predicates_by_index = {p.token_index: p for p in sentence.predicates}
            for predicate in sentence.predicates:
                labels_by_child: dict[int, set[str]] = defaultdict(set)
                for argument in predicate.arguments:
                    child = _argument_head(
                        argument.start_token, argument.end_token, sentence.heads
                    )
                    if child is None or sentence.heads[child] != predicate.token_index:
                        self.unaligned_gold_arguments += 1
                        continue
                    labels_by_child[child].add(argument.role)

                children = [
                    index for index, head in enumerate(sentence.heads)
                    if head == predicate.token_index
                ]
                for child in children:
                    labels = labels_by_child.get(child, set())
                    if len(labels) > 1:
                        self.conflicting_gold_candidates += 1
                        continue
                    label = next(iter(labels)) if labels else NO_ROLE
                    candidate = RoleCandidate(
                        predicate_lemma=predicate.lemma,
                        predicate_pos=sentence.pos[predicate.token_index],
                        argument_lemma=sentence.tokens[child].casefold(),
                        argument_pos=sentence.pos[child],
                        grammatical_relation=sentence.dependency_relations[child],
                        token_distance=child - predicate.token_index,
                        direction="left" if child < predicate.token_index else "right",
                    )
                    self._observe(label, candidate_features(candidate))
                    self.training_candidates += 1

        if not self.class_counts:
            raise ValueError("no dependency-aligned predicate-argument candidates found")
        return self

    def _observe(self, label: str, features: Iterable[str]) -> None:
        self.class_counts[label] += 1
        for feature in set(features):
            self.feature_counts[label][feature] += 1
            self.feature_totals[label] += 1
            self.vocabulary.add(feature)

    def predict(self, candidate: RoleCandidate) -> RolePrediction:
        if not self.class_counts:
            raise RuntimeError("fit the role labeler before prediction")
        feature_values = set(candidate_features(candidate))
        vocab_size = max(1, len(self.vocabulary))
        total_examples = sum(self.class_counts.values())
        log_scores: dict[str, float] = {}
        for label, class_count in self.class_counts.items():
            score = log(class_count / total_examples)
            denominator = self.feature_totals[label] + self.smoothing * vocab_size
            for feature in feature_values:
                count = self.feature_counts[label].get(feature, 0)
                score += log((count + self.smoothing) / denominator)
            log_scores[label] = score
        maximum = max(log_scores.values())
        weights = {label: exp(value - maximum) for label, value in log_scores.items()}
        total = sum(weights.values())
        ranked = tuple(sorted(
            ((label, weight / total) for label, weight in weights.items()),
            key=lambda item: (-item[1], item[0]),
        ))
        top = ranked[0][0]
        status = "no_role_candidate" if top == NO_ROLE else "role_candidate"
        return RolePrediction(ranked_roles=ranked, status=status)

    def predict_analysis(self, analysis: object) -> tuple[tuple[int, int, RolePrediction], ...]:
        """Rank roles for transfer hypotheses; no prediction is auto-accepted."""
        tokens = {item.index: item for item in analysis.tokens}
        output = []
        for argument in analysis.arguments:
            predicate = tokens.get(argument.head_index)
            participant = tokens.get(argument.child_index)
            if predicate is None or participant is None:
                continue
            candidate = RoleCandidate(
                predicate_lemma=predicate.lemma,
                predicate_pos=predicate.upos,
                argument_lemma=participant.lemma,
                argument_pos=participant.upos,
                grammatical_relation=argument.relation,
                token_distance=argument.child_index - argument.head_index,
                direction="left" if argument.child_index < argument.head_index else "right",
                marker=argument.marker,
            )
            output.append((
                argument.head_index, argument.child_index, self.predict(candidate)
            ))
        return tuple(output)

    def summary(self) -> dict:
        return {
            "schema": SCHEMA,
            "model": "multinomial_naive_bayes",
            "training_sentences": self.training_sentences,
            "training_documents": len(self.training_documents),
            "training_candidates": self.training_candidates,
            "role_classes": len(self.class_counts) - int(NO_ROLE in self.class_counts),
            "includes_no_role_class": NO_ROLE in self.class_counts,
            "unaligned_gold_arguments": self.unaligned_gold_arguments,
            "conflicting_gold_candidates": self.conflicting_gold_candidates,
            "scores_calibrated": False,
            "predictions_auto_accepted": False,
            "feature_count": len(self.vocabulary),
        }
