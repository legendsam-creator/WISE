"""Predicate-level structured semantic-role assignment experiment.

The decoder learns which distinct semantic roles tend to co-occur within a
predicate's argument set. It reranks independent candidate predictions using
that training-only pairwise signal. It does not use predicate rolesets.
"""
from __future__ import annotations

from collections import Counter
from math import log
from typing import Sequence

from wise_n.semantic_role_labeler_v1 import (
    NO_ROLE, RoleCandidate, RolePrediction, _argument_head, _dependency_path,
)


def _candidate_groups(sentences):
    """Yield (candidate tuple, gold-label tuple) for each predicate."""
    for sentence in sentences:
        for predicate in sentence.predicates:
            labels_by_child = {}
            for argument in predicate.arguments:
                child = _argument_head(
                    argument.start_token, argument.end_token, sentence.heads
                )
                if child is None:
                    continue
                labels_by_child.setdefault(child, set()).add(argument.role)

            children = set(labels_by_child)
            children.update(
                index for index, head in enumerate(sentence.heads)
                if head == predicate.token_index
            )
            candidates, labels = [], []
            for child in sorted(children):
                gold_labels = labels_by_child.get(child, set())
                if len(gold_labels) > 1:
                    continue
                path = _dependency_path(
                    predicate.token_index, child, sentence.heads,
                    sentence.dependency_relations,
                )
                candidates.append(RoleCandidate(
                    predicate_lemma=predicate.lemma,
                    predicate_pos=sentence.pos[predicate.token_index],
                    argument_lemma=sentence.tokens[child].casefold(),
                    argument_pos=sentence.pos[child],
                    grammatical_relation=sentence.dependency_relations[child],
                    token_distance=child - predicate.token_index,
                    direction="left" if child < predicate.token_index else "right",
                    dependency_path=path,
                ))
                labels.append(next(iter(gold_labels)) if gold_labels else NO_ROLE)
            if candidates:
                yield tuple(candidates), tuple(labels)


class PredicateRoleDecoder:
    """Small pairwise role-set reranker; independent scores remain the unary term."""

    def __init__(self, *, pair_weight: float = 0.25, smoothing: float = 0.5,
                 max_passes: int = 5) -> None:
        if pair_weight < 0 or smoothing <= 0 or max_passes < 1:
            raise ValueError("invalid decoder configuration")
        self.pair_weight = float(pair_weight)
        self.smoothing = float(smoothing)
        self.max_passes = int(max_passes)
        self.group_count = 0
        self.role_counts: Counter[str] = Counter()
        self.pair_counts: Counter[tuple[str, str]] = Counter()
        self.pair_scores: dict[tuple[str, str], float] = {}

    def fit(self, sentences: Sequence[object]) -> "PredicateRoleDecoder":
        if not sentences:
            raise ValueError("training sentences are required")
        if any(getattr(row, "split", None) != "train" for row in sentences):
            raise ValueError("fit accepts training-split sentences only")
        if any(not getattr(row, "document_id", None) for row in sentences):
            raise ValueError("every training sentence needs a document_id")

        self.group_count = 0
        self.role_counts.clear()
        self.pair_counts.clear()
        self.pair_scores.clear()
        for _candidates, labels in _candidate_groups(sentences):
            roles = sorted(set(label for label in labels if label != NO_ROLE))
            self.group_count += 1
            self.role_counts.update(roles)
            for index, left in enumerate(roles):
                for right in roles[index + 1:]:
                    self.pair_counts[(left, right)] += 1

        if self.group_count == 0:
            raise ValueError("no predicate candidate groups found")
        alpha = self.smoothing
        for pair, count in self.pair_counts.items():
            left, right = pair
            joint = (count + alpha) / (self.group_count + alpha)
            p_left = (self.role_counts[left] + alpha) / (self.group_count + alpha)
            p_right = (self.role_counts[right] + alpha) / (self.group_count + alpha)
            # Bounded PMI prevents rare pairs from dominating the unary evidence.
            self.pair_scores[pair] = max(-2.0, min(2.0, log(joint / (p_left * p_right))))
        return self

    def _compatibility(self, left: str, right: str) -> float:
        if left == NO_ROLE or right == NO_ROLE or left == right:
            return 0.0
        pair = tuple(sorted((left, right)))
        return self.pair_scores.get(pair, 0.0)

    def decode(self, predictions: Sequence[RolePrediction]) -> tuple[str, ...]:
        if not self.group_count:
            raise RuntimeError("fit the predicate role decoder before prediction")
        if not predictions:
            return ()
        assignments = [prediction.top_role or NO_ROLE for prediction in predictions]
        for _ in range(self.max_passes):
            changed = False
            for index, prediction in enumerate(predictions):
                ranked = prediction.ranked_roles
                if not ranked:
                    continue
                best_role = assignments[index]
                best_score = float("-inf")
                for role, probability in ranked:
                    unary = log(max(probability, 1e-12))
                    interactions = [
                        self._compatibility(role, other)
                        for other_index, other in enumerate(assignments)
                        if other_index != index
                    ]
                    pair_term = sum(interactions) / max(1, len(interactions))
                    score = unary + self.pair_weight * pair_term
                    if score > best_score:
                        best_score, best_role = score, role
                if best_role != assignments[index]:
                    assignments[index] = best_role
                    changed = True
            if not changed:
                break
        return tuple(assignments)

    def summary(self) -> dict:
        return {
            "model": "predicate_role_pairwise_pmi_reranker",
            "training_predicate_groups": self.group_count,
            "observed_roles": len(self.role_counts),
            "observed_role_pairs": len(self.pair_counts),
            "pair_weight": self.pair_weight,
            "smoothing": self.smoothing,
            "max_passes": self.max_passes,
            "uses_predicate_roleset": False,
            "scores_calibrated": False,
        }
