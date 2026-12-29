from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import combinations
from math import sqrt
from typing import Sequence

from .robust_induction import PartiallyObservedExample
from .robust_induction_v06 import LabeledGraphExample
from .world import Edge, World


@dataclass(frozen=True, order=True)
class RelationContext:
    """Bounded root-relative structural context for one observed relation."""
    source_depth: int
    source_type: str
    source_attributes: tuple[str, ...]
    target_type: str
    target_attributes: tuple[str, ...]


@dataclass(frozen=True)
class RelationProfile:
    relation: str
    observed_positive: int
    observed_negative: int
    positive_support: int
    negative_support: int
    positive_contexts: tuple[tuple[RelationContext, int], ...]
    negative_contexts: tuple[tuple[RelationContext, int], ...]

    @property
    def support(self) -> int:
        return self.positive_support + self.negative_support

    @property
    def positive_rate(self) -> float:
        return self.positive_support / self.observed_positive if self.observed_positive else 0.0

    @property
    def negative_rate(self) -> float:
        return self.negative_support / self.observed_negative if self.observed_negative else 0.0


@dataclass(frozen=True, order=True)
class RelationPairScore:
    first: str
    second: str
    similarity: float
    positive_rate_delta: float
    negative_rate_delta: float


@dataclass(frozen=True)
class RelationEquivalenceGroup:
    relations: tuple[str, ...]
    minimum_pair_similarity: float


@dataclass(frozen=True)
class EquivalenceDiscovery:
    profiles: tuple[RelationProfile, ...]
    groups: tuple[RelationEquivalenceGroup, ...]
    pair_scores: tuple[RelationPairScore, ...]
    labeled_examples: int
    skipped_unlabeled_examples: int

    def to_dict(self) -> dict:
        return {
            "labeled_examples": self.labeled_examples,
            "skipped_unlabeled_examples": self.skipped_unlabeled_examples,
            "profiles": [
                {
                    "relation": p.relation,
                    "support": p.support,
                    "positive_support": p.positive_support,
                    "negative_support": p.negative_support,
                    "positive_rate": p.positive_rate,
                    "negative_rate": p.negative_rate,
                    "context_count": len(p.positive_contexts) + len(p.negative_contexts),
                }
                for p in self.profiles
            ],
            "groups": [
                {
                    "relations": list(group.relations),
                    "minimum_pair_similarity": group.minimum_pair_similarity,
                }
                for group in self.groups
            ],
            "pair_scores": [
                {
                    "first": pair.first,
                    "second": pair.second,
                    "similarity": pair.similarity,
                    "positive_rate_delta": pair.positive_rate_delta,
                    "negative_rate_delta": pair.negative_rate_delta,
                }
                for pair in self.pair_scores
            ],
        }


class BehavioralEquivalenceInducer:
    """Discover bounded observational equivalence between opaque relation labels.

    Relations are compared using their distributions of root-relative typed
    edge contexts, split by observed positive/negative labels. Unknown relation
    evidence and missing labels are excluded rather than treated as negatives.
    The result is observational equivalence on this sample, not proof of
    unrestricted semantic synonymy.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_support: int = 5,
        min_observed_per_class: int = 12,
        similarity_threshold: float = 0.85,
        prevalence_tolerance: float = 0.20,
        max_relations: int = 64,
        max_contexts_per_relation: int = 128,
    ) -> None:
        if max_depth < 1 or min_support < 1 or min_observed_per_class < 1:
            raise ValueError("depth and support bounds must be positive")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        if not 0.0 <= prevalence_tolerance <= 1.0:
            raise ValueError("prevalence_tolerance must be between zero and one")
        if max_relations < 2 or max_contexts_per_relation < 1:
            raise ValueError("vocabulary and context bounds are invalid")
        self.max_depth = max_depth
        self.min_support = min_support
        self.min_observed_per_class = min_observed_per_class
        self.similarity_threshold = similarity_threshold
        self.prevalence_tolerance = prevalence_tolerance
        self.max_relations = max_relations
        self.max_contexts_per_relation = max_contexts_per_relation

    def _profiles(
        self, examples: Sequence[PartiallyObservedExample]
    ) -> tuple[tuple[RelationProfile, ...], int, int]:
        if not examples:
            raise ValueError("at least one example is required")
        labeled_count = sum(item.label is not None for item in examples)
        if not labeled_count:
            raise ValueError("at least one labeled example is required")

        relations = sorted(
            {edge.relation for item in examples for edge in item.world.edges}
            | {rel for item in examples for rel in item.unknown_relations}
        )
        if len(relations) > self.max_relations:
            raise ValueError(
                f"relation inventory exceeded cap {self.max_relations}"
            )

        stats = {
            rel: {
                "observed_positive": 0,
                "observed_negative": 0,
                "positive_support": 0,
                "negative_support": 0,
                "positive_contexts": Counter(),
                "negative_contexts": Counter(),
            }
            for rel in relations
        }
        skipped_unlabeled = 0

        for item in examples:
            if item.label is None:
                skipped_unlabeled += 1
                continue
            label = item.label
            class_name = "positive" if label else "negative"
            observed_key = "observed_positive" if label else "observed_negative"
            support_key = "positive_support" if label else "negative_support"
            contexts_key = "positive_contexts" if label else "negative_contexts"

            for relation in relations:
                if relation not in item.unknown_relations:
                    stats[relation][observed_key] += 1

            nodes = {node.node_id: node for node in item.world.nodes}
            if item.node_id not in nodes:
                raise ValueError("an example refers to a missing root node")

            outgoing: dict[str, list[Edge]] = {}
            for edge in item.world.edges:
                if edge.relation in item.unknown_relations:
                    continue
                outgoing.setdefault(edge.source, []).append(edge)

            depths = {item.node_id: 0}
            queue = deque([item.node_id])
            while queue:
                source_id = queue.popleft()
                source_depth = depths[source_id]
                if source_depth >= self.max_depth:
                    continue
                for edge in outgoing.get(source_id, ()):
                    if edge.target in nodes and edge.target not in depths:
                        depths[edge.target] = source_depth + 1
                        queue.append(edge.target)

            seen: dict[str, set[RelationContext]] = {}
            for edge in item.world.edges:
                if edge.relation in item.unknown_relations:
                    continue
                source_depth = depths.get(edge.source)
                source = nodes.get(edge.source)
                target = nodes.get(edge.target)
                if (
                    source_depth is None
                    or source_depth >= self.max_depth
                    or source is None
                    or target is None
                ):
                    continue
                context = RelationContext(
                    source_depth=source_depth,
                    source_type=source.kind,
                    source_attributes=tuple(sorted(source.attributes)),
                    target_type=target.kind,
                    target_attributes=tuple(sorted(target.attributes)),
                )
                seen.setdefault(edge.relation, set()).add(context)

            for relation, contexts in seen.items():
                stats[relation][support_key] += 1
                counter: Counter = stats[relation][contexts_key]
                for context in contexts:
                    counter[context] += 1
                if (
                    len(stats[relation]["positive_contexts"])
                    + len(stats[relation]["negative_contexts"])
                    > self.max_contexts_per_relation
                ):
                    raise ValueError(
                        f"context vocabulary for {relation!r} exceeded cap "
                        f"{self.max_contexts_per_relation}"
                    )

        profiles = []
        for relation in relations:
            row = stats[relation]
            profiles.append(RelationProfile(
                relation=relation,
                observed_positive=row["observed_positive"],
                observed_negative=row["observed_negative"],
                positive_support=row["positive_support"],
                negative_support=row["negative_support"],
                positive_contexts=tuple(sorted(row["positive_contexts"].items())),
                negative_contexts=tuple(sorted(row["negative_contexts"].items())),
            ))
        return tuple(profiles), labeled_count, skipped_unlabeled

    @staticmethod
    def _context_vector(profile: RelationProfile) -> dict[tuple[bool, RelationContext], float]:
        vector: dict[tuple[bool, RelationContext], float] = {}
        for label, rows in (
            (True, profile.positive_contexts),
            (False, profile.negative_contexts),
        ):
            total = sum(count for _, count in rows)
            if total:
                for context, count in rows:
                    vector[(label, context)] = count / total
        return vector

    @staticmethod
    def _cosine(
        first: dict[tuple[bool, RelationContext], float],
        second: dict[tuple[bool, RelationContext], float],
    ) -> float:
        if not first or not second:
            return 0.0
        dot = sum(value * second.get(key, 0.0) for key, value in first.items())
        norm_first = sqrt(sum(value * value for value in first.values()))
        norm_second = sqrt(sum(value * value for value in second.values()))
        if not norm_first or not norm_second:
            return 0.0
        return dot / (norm_first * norm_second)

    def induce(
        self, examples: Sequence[PartiallyObservedExample]
    ) -> EquivalenceDiscovery:
        profiles, labeled_count, skipped_unlabeled = self._profiles(examples)
        eligible = [
            profile for profile in profiles
            if profile.support >= self.min_support
            and profile.observed_positive >= self.min_observed_per_class
            and profile.observed_negative >= self.min_observed_per_class
        ]
        if len(eligible) * (len(eligible) - 1) // 2 > 2048:
            raise ValueError("pair-comparison budget exceeded")

        vectors = {profile.relation: self._context_vector(profile) for profile in eligible}
        score_rows: list[RelationPairScore] = []
        score_lookup: dict[tuple[str, str], float] = {}
        for first, second in combinations(eligible, 2):
            positive_delta = abs(first.positive_rate - second.positive_rate)
            negative_delta = abs(first.negative_rate - second.negative_rate)
            cosine = self._cosine(vectors[first.relation], vectors[second.relation])
            if (
                positive_delta > self.prevalence_tolerance
                or negative_delta > self.prevalence_tolerance
            ):
                similarity = 0.0
            else:
                similarity = cosine * (1.0 - (positive_delta + negative_delta) / 2.0)
            pair = RelationPairScore(
                first=first.relation,
                second=second.relation,
                similarity=similarity,
                positive_rate_delta=positive_delta,
                negative_rate_delta=negative_delta,
            )
            score_rows.append(pair)
            score_lookup[(first.relation, second.relation)] = similarity

        clusters: list[set[str]] = [{profile.relation} for profile in eligible]
        for pair in sorted(
            score_rows,
            key=lambda row: (-row.similarity, row.first, row.second),
        ):
            if pair.similarity < self.similarity_threshold:
                continue
            first_cluster = next((c for c in clusters if pair.first in c), None)
            second_cluster = next((c for c in clusters if pair.second in c), None)
            if first_cluster is None or second_cluster is None or first_cluster is second_cluster:
                continue
            complete_link = all(
                score_lookup.get(tuple(sorted((left, right))), 0.0)
                >= self.similarity_threshold
                for left in first_cluster
                for right in second_cluster
            )
            if complete_link:
                merged = first_cluster | second_cluster
                clusters.remove(first_cluster)
                clusters.remove(second_cluster)
                clusters.append(merged)

        groups = []
        for cluster in clusters:
            if len(cluster) < 2:
                continue
            pair_values = [
                score_lookup[tuple(sorted((left, right)))]
                for left, right in combinations(sorted(cluster), 2)
            ]
            groups.append(RelationEquivalenceGroup(
                relations=tuple(sorted(cluster)),
                minimum_pair_similarity=min(pair_values),
            ))
        groups.sort(key=lambda group: group.relations)
        return EquivalenceDiscovery(
            profiles=profiles,
            groups=tuple(groups),
            pair_scores=tuple(sorted(score_rows, key=lambda row: (row.first, row.second))),
            labeled_examples=labeled_count,
            skipped_unlabeled_examples=skipped_unlabeled,
        )


def canonical_relation_map(
    groups: Sequence[RelationEquivalenceGroup],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    ordered = sorted(groups, key=lambda group: group.relations)
    for index, group in enumerate(ordered):
        canonical = f"EQUIV_REL_{index:03d}"
        for relation in group.relations:
            if relation in mapping:
                raise ValueError("a relation cannot belong to multiple equivalence groups")
            mapping[relation] = canonical
    return mapping


def canonicalize_world(
    world: World, groups: Sequence[RelationEquivalenceGroup]
) -> World:
    mapping = canonical_relation_map(groups)
    return World(
        world.nodes,
        tuple(
            Edge(edge.source, mapping.get(edge.relation, edge.relation), edge.target)
            for edge in world.edges
        ),
    )


def canonicalize_labeled_examples(
    examples: Sequence[LabeledGraphExample],
    groups: Sequence[RelationEquivalenceGroup],
) -> list[LabeledGraphExample]:
    return [
        LabeledGraphExample(
            canonicalize_world(item.world, groups), item.node_id, item.positive
        )
        for item in examples
    ]


def canonicalize_partial_examples(
    examples: Sequence[PartiallyObservedExample],
    groups: Sequence[RelationEquivalenceGroup],
) -> list[PartiallyObservedExample]:
    mapping = canonical_relation_map(groups)
    return [
        PartiallyObservedExample(
            world=World(
                item.world.nodes,
                tuple(
                    Edge(edge.source, mapping.get(edge.relation, edge.relation), edge.target)
                    for edge in item.world.edges
                ),
            ),
            node_id=item.node_id,
            label=item.label,
            unknown_relations=frozenset(
                mapping.get(relation, relation) for relation in item.unknown_relations
            ),
        )
        for item in examples
    ]
