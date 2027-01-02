"""Bounded inductive relational rule learning over WISE Worlds.

Learns minimal conjunctions of existential path/attribute predicates from
labelled node examples. This is a non-neural ILP-style baseline, not natural
language understanding. Candidate rules are hypotheses and require held-out
validation before promotion.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

from .world import World


def _world_index(world: World):
    by_id = {node.node_id: node for node in world.nodes}
    adjacency: dict[str, dict[str, set[str]]] = {}
    for edge in world.edges:
        adjacency.setdefault(edge.source, {}).setdefault(edge.relation, set()).add(edge.target)
    return by_id, adjacency


def _matches_index(feature: "RelationalFeature", node_id: str, by_id, adjacency) -> bool:
    if node_id not in by_id:
        return False
    frontier = {node_id}
    for relation in feature.path:
        next_frontier = set()
        for current in frontier:
            next_frontier.update(adjacency.get(current, {}).get(relation, ()))
        frontier = next_frontier
        if not frontier:
            return False
    return any(
        (target := by_id.get(candidate)) is not None
        and target.kind == feature.target_type
        and feature.target_attribute in target.attributes
        for candidate in frontier
    )


@dataclass(frozen=True, order=True)
class RelationalFeature:
    path: tuple[str, ...]
    target_type: str
    target_attribute: str

    def matches(self, world: World, node_id: str) -> bool:
        by_id, adjacency = _world_index(world)
        return _matches_index(self, node_id, by_id, adjacency)


@dataclass(frozen=True)
class LearnedConjunction:
    features: tuple[RelationalFeature, ...]

    def matches(self, world: World, node_id: str) -> bool:
        if not self.features:
            return False
        by_id, adjacency = _world_index(world)
        return all(
            _matches_index(feature, node_id, by_id, adjacency)
            for feature in self.features
        )


@dataclass(frozen=True)
class RuleLearningResult:
    status: str
    rule: LearnedConjunction | None
    explored_candidates: int
    eligible_features: int
    truncated: bool
    reason: str


def _validate_world(world: World) -> dict[str, object]:
    if not isinstance(world, World):
        raise TypeError("world must be a WISE World")
    by_id = {}
    for node in world.nodes:
        if not node.node_id or node.node_id in by_id:
            raise ValueError("world node IDs must be non-empty and unique")
        by_id[node.node_id] = node
    if any(edge.source not in by_id or edge.target not in by_id for edge in world.edges):
        raise ValueError("world edges must reference existing nodes")
    return by_id


def _observed_paths(world: World, max_depth: int, max_features: int):
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for edge in world.edges:
        adjacency.setdefault(edge.source, []).append((edge.relation, edge.target))
    paths: set[tuple[str, ...]] = {()}
    frontier = {(node.node_id, ()) for node in world.nodes}
    state_budget = max_features * 10
    visited_states = 0
    for _ in range(max_depth):
        next_frontier = set()
        for node_id, path in frontier:
            for relation, target in adjacency.get(node_id, ()):
                next_path = path + (relation,)
                paths.add(next_path)
                next_frontier.add((target, next_path))
                visited_states += 1
                if len(paths) > max_features or visited_states > state_budget:
                    return None
        frontier = next_frontier
    return tuple(sorted(paths))


def learn_conjunction(
    world: World,
    labels: Mapping[str, bool],
    *,
    max_path_depth: int = 2,
    max_features: int = 20_000,
    max_candidates: int = 100_000,
) -> RuleLearningResult:
    """Find a smallest conjunction that covers positives and rejects negatives.

    Only path/attribute predicates observed in the supplied World are
    considered. The search is deterministic, finite and explicitly bounded.
    """
    by_id = _validate_world(world)
    if not isinstance(labels, Mapping) or not labels:
        raise ValueError("labels must be a non-empty mapping")
    if any(not isinstance(node_id, str) or node_id not in by_id for node_id in labels):
        raise ValueError("every labelled node ID must exist in the World")
    if any(type(label) is not bool for label in labels.values()):
        raise TypeError("labels must be booleans")
    positives = tuple(sorted(node_id for node_id, label in labels.items() if label))
    negatives = tuple(sorted(node_id for node_id, label in labels.items() if not label))
    if not positives or not negatives:
        raise ValueError("both positive and negative examples are required")
    limits = (max_path_depth, max_features, max_candidates)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in limits):
        raise ValueError("search limits must be integers")
    if max_path_depth < 0 or max_features < 1 or max_candidates < 1:
        raise ValueError("max_path_depth must be non-negative; other limits must be positive")

    by_id, adjacency = _world_index(world)
    paths = _observed_paths(world, max_path_depth, max_features)
    if paths is None:
        return RuleLearningResult(
            "truncated", None, 0, 0, True,
            "observed path vocabulary exceeded max_features",
        )
    target_types = sorted({node.kind for node in world.nodes})
    target_attributes = sorted({
        attribute for node in world.nodes for attribute in node.attributes
    })
    features = []
    explored = 0
    for path in paths:
        for target_type in target_types:
            for attribute in target_attributes:
                if explored >= max_candidates:
                    return RuleLearningResult(
                        "truncated", None, explored, len(features), True,
                        "feature evaluation exceeded max_candidates",
                    )
                explored += 1
                feature = RelationalFeature(path, target_type, attribute)
                if all(_matches_index(feature, node_id, by_id, adjacency)
                       for node_id in positives):
                    excluded = tuple(
                        node_id for node_id in negatives
                        if not _matches_index(feature, node_id, by_id, adjacency)
                    )
                    if excluded:
                        features.append((feature, frozenset(excluded)))
    # Keep the lexicographically first feature for each identical exclusion set.
    by_exclusion = {}
    for feature, excluded in sorted(features, key=lambda item: item[0]):
        by_exclusion.setdefault(excluded, feature)
    candidates = tuple(
        (feature, excluded)
        for excluded, feature in sorted(by_exclusion.items(), key=lambda item: item[1])
    )
    if not candidates:
        return RuleLearningResult(
            "no_solution", None, explored, 0, False,
            "no single observed predicate separates any negative example while covering all positives",
        )

    all_negatives = frozenset(negatives)
    search_explored = 0
    for width in range(1, len(candidates) + 1):
        for indices in combinations(range(len(candidates)), width):
            if search_explored >= max_candidates - explored:
                return RuleLearningResult(
                    "truncated", None, explored + search_explored, len(candidates), True,
                    "conjunction search exceeded max_candidates",
                )
            search_explored += 1
            covered = frozenset().union(*(candidates[index][1] for index in indices))
            if covered == all_negatives:
                rule = LearnedConjunction(tuple(candidates[index][0] for index in indices))
                return RuleLearningResult(
                    "found", rule, explored + search_explored, len(candidates), False,
                    "smallest observed-predicate conjunction separates supplied examples",
                )
    return RuleLearningResult(
        "no_solution", None, explored + search_explored, len(candidates), False,
        "no conjunction in the observed predicate vocabulary separates the examples",
    )
