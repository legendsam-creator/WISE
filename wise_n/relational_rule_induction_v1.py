"""Bounded inductive relational rule learning over WISE Worlds.

Learns minimal conjunctions of existential, typed path predicates from labelled
node examples. Every path step retains its relation, target type and target
attribute, matching WISE SymbolicRule path semantics. This is a non-neural ILP
baseline, not natural-language understanding.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

from .semantic_ir import SYMBOLIC_RULE_SCHEMA, SemanticFrame
from .world import World


def _nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


@dataclass(frozen=True, order=True)
class RelationalFeature:
    # Each step is (relation, target_type, target_attribute), matching the
    # typed path representation used by WISE.SymbolicRule.v1.
    path: tuple[tuple[str, str, str], ...]
    target_type: str = ""
    target_attribute: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.path, tuple):
            raise TypeError("feature path must be a tuple")
        if not self.path:
            _nonempty(self.target_type, "root feature target_type")
            _nonempty(self.target_attribute, "root feature target_attribute")
        else:
            if self.target_type or self.target_attribute:
                raise ValueError("non-empty path features store type and attribute on each path step")
            for step in self.path:
                if not isinstance(step, tuple) or len(step) != 3:
                    raise ValueError("each path step must be a (relation, target_type, target_attribute) tuple")
                for field, value in zip(("relation", "target_type", "target_attribute"), step):
                    _nonempty(value, f"path step {field}")


def _world_index(world: World):
    by_id = {node.node_id: node for node in world.nodes}
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for edge in world.edges:
        adjacency.setdefault(edge.source, []).append((edge.relation, edge.target))
    return by_id, adjacency


def _matches_index(feature: RelationalFeature, node_id: str, by_id, adjacency) -> bool:
    root = by_id.get(node_id)
    if root is None:
        return False
    if not feature.path:
        return (
            root.kind == feature.target_type
            and feature.target_attribute in root.attributes
        )
    frontier = {node_id}
    for relation, target_type, target_attribute in feature.path:
        next_frontier = set()
        for current in frontier:
            for edge_relation, target_id in adjacency.get(current, ()):
                target = by_id.get(target_id)
                if (
                    edge_relation == relation
                    and target is not None
                    and target.kind == target_type
                    and target_attribute in target.attributes
                ):
                    next_frontier.add(target_id)
        frontier = next_frontier
        if not frontier:
            return False
    return bool(frontier)


@dataclass(frozen=True)
class LearnedConjunction:
    root_type: str
    root_attribute: str
    features: tuple[RelationalFeature, ...]

    def __post_init__(self) -> None:
        _nonempty(self.root_type, "rule root_type")
        _nonempty(self.root_attribute, "rule root_attribute")
        if not isinstance(self.features, tuple) or any(
            not isinstance(feature, RelationalFeature) for feature in self.features
        ):
            raise TypeError("rule features must be a tuple of RelationalFeature values")

    def matches(self, world: World, node_id: str) -> bool:
        by_id, adjacency = _world_index(world)
        root = by_id.get(node_id)
        if (root is None or root.kind != self.root_type
                or self.root_attribute not in root.attributes):
            return False
        return all(
            _matches_index(feature, node_id, by_id, adjacency)
            for feature in self.features
        )

    def to_semantic_frame(
        self, *, name: str, source: str, confidence: float = 1.0
    ) -> SemanticFrame:
        """Export the learned rule through the existing WISE SymbolicRule contract."""
        _nonempty(name, "rule name")
        _nonempty(source, "rule source")
        predicates = []
        for feature in self.features:
            if not 1 <= len(feature.path) <= 3:
                raise ValueError("SymbolicRule export supports path depths from one to three")
            predicates.append({
                "path": [
                    {
                        "relation": relation,
                        "target_type": target_type,
                        "target_attribute": target_attribute,
                    }
                    for relation, target_type, target_attribute in feature.path
                ],
                "negated": False,
            })
        return SemanticFrame(
            task={
                "schema": SYMBOLIC_RULE_SCHEMA,
                "name": name,
                "root_type": self.root_type,
                "root_attribute": self.root_attribute,
                "predicates": predicates,
                "support": None,
                "counterexamples": None,
            },
            source=source,
            confidence=confidence,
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
        if (not isinstance(node.node_id, str) or not node.node_id.strip()
                or node.node_id in by_id):
            raise ValueError("world node IDs must be non-empty unique strings")
        if not isinstance(node.kind, str) or not node.kind.strip():
            raise ValueError("world node kinds must be non-empty strings")
        if (not isinstance(node.attributes, (set, frozenset, tuple, list))
                or any(not isinstance(value, str) or not value.strip()
                       for value in node.attributes)):
            raise ValueError("world node attributes must be non-empty strings")
        by_id[node.node_id] = node
    for edge in world.edges:
        if (not isinstance(edge.relation, str) or not edge.relation.strip()
                or edge.source not in by_id or edge.target not in by_id):
            raise ValueError("world edges must have a relation and reference existing nodes")
    return by_id


def _observed_paths(world: World, max_depth: int, max_features: int):
    by_id, adjacency = _world_index(world)
    paths: set[tuple[tuple[str, str, str], ...]] = {()}
    frontier = {(node.node_id, ()) for node in world.nodes}
    state_budget = max_features * 10
    visited_states = 0
    for _ in range(max_depth):
        next_frontier = set()
        for node_id, path in frontier:
            for relation, target_id in adjacency.get(node_id, ()):
                target = by_id[target_id]
                for attribute in target.attributes:
                    next_path = path + ((relation, target.kind, attribute),)
                    paths.add(next_path)
                    next_frontier.add((target_id, next_path))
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

    Only typed relation paths observed in the supplied World are considered.
    Search is deterministic, finite and explicitly bounded.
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
    if max_path_depth > 3:
        raise ValueError("max_path_depth cannot exceed the SymbolicRule contract limit of three")

    positive_nodes = [by_id[node_id] for node_id in positives]
    positive_types = {node.kind for node in positive_nodes}
    if len(positive_types) != 1:
        return RuleLearningResult(
            "no_solution", None, 0, 0, False,
            "positive examples must share one root node type for SymbolicRule export",
        )
    root_type = next(iter(positive_types))
    common_attributes = set(positive_nodes[0].attributes)
    for node in positive_nodes[1:]:
        common_attributes.intersection_update(node.attributes)
    if not common_attributes:
        return RuleLearningResult(
            "no_solution", None, 0, 0, False,
            "positive examples have no common root attribute",
        )
    root_attribute = min(
        common_attributes,
        key=lambda attribute: (
            -sum(
                by_id[node_id].kind != root_type
                or attribute not in by_id[node_id].attributes
                for node_id in negatives
            ),
            attribute,
        ),
    )
    eligible_negatives = tuple(
        node_id for node_id in negatives
        if by_id[node_id].kind == root_type
        and root_attribute in by_id[node_id].attributes
    )
    if not eligible_negatives:
        return RuleLearningResult(
            "found", LearnedConjunction(root_type, root_attribute, ()),
            0, 0, False,
            "root type/attribute alone separates the supplied examples",
        )

    by_id, adjacency = _world_index(world)
    paths = _observed_paths(world, max_path_depth, max_features)
    if paths is None:
        return RuleLearningResult(
            "truncated", None, 0, 0, True,
            "observed typed path vocabulary or traversal-state budget exceeded",
        )

    features = []
    explored = 0
    for path in paths:
        if not path:
            continue
        feature = RelationalFeature(path)
        if explored >= max_candidates:
            return RuleLearningResult(
                "truncated", None, explored, len(features), True,
                "feature evaluation exceeded max_candidates",
            )
        explored += 1
        if all(_matches_index(feature, node_id, by_id, adjacency)
               for node_id in positives):
            excluded = frozenset(
                node_id for node_id in eligible_negatives
                if not _matches_index(feature, node_id, by_id, adjacency)
            )
            if excluded:
                features.append((feature, excluded))

    # One representative per identical negative-exclusion signature suffices:
    # all retained features already cover every positive example.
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
            "no observed typed predicate separates eligible negative examples while covering all positives",
        )

    all_negatives = frozenset(eligible_negatives)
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
                rule = LearnedConjunction(
                    root_type, root_attribute,
                    tuple(candidates[index][0] for index in indices),
                )
                return RuleLearningResult(
                    "found", rule, explored + search_explored, len(candidates), False,
                    "smallest observed typed-predicate conjunction separates supplied examples",
                )
    return RuleLearningResult(
        "no_solution", None, explored + search_explored, len(candidates), False,
        "no conjunction in the observed typed-predicate vocabulary separates eligible negatives",
    )
