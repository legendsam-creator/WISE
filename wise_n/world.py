from __future__ import annotations

from dataclasses import dataclass

from .composition import ConceptQuery


@dataclass(frozen=True)
class Node:
    node_id: str
    kind: str
    attributes: frozenset[str]


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str


@dataclass(frozen=True)
class World:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]

    def evaluate(self, query: ConceptQuery) -> int | bool | list[str]:
        by_id = {n.node_id: n for n in self.nodes}
        outgoing: dict[str, list[Edge]] = {}
        for edge in self.edges:
            outgoing.setdefault(edge.source, []).append(edge)

        def matches(node_id: str, base_type: str, base_attribute: str, constraints) -> bool:
            node = by_id.get(node_id)
            if node is None or node.kind != base_type or base_attribute not in node.attributes:
                return False
            for constraint in constraints:
                found = False
                for edge in outgoing.get(node_id, ()):
                    if edge.relation != constraint.relation:
                        continue
                    if matches(edge.target, constraint.target_type, constraint.target_attribute,
                               constraint.target_constraints):
                        found = True
                        break
                if not found:
                    return False
            return True

        selected = sorted(
            node.node_id for node in self.nodes
            if matches(node.node_id, query.base_type, query.base_attribute, query.constraints)
        )
        if query.action == "count":
            return len(selected)
        if query.action == "exists":
            return bool(selected)
        if query.action in ("list", "matches"):
            return selected
        raise ValueError(f"unsupported query action: {query.action}")


def reference_evaluate(world: World, query: ConceptQuery) -> int | bool | list[str]:
    """Independent recursive evaluator, intentionally not sharing the fast path."""
    def satisfies(candidate: Node, entity_type: str, attribute: str, requirements) -> bool:
        if candidate.kind != entity_type or attribute not in candidate.attributes:
            return False
        for requirement in requirements:
            requirement_satisfied = False
            for edge in world.edges:
                if edge.source != candidate.node_id or edge.relation != requirement.relation:
                    continue
                for target in world.nodes:
                    if target.node_id == edge.target and satisfies(
                        target, requirement.target_type, requirement.target_attribute,
                        requirement.target_constraints,
                    ):
                        requirement_satisfied = True
                        break
                if requirement_satisfied:
                    break
            if not requirement_satisfied:
                return False
        return True

    answers = sorted(
        node.node_id for node in world.nodes
        if satisfies(node, query.base_type, query.base_attribute, query.constraints)
    )
    if query.action == "count":
        return len(answers)
    if query.action == "exists":
        return bool(answers)
    return answers
