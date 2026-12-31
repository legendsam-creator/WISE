from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

from .robust_induction_v06 import LabeledGraphExample
from .world import Edge, Node, World


@dataclass(frozen=True)
class PrimitiveInventory:
    """Observed token inventory grouped by structural role, not English meaning."""
    node_types: frozenset[str]
    attributes: frozenset[str]
    relations: frozenset[str]
    examples_seen: int
    worlds_seen: int

    @property
    def total_symbols(self) -> int:
        return len(self.node_types) + len(self.attributes) + len(self.relations)

    def to_dict(self) -> dict:
        return {
            "node_types": sorted(self.node_types),
            "attributes": sorted(self.attributes),
            "relations": sorted(self.relations),
            "examples_seen": self.examples_seen,
            "worlds_seen": self.worlds_seen,
            "total_symbols": self.total_symbols,
        }


def discover_primitive_inventory(examples: Sequence[LabeledGraphExample]) -> PrimitiveInventory:
    """Discover which opaque symbols occur as types, attributes and relations.

    This is structural role induction only. It deliberately does not claim to
    infer natural-language meanings or synonym equivalence.
    """
    if not examples:
        raise ValueError("at least one labeled example is required")
    node_types: set[str] = set()
    attributes: set[str] = set()
    relations: set[str] = set()
    world_signatures: set[tuple] = set()
    for item in examples:
        node_types.update(node.kind for node in item.world.nodes)
        for node in item.world.nodes:
            attributes.update(node.attributes)
        relations.update(edge.relation for edge in item.world.edges)
        world_signatures.add((tuple(sorted(n.node_id for n in item.world.nodes)),
                              tuple(sorted((e.source, e.relation, e.target) for e in item.world.edges))))
    if not node_types or not attributes:
        raise ValueError("examples must contain typed nodes with attributes")
    return PrimitiveInventory(
        frozenset(node_types), frozenset(attributes), frozenset(relations),
        len(examples), len(world_signatures),
    )


@dataclass(frozen=True)
class OpaqueVocabulary:
    type_map: dict[str, str]
    attribute_map: dict[str, str]
    relation_map: dict[str, str]

    @classmethod
    def from_inventory(cls, inventory: PrimitiveInventory, seed: int = 0) -> "OpaqueVocabulary":
        rng = random.Random(seed)

        def build(values: Iterable[str], prefix: str) -> dict[str, str]:
            ordered = sorted(values)
            labels = [f"{prefix}_{index:03d}" for index in range(len(ordered))]
            rng.shuffle(labels)
            return dict(zip(ordered, labels))

        return cls(
            build(inventory.node_types, "TYPE"),
            build(inventory.attributes, "ATTR"),
            build(inventory.relations, "REL"),
        )

    def transform_world(self, world: World) -> World:
        missing_types = {node.kind for node in world.nodes} - self.type_map.keys()
        missing_attrs = {attr for node in world.nodes for attr in node.attributes} - self.attribute_map.keys()
        missing_relations = {edge.relation for edge in world.edges} - self.relation_map.keys()
        if missing_types or missing_attrs or missing_relations:
            raise ValueError("world contains symbols absent from the discovered inventory")
        nodes = tuple(Node(
            node.node_id,
            self.type_map[node.kind],
            frozenset(self.attribute_map[attr] for attr in node.attributes),
        ) for node in world.nodes)
        edges = tuple(Edge(
            edge.source, self.relation_map[edge.relation], edge.target
        ) for edge in world.edges)
        return World(nodes, edges)

    def transform_examples(self, examples: Sequence[LabeledGraphExample]) -> list[LabeledGraphExample]:
        return [
            LabeledGraphExample(self.transform_world(item.world), item.node_id, item.positive)
            for item in examples
        ]

    def to_dict(self) -> dict:
        return {
            "type_symbols": len(self.type_map),
            "attribute_symbols": len(self.attribute_map),
            "relation_symbols": len(self.relation_map),
        }
