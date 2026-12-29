from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from .composition import ConceptQuery, RelationConstraint
from .grounder import PRIMITIVES
from .world import Edge, Node, World

ATTRS = tuple(k.removeprefix("attr:") for k in PRIMITIVES if k.startswith("attr:"))
TYPES = tuple(k.removeprefix("type:") for k in PRIMITIVES if k.startswith("type:"))
RELS = tuple(k.removeprefix("rel:") for k in PRIMITIVES if k.startswith("rel:"))


def choose_alias(canonical: str, rng: random.Random) -> str:
    return rng.choice(PRIMITIVES[canonical])


def render_query(query: ConceptQuery, rng: random.Random, variant: int | None = None) -> str:
    action = {
        "count": ["count", "how many", "give the number of", "what is the total of"],
        "list": ["list", "show", "find", "identify"],
        "exists": ["does there exist", "is there", "check whether any"],
    }[query.action]
    action_text = rng.choice(action)
    base_attr = choose_alias("attr:" + query.base_attribute, rng)
    base_type = choose_alias("type:" + query.base_type, rng)
    if variant is None:
        variant = rng.randrange(4)
    if variant == 0:
        phrase = f"{action_text} the {base_attr} {base_type}"
        for c in query.constraints:
            rel = choose_alias("rel:" + c.relation, rng)
            attr = choose_alias("attr:" + c.target_attribute, rng)
            typ = choose_alias("type:" + c.target_type, rng)
            phrase += f" {rel} to the {attr} {typ}"
        return phrase
    if variant == 1:
        phrase = f"{action_text} every {base_attr} {base_type}"
        for c in query.constraints:
            rel = choose_alias("rel:" + c.relation, rng)
            attr = choose_alias("attr:" + c.target_attribute, rng)
            typ = choose_alias("type:" + c.target_type, rng)
            phrase += f" that is {rel} by the {attr} {typ}"
        return phrase
    if variant == 2:
        phrase = f"{action_text} {base_attr} {base_type}"
        for c in query.constraints:
            rel = choose_alias("rel:" + c.relation, rng)
            attr = choose_alias("attr:" + c.target_attribute, rng)
            typ = choose_alias("type:" + c.target_type, rng)
            phrase += f" which are {rel} with {attr} {typ}"
        return phrase
    phrase = f"{action_text} the {base_attr} {base_type} satisfying all conditions: "
    parts = []
    for c in query.constraints:
        rel = choose_alias("rel:" + c.relation, rng)
        attr = choose_alias("attr:" + c.target_attribute, rng)
        typ = choose_alias("type:" + c.target_type, rng)
        parts.append(f"{rel} {attr} {typ}")
    return phrase + " and ".join(parts)


def make_random_query(rng: random.Random, min_constraints: int = 1, max_constraints: int = 4,
                      action: str | None = None) -> ConceptQuery:
    n = rng.randint(min_constraints, max_constraints)
    pool = [(r, t, a) for r in RELS for t in TYPES for a in ATTRS]
    picked = rng.sample(pool, n)
    constraints = tuple(RelationConstraint(*x) for x in picked)
    return ConceptQuery(
        action=action or rng.choice(("count", "list", "exists")),
        base_type=rng.choice(TYPES),
        base_attribute=rng.choice(ATTRS),
        constraints=constraints,
    )


def make_world(rng: random.Random, nodes_per_type: int = 8, edge_probability: float = 0.16) -> World:
    nodes: list[Node] = []
    for typ in TYPES:
        for i in range(nodes_per_type):
            node_id = f"{typ[:2]}_{i:02d}"
            attr = rng.choice(ATTRS)
            nodes.append(Node(node_id, typ, frozenset({attr})))
    edges: list[Edge] = []
    for source in nodes:
        for target in nodes:
            if source.node_id == target.node_id:
                continue
            if rng.random() < edge_probability:
                edges.append(Edge(source.node_id, rng.choice(RELS), target.node_id))
    return World(tuple(nodes), tuple(edges))


@dataclass(frozen=True)
class Example:
    text: str
    query: ConceptQuery
    world: World
    expected: int | bool | list[str]


def make_examples(count: int, seed: int, min_constraints: int, max_constraints: int,
                  actions: Iterable[str] = ("count", "list", "exists")) -> list[Example]:
    from .world import reference_evaluate
    rng = random.Random(seed)
    out = []
    actions = tuple(actions)
    for i in range(count):
        query = make_random_query(rng, min_constraints, max_constraints, rng.choice(actions))
        world = make_world(rng)
        out.append(Example(render_query(query, rng, variant=i % 4), query, world,
                           reference_evaluate(world, query)))
    return out
