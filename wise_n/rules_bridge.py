"""Turn WISE's existing worlds and queries into facts and rules for the engine."""

from __future__ import annotations

import itertools

from .composition import ConceptQuery
from .rules_engine import Fact, Rulebook
from .world import World


def world_facts(world: World) -> set[Fact]:
    facts: set[Fact] = set()
    for node in world.nodes:
        facts.add(("kind_of", node.node_id, node.kind))
        facts.update(("attr", node.node_id, a) for a in node.attributes)
    facts.update(("edge", e.source, e.relation, e.target) for e in world.edges)
    return facts


def query_rule(query: ConceptQuery) -> str:
    """One rule, selected(X0), equivalent to the query's type and constraints."""
    numbers = itertools.count(1)
    body = ["kind_of(X0, %s)" % query.base_type, "attr(X0, %s)" % query.base_attribute]

    def walk(source: str, constraints) -> None:
        for c in constraints:
            target = "X%d" % next(numbers)
            body.extend([
                "edge(%s, %s, %s)" % (source, c.relation, target),
                "kind_of(%s, %s)" % (target, c.target_type),
                "attr(%s, %s)" % (target, c.target_attribute),
            ])
            walk(target, c.target_constraints)

    walk("X0", query.constraints)
    return "selected(X0) :- %s." % ", ".join(body)


def answer_with_rules(world: World, query: ConceptQuery) -> int | bool | list[str]:
    store = Rulebook(query_rule(query)).infer(world_facts(world))
    selected = sorted(f[1] for f in store.by_pred.get("selected", []))
    if query.action == "count":
        return len(selected)
    if query.action == "exists":
        return bool(selected)
    return selected
