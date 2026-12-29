from __future__ import annotations

import random
from dataclasses import dataclass

from .robust_induction_v06 import LabeledGraphExample, PathPattern, PathStep
from .world import Edge, Node, World


ROOT_TYPE = "device"
ROOT_ATTRIBUTE = "green"

ALPHA = PathPattern((
    PathStep("connected_to", "tree", "red"),
    PathStep("protected_by", "guardian", "silver"),
    PathStep("supports", "tower", "blue"),
))
BETA = PathPattern((
    PathStep("contains", "stone", "blue"),
    PathStep("supports", "tower", "blue"),
))
BLOCKER = PathPattern((
    PathStep("adjacent_to", "tower", "blue"),
    PathStep("above", "stone", "red"),
))


@dataclass(frozen=True)
class HeldOutCompositionExample:
    world: World
    node_id: str
    alpha_present: bool
    beta_present: bool
    blocker_present: bool
    positive: bool


def _append_path(
    nodes: list[Node],
    edges: list[Edge],
    root_id: str,
    pattern: PathPattern,
    include_steps: int | None = None,
    prefix: str = "path",
) -> None:
    count = len(pattern.steps) if include_steps is None else include_steps
    source_id = root_id
    for index, step in enumerate(pattern.steps[:count]):
        target_id = f"{prefix}_{index}"
        nodes.append(Node(target_id, step.target_type, frozenset({step.target_attribute})))
        edges.append(Edge(source_id, step.relation, target_id))
        source_id = target_id


def _make_world(
    active: dict[str, bool],
    seed: int,
    domain: str,
    partial_near_misses: bool = True,
) -> World:
    rng = random.Random(seed)
    root_id = f"{domain}_{seed}_root"
    nodes = [Node(root_id, ROOT_TYPE, frozenset({ROOT_ATTRIBUTE}))]
    edges: list[Edge] = []
    patterns = {"alpha": ALPHA, "beta": BETA, "blocker": BLOCKER}

    for name, pattern in patterns.items():
        if active.get(name, False):
            _append_path(nodes, edges, root_id, pattern, prefix=f"{domain}_{seed}_{name}")
        elif partial_near_misses and rng.random() < 0.35:
            _append_path(
                nodes,
                edges,
                root_id,
                pattern,
                include_steps=max(1, pattern.depth - 1),
                prefix=f"{domain}_{seed}_{name}_near",
            )

    distractor_count = rng.randint(3, 9) if domain.startswith("heldout") else rng.randint(2, 5)
    distractor_ids: list[str] = []
    options = (
        ("tree", "red"), ("guardian", "silver"), ("stone", "blue"),
        ("tower", "blue"), ("vehicle", "blue"),
    )
    for index in range(distractor_count):
        node_id = f"{domain}_{seed}_decoy_{index}"
        node_type, attribute = rng.choice(options)
        nodes.append(Node(node_id, node_type, frozenset({attribute})))
        distractor_ids.append(node_id)
    for index in range(max(0, distractor_count - 1)):
        source_id = distractor_ids[index]
        target_id = distractor_ids[index + 1]
        relation = rng.choice((
            "connected_to", "protected_by", "contains", "supports",
            "adjacent_to", "above",
        ))
        edges.append(Edge(source_id, relation, target_id))

    return World(tuple(nodes), tuple(edges))


def make_component_dataset(
    pattern_name: str,
    positives: int = 60,
    negatives: int = 60,
    seed: int = 100,
    domain: str = "component_train",
) -> list[LabeledGraphExample]:
    if pattern_name not in {"alpha", "beta", "blocker"}:
        raise ValueError("unknown component name")
    if positives < 2 or negatives < 2:
        raise ValueError("need at least two positive and negative examples")
    result: list[LabeledGraphExample] = []
    for index in range(positives):
        world = _make_world(
            {pattern_name: True},
            seed + index,
            domain,
            partial_near_misses=False,
        )
        result.append(LabeledGraphExample(world, world.nodes[0].node_id, True))
    for index in range(negatives):
        world = _make_world(
            {pattern_name: False},
            seed + 100_000 + index,
            domain,
            partial_near_misses=True,
        )
        result.append(LabeledGraphExample(world, world.nodes[0].node_id, False))
    random.Random(seed + 71).shuffle(result)
    return result


def make_heldout_composition_dataset(
    repetitions_per_state: int = 40,
    seed: int = 900_000,
) -> list[HeldOutCompositionExample]:
    if repetitions_per_state < 1:
        raise ValueError("repetitions_per_state must be positive")
    result: list[HeldOutCompositionExample] = []
    index = 0
    for alpha_present in (False, True):
        for beta_present in (False, True):
            for blocker_present in (False, True):
                for repeat in range(repetitions_per_state):
                    local_seed = seed + index * 37 + repeat
                    world = _make_world(
                        {
                            "alpha": alpha_present,
                            "beta": beta_present,
                            "blocker": blocker_present,
                        },
                        local_seed,
                        "heldout_transfer",
                        partial_near_misses=True,
                    )
                    root_id = world.nodes[0].node_id
                    label = (alpha_present or beta_present) and not blocker_present
                    result.append(HeldOutCompositionExample(
                        world,
                        root_id,
                        alpha_present,
                        beta_present,
                        blocker_present,
                        label,
                    ))
                index += 1
    random.Random(seed ^ 0x51A7).shuffle(result)
    return result
