from __future__ import annotations

import random
from dataclasses import replace

from .robust_induction import PartiallyObservedExample
from .robust_induction_v06 import LabeledGraphExample
from .robust_data_v06 import make_component_dataset
from .world import Edge, Node, World


ALIAS_RELATIONS = ("signal_a", "signal_b", "signal_c")
DECOY_RELATION = "signal_decoy"


def make_alias_component_dataset(
    positives: int = 72,
    negatives: int = 72,
    seed: int = 1000,
    domain: str = "behavioral_equivalence",
    decoy_rate: float = 0.70,
) -> list[LabeledGraphExample]:
    """Replace one hidden relation with per-example opaque aliases.

    The task generator's canonical relation is used only by this data fixture.
    The inducer receives only the resulting graph labels and observations.
    A same-context decoy relation occurs at a different class-conditional rate
    so the benchmark can test whether label-conditioned profiles reject it.
    """
    if not 0.0 <= decoy_rate <= 1.0:
        raise ValueError("decoy_rate must be between zero and one")
    source = make_component_dataset(
        "alpha", positives=positives, negatives=negatives,
        seed=seed, domain=domain,
    )
    rng = random.Random(seed ^ 0xB30A)
    result: list[LabeledGraphExample] = []
    class_counts = {True: 0, False: 0}
    class_offsets = {
        True: rng.randrange(len(ALIAS_RELATIONS)),
        False: rng.randrange(len(ALIAS_RELATIONS)),
    }
    for index, item in enumerate(source):
        # Counterbalance aliases within each label class. This prevents a
        # random alias-frequency imbalance from becoming a false negative
        # for the equivalence learner's class-conditional profile comparison.
        nodes_by_id = {node.node_id: node for node in item.world.nodes}
        edges: list[Edge] = []
        for edge in item.world.edges:
            target = nodes_by_id.get(edge.target)
            if (
                edge.source == item.node_id
                and edge.relation == "connected_to"
                and target is not None
                and target.kind == "tree"
                and "red" in target.attributes
            ):
                # Balance only over examples where the target relation is
                # actually present. Negative near-miss graphs may omit it.
                ordinal = class_counts[item.positive]
                class_counts[item.positive] += 1
                alias = ALIAS_RELATIONS[
                    (ordinal + class_offsets[item.positive]) % len(ALIAS_RELATIONS)
                ]
                edges.append(Edge(edge.source, alias, edge.target))
            else:
                edges.append(edge)

        nodes = list(item.world.nodes)
        if rng.random() < decoy_rate:
            decoy_id = f"{domain}_{seed}_{index}_same_context_decoy"
            nodes.append(Node(decoy_id, "tree", frozenset({"red"})))
            edges.append(Edge(item.node_id, DECOY_RELATION, decoy_id))

        result.append(LabeledGraphExample(
            World(tuple(nodes), tuple(edges)), item.node_id, item.positive
        ))
    return result


def add_incomplete_and_noisy_evidence(
    examples: list[LabeledGraphExample],
    seed: int,
    unknown_rate: float = 0.08,
    label_noise_rate: float = 0.04,
    label_missing_rate: float = 0.04,
) -> list[PartiallyObservedExample]:
    """Create masked relation evidence and noisy/missing labels reproducibly."""
    for rate, name in (
        (unknown_rate, "unknown_rate"),
        (label_noise_rate, "label_noise_rate"),
        (label_missing_rate, "label_missing_rate"),
    ):
        if not 0.0 <= rate <= 1.0:
            raise ValueError(name + " must be between zero and one")

    rng = random.Random(seed ^ 0x8C11)
    out: list[PartiallyObservedExample] = []
    for item in examples:
        relations = {edge.relation for edge in item.world.edges}
        unknown = frozenset(
            relation for relation in relations if rng.random() < unknown_rate
        )
        label: bool | None = item.positive
        if rng.random() < label_missing_rate:
            label = None
        elif rng.random() < label_noise_rate:
            label = not label
        out.append(PartiallyObservedExample(
            world=item.world,
            node_id=item.node_id,
            label=label,
            unknown_relations=unknown,
        ))
    return out
