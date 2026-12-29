from __future__ import annotations

import random

from .grounder import PRIMITIVES
from .induction import Literal
from .induction_data import TargetSpecification, build_example
from .robust_induction import PartiallyObservedExample
from .world import World

RELATIONS = tuple(key.removeprefix("rel:") for key in PRIMITIVES if key.startswith("rel:"))


def build_partial_example(
    spec: TargetSpecification,
    seed: int,
    failed_literal: Literal | None = None,
    shifted_environment: bool = False,
    evidence_missing_rate: float = 0.0,
    label_noise_rate: float = 0.0,
    label_missing_rate: float = 0.0,
) -> PartiallyObservedExample:
    """Generate independent label corruption and relation-evidence omission."""
    for value, name in (
        (evidence_missing_rate, "evidence_missing_rate"),
        (label_noise_rate, "label_noise_rate"),
        (label_missing_rate, "label_missing_rate"),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(name + " must be between zero and one")

    source = build_example(
        spec,
        seed=seed,
        failed_literal=failed_literal,
        shifted_environment=shifted_environment,
    )
    rng = random.Random(seed ^ 0x5A17)
    unknown_relations = frozenset(
        relation for relation in RELATIONS
        if rng.random() < evidence_missing_rate
    )
    observed_edges = tuple(
        edge for edge in source.world.edges
        if not (edge.source == source.node_id and edge.relation in unknown_relations)
    )
    world = World(source.world.nodes, observed_edges)

    label: bool | None = source.positive
    if rng.random() < label_missing_rate:
        label = None
    elif rng.random() < label_noise_rate:
        label = not label

    return PartiallyObservedExample(
        world=world,
        node_id=source.node_id,
        label=label,
        unknown_relations=unknown_relations,
    )


def make_partial_dataset(
    spec: TargetSpecification,
    positives: int = 80,
    negatives_per_literal: int = 20,
    seed: int = 1000,
    shifted_environment: bool = False,
    evidence_missing_rate: float = 0.0,
    label_noise_rate: float = 0.0,
    label_missing_rate: float = 0.0,
) -> list[PartiallyObservedExample]:
    if positives < 2 or negatives_per_literal < 2:
        raise ValueError("need at least two positive and negative examples")
    out: list[PartiallyObservedExample] = []
    for index in range(positives):
        out.append(build_partial_example(
            spec,
            seed + index,
            shifted_environment=shifted_environment,
            evidence_missing_rate=evidence_missing_rate,
            label_noise_rate=label_noise_rate,
            label_missing_rate=label_missing_rate,
        ))
    for literal_index, literal in enumerate(spec.as_concept().literals):
        for index in range(negatives_per_literal):
            out.append(build_partial_example(
                spec,
                seed + 100_000 + literal_index * 10_000 + index,
                failed_literal=literal,
                shifted_environment=shifted_environment,
                evidence_missing_rate=evidence_missing_rate,
                label_noise_rate=label_noise_rate,
                label_missing_rate=label_missing_rate,
            ))
    random.Random(seed + 771).shuffle(out)
    return out
