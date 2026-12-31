from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .ontology import PRIMITIVES
from .induction import InducedConcept, LabeledExample, Literal
from .world import Edge, Node, World

TYPES = tuple(key.removeprefix("type:") for key in PRIMITIVES if key.startswith("type:"))
ATTRS = tuple(key.removeprefix("attr:") for key in PRIMITIVES if key.startswith("attr:"))
RELS = tuple(key.removeprefix("rel:") for key in PRIMITIVES if key.startswith("rel:"))


def _different(options: Sequence[str], value: str) -> str:
    return next(item for item in options if item != value)


@dataclass(frozen=True)
class TargetSpecification:
    """Ground-truth program used only by the synthetic data generator."""
    root_type: str
    root_attribute: str
    required_edges: tuple[Literal, ...]

    def as_concept(self, name: str = "oracle") -> InducedConcept:
        literals = (
            Literal.node_type(self.root_type),
            Literal.node_attribute(self.root_attribute),
            *self.required_edges,
        )
        return InducedConcept(name, tuple(sorted(literals)), 1, 1, 1.0)


def build_example(
    spec: TargetSpecification,
    seed: int,
    failed_literal: Literal | None = None,
    shifted_environment: bool = False,
) -> LabeledExample:
    """Build one labeled entity example, optionally in a shifted graph environment."""
    rng = random.Random(seed)
    prefix = f"novel_domain_{seed}_" if shifted_environment else f"train_domain_{seed}_"
    root_type = spec.root_type
    root_attr = spec.root_attribute
    if failed_literal is not None and failed_literal.kind == "node_type":
        root_type = _different(TYPES, root_type)
    if failed_literal is not None and failed_literal.kind == "node_attribute":
        root_attr = _different(ATTRS, root_attr)

    root_id = prefix + "root"
    nodes = [Node(root_id, root_type, frozenset({root_attr}))]
    edges: list[Edge] = []
    all_features = set(spec.required_edges)
    for index, literal in enumerate(spec.required_edges):
        target_id = prefix + f"target_{index}"
        nodes.append(Node(target_id, literal.target_type, frozenset({literal.target_attribute})))
        if literal != failed_literal:
            edges.append(Edge(root_id, literal.value, target_id))

    # Add irrelevant entities and edges to alter graph density and naming across
    # domains. They are prevented from accidentally satisfying required literals.
    distractor_count = 12 if shifted_environment else 4
    for index in range(distractor_count):
        node_id = prefix + f"decoy_{index}"
        kind = rng.choice(TYPES)
        attr = rng.choice(ATTRS)
        nodes.append(Node(node_id, kind, frozenset({attr})))
        relation = rng.choice(RELS)
        proposed = Literal.outgoing_relation(relation, kind, attr)
        if proposed not in all_features and rng.random() < (0.8 if shifted_environment else 0.35):
            edges.append(Edge(root_id, relation, node_id))

    expected = failed_literal is None
    return LabeledExample(World(tuple(nodes), tuple(edges)), root_id, expected)


def make_induction_dataset(
    spec: TargetSpecification,
    positives: int = 48,
    negatives_per_literal: int = 24,
    seed: int = 100,
    shifted_environment: bool = False,
) -> list[LabeledExample]:
    if positives < 2 or negatives_per_literal < 2:
        raise ValueError("need at least two positive and negative examples")
    out: list[LabeledExample] = []
    for index in range(positives):
        out.append(build_example(spec, seed + index, shifted_environment=shifted_environment))
    for literal_index, literal in enumerate(spec.as_concept().literals):
        # The generator provides a balanced set of near-miss negatives, each
        # violating exactly one required literal. The learner is not told which.
        for index in range(negatives_per_literal):
            out.append(build_example(
                spec,
                seed + 100_000 + literal_index * 10_000 + index,
                failed_literal=literal,
                shifted_environment=shifted_environment,
            ))
    random.Random(seed + 77).shuffle(out)
    return out


def make_shifted_concept_composition_dataset(
    spec: TargetSpecification,
    positives: int = 60,
    negatives_per_literal: int = 35,
    seed: int = 500_000,
) -> list[LabeledExample]:
    return make_induction_dataset(
        spec,
        positives=positives,
        negatives_per_literal=negatives_per_literal,
        seed=seed,
        shifted_environment=True,
    )
