from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

from .grounder import PRIMITIVES
from .world import World


@dataclass(frozen=True, order=True)
class Literal:
    """A small executable predicate over one candidate entity."""
    kind: str
    value: str
    target_type: str = ""
    target_attribute: str = ""

    @classmethod
    def node_type(cls, value: str) -> "Literal":
        return cls("node_type", value)

    @classmethod
    def node_attribute(cls, value: str) -> "Literal":
        return cls("node_attribute", value)

    @classmethod
    def outgoing_relation(cls, relation: str, target_type: str, target_attribute: str) -> "Literal":
        return cls("outgoing_relation", relation, target_type, target_attribute)

    def matches(self, world: World, node_id: str) -> bool:
        nodes = {node.node_id: node for node in world.nodes}
        node = nodes.get(node_id)
        if node is None:
            return False
        if self.kind == "node_type":
            return node.kind == self.value
        if self.kind == "node_attribute":
            return self.value in node.attributes
        if self.kind == "outgoing_relation":
            for edge in world.edges:
                if edge.source != node_id or edge.relation != self.value:
                    continue
                target = nodes.get(edge.target)
                if (
                    target is not None
                    and target.kind == self.target_type
                    and self.target_attribute in target.attributes
                ):
                    return True
            return False
        raise ValueError(f"unsupported literal kind: {self.kind}")


@dataclass(frozen=True)
class LabeledExample:
    world: World
    node_id: str
    positive: bool


@dataclass(frozen=True)
class InducedConcept:
    name: str
    literals: tuple[Literal, ...]
    support: int
    counterexamples: int
    training_accuracy: float

    @property
    def base_type(self) -> str:
        values = [x.value for x in self.literals if x.kind == "node_type"]
        if len(values) != 1:
            raise ValueError("induced concept must contain exactly one root type")
        return values[0]

    @property
    def base_attribute(self) -> str:
        values = [x.value for x in self.literals if x.kind == "node_attribute"]
        if len(values) != 1:
            raise ValueError("induced concept must contain exactly one root attribute")
        return values[0]

    def matches(self, world: World, node_id: str) -> bool:
        return all(literal.matches(world, node_id) for literal in self.literals)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "literals": [
                {
                    "kind": item.kind,
                    "value": item.value,
                    "target_type": item.target_type or None,
                    "target_attribute": item.target_attribute or None,
                }
                for item in self.literals
            ],
            "support": self.support,
            "counterexamples": self.counterexamples,
            "training_accuracy": self.training_accuracy,
        }


class ConceptInductionError(ValueError):
    pass


class ConceptInducer:
    """Induce a minimal conjunctive relational rule from labeled examples.

    No concept definition, task template, or complete query is provided to the
    learner. It searches a declared primitive feature vocabulary for the
    smallest conjunction that covers every positive example and excludes every
    negative example. This is a transparent symbolic program-induction baseline,
    not an unrestricted learner or a neural concept-discovery system.
    """

    @staticmethod
    def candidate_literals() -> tuple[Literal, ...]:
        kinds = [key.removeprefix("type:") for key in PRIMITIVES if key.startswith("type:")]
        attributes = [key.removeprefix("attr:") for key in PRIMITIVES if key.startswith("attr:")]
        relations = [key.removeprefix("rel:") for key in PRIMITIVES if key.startswith("rel:")]
        candidates = [Literal.node_type(value) for value in kinds]
        candidates.extend(Literal.node_attribute(value) for value in attributes)
        candidates.extend(
            Literal.outgoing_relation(rel, target_type, target_attribute)
            for rel in relations
            for target_type in kinds
            for target_attribute in attributes
        )
        return tuple(sorted(candidates))

    def induce(
        self,
        name: str,
        examples: Sequence[LabeledExample],
        max_literals: int = 6,
        max_candidates_for_search: int = 32,
    ) -> InducedConcept:
        if not name.strip():
            raise ConceptInductionError("concept name cannot be empty")
        positives = [ex for ex in examples if ex.positive]
        negatives = [ex for ex in examples if not ex.positive]
        if not positives or not negatives:
            raise ConceptInductionError("induction requires both positive and negative examples")
        for ex in examples:
            if not any(node.node_id == ex.node_id for node in ex.world.nodes):
                raise ConceptInductionError(f"example node {ex.node_id!r} is absent from its world")

        common: list[Literal] = []
        for candidate in self.candidate_literals():
            if all(candidate.matches(ex.world, ex.node_id) for ex in positives):
                if any(not candidate.matches(ex.world, ex.node_id) for ex in negatives):
                    common.append(candidate)

        # Keep the search bounded. If the ontology ever grows enough to exceed
        # this guard, fail visibly instead of silently producing a greedy guess.
        if len(common) > max_candidates_for_search:
            raise ConceptInductionError(
                f"{len(common)} common-positive literals exceed the exact-search bound "
                f"of {max_candidates_for_search}; reduce the ontology or use a bounded learner"
            )

        selected: tuple[Literal, ...] | None = None
        # Increasing cardinality gives a minimum-literal exact rule. Deterministic
        # ordering makes results reproducible across machines and runs.
        for size in range(1, min(max_literals, len(common)) + 1):
            for proposed in combinations(common, size):
                if all(
                    not all(literal.matches(ex.world, ex.node_id) for literal in proposed)
                    for ex in negatives
                ):
                    selected = tuple(proposed)
                    break
            if selected is not None:
                break

        if selected is None:
            raise ConceptInductionError(
                "no exact conjunctive concept found within max_literals; "
                "examples may be noisy or the target may require disjunction/negation"
            )

        correct = sum(
            all(literal.matches(ex.world, ex.node_id) for literal in selected) == ex.positive
            for ex in examples
        )
        accuracy = correct / len(examples)
        if accuracy != 1.0:
            raise AssertionError("internal induction error: selected rule is not consistent")
        return InducedConcept(
            name=name.strip(),
            literals=selected,
            support=len(positives),
            counterexamples=len(negatives),
            training_accuracy=accuracy,
        )


class ConceptLibrary:
    """Store concepts learned from examples and compose compatible concepts."""

    def __init__(self) -> None:
        self._concepts: dict[str, InducedConcept] = {}

    def add(self, concept: InducedConcept) -> None:
        if concept.name in self._concepts:
            raise ConceptInductionError(f"concept {concept.name!r} already exists")
        self._concepts[concept.name] = concept

    def get(self, name: str) -> InducedConcept:
        return self._concepts[name]

    def compose(self, name: str, *concept_names: str) -> InducedConcept:
        if not concept_names:
            raise ConceptInductionError("composition needs at least one learned concept")
        parts = [self.get(item) for item in concept_names]
        bases = {(item.base_type, item.base_attribute) for item in parts}
        if len(bases) != 1:
            raise ConceptInductionError("concepts can only be conjunctively composed when their root types and attributes agree")
        literals = tuple(sorted({literal for item in parts for literal in item.literals}))
        if not any(x.kind == "node_type" for x in literals) or not any(x.kind == "node_attribute" for x in literals):
            raise ConceptInductionError("composed concept lost its root type or attribute")
        composed = InducedConcept(
            name=name,
            literals=literals,
            support=min(item.support for item in parts),
            counterexamples=sum(item.counterexamples for item in parts),
            training_accuracy=1.0,
        )
        self.add(composed)
        return composed

    def classify(self, concept_name: str, world: World) -> list[str]:
        concept = self.get(concept_name)
        return sorted(node.node_id for node in world.nodes if concept.matches(world, node.node_id))
