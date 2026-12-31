from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Sequence

from .grounder import PRIMITIVES
from .induction import ConceptInductionError, Literal
from .world import World


@dataclass(frozen=True)
class PartiallyObservedExample:
    """An example with optional labels and explicitly unknown relation evidence."""
    world: World
    node_id: str
    label: bool | None
    unknown_relations: frozenset[str] = frozenset()

    def literal_state(self, literal: Literal) -> bool | None:
        if literal.kind == "outgoing_relation" and literal.value in self.unknown_relations:
            return None
        return literal.matches(self.world, self.node_id)


def candidate_literals() -> tuple[Literal, ...]:
    types = [key.removeprefix("type:") for key in PRIMITIVES if key.startswith("type:")]
    attributes = [key.removeprefix("attr:") for key in PRIMITIVES if key.startswith("attr:")]
    relations = [key.removeprefix("rel:") for key in PRIMITIVES if key.startswith("rel:")]
    out = [Literal.node_type(value) for value in types]
    out.extend(Literal.node_attribute(value) for value in attributes)
    out.extend(
        Literal.outgoing_relation(relation, target_type, target_attribute)
        for relation in relations
        for target_type in types
        for target_attribute in attributes
    )
    return tuple(sorted(out))


def _rule_state(states: Sequence[bool | None]) -> bool | None:
    if any(state is False for state in states):
        return False
    if all(state is True for state in states):
        return True
    return None


@dataclass(frozen=True)
class RobustConcept:
    name: str
    literals: tuple[Literal, ...]
    labeled_positive_examples: int
    labeled_negative_examples: int
    training_balanced_accuracy: float
    training_coverage: float
    candidate_count: int

    def predict(self, example: PartiallyObservedExample) -> bool | None:
        return _rule_state([example.literal_state(item) for item in self.literals])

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
            "labeled_positive_examples": self.labeled_positive_examples,
            "labeled_negative_examples": self.labeled_negative_examples,
            "training_balanced_accuracy": self.training_balanced_accuracy,
            "training_coverage": self.training_coverage,
            "candidate_count": self.candidate_count,
        }


class NoiseRobustInducer:
    """Bounded minimum-complexity conjunction induction under noisy evidence."""

    def __init__(
        self,
        max_literals: int = 5,
        max_candidate_literals: int = 14,
        min_positive_support: float = 0.55,
        min_discrimination_gap: float = 0.03,
        complexity_tolerance: float = 0.002,
    ) -> None:
        if max_literals < 2 or max_candidate_literals < 2:
            raise ValueError("search bounds must allow a root type and attribute")
        self.max_literals = max_literals
        self.max_candidate_literals = max_candidate_literals
        self.min_positive_support = min_positive_support
        self.min_discrimination_gap = min_discrimination_gap
        self.complexity_tolerance = complexity_tolerance

    def induce(self, name: str, examples: Sequence[PartiallyObservedExample]) -> RobustConcept:
        if not name.strip():
            raise ConceptInductionError("concept name cannot be empty")
        labeled = [item for item in examples if item.label is not None]
        positives = [item for item in labeled if item.label is True]
        negatives = [item for item in labeled if item.label is False]
        if not positives or not negatives:
            raise ConceptInductionError("robust induction requires labeled positive and negative examples")

        universe = candidate_literals()
        matrix = {
            literal: [item.literal_state(literal) for item in labeled]
            for literal in universe
        }

        ranked: list[tuple[float, float, Literal]] = []
        positive_indices = [i for i, item in enumerate(labeled) if item.label is True]
        negative_indices = [i for i, item in enumerate(labeled) if item.label is False]
        for literal in universe:
            pos_known = [matrix[literal][i] for i in positive_indices if matrix[literal][i] is not None]
            neg_known = [matrix[literal][i] for i in negative_indices if matrix[literal][i] is not None]
            if not pos_known or not neg_known:
                continue
            pos_rate = sum(state is True for state in pos_known) / len(pos_known)
            neg_rate = sum(state is True for state in neg_known) / len(neg_known)
            gap = pos_rate - neg_rate
            if pos_rate >= self.min_positive_support and gap >= self.min_discrimination_gap:
                ranked.append((gap, pos_rate, literal))

        ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
        candidates = [row[2] for row in ranked[: self.max_candidate_literals]]
        if not any(item.kind == "node_type" for item in candidates):
            raise ConceptInductionError("no discriminative root-type predicate survived candidate filtering")
        if not any(item.kind == "node_attribute" for item in candidates):
            raise ConceptInductionError("no discriminative root-attribute predicate survived candidate filtering")

        def score(rule: tuple[Literal, ...]) -> tuple[float, float]:
            tp = tn = covered = 0
            for index, example in enumerate(labeled):
                prediction = _rule_state([matrix[item][index] for item in rule])
                if prediction is not None:
                    covered += 1
                if example.label is True and prediction is True:
                    tp += 1
                if example.label is False and prediction is False:
                    tn += 1
            balanced_accuracy = 0.5 * (tp / len(positives) + tn / len(negatives))
            return balanced_accuracy, covered / len(labeled)

        evaluated: list[tuple[float, float, tuple[Literal, ...]]] = []
        for size in range(2, min(self.max_literals, len(candidates)) + 1):
            for proposed in combinations(candidates, size):
                if sum(item.kind == "node_type" for item in proposed) != 1:
                    continue
                if sum(item.kind == "node_attribute" for item in proposed) != 1:
                    continue
                balanced_accuracy, coverage = score(proposed)
                evaluated.append((balanced_accuracy, coverage, tuple(proposed)))

        if not evaluated:
            raise ConceptInductionError("no valid type-and-attribute conjunction fits the search bound")
        best_accuracy = max(row[0] for row in evaluated)
        near_best = [
            row for row in evaluated
            if row[0] >= best_accuracy - self.complexity_tolerance
        ]
        near_best.sort(key=lambda row: (len(row[2]), -row[1], row[2]))
        selected_accuracy, selected_coverage, selected = near_best[0]
        return RobustConcept(
            name=name.strip(),
            literals=selected,
            labeled_positive_examples=len(positives),
            labeled_negative_examples=len(negatives),
            training_balanced_accuracy=selected_accuracy,
            training_coverage=selected_coverage,
            candidate_count=len(candidates),
        )


@dataclass
class _TreeNode:
    prediction: bool
    feature: Literal | None = None
    branches: dict[bool | None, "_TreeNode"] = field(default_factory=dict)


class TernaryDecisionTree:
    """Greedy Gini tree baseline with true, false and unknown branches."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 3) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self._root: _TreeNode | None = None

    @staticmethod
    def _majority(examples: Sequence[PartiallyObservedExample]) -> bool:
        return sum(item.label is True for item in examples) * 2 > len(examples)

    @staticmethod
    def _gini(examples: Sequence[PartiallyObservedExample]) -> float:
        if not examples:
            return 0.0
        rate = sum(item.label is True for item in examples) / len(examples)
        return 2.0 * rate * (1.0 - rate)

    def fit(self, examples: Sequence[PartiallyObservedExample]) -> "TernaryDecisionTree":
        labeled = [item for item in examples if item.label is not None]
        if not any(item.label is True for item in labeled) or not any(item.label is False for item in labeled):
            raise ValueError("decision tree requires labeled positive and negative examples")
        features = candidate_literals()
        matrix = {
            feature: [item.literal_state(feature) for item in labeled]
            for feature in features
        }

        def grow(indices: list[int], depth: int, used: frozenset[Literal]) -> _TreeNode:
            rows = [labeled[index] for index in indices]
            node = _TreeNode(self._majority(rows))
            if depth >= self.max_depth or len(rows) < self.min_samples_leaf * 2:
                return node
            parent_impurity = self._gini(rows)
            best_gain = 0.0
            best_feature: Literal | None = None
            best_groups: dict[bool | None, list[int]] | None = None
            for feature in features:
                if feature in used:
                    continue
                groups: dict[bool | None, list[int]] = {True: [], False: [], None: []}
                for index in indices:
                    groups[matrix[feature][index]].append(index)
                nonempty = {key: value for key, value in groups.items() if value}
                if len(nonempty) < 2 or any(
                    len(value) < self.min_samples_leaf for value in nonempty.values()
                ):
                    continue
                weighted = sum(
                    len(group) / len(indices) * self._gini([labeled[index] for index in group])
                    for group in nonempty.values()
                )
                gain = parent_impurity - weighted
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feature = feature
                    best_groups = nonempty
            if best_feature is None or best_groups is None:
                return node
            node.feature = best_feature
            next_used = used | {best_feature}
            node.branches = {
                state: grow(group, depth + 1, next_used)
                for state, group in best_groups.items()
            }
            return node

        self._root = grow(list(range(len(labeled))), 0, frozenset())
        return self

    def predict(self, example: PartiallyObservedExample) -> bool:
        if self._root is None:
            raise RuntimeError("decision tree has not been fitted")
        node = self._root
        while node.feature is not None:
            state = example.literal_state(node.feature)
            child = node.branches.get(state)
            if child is None:
                return node.prediction
            node = child
        return node.prediction


def evaluate_predictions(examples: Iterable[PartiallyObservedExample], predictor) -> dict[str, float | int]:
    tp = tn = fp = fn = abstained_positive = abstained_negative = 0
    total = 0
    for example in examples:
        if example.label is None:
            continue
        total += 1
        prediction = predictor(example)
        if prediction is None:
            if example.label:
                abstained_positive += 1
            else:
                abstained_negative += 1
        elif prediction and example.label:
            tp += 1
        elif not prediction and not example.label:
            tn += 1
        elif prediction:
            fp += 1
        else:
            fn += 1
    positives = tp + fn + abstained_positive
    negatives = tn + fp + abstained_negative
    covered = tp + tn + fp + fn
    correct = tp + tn
    return {
        "examples": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "abstained_positive": abstained_positive,
        "abstained_negative": abstained_negative,
        "accuracy": correct / total if total else 0.0,
        "balanced_accuracy": 0.5 * (tp / positives if positives else 0.0)
        + 0.5 * (tn / negatives if negatives else 0.0),
        "coverage": covered / total if total else 0.0,
        "selective_accuracy": correct / covered if covered else 0.0,
    }
