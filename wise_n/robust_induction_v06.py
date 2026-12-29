from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .induction import ConceptInductionError
from .world import World


@dataclass(frozen=True, order=True)
class PathStep:
    """One typed edge traversal in a root-anchored relational path."""
    relation: str
    target_type: str
    target_attribute: str

    def __post_init__(self) -> None:
        if not self.relation or not self.target_type or not self.target_attribute:
            raise ValueError("path steps require a relation, target type and target attribute")


@dataclass(frozen=True, order=True)
class PathPattern:
    """An ordered sequence of typed edge traversals."""
    steps: tuple[PathStep, ...]

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("a path pattern must contain at least one step")

    @property
    def depth(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict:
        return {
            "steps": [
                {
                    "relation": step.relation,
                    "target_type": step.target_type,
                    "target_attribute": step.target_attribute,
                }
                for step in self.steps
            ]
        }


@dataclass(frozen=True, order=True)
class SignedPathPredicate:
    """An existential path predicate, optionally negated."""
    pattern: PathPattern
    negated: bool = False

    def matches(self, world: World, node_id: str) -> bool:
        present = path_exists(world, node_id, self.pattern)
        return not present if self.negated else present

    def to_dict(self) -> dict:
        return {"path": self.pattern.to_dict(), "negated": self.negated}


def path_exists(world: World, root_id: str, pattern: PathPattern) -> bool:
    """Evaluate an exact typed path without unbounded graph recursion."""
    nodes = {node.node_id: node for node in world.nodes}
    if root_id not in nodes:
        return False
    outgoing: dict[str, list] = {}
    for edge in world.edges:
        outgoing.setdefault(edge.source, []).append(edge)
    frontier = {root_id}
    for step in pattern.steps:
        next_frontier: set[str] = set()
        for source_id in frontier:
            for edge in outgoing.get(source_id, ()):
                if edge.relation != step.relation:
                    continue
                target = nodes.get(edge.target)
                if (
                    target is not None
                    and target.kind == step.target_type
                    and step.target_attribute in target.attributes
                ):
                    next_frontier.add(target.node_id)
        if not next_frontier:
            return False
        frontier = next_frontier
    return bool(frontier)


def enumerate_path_patterns(world: World, root_id: str, max_depth: int = 3) -> set[PathPattern]:
    """Mine path signatures present in an example, up to max_depth."""
    if max_depth < 1:
        raise ValueError("max_depth must be at least one")
    nodes = {node.node_id: node for node in world.nodes}
    if root_id not in nodes:
        return set()
    outgoing: dict[str, list] = {}
    for edge in world.edges:
        outgoing.setdefault(edge.source, []).append(edge)
    found: set[PathPattern] = set()

    def walk(current_id: str, prefix: tuple[PathStep, ...]) -> None:
        if len(prefix) >= max_depth:
            return
        for edge in outgoing.get(current_id, ()):
            target = nodes.get(edge.target)
            if target is None:
                continue
            for attribute in sorted(target.attributes):
                step = PathStep(edge.relation, target.kind, attribute)
                path = prefix + (step,)
                found.add(PathPattern(path))
                walk(target.node_id, path)

    walk(root_id, ())
    return found


@dataclass(frozen=True)
class LabeledGraphExample:
    world: World
    node_id: str
    positive: bool


@dataclass(frozen=True)
class RelationalConcept:
    """A bounded conjunctive rule over a typed root and signed relational paths."""
    name: str
    root_type: str
    root_attribute: str
    predicates: tuple[SignedPathPredicate, ...]
    support: int
    counterexamples: int
    training_accuracy: float
    searched_patterns: int

    def matches(self, world: World, node_id: str) -> bool:
        nodes = {node.node_id: node for node in world.nodes}
        root = nodes.get(node_id)
        if root is None or root.kind != self.root_type:
            return False
        if self.root_attribute not in root.attributes:
            return False
        return all(predicate.matches(world, node_id) for predicate in self.predicates)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "root_type": self.root_type,
            "root_attribute": self.root_attribute,
            "predicates": [item.to_dict() for item in self.predicates],
            "support": self.support,
            "counterexamples": self.counterexamples,
            "training_accuracy": self.training_accuracy,
            "searched_patterns": self.searched_patterns,
        }


class RelationalConceptInducer:
    """Induce a bounded conjunction of observed paths and their negations.

    A candidate signed path must be true for all positive examples. A bounded
    greedy set-cover pass selects predicates that jointly exclude negatives.
    The learner is not shown a target definition or a task-template label.
    """

    def __init__(self, max_depth: int = 3, max_predicates: int = 4, max_patterns: int = 512):
        if max_depth < 1 or max_predicates < 1 or max_patterns < 1:
            raise ValueError("induction search bounds must be positive")
        self.max_depth = max_depth
        self.max_predicates = max_predicates
        self.max_patterns = max_patterns

    def induce(self, name: str, examples: Sequence[LabeledGraphExample]) -> RelationalConcept:
        if not name.strip():
            raise ConceptInductionError("concept name cannot be empty")
        positives = [item for item in examples if item.positive]
        negatives = [item for item in examples if not item.positive]
        if not positives or not negatives:
            raise ConceptInductionError("induction requires positive and negative examples")

        positive_roots = []
        for item in positives:
            node = next((node for node in item.world.nodes if node.node_id == item.node_id), None)
            if node is None:
                raise ConceptInductionError("a positive example refers to a missing root node")
            positive_roots.append(node)
        root_types = {root.kind for root in positive_roots}
        if len(root_types) != 1:
            raise ConceptInductionError("positive examples must share one root type")
        common_attributes = set(positive_roots[0].attributes)
        for root in positive_roots[1:]:
            common_attributes.intersection_update(root.attributes)
        if not common_attributes:
            raise ConceptInductionError("positive examples must share a root attribute")
        root_type = next(iter(root_types))
        root_attribute = sorted(common_attributes)[0]

        patterns: set[PathPattern] = set()
        for example in examples:
            patterns.update(enumerate_path_patterns(example.world, example.node_id, self.max_depth))
            if len(patterns) > self.max_patterns:
                raise ConceptInductionError(
                    f"observed path vocabulary exceeded cap {self.max_patterns}"
                )
        ordered_patterns = sorted(patterns)

        candidates: list[tuple[SignedPathPredicate, frozenset[int]]] = []
        for pattern in ordered_patterns:
            states = [
                path_exists(item.world, item.node_id, pattern)
                for item in positives
            ]
            if all(states):
                predicate = SignedPathPredicate(pattern, False)
            elif not any(states):
                predicate = SignedPathPredicate(pattern, True)
            else:
                continue
            excluded = frozenset(
                index for index, item in enumerate(negatives)
                if not predicate.matches(item.world, item.node_id)
            )
            if excluded:
                candidates.append((predicate, excluded))

        if not candidates:
            raise ConceptInductionError(
                "no positive-consistent path predicate distinguishes the negatives"
            )

        uncovered = set(range(len(negatives)))
        selected: list[SignedPathPredicate] = []
        while uncovered:
            ranked = sorted(
                candidates,
                key=lambda item: (
                    -len(item[1] & uncovered),
                    item[0].pattern.depth,
                    item[0].negated,
                    item[0].pattern,
                ),
            )
            best_predicate, covered = ranked[0]
            gain = covered & uncovered
            if not gain or best_predicate in selected:
                raise ConceptInductionError("bounded path induction stalled before covering negatives")
            selected.append(best_predicate)
            uncovered.difference_update(gain)
            if len(selected) > self.max_predicates:
                raise ConceptInductionError(
                    f"concept requires more than {self.max_predicates} path predicates"
                )

        concept = RelationalConcept(
            name=name.strip(),
            root_type=root_type,
            root_attribute=root_attribute,
            predicates=tuple(selected),
            support=len(positives),
            counterexamples=len(negatives),
            training_accuracy=1.0,
            searched_patterns=len(ordered_patterns),
        )
        if not all(concept.matches(item.world, item.node_id) for item in positives):
            raise AssertionError("inducer generated a rule that rejects a positive example")
        if any(concept.matches(item.world, item.node_id) for item in negatives):
            raise AssertionError("inducer generated a rule that accepts a negative example")
        return concept


# Public name used by the v0.6 tests and benchmark.
PathConceptInducer = RelationalConceptInducer


@dataclass(frozen=True)
class LogicExpression:
    """A Boolean expression tree over independently induced relational concepts."""
    operator: str
    concept: RelationalConcept | None = None
    children: tuple["LogicExpression", ...] = ()

    def __post_init__(self) -> None:
        if self.operator == "concept":
            if self.concept is None or self.children:
                raise ValueError("concept expression requires one concept and no children")
        elif self.operator == "not":
            if self.concept is not None or len(self.children) != 1:
                raise ValueError("NOT expression requires exactly one child")
        elif self.operator in {"and", "or"}:
            if self.concept is not None or len(self.children) < 2:
                raise ValueError("AND/OR expressions require at least two children")
        else:
            raise ValueError(f"unsupported Boolean operator: {self.operator}")

    def matches(self, world: World, node_id: str) -> bool:
        if self.operator == "concept":
            assert self.concept is not None
            return self.concept.matches(world, node_id)
        if self.operator == "not":
            return not self.children[0].matches(world, node_id)
        if self.operator == "and":
            return all(child.matches(world, node_id) for child in self.children)
        return any(child.matches(world, node_id) for child in self.children)

    def to_dict(self) -> dict:
        if self.operator == "concept":
            assert self.concept is not None
            return {"operator": "concept", "concept": self.concept.to_dict()}
        return {
            "operator": self.operator,
            "children": [child.to_dict() for child in self.children],
        }


class RelationalConceptLibrary:
    def __init__(self) -> None:
        self._concepts: dict[str, RelationalConcept] = {}

    def add(self, concept: RelationalConcept) -> None:
        if concept.name in self._concepts:
            raise ConceptInductionError(f"concept {concept.name!r} already exists")
        self._concepts[concept.name] = concept

    def get(self, name: str) -> RelationalConcept:
        try:
            return self._concepts[name]
        except KeyError as exc:
            raise ConceptInductionError(f"unknown concept: {name}") from exc

    def ref(self, name: str) -> LogicExpression:
        return LogicExpression("concept", concept=self.get(name))

    def negate(self, name: str) -> LogicExpression:
        return LogicExpression("not", children=(self.ref(name),))

    def any_of(self, *names: str) -> LogicExpression:
        return LogicExpression("or", children=tuple(self.ref(name) for name in names))

    def all_of(self, *expressions: LogicExpression) -> LogicExpression:
        return LogicExpression("and", children=tuple(expressions))


@dataclass
class _TreeNode:
    prediction: bool
    feature: PathPattern | None = None
    branches: dict[bool, "_TreeNode"] = field(default_factory=dict)


class PathDecisionTree:
    """Greedy Gini baseline over the same mined path features and component labels."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 3):
        if max_depth < 1 or min_samples_leaf < 1:
            raise ValueError("tree bounds must be positive")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.features: tuple[PathPattern, ...] = ()
        self._root: _TreeNode | None = None

    @staticmethod
    def _gini(examples: Sequence[LabeledGraphExample]) -> float:
        if not examples:
            return 0.0
        rate = sum(item.positive for item in examples) / len(examples)
        return 2.0 * rate * (1.0 - rate)

    def fit(self, examples: Sequence[LabeledGraphExample], features: Sequence[PathPattern]):
        if not any(item.positive for item in examples) or not any(not item.positive for item in examples):
            raise ValueError("decision tree requires positive and negative examples")
        self.features = tuple(sorted(set(features)))
        matrix = {
            feature: [path_exists(item.world, item.node_id, feature) for item in examples]
            for feature in self.features
        }

        def grow(indices: list[int], depth: int, used: frozenset[PathPattern]) -> _TreeNode:
            rows = [examples[index] for index in indices]
            positives = sum(item.positive for item in rows)
            node = _TreeNode(positives * 2 > len(rows))
            if depth >= self.max_depth or len(rows) < 2 * self.min_samples_leaf:
                return node
            impurity = self._gini(rows)
            best_gain = 0.0
            best_feature = None
            best_groups = None
            for feature in self.features:
                if feature in used:
                    continue
                yes = [index for index in indices if matrix[feature][index]]
                no = [index for index in indices if not matrix[feature][index]]
                if len(yes) < self.min_samples_leaf or len(no) < self.min_samples_leaf:
                    continue
                weighted = (
                    len(yes) / len(indices) * self._gini([examples[i] for i in yes])
                    + len(no) / len(indices) * self._gini([examples[i] for i in no])
                )
                gain = impurity - weighted
                if gain > best_gain + 1e-12:
                    best_gain, best_feature, best_groups = gain, feature, (yes, no)
            if best_feature is None or best_groups is None:
                return node
            node.feature = best_feature
            next_used = used | {best_feature}
            node.branches = {
                True: grow(best_groups[0], depth + 1, next_used),
                False: grow(best_groups[1], depth + 1, next_used),
            }
            return node

        self._root = grow(list(range(len(examples))), 0, frozenset())
        return self

    def predict(self, world: World, node_id: str) -> bool:
        if self._root is None:
            raise RuntimeError("decision tree has not been fitted")
        node = self._root
        while node.feature is not None:
            state = path_exists(world, node_id, node.feature)
            node = node.branches[state]
        return node.prediction


def collect_path_vocabulary(
    examples: Iterable[LabeledGraphExample],
    max_depth: int = 3,
) -> tuple[PathPattern, ...]:
    vocabulary: set[PathPattern] = set()
    for example in examples:
        vocabulary.update(enumerate_path_patterns(example.world, example.node_id, max_depth))
    return tuple(sorted(vocabulary))


def binary_metrics(expected: Sequence[bool], predicted: Sequence[bool]) -> dict:
    if len(expected) != len(predicted) or not expected:
        raise ValueError("metrics require equally sized, non-empty vectors")
    tp = sum(y and p for y, p in zip(expected, predicted))
    tn = sum((not y) and (not p) for y, p in zip(expected, predicted))
    fp = sum((not y) and p for y, p in zip(expected, predicted))
    fn = sum(y and (not p) for y, p in zip(expected, predicted))
    positives, negatives = tp + fn, tn + fp
    return {
        "examples": len(expected),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / len(expected),
        "balanced_accuracy": 0.5 * (tp / positives if positives else 0.0)
        + 0.5 * (tn / negatives if negatives else 0.0),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else 0.0,
    }
