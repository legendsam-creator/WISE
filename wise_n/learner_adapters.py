"""Adapters that normalize WISE's distinct vocabulary learners.

The adapters preserve each learner's identity and evidence. They do not pretend
that utterance-level intent classification is equivalent to lexical grounding.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .semantic_ir import (
    INTENT_CLASSIFICATION_SCHEMA,
    SLOT_CLASSIFICATION_SCHEMA,
    SemanticEvidence,
    SemanticFrame,
    UnresolvedEvidence,
)

_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


@dataclass(frozen=True)
class GroundingBatch:
    evidence: tuple[SemanticEvidence, ...]
    unresolved: tuple[UnresolvedEvidence, ...]
    source: str


class LexicalGrounderAdapter:
    """Common adapter for the v0.3 learned grounder and v0.9 symbolic lexicon."""

    def __init__(self, learner: Any, source: str, threshold: float = 0.55) -> None:
        if not callable(getattr(learner, "ground", None)):
            raise TypeError("learner must expose ground(text, threshold)")
        self.learner = learner
        self.source = source
        self.threshold = float(threshold)

    def ground(self, text: str) -> GroundingBatch:
        tokens = self.learner.ground(text, self.threshold)
        evidence = tuple(
            SemanticEvidence(
                surface=token.token,
                label=token.label,
                start=token.start,
                end=token.end,
                confidence=token.confidence,
                source=self.source,
            )
            for token in tokens
            if token.label != "OTHER"
        )
        return GroundingBatch(evidence=evidence, unresolved=(), source=self.source)

    def interpret(self, text: str, concept_library: Any = None) -> SemanticFrame:
        from .composition import parse_compositional_query

        query = parse_compositional_query(
            text,
            self.learner,
            threshold=self.threshold,
            concept_library=concept_library,
        )
        batch = self.ground(text)
        return SemanticFrame.from_concept_query(
            query, self.source, batch.evidence, batch.unresolved
        )


class SymbolicGrounderAdapter(LexicalGrounderAdapter):
    """Adapter for v0.9's exact supervised word-to-symbol lexicon."""

    def __init__(self, learner: Any) -> None:
        super().__init__(learner, source="symbolic_grounder_v09", threshold=0.0)


class TinyLexicalGrounderAdapter(LexicalGrounderAdapter):
    """Adapter for the older compact supervised neural lexical grounder."""

    def __init__(self, learner: Any, threshold: float = 0.55) -> None:
        super().__init__(learner, source="tiny_lexical_grounder_v03", threshold=threshold)


class ContextualLexiconAdapter:
    """Adapter for v1.0's incrementally learned, context-sensitive lexicon."""

    def __init__(self, lexicon: Any) -> None:
        if not callable(getattr(lexicon, "ground_with_status", None)):
            raise TypeError("lexicon must expose ground_with_status(text)")
        self.lexicon = lexicon
        self.source = "contextual_lexicon_v10"

    @staticmethod
    def _locate(text: str, surface: str, cursor: int) -> tuple[int, int]:
        pattern = re.compile(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", re.I)
        match = pattern.search(text, cursor)
        if match is None:
            match = pattern.search(text)
        return (match.start(), match.end()) if match else (0, 0)

    def ground(self, text: str) -> GroundingBatch:
        grounded, unresolved = self.lexicon.ground_with_status(text)
        evidence = tuple(
            SemanticEvidence(
                surface=token.token,
                label=token.label,
                start=token.start,
                end=token.end,
                confidence=token.confidence,
                source=self.source,
            )
            for token in grounded
        )
        unresolved_items: list[UnresolvedEvidence] = []
        cursor = 0
        for surface, reason in unresolved:
            start, end = self._locate(text, surface, cursor)
            cursor = max(cursor, end)
            unresolved_items.append(
                UnresolvedEvidence(
                    surface=surface,
                    start=start,
                    end=end,
                    reason=reason,
                    source=self.source,
                )
            )
        return GroundingBatch(
            evidence=evidence,
            unresolved=tuple(unresolved_items),
            source=self.source,
        )

    def interpret(self, text: str) -> SemanticFrame:
        from .contextual_grounding_v10 import parse_contextual_query

        query = parse_contextual_query(text, self.lexicon)
        batch = self.ground(text)
        return SemanticFrame.from_concept_query(
            query, self.source, batch.evidence, batch.unresolved
        )


class SparseLabelMemoryAdapter:
    """Adapter for v1.1 utterance/slot classification, not command execution."""

    def __init__(
        self,
        memory: Any,
        source: str = "sparse_label_memory_v11",
        task_schema: str = INTENT_CLASSIFICATION_SCHEMA,
    ) -> None:
        if not callable(getattr(memory, "predict", None)):
            raise TypeError("memory must expose predict(text)")
        if task_schema not in {INTENT_CLASSIFICATION_SCHEMA, SLOT_CLASSIFICATION_SCHEMA}:
            raise ValueError("task_schema must be intent or slot classification")
        self.memory = memory
        self.source = source
        self.task_schema = task_schema

    def classify(self, text: str) -> SemanticFrame:
        prediction = self.memory.predict(text)
        return SemanticFrame.from_classification(prediction, self.source, self.task_schema)

    def learn(self, text: str, label: str) -> None:
        observe = getattr(self.memory, "observe", None)
        if not callable(observe):
            raise TypeError("memory must expose observe(text, label)")
        observe(text, label)



class SymbolicReasoningAdapter:
    """Normalize v0.4-v0.8 symbolic induction and discovery artifacts.

    Learned rules become typed, bounded WISE.SymbolicRule.v1 frames. Structural
    inventories and relation-equivalence findings become evidence-only frames.
    """

    @staticmethod
    def _rule_frame(
        *,
        source: str,
        name: str,
        root_type: str,
        root_attribute: str,
        predicates: list[dict[str, Any]],
        support: int | None = None,
        counterexamples: int | None = None,
        training_metrics: dict[str, Any] | None = None,
    ) -> SemanticFrame:
        task: dict[str, Any] = {
            "schema": "WISE.SymbolicRule.v1",
            "name": name,
            "root_type": root_type,
            "root_attribute": root_attribute,
            "predicates": predicates,
        }
        if support is not None:
            task["support"] = int(support)
        if counterexamples is not None:
            task["counterexamples"] = int(counterexamples)
        if training_metrics:
            task["training_metrics"] = dict(training_metrics)
        return SemanticFrame(task=task, source=source)

    @staticmethod
    def _literal_rule(concept: Any, source: str, metrics: dict[str, Any]) -> SemanticFrame:
        literals = tuple(getattr(concept, "literals", ()))
        root_types = [item.value for item in literals if item.kind == "node_type"]
        root_attributes = [item.value for item in literals if item.kind == "node_attribute"]
        if len(root_types) != 1 or len(root_attributes) != 1:
            raise ValueError("induced concept must have exactly one root type and attribute")
        predicates: list[dict[str, Any]] = []
        for literal in literals:
            if literal.kind in {"node_type", "node_attribute"}:
                continue
            if literal.kind != "outgoing_relation":
                raise ValueError(f"unsupported induced literal kind: {literal.kind}")
            predicates.append({
                "path": [{
                    "relation": literal.value,
                    "target_type": literal.target_type,
                    "target_attribute": literal.target_attribute,
                }],
                "negated": False,
            })
        return SymbolicReasoningAdapter._rule_frame(
            source=source,
            name=str(concept.name),
            root_type=root_types[0],
            root_attribute=root_attributes[0],
            predicates=predicates,
            support=getattr(concept, "support", getattr(concept, "labeled_positive_examples", None)),
            counterexamples=getattr(concept, "counterexamples", getattr(concept, "labeled_negative_examples", None)),
            training_metrics=metrics,
        )

    def from_induced_concept(self, concept: Any) -> SemanticFrame:
        """Adapt v0.4 InducedConcept."""
        return self._literal_rule(
            concept, "concept_inducer_v04",
            {"training_accuracy": float(concept.training_accuracy)},
        )

    def from_robust_concept(self, concept: Any) -> SemanticFrame:
        """Adapt v0.5 RobustConcept while retaining its coverage metric."""
        return self._literal_rule(
            concept, "noise_robust_inducer_v05",
            {
                "training_balanced_accuracy": float(concept.training_balanced_accuracy),
                "training_coverage": float(concept.training_coverage),
                "candidate_count": int(concept.candidate_count),
            },
        )

    def from_relational_concept(self, concept: Any) -> SemanticFrame:
        """Adapt v0.6 RelationalConcept, including multi-hop and negated paths."""
        predicates = []
        for predicate in concept.predicates:
            predicates.append({
                "path": [
                    {
                        "relation": step.relation,
                        "target_type": step.target_type,
                        "target_attribute": step.target_attribute,
                    }
                    for step in predicate.pattern.steps
                ],
                "negated": bool(predicate.negated),
            })
        return self._rule_frame(
            source="relational_path_inducer_v06",
            name=str(concept.name),
            root_type=str(concept.root_type),
            root_attribute=str(concept.root_attribute),
            predicates=predicates,
            support=int(concept.support),
            counterexamples=int(concept.counterexamples),
            training_metrics={
                "training_accuracy": float(concept.training_accuracy),
                "searched_patterns": int(concept.searched_patterns),
            },
        )

    @staticmethod
    def _discovery_frame(artifact_type: str, value: Any, source: str) -> SemanticFrame:
        to_dict = getattr(value, "to_dict", None)
        if not callable(to_dict):
            raise TypeError("discovery result must expose to_dict()")
        return SemanticFrame(
            task={
                "schema": "WISE.SymbolicDiscovery.v1",
                "artifact_type": artifact_type,
                "data": to_dict(),
            },
            source=source,
            confidence=1.0,
        )

    def from_primitive_inventory(self, inventory: Any) -> SemanticFrame:
        """Adapt v0.7 PrimitiveInventory as non-executable discovery evidence."""
        return self._discovery_frame(
            "primitive_inventory", inventory, "primitive_inventory_discovery_v07"
        )

    def from_relation_equivalence(self, discovery: Any) -> SemanticFrame:
        """Adapt v0.8 EquivalenceDiscovery as non-executable evidence."""
        return self._discovery_frame(
            "relation_equivalence", discovery, "behavioral_equivalence_discovery_v08"
        )
