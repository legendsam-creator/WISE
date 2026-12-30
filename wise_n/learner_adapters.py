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
