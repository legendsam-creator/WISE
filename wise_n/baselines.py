from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .composition import ConceptQuery


class ExactCompositionMemorizer:
    """Baseline that knows only complete query signatures observed in training."""
    name = "exact_composition_memorizer"

    def __init__(self, training_queries: Iterable[ConceptQuery]):
        self.seen = {self.signature(q) for q in training_queries}

    @staticmethod
    def signature(q: ConceptQuery) -> tuple:
        return (q.action, q.base_type, q.base_attribute,
                tuple((c.relation, c.target_type, c.target_attribute) for c in q.constraints))

    def accepts(self, q: ConceptQuery) -> bool:
        return self.signature(q) in self.seen


class FlatIntentBaseline:
    """A deliberately limited single-label baseline like the v0.2 task classifier."""
    name = "flat_single_intent"

    def accepts(self, q: ConceptQuery) -> bool:
        return len(q.constraints) == 1


@dataclass
class Scores:
    total: int = 0
    parsed: int = 0
    exact_ir: int = 0
    answer_correct: int = 0
    verified: int = 0
    memorizer_accepted: int = 0
    flat_accepted: int = 0

    def report(self) -> dict[str, float | int]:
        d = self.__dict__.copy()
        for key in ("parsed", "exact_ir", "answer_correct", "verified", "memorizer_accepted", "flat_accepted"):
            d[key + "_rate"] = getattr(self, key) / self.total if self.total else 0.0
        return d
