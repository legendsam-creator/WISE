"""Compact non-neural reasoning over WISE's validated utterance meaning graph.

This module joins the existing syntax-to-meaning adapter with the bounded
symbolic rule engine. It does not parse arbitrary raw English by itself:
callers supply a WISE PreparedSentence or a validated UtteranceMeaning.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from .utterance_meaning_adapter_v1 import (
    DEFAULT_ARGUMENT_CONFIDENCE,
    adapt_prepared_sentence,
)
from .utterance_meaning_v1 import UtteranceMeaning
from .utterance_rulebook_v1 import (
    UtteranceReasoningResult,
    UtteranceRuleReasoner,
)

COMPACT_SYMBOLIC_REASONER_SCHEMA = "WISE.CompactSymbolicReasoner.v1"


@dataclass(frozen=True)
class CompactSymbolicAnalysis:
    """A meaning graph and its evidence-preserving symbolic consequences."""

    schema: str
    meaning: UtteranceMeaning
    reasoning: UtteranceReasoningResult

    @property
    def executable(self) -> bool:
        # Reasoning outputs are evidence, never permission to perform actions.
        return False


class CompactSymbolicReasoner:
    """Small rule-based reasoner with explicit fact and rule-match ceilings.

    The rule core uses only Python's standard library. Its default inference
    ceilings are 8,000 facts and 20,000 rule matches per inference. These are
    work/memory guards for the symbolic store, not a claim about total process
    RSS. No neural weights, vector index, or retained training corpus is used.
    """

    def __init__(
        self,
        *,
        max_facts: int = 8_000,
        max_rule_matches: int = 20_000,
        minimum_argument_confidence: float = DEFAULT_ARGUMENT_CONFIDENCE,
    ) -> None:
        if (
            isinstance(minimum_argument_confidence, bool)
            or not isinstance(minimum_argument_confidence, (int, float))
            or not isfinite(float(minimum_argument_confidence))
            or not 0.0 <= float(minimum_argument_confidence) <= 1.0
        ):
            raise ValueError("minimum_argument_confidence must be a finite number between 0 and 1")
        self.reasoner = UtteranceRuleReasoner(
            max_facts=max_facts,
            max_rule_matches=max_rule_matches,
        )
        self.minimum_argument_confidence = float(minimum_argument_confidence)

    def reason_meaning(self, meaning: UtteranceMeaning) -> CompactSymbolicAnalysis:
        """Reason over a validated meaning graph without mutating it."""
        if not isinstance(meaning, UtteranceMeaning):
            raise TypeError("meaning must be a validated UtteranceMeaning")
        result = self.reasoner.reason(meaning)
        return CompactSymbolicAnalysis(
            COMPACT_SYMBOLIC_REASONER_SCHEMA,
            meaning,
            result,
        )

    def analyse_prepared_sentence(
        self,
        prepared_sentence: object,
        *,
        lenticular_cases: Iterable[object] = (),
    ) -> CompactSymbolicAnalysis:
        """Adapt one WISE PreparedSentence, then derive supported consequences.

        The upstream WISE linguistic pipeline remains responsible for token,
        mention and dependency analysis. LSE alternatives can be supplied, but
        the adapter keeps unresolved alternatives as candidates.
        """
        meaning = adapt_prepared_sentence(
            prepared_sentence,
            lenticular_cases=lenticular_cases,
            minimum_argument_confidence=self.minimum_argument_confidence,
        )
        return self.reason_meaning(meaning)

    def analyse_prepared_document(
        self,
        prepared_sentences: Iterable[object],
    ):
        """Build a document graph with clause links, cross-sentence references,
        and speech-act/quotation frames.

        Each sentence is adapted independently first. The document composer
        then links only evidence-backed candidates across those validated
        graphs; uncertain antecedents and clause attachments stay unresolved
        or hypothesized. This method does not convert them into rule facts.
        """
        from .compositional_discourse_v1 import analyse_prepared_document

        return analyse_prepared_document(
            tuple(prepared_sentences),
            minimum_argument_confidence=self.minimum_argument_confidence,
        )
