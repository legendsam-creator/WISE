"""Connect contextual utterance construction to bounded hybrid reasoning.

This adapter wires WISE's contextual sense candidates and evidence-carrying
meaning graph into bidirectional symbolic reasoning and lexical-sense feedback.
All feedback remains advisory; it never selects or promotes a lexical sense.
"""
from __future__ import annotations

from typing import Iterable, Mapping

from .english_meaning_graph_v2 import PredicateRoleFrameLearner, build_utterance_meaning_v2
from .hybrid_reasoning_v1 import FeedbackRefiner, HybridReasoningEngine, HybridReasoningResult
from .lexical_feedback_v1 import (
    ContextualSenseRelation,
    LexicalFeedbackResult,
    LexicalSenseFeedbackEngine,
    candidates_from_mention,
)
from .linguistic_transfer_v17 import EnglishLinguisticTransfer
from .utterance_meaning_v1 import UtteranceMeaning
from .word_sense_v16 import SparseSenseDisambiguator


class HybridSemanticAdapter:
    """Build contextual meaning, reason over it, and expose bounded feedback."""

    def __init__(
        self,
        analyzer: EnglishLinguisticTransfer,
        *,
        sense_disambiguator: SparseSenseDisambiguator | None = None,
        role_frames: PredicateRoleFrameLearner | None = None,
        sense_model_parameters: dict | None = None,
        reasoner: HybridReasoningEngine | None = None,
        lexical_feedback: LexicalSenseFeedbackEngine | None = None,
    ) -> None:
        if not callable(getattr(analyzer, "analyze", None)):
            raise TypeError("analyzer must expose analyze(text)")
        if sense_disambiguator is not None and not isinstance(
            sense_disambiguator, SparseSenseDisambiguator
        ):
            raise TypeError("sense_disambiguator must be a SparseSenseDisambiguator")
        if role_frames is not None and not isinstance(role_frames, PredicateRoleFrameLearner):
            raise TypeError("role_frames must be a PredicateRoleFrameLearner")
        if sense_model_parameters is not None and not isinstance(sense_model_parameters, dict):
            raise TypeError("sense_model_parameters must be a mapping")
        if lexical_feedback is not None and not isinstance(
            lexical_feedback, LexicalSenseFeedbackEngine
        ):
            raise TypeError("lexical_feedback must be a LexicalSenseFeedbackEngine")
        self.analyzer = analyzer
        self.sense_disambiguator = sense_disambiguator
        self.role_frames = role_frames
        self.sense_model_parameters = dict(sense_model_parameters or {})
        self.reasoner = reasoner or HybridReasoningEngine()
        self.lexical_feedback = lexical_feedback or LexicalSenseFeedbackEngine()

    def analyze(
        self,
        text: str,
        *,
        refiner: FeedbackRefiner | None = None,
        max_rounds: int = 1,
        utterance_id: str | None = None,
        diagnostics: dict | None = None,
        **meaning_options,
    ) -> HybridReasoningResult:
        """Build a contextual meaning graph and run bounded symbolic feedback."""
        reserved = {
            "analyzer", "sense_disambiguator", "role_frames",
            "sense_model_parameters", "utterance_id", "diagnostics",
        }
        overlap = reserved.intersection(meaning_options)
        if overlap:
            raise ValueError(f"adapter-owned options cannot be overridden: {sorted(overlap)}")
        meaning = build_utterance_meaning_v2(
            text,
            self.analyzer,
            role_frames=self.role_frames,
            sense_disambiguator=self.sense_disambiguator,
            sense_model_parameters=self.sense_model_parameters,
            utterance_id=utterance_id,
            diagnostics=diagnostics,
            **meaning_options,
        )
        return self.reasoner.run(meaning, refiner=refiner, max_rounds=max_rounds)

    def rerank_lexical_candidates(
        self,
        meaning: UtteranceMeaning,
        mention_id: str,
        base_scores: Mapping[str, float],
        relations: Iterable[ContextualSenseRelation],
        *,
        weight: float = 0.1,
    ) -> LexicalFeedbackResult:
        """Return an advisory lexical ranking for one existing meaning mention."""
        if not isinstance(meaning, UtteranceMeaning):
            raise TypeError("meaning must be a validated UtteranceMeaning")
        mention = next(
            (item for item in meaning.mentions if item.mention_id == mention_id),
            None,
        )
        if mention is None:
            raise ValueError(f"unknown meaning mention: {mention_id}")
        candidates = candidates_from_mention(mention)
        return self.lexical_feedback.rerank(
            mention_id, candidates, base_scores, relations, weight=weight
        )
