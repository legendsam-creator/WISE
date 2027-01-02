"""Connect contextual utterance construction to bounded hybrid reasoning.

This adapter wires WISE's existing contextual sense candidates and evidence-
carrying meaning graph into the bidirectional symbolic reasoner. Feedback is
still advisory: only an explicitly supplied refiner may revise candidate-level
fields, and the reasoner validates that no evidence or truth-bearing claim is
changed or manufactured.
"""
from __future__ import annotations

from .english_meaning_graph_v2 import PredicateRoleFrameLearner, build_utterance_meaning_v2
from .hybrid_reasoning_v1 import FeedbackRefiner, HybridReasoningEngine, HybridReasoningResult
from .linguistic_transfer_v17 import EnglishLinguisticTransfer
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
        self.analyzer = analyzer
        self.sense_disambiguator = sense_disambiguator
        self.role_frames = role_frames
        self.sense_model_parameters = dict(sense_model_parameters or {})
        self.reasoner = reasoner or HybridReasoningEngine()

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
