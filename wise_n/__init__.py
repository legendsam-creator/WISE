"""WISE-N experimental prototype with lazy public imports.

Importing the package or the v0.9 symbolic route does not load NumPy or the
legacy numerical lexical grounder. The older learned path remains opt-in.
"""

__all__ = ["TinyLexicalGrounder", "WISENCompositional", "SemanticFrame", "UnifiedWISE", "WorldTaskExecutor", "EndToEndWISE", "VerifiedMemory", "QueryPlanner", "LogicQueryAgent", "LogicQueryInterpreter", "LogicQueryPlanner", "ExampleConceptLearner", "ReasoningOperatorDiscovery", "WordNetLexicalGraph", "WordNetSemanticBridge", "UtteranceMeaning", "MeaningEvidence", "MeaningMention", "EntityNode", "PredicateNode", "EventFrame", "RoleAssignment", "SemanticRelation", "DiscourseLink", "ScopeOperator", "InterpretationGroup", "UnresolvedSpan", "adapt_prepared_sentence", "adapt_prepared_sentences", "UtteranceRuleReasoner", "UtteranceReasoningResult", "DerivedFact", "meaning_to_rule_facts", "wordnet_relation_candidates", "PredicateRoleFrameLearner", "build_utterance_meaning_v2", "EnglishLinguisticTransfer", "MRSRepresentation", "DRSRepresentation", "build_mrs", "build_drs"]


def __getattr__(name: str):
    if name == "TinyLexicalGrounder":
        from .grounder import TinyLexicalGrounder
        return TinyLexicalGrounder
    if name == "WISENCompositional":
        from .system import WISENCompositional
        return WISENCompositional
    if name in {
        "UtteranceMeaning", "MeaningEvidence", "MeaningMention", "EntityNode",
        "PredicateNode", "EventFrame", "RoleAssignment", "SemanticRelation",
        "DiscourseLink", "ScopeOperator", "InterpretationGroup", "UnresolvedSpan",
    }:
        from . import utterance_meaning_v1
        return getattr(utterance_meaning_v1, name)
    if name in {"adapt_prepared_sentence", "adapt_prepared_sentences"}:
        from . import utterance_meaning_adapter_v1
        return getattr(utterance_meaning_adapter_v1, name)
    if name in {
        "UtteranceRuleReasoner", "UtteranceReasoningResult", "DerivedFact",
        "meaning_to_rule_facts", "wordnet_relation_candidates",
    }:
        from . import utterance_rulebook_v1
        return getattr(utterance_rulebook_v1, name)
    if name in {"PredicateRoleFrameLearner", "build_utterance_meaning_v2"}:
        from . import english_meaning_graph_v2
        return getattr(english_meaning_graph_v2, name)
    if name == "EnglishLinguisticTransfer":
        from .linguistic_transfer_v17 import EnglishLinguisticTransfer
        return EnglishLinguisticTransfer
    if name in {"MRSRepresentation", "DRSRepresentation", "build_mrs", "build_drs"}:
        from . import mrs_drs_v1
        return getattr(mrs_drs_v1, name)
    if name == "SemanticFrame":
        from .semantic_ir import SemanticFrame
        return SemanticFrame
    if name == "UnifiedWISE":
        from .unified import UnifiedWISE
        return UnifiedWISE
    if name == "WorldTaskExecutor":
        from .unified import WorldTaskExecutor
        return WorldTaskExecutor
    if name in {"EndToEndWISE", "VerifiedMemory", "QueryPlanner"}:
        from .agent_v13 import EndToEndWISE, QueryPlanner, VerifiedMemory
        return {"EndToEndWISE": EndToEndWISE, "VerifiedMemory": VerifiedMemory, "QueryPlanner": QueryPlanner}[name]
    if name in {"LogicQueryAgent", "LogicQueryInterpreter", "LogicQueryPlanner"}:
        from .logic_query_v14 import LogicQueryAgent, LogicQueryInterpreter, LogicQueryPlanner
        return {"LogicQueryAgent": LogicQueryAgent, "LogicQueryInterpreter": LogicQueryInterpreter, "LogicQueryPlanner": LogicQueryPlanner}[name]
    if name in {"WordNetLexicalGraph", "WordNetSemanticBridge"}:
        from .wordnet_semantics_v15 import WordNetLexicalGraph, WordNetSemanticBridge
        return {"WordNetLexicalGraph": WordNetLexicalGraph, "WordNetSemanticBridge": WordNetSemanticBridge}[name]
    if name in {"ExampleConceptLearner", "ReasoningOperatorDiscovery"}:
        from .concept_operator_v14 import ExampleConceptLearner, ReasoningOperatorDiscovery
        return {"ExampleConceptLearner": ExampleConceptLearner, "ReasoningOperatorDiscovery": ReasoningOperatorDiscovery}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
