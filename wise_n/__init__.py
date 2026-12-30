"""WISE-N experimental prototype with lazy public imports.

Importing the package or the v0.9 symbolic route does not load NumPy or the
legacy numerical lexical grounder. The older learned path remains opt-in.
"""

__all__ = ["TinyLexicalGrounder", "WISENCompositional", "SemanticFrame", "UnifiedWISE", "WorldTaskExecutor", "EndToEndWISE", "VerifiedMemory", "QueryPlanner"]


def __getattr__(name: str):
    if name == "TinyLexicalGrounder":
        from .grounder import TinyLexicalGrounder
        return TinyLexicalGrounder
    if name == "WISENCompositional":
        from .system import WISENCompositional
        return WISENCompositional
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
