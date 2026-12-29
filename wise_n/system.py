from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .composition import ConceptQuery, parse_compositional_query
from .concepts import ConceptLibrary
from .grounder import TinyLexicalGrounder
from .world import World


@dataclass(frozen=True)
class WISEResult:
    task_ir: dict[str, Any]
    answer: Any
    parse_ms: float
    execute_ms: float
    verified: bool


class WISENCompositional:
    """WISE-N v0.3: learned primitive grounding + typed compositional semantics."""

    name = "wise_n_compositional"

    def __init__(self, grounder: TinyLexicalGrounder, concept_library: ConceptLibrary | None = None):
        self.grounder = grounder
        self.concepts = concept_library or ConceptLibrary()

    def define(self, text: str) -> str:
        """Acquire a new named concept from a compositional definition."""
        return self.concepts.define_from_text(text, self.grounder)

    def interpret(self, text: str) -> ConceptQuery:
        return parse_compositional_query(text, self.grounder, concept_library=self.concepts)

    def solve(self, text: str, world: World) -> WISEResult:
        t0 = time.perf_counter()
        query = self.interpret(text)
        t1 = time.perf_counter()
        answer = world.evaluate(query)
        t2 = time.perf_counter()
        from .world import reference_evaluate
        expected = reference_evaluate(world, query)
        return WISEResult(
            task_ir=query.to_task_ir(),
            answer=answer,
            parse_ms=(t1 - t0) * 1000,
            execute_ms=(t2 - t1) * 1000,
            verified=answer == expected,
        )
