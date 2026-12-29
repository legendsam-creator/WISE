from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .composition import ConceptQuery
from .contextual_grounding_v10 import ContextualLexicon, parse_contextual_query
from .world import World, reference_evaluate


@dataclass(frozen=True)
class ContextualWISEResult:
    task_ir: dict[str, Any]
    answer: Any
    parse_ms: float
    execute_ms: float
    verified: bool


class WISENContextual:
    """WISE-N v1.0 research route: incremental contextual lexical learning."""

    name = "wise_n_contextual_v10"

    def __init__(self, lexicon: ContextualLexicon) -> None:
        self.lexicon = lexicon

    def learn_word(self, surface: str, label: str, context: str = "") -> None:
        self.lexicon.add_example(surface, label, context)

    def interpret(self, text: str) -> ConceptQuery:
        return parse_contextual_query(text, self.lexicon)

    def solve(self, text: str, world: World) -> ContextualWISEResult:
        started = time.perf_counter()
        query = self.interpret(text)
        parsed = time.perf_counter()
        answer = world.evaluate(query)
        executed = time.perf_counter()
        expected = reference_evaluate(world, query)
        return ContextualWISEResult(
            task_ir=query.to_task_ir(),
            answer=answer,
            parse_ms=(parsed - started) * 1000,
            execute_ms=(executed - parsed) * 1000,
            verified=answer == expected,
        )
