from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .composition import ConceptQuery, ParseError, parse_compositional_query
from .symbolic_grounding_v09 import SymbolicGrounder
from .world import World, reference_evaluate


@dataclass(frozen=True)
class SymbolicWISEResult:
    task_ir: dict[str, Any]
    answer: Any
    parse_ms: float
    execute_ms: float
    verified: bool


class WISENSymbolic:
    """WISE-N v0.9: dependency-light symbolic language-to-TaskIR route."""

    name = "wise_n_symbolic_v09"

    def __init__(self, grounder: SymbolicGrounder) -> None:
        self.grounder = grounder

    def interpret(self, text: str) -> ConceptQuery:
        return parse_compositional_query(text, self.grounder)

    def solve(self, text: str, world: World) -> SymbolicWISEResult:
        started = time.perf_counter()
        query = self.interpret(text)
        parsed = time.perf_counter()
        answer = world.evaluate(query)
        executed = time.perf_counter()
        expected = reference_evaluate(world, query)
        return SymbolicWISEResult(
            task_ir=query.to_task_ir(),
            answer=answer,
            parse_ms=(parsed - started) * 1000,
            execute_ms=(executed - parsed) * 1000,
            verified=answer == expected,
        )
