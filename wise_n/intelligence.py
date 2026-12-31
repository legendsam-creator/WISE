"""Common entry point for WISE's structured reasoning services.

The suite composes mathematical reasoning, decision analysis and trace auditing.
It does not claim autonomous general intelligence or parse arbitrary prose.
"""
from __future__ import annotations

from .cognition import ReasoningAuditor, ReasoningTrace, AuditReport
from .mathematics import MathProblem, MathReasoner, MathResult
from .wisdom import (
    DecisionProblem,
    JudgmentEngine,
    JudgmentProfile,
    JudgmentReport,
)


class WISEIntelligence:
    """Coordinated API for the first structured reasoning capabilities."""

    def __init__(self) -> None:
        self.math_reasoner = MathReasoner()
        self.judgment_engine = JudgmentEngine()
        self.reasoning_auditor = ReasoningAuditor()

    def solve_math(self, problem: MathProblem | object) -> MathResult:
        if hasattr(problem, "task_schema"):
            return self.math_reasoner.solve_frame(problem)  # type: ignore[arg-type]
        if not isinstance(problem, MathProblem):
            raise TypeError("solve_math requires MathProblem or a WISE.MathProblem.v1 SemanticFrame")
        return self.math_reasoner.solve(problem)

    def assess_decision(
        self,
        problem: DecisionProblem | object,
        profile: JudgmentProfile | None = None,
    ) -> JudgmentReport:
        if hasattr(problem, "task_schema"):
            return self.judgment_engine.assess_frame(problem, profile)  # type: ignore[arg-type]
        if not isinstance(problem, DecisionProblem):
            raise TypeError("assess_decision requires DecisionProblem or a WISE.DecisionProblem.v1 SemanticFrame")
        return self.judgment_engine.assess(problem, profile)

    def audit_reasoning(self, trace: ReasoningTrace) -> AuditReport:
        return self.reasoning_auditor.audit(trace)


ReasoningSuite = WISEIntelligence
